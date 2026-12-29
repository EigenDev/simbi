// =============================================================================
// multirate.rs
//
// three coarse Riemann evaluations supply two fine SSP-RK3 steps.
// a rejected projection switches the remaining stages to direct solves.
//
// usage:
//   let mut fans = Coarse::default();
//   let ready = fans.supply(hier, stage);
// =============================================================================

use super::*;
use symbi_sim::stage::{FluxAhead, fold_fluxes_ahead};

#[path = "shear.rs"]
pub(super) mod shear;

pub(super) type ScalarField = Field<f64, 2, HostMemory>;
pub(super) type Values = Vec<Vec<f64>>;

pub(super) fn conserved_and_magnetic(store: &Store) -> Vec<&ScalarField> {
    let m = store.fields.mhd.as_ref().unwrap();
    let mut fields = store.fields.cons.exchange_fields();
    fields.extend(m.bcell.b.iter());
    fields.extend(m.bface.b.iter());
    fields
}

pub(super) fn face_fields(store: &Store, dd: usize) -> Vec<&ScalarField> {
    let m = store.fields.mhd.as_ref().unwrap();
    let p = m.poynting.as_ref().unwrap();
    let mut fields = store.fields.flux[dd].exchange_fields();
    fields.extend(m.bflux[dd].f.iter());
    fields.extend(p.face_mag[dd].f.iter());
    fields.extend([&m.wave_speed_l[dd], &m.wave_speed_r[dd]]);
    fields.extend(m.v_upwind[dd].iter());
    fields
}

pub(super) fn read(fields: &[&ScalarField]) -> Values {
    fields
        .iter()
        .map(|field| field.download().unwrap())
        .collect()
}

pub(super) fn write(fields: &[&ScalarField], data: &Values) {
    assert_eq!(fields.len(), data.len());
    for (field, values) in fields.iter().zip(data) {
        field.upload(values).unwrap();
    }
}

fn recover(hier: &Rel) -> Result<(), u8> {
    let root = &hier.levels[0];
    root.kernels.c2p(&root.state);
    assert!(root.state.composite_ownership.decision_excluded.is_none());
    let status = root.kernels.recovery_status(&root.state);
    if status != 0 {
        return Err(status);
    }
    hier.fill_physical_ghosts(0);
    assert!(max_div_b(&root.state) < 1e-12);
    Ok(())
}

fn require_physical_primitives(store: &Store) {
    let prim = &store.fields.prim;
    let pressure = prim.pre_field().unwrap();
    for cell in store.geom.interior.iter() {
        let rho = *prim.rho.at(cell);
        let p = *pressure.at(cell);
        let speed2 = (0..3).map(|kk| prim.vel[kk].at(cell).powi(2)).sum::<f64>();
        assert!(rho.is_finite() && rho > 0. && p.is_finite() && p > 0. && speed2 < 1.);
    }
}

#[derive(Default)]
pub(super) struct Coarse {
    fan: Fan,
    previous: Values,
    fans: Vec<[Values; 2]>,
    rows: usize,
    refused: Option<(usize, u8)>,
}

impl Coarse {
    pub(super) fn new(fan: Fan) -> Self {
        Self {
            fan,
            ..Default::default()
        }
    }

    const SAMPLES: [usize; 3] = [0, 1, 3];

    // A is the step entry, B the first half-step Euler predictor and
    // D the completed first half. restriction is linear on these fields.
    fn evaluate(&mut self, hier: &Rel) -> Result<(), u8> {
        let root = &hier.levels[0];
        let store = &root.state;
        let fields = conserved_and_magnetic(store);
        let live = read(&fields);
        let projected = !self.previous.is_empty();
        let result = if projected {
            assert_eq!(fields.len(), self.previous.len());
            // 2B - A is the full Euler predictor. 2D - B has the
            // midpoint and curvature of the third coarse RK stage.
            for ((field, current), prior) in fields.iter().zip(&live).zip(&self.previous) {
                let values: Vec<_> = current
                    .iter()
                    .zip(prior)
                    .map(|(x, y)| x + (x - y))
                    .collect();
                field.upload(&values).unwrap();
            }
            recover(hier)
        } else {
            Ok(())
        };
        if result.is_ok() {
            assert_eq!(root.kernels.recovery_status(store), 0);
            require_physical_primitives(store);
            root.kernels.wave_speeds(store);
            let samples = std::array::from_fn(|dd| {
                root.kernels.flux(store, dd);
                read(&face_fields(store, dd))
            });
            self.fan.check(store);
            self.fans.push(samples);
        }
        if projected {
            // both outcomes resume on the live conserved and primitive fields.
            write(&fields, &live);
            recover(hier).expect("the accepted live state must recover");
        }
        self.previous = live;
        result
    }

    pub(super) fn supply(&mut self, hier: &Rel, stage: usize) -> Option<FluxAhead> {
        let row = self.rows;
        assert_eq!(row % 3, stage);
        self.rows += 1;
        // a missing sample invalidates the remaining interpolation rows.
        // returning None delegates the parent flux to the live stage.
        if self.refused.is_some() {
            return None;
        }
        if Self::SAMPLES.contains(&row) {
            if let Err(status) = self.evaluate(hier) {
                self.refused = Some((row, status));
                return None;
            }
        }
        let faces = interpolate(&self.fans, row);
        let store = &hier.levels[0].state.store;
        Some(Self::install(store, faces))
    }

    fn install(store: &Store, faces: [Values; 2]) -> FluxAhead {
        let ready = fold_fluxes_ahead(
            &[store],
            &[Box::new(move |store, dd| {
                let fields = face_fields(store, dd);
                write(&fields, &faces[dd]);
                // record each completed host transfer by its destination field.
                #[cfg(debug_assertions)]
                store
                    .workspace
                    .stage_writes
                    .lock()
                    .unwrap()
                    .as_mut()
                    .unwrap()
                    .extend(fields.into_iter().map(|field| field as *const _ as usize));
            })],
        );
        ready.into_iter().next().unwrap()
    }

    pub(super) fn check_refusal(self, row: usize) {
        use symbi_hydro::c2p_result::ErrorCode;
        assert_eq!(self.refused, Some((row, ErrorCode::INVALID_PRIMITIVE.0)));
        assert_eq!(self.rows, 6);
        assert_eq!(
            self.fans.len(),
            Self::SAMPLES.iter().filter(|&&sample| sample < row).count()
        );
    }

    pub(super) fn check(self) {
        assert_eq!(self.refused, None);
        assert_eq!((self.fans.len(), self.rows), (3, 6));
    }
}

/// each row evaluates to a base plus a scaled difference. the raw
/// coarse fan samples are the entry, Euler predictor and RK midpoint.
/// the fine times in units of the coarse step are 0, 1/2, 1/4, 1/2, 1, 3/4.
fn interpolate(fans: &[[Values; 2]], row: usize) -> [Values; 2] {
    let (base, delta, weight) = match row {
        0 => return fans[0].clone(),
        1 => (0, 1, 0.5),
        2 => (0, 1, 0.25),
        3 => return fans[2].clone(),
        4 => (2, 1, 0.5),
        5 => (2, 2, 0.5),
        _ => unreachable!(),
    };
    std::array::from_fn(|dd| {
        let mut axis = fans[base][dd].clone();
        for (ii, field) in axis.iter_mut().enumerate() {
            let start = &fans[0][dd][ii];
            let add = &fans[delta][dd][ii];
            for ((out, end), entry) in field.iter_mut().zip(add).zip(start) {
                *out += weight * (end - entry);
            }
        }
        axis
    })
}

#[test]
fn paired_quadrature_reproduces_stage_times_and_the_coarse_rk_weights() {
    // unit basis inputs expose all three coefficients of each row.
    let basis: Vec<_> = (0..3)
        .map(|ii| {
            std::array::from_fn(|_| {
                let mut v = vec![0.0; 3];
                v[ii] = 1.0;
                vec![v]
            })
        })
        .collect();
    let mut total = [0.0; 3];
    for (row, (time, weight)) in [
        (0., 1.),
        (0.5, 1.),
        (0.25, 4.),
        (0.5, 1.),
        (1., 1.),
        (0.75, 4.),
    ]
    .into_iter()
    .enumerate()
    {
        let faces = interpolate(&basis, row);
        let w = &faces[0][0];
        assert_eq!(w.iter().sum::<f64>(), 1.);
        assert_eq!(w[1] + 0.5 * w[2], time);
        for (sum, coeff) in total.iter_mut().zip(w) {
            *sum += weight * coeff;
        }
    }
    assert_eq!(total, [2., 2., 8.]);
}

#[test]
fn moving_contact_recovers_from_a_forced_bad_midpoint_at_the_half_step() {
    use contact::seed;

    let cell = [16, 16];
    let mut paired = seed(cell);
    let mut direct = seed(cell);
    let dt = 0.16 * paired.levels[0].state.geom.dx[0];
    let half = |hier: &mut Rel, cache: Option<&mut Coarse>| {
        advance(
            hier,
            dt,
            Schedule::IntegratedRk3(PpmIntegral::Events),
            cache,
            verify_shared_fluxes,
        );
    };

    // both histories end at D after one successful interpolated half.
    let mut cache = Coarse::default();
    half(&mut paired, Some(&mut cache));
    half(&mut direct, Some(&mut Coarse::default()));
    assert_eq!((cache.rows, cache.fans.len(), cache.refused), (3, 2, None));
    assert!(snapshot(&paired) == snapshot(&direct));

    // change only the stored predictor so 2D - B has negative density.
    let den = &paired.levels[0].state.fields.cons.den;
    let index = den.domain().flat_index(cell);
    assert!(*den.at(cell) > 0.);
    cache.previous[0][index] = 3.0 * den.at(cell);
    half(&mut paired, Some(&mut cache));
    half(&mut direct, None);
    cache.check_refusal(3);
    assert!(
        snapshot(&paired) == snapshot(&direct),
        "second half differs from direct evaluation at D"
    );
}
