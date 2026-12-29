// =============================================================================
// multirate.rs
//
// three coarse Riemann evaluations supply the six stages of two fine
// SSP-RK3 steps in the smooth periodic Cartesian reference.
//
// usage:
//   let mut fans = Coarse::default();
//   let ready = fans.supply(hier, stage);
// =============================================================================

use super::*;
use symbi_sim::stage::{FluxAhead, fold_fluxes_ahead};

type ScalarField = Field<f64, 2, HostMemory>;
type Values = Vec<Vec<f64>>;

fn conserved_and_magnetic(store: &Store) -> Vec<&ScalarField> {
    let m = store.fields.mhd.as_ref().unwrap();
    let mut fields = store.fields.cons.exchange_fields();
    fields.extend(m.bcell.b.iter());
    fields.extend(m.bface.b.iter());
    fields
}

fn face_fields(store: &Store, dd: usize) -> Vec<&ScalarField> {
    let m = store.fields.mhd.as_ref().unwrap();
    let p = m.poynting.as_ref().unwrap();
    let mut fields = store.fields.flux[dd].exchange_fields();
    fields.extend(m.bflux[dd].f.iter());
    fields.extend(p.face_mag[dd].f.iter());
    fields.extend([&m.wave_speed_l[dd], &m.wave_speed_r[dd]]);
    fields.extend(m.v_upwind[dd].iter());
    fields
}

fn read(fields: &[&ScalarField]) -> Values {
    fields
        .iter()
        .map(|field| field.download().unwrap())
        .collect()
}

fn write(fields: &[&ScalarField], data: &Values) {
    assert_eq!(fields.len(), data.len());
    for (field, values) in fields.iter().zip(data) {
        field.upload(values).unwrap();
    }
}

fn recover(hier: &Rel) {
    let root = &hier.levels[0];
    root.kernels.c2p(&root.state);
    assert_eq!(root.kernels.recovery_status(&root.state), 0);
    hier.fill_physical_ghosts(0);
    assert!(max_div_b(&root.state) < 1e-12);
}

#[derive(Default)]
pub(super) struct Coarse {
    previous: Values,
    fans: Vec<[Values; 2]>,
    rows: usize,
}

impl Coarse {
    // A is the step entry, B the first half-step Euler predictor and
    // D the completed first half. restriction is linear on these fields.
    fn evaluate(&mut self, hier: &Rel) {
        let root = &hier.levels[0];
        let store = &root.state;
        let fields = conserved_and_magnetic(store);
        let live = read(&fields);
        if !self.previous.is_empty() {
            assert_eq!(fields.len(), self.previous.len());
            // 2B - A is the full Euler predictor. 2D - B has the
            // midpoint and curvature of the third coarse RK stage.
            for ((field, current), prior) in fields.iter().zip(&live).zip(&self.previous) {
                let projected: Vec<_> = current
                    .iter()
                    .zip(prior)
                    .map(|(x, y)| x + (x - y))
                    .collect();
                field.upload(&projected).unwrap();
            }
            recover(hier);
        }
        root.kernels.wave_speeds(store);
        let samples = std::array::from_fn(|dd| {
            root.kernels.flux(store, dd);
            read(&face_fields(store, dd))
        });
        require_one_sided(store);
        self.fans.push(samples);
        if !self.previous.is_empty() {
            write(&fields, &live);
            recover(hier);
        }
        self.previous = live;
    }

    pub(super) fn supply(&mut self, hier: &Rel, stage: usize) -> FluxAhead {
        let row = self.rows;
        assert_eq!(row % 3, stage);
        self.rows += 1;
        if matches!(row, 0 | 1 | 3) {
            self.evaluate(hier);
        }
        let faces = interpolate(&self.fans, row);
        let store = &hier.levels[0].state.store;
        fold_fluxes_ahead(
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
        )
        .pop()
        .unwrap()
    }

    pub(super) fn check(self) {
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
