// =============================================================================
// rmhd_ct_transport.rs
//
// compare CT induction and energy on a periodic plane and its 3D extrusion.
// a cold shear exercises whole-step recovery after the flux correction.
//
// usage:
//   cargo test -p symbi --test rmhd_ct_transport
// =============================================================================

use symbi::Tensor;
use symbi::prelude::Solver;
use symbi::regimes::substrate_rmhd::RmhdSubstrateKernelSet;
use symbi::sim::evolve::evolve_with_callback;
use symbi::sim::state::*;
use symbi::symbi_geometry::{Cartesian, Metric};
use symbi::symbi_hydro::{Density, IdealGas, MhdPrim, Pressure, Prim, Rmhd};
use symbi::symbi_xpu::{CpuSpace, HostMemory};

type Grid<const D: usize> =
    SimStateGeneric<Rmhd, D, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>;
const GAMMA: f64 = 4.0 / 3.0;
const N: usize = 16;
const CFL: f64 = 0.2;

#[derive(Clone, Copy)]
enum Seed {
    Cold,
    Jump,
    Shear,
}

fn sample<const D: usize>(seed: Seed, at: [f64; D]) -> [f64; 8] {
    let phase = |dd: usize| at[dd] * std::f64::consts::TAU / 2f64.sqrt();
    let (x, y) = (phase(0), phase(1));
    let cold = matches!(seed, Seed::Cold);
    let jump = matches!(seed, Seed::Jump);
    let strong = if cold || jump { 8.0 } else { 1.0 };
    [
        1.0 + 0.12 * y.cos(),
        0.86 * if jump { x.sin().signum() } else { x.sin() },
        0.18 * x.cos(),
        if cold { 0.0 } else { 0.08 * (x + y).sin() },
        (0.15 + 0.02 * y.sin()) * if cold { 0.0062 } else { 1.0 },
        strong * (0.15 + 0.07 * y.cos()),
        strong * (0.18 + 0.06 * x.sin()),
        if cold {
            0.0
        } else {
            strong * (0.13 + 0.03 * (x + y).cos())
        },
    ]
}

fn march<const D: usize>(ts: Timestepping, seed: Seed, solver: Solver, ct: CtMethod, preallocated: bool) -> Vec<[f64; 8]>
where
    Cartesian: Metric<f64, D>,
{
    let mut shape = [N; D];
    if D == 3 {
        shape[2] = 4;
    }
    let mut sim = Grid::<D>::build(Rmhd, IdealGas { gamma: GAMMA }, Cartesian)
        .cells(shape)
        .spacing([2f64.sqrt() / N as f64; D])
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .cfl(CFL)
        .timestepping(ts)
        .allocate()
        .unwrap()
        .set_initial(|at| {
            let q = sample(seed, at);
            MhdPrim::new(
                Prim::adiabatic(
                    Density(q[0]),
                    Tensor::new([q[1], q[2], q[3]]),
                    Pressure(q[4]),
                ),
                Tensor::new([q[5], q[6], q[7]]),
            )
        })
        .seed_faces(|dd, at| sample(seed, at)[5 + dd])
        .build();
    let mut kernels =
        RmhdSubstrateKernelSet::<HostMemory, f64, D>::new(GAMMA, CFL, 1.5, &sim.geom.allocated)
            .with_solver(solver)
            .unwrap()
            .ct_method(ct);
    if preallocated {
        let allocated = sim.geom.allocated.clone();
        sim.fields
            .mhd
            .as_mut()
            .unwrap()
            .alloc_poynting(&allocated)
            .unwrap();
        kernels = kernels.with_poynting_energy_flux().unwrap();
    }
    let mean = |s: &Grid<D>| {
        let f = s.fields.cons.nrg_field().unwrap().view();
        s.geom.interior.iter().map(|c| *f.at(c)).sum::<f64>()
            / shape.iter().product::<usize>() as f64
    };
    let entry = mean(&sim);
    let cold = matches!(seed, Seed::Cold);
    let end = if cold { 0.011784740097281145 } else { 0.001 };
    let mut times = vec![];
    evolve_with_callback(&mut sim, &kernels, end, 1, |s| {
        // periodic fluxes telescope. allow one rounding per cell in the two sums.
        let err = (mean(s) - entry).abs();
        assert!(
            err < 2. * shape.iter().product::<usize>() as f64 * f64::EPSILON * entry.abs(),
            "mean energy drift {err:e}"
        );
        times.push(s.time);
    })
    .unwrap();
    assert_eq!(sim.time, end);
    assert!(sim.fields.mhd.as_ref().unwrap().poynting.is_some());
    if cold {
        assert_eq!(sim.iteration, 2);
        assert_eq!(times[0], end * 0.5, "the failing predictor must be retried");
    }
    let p = &sim.fields.prim;
    let m = sim.fields.mhd.as_ref().unwrap();
    let mut moved = false;
    let rows = sim
        .geom
        .interior
        .iter()
        .map(|c| {
            let q = [
                *p.rho.view().at(c),
                *p.vel[0].view().at(c),
                *p.vel[1].view().at(c),
                *p.vel[2].view().at(c),
                *p.pre_field().unwrap().view().at(c),
                *m.bcell[0].view().at(c),
                *m.bcell[1].view().at(c),
                *m.bcell[2].view().at(c),
            ];
            assert!(q.iter().all(|v| v.is_finite()) && q[0] > 0. && q[4] > 0.);
            let mut div = 0.;
            for dd in 0..D {
                let mut next = c;
                next[dd] += 1;
                let face = m.bface[dd].view();
                div += *face.at(next) - *face.at(c);
            }
            assert!(div.abs() < 1e-13);
            let before = sample(seed, sim.geom.cell_coord(c));
            moved |= (q[if cold { 0 } else { 7 }] - before[if cold { 0 } else { 7 }]).abs() > 1e-6;
            q
        })
        .collect();
    assert!(moved, "the profile must evolve");
    rows
}

fn extrusion(solver: Solver, preallocated: bool) {
    for ts in [Timestepping::Rk2, Timestepping::Rk3] {
        compare_plane(ts, solver, preallocated);
    }
}

fn compare_plane(ts: Timestepping, solver: Solver, preallocated: bool) {
    for seed in [Seed::Shear, Seed::Jump] {
        let plane = march::<2>(ts, seed, solver, CtMethod::Uct, preallocated);
        let cube = march::<3>(ts, seed, solver, CtMethod::Uct, preallocated);
        assert_eq!(plane.len(), N * N);
        assert_eq!(cube.len(), 4 * plane.len());
        for (base, stack) in plane.iter().zip(cube.chunks_exact(4)) {
            for row in stack {
                for ii in 0..8 {
                    let gap = (row[ii] - base[ii]).abs();
                    assert!(gap < 1e-12, "{solver:?} component {ii} gap {gap:e}");
                }
            }
        }
    }
}

#[test]
fn cold_shear_retries_without_publishing_a_freeze() {
    for ts in [Timestepping::Rk2, Timestepping::Rk3] {
        march::<2>(ts, Seed::Cold, Solver::Hlle, CtMethod::Contact, false);
        march::<2>(ts, Seed::Cold, Solver::Hlle, CtMethod::Contact, true);
    }
}
#[test]
fn hlle_uct_reduces_to_the_plane() {
    extrusion(Solver::Hlle, false);
}
#[test]
fn hlld_uct_reduces_to_the_plane() {
    extrusion(Solver::Hlld, false);
}
#[test]
fn edge_energy_reduces_to_the_plane() {
    for solver in [Solver::Hlle, Solver::Hlld] {
        extrusion(solver, true);
    }
}

/// the six transverse terms of the Poynting flux have independent signs.
/// exercise each with gradients along every coordinate and read the stage's
/// own edge fields before temporal averaging.
#[test]
fn all_six_face_terms_transport_energy_in_a_volume() {
    for ts in [Timestepping::Rk2, Timestepping::Rk3] {
        check_face_terms(ts);
    }
}

fn check_face_terms(ts: Timestepping) {
    for solver in [Solver::Hlle, Solver::Hlld] {
        for ct in [CtMethod::Contact, CtMethod::Uct] {
            let shape = [8, 10, 12];
            let wave = |x: f64| (std::f64::consts::TAU * x).sin();
            let field = |dd: usize, x: [f64; 3]| {
                0.3 + 0.2 * wave(x[(dd + 1) % 3]) - 0.1 * wave(x[(dd + 2) % 3])
            };
            let mut sim = Grid::<3>::build(Rmhd, IdealGas { gamma: GAMMA }, Cartesian)
                .cells(shape)
                .spacing(shape.map(|n| 1.0 / n as f64))
                .boundaries(Boundaries::uniform(BoundaryType::Periodic))
                .cfl(CFL)
                .timestepping(ts)
                .allocate()
                .unwrap()
                .set_initial(|x| {
                    let v = Tensor::new(std::array::from_fn(|dd| 0.15 * wave(x[dd])));
                    let b = Tensor::new(std::array::from_fn(|dd| field(dd, x)));
                    MhdPrim::new(Prim::adiabatic(Density(1.0), v, Pressure(1.0)), b)
                })
                .seed_faces(field)
                .build();
            let kernels = RmhdSubstrateKernelSet::<HostMemory, f64, 3>::new(
                GAMMA,
                CFL,
                1.5,
                &sim.geom.allocated,
            )
            .with_solver(solver)
            .unwrap()
            .ct_method(ct);
            evolve_with_callback(&mut sim, &kernels, 0.001, 1, |_| {}).unwrap();
            assert_eq!((sim.time, sim.iteration), (0.001, 1));
            let mhd = sim.fields.mhd.as_ref().unwrap();
            let saved = mhd
                .poynting
                .as_ref()
                .expect("automatic CT energy transport");
            for (dd, pairs) in [
                [(1, 2, -1.0), (2, 1, 1.0)],
                [(2, 0, -1.0), (0, 2, 1.0)],
                [(0, 1, -1.0), (1, 0, 1.0)],
            ]
            .into_iter()
            .enumerate()
            {
                let mut active = [false; 2];
                let energy = sim.fields.flux[dd].nrg_field().unwrap().view();
                let raw = saved.face_nrg[dd].view();
                for cell in sim.geom.interior.extend(dd, 0, 1).iter() {
                    let mut expected = *raw.at(cell);
                    let mut scale = expected.abs();
                    for (ii, (tt, kk, sign)) in pairs.into_iter().enumerate() {
                        let mut next = cell;
                        next[tt] += 1;
                        let edge = saved.efield_own[kk].view();
                        let left = *edge.at(cell);
                        let right = *edge.at(next);
                        let induction = *mhd.bflux[dd][tt].view().at(cell);
                        let field = *saved.face_mag[dd][tt].view().at(cell);
                        let change = (sign * 0.5 * (left + right) - induction) * field;
                        expected += change;
                        scale += (left.abs() + right.abs() + induction.abs()) * field.abs();
                        active[ii] |= change.abs() > 1e-6 && (left - right).abs() > 1e-6;
                    }
                    // allow rounding from summing the two corrections in either order.
                    let actual = *energy.at(cell);
                    assert!(
                        scale.is_finite()
                            && (expected - actual).abs() <= 8.0 * f64::EPSILON * scale,
                        "{solver:?} {ct:?} face {dd} {cell:?} expected {expected:e}, got {actual:e}"
                    );
                }
                assert_eq!(active, [true; 2], "{solver:?} {ct:?} axis {dd}");
            }
        }
    }
}
