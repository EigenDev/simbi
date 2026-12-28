// =============================================================================
// overlap.rs
//
// check the magnetic sweep partition and replay across a worker cut.
//
// usage:
//   cargo test -p symbi --test worker_mhd_processes overlap
// =============================================================================

use super::*;
use symbi_sim::substrate_seam::KernelSet;

#[test]
fn magnetic_faces_survive_a_cut_correction_and_a_rejected_corrector() {
    if in_worker_role() {
        worker_main();
    }
    let test = "overlap::magnetic_faces_survive_a_cut_correction_and_a_rejected_corrector";
    let mut grids = Vec::new();
    for solver in ["hlle", "hlld"] {
        for ct in ["contact", "uct"] {
            let arm = Arm {
                cuts0: vec![29],
                cuts1: vec![35],
                owner: if ct == "contact" {
                    vec![0, 0, 1, 1]
                } else {
                    vec![0, 1, 0, 1]
                },
            };
            let run = |mode: &str, expected: u64| {
                let outcomes = run_arm(
                    test,
                    mode,
                    &arm,
                    &[
                        ("W_CT", ct.into()),
                        ("W_SOLVER", solver.into()),
                        ("W_TROUBLE_STAGE", "1".into()),
                        ("W_TROUBLE_I", "28".into()),
                        ("W_TROUBLE_J", "34".into()),
                        ("W_REJECT", "1".into()),
                        ("RAYON_NUM_THREADS", "2".into()),
                        ("SYMBI_TILE_SCHEDULE", mode.into()),
                        ("W_OVERLAP", expected.to_string()),
                        (
                            "W_EDGES",
                            expected.to_string(),
                        ),
                    ],
                );
                assert_all_ok(&outcomes, mode);
                assert_eq!(outcomes.len(), 2);
                for (ww, outcome) in outcomes.iter().enumerate() {
                    let r = outcome.report.as_ref().unwrap();
                    assert_eq!(
                        (r.steps, r.troubled, r.frozen),
                        (STEPS, u64::from(ww == 0), 0)
                    );
                    assert!(r.div < DIV_TOL && r.audit_faces > 0);
                    assert!(r.audits >= 1 + 2 * STEPS);
                }
                assert!(outcomes[1].report.as_ref().unwrap().neighbor > 0);
                let grid = assemble(&outcomes, mode);
                assert!(assembled_div(&grid) < DIV_TOL);
                (outcomes, grid)
            };
            let (ordered, reference) = run("order", 0);
            // every corrector consumes its own split sweep, including the rejected one.
            let (concurrent, _) = run("auto", STEPS + 1);
            for (want, got) in ordered.iter().zip(&concurrent) {
                assert!(
                    want.records == got.records,
                    "{solver} {ct}: worker fields differ"
                );
                let (want, got) = (want.report.as_ref().unwrap(), got.report.as_ref().unwrap());
                assert_eq!(
                    (want.exchanges, want.neighbor, want.audits),
                    (got.exchanges, got.neighbor, got.audits)
                );
            }
            assert!(
                !grids.contains(&reference.faces),
                "{solver} {ct}: duplicate face evolution"
            );
            grids.push(reference.faces);
        }
    }
}

#[test]
fn transverse_faces_wait_for_the_halo_in_every_sweep() {
    let sim = tile(&uncut(), 0);
    let volume =
        SimState::<NewtonianMhd, 3, Cartesian, IdealGas<f64>, CpuSpace, HostMemory>::build(
            NewtonianMhd,
            IdealGas { gamma: GAMMA },
            Cartesian,
        )
        .cells([9, 7, 5])
        .spacing([0.1, 0.2, 0.3])
        .boundaries(Boundaries::uniform(BoundaryType::Periodic))
        .cfl(0.3)
        .allocate()
        .unwrap()
        .set_initial(|[x, y, z]| {
            MhdPrim::new(
                Prim::adiabatic(Density(1.0 + x), Tensor::new([y, z, x]), Pressure(2.0 + z)),
                Tensor::new([y, z, x]),
            )
        })
        .seed_faces(|dd, [x, y, z]| [y, z, x][dd])
        .build();
    // both contact and UCT consume the completed interior face sweeps.
    for solver in [Solver::Hlle, Solver::Hlld] {
        check_windows(&sim, sim.substrate().with_solver(solver).unwrap());
        check_windows(&volume, volume.substrate().with_solver(solver).unwrap());
        check_windows(&sim, sim.substrate().ct_method(CtMethod::Uct).with_solver(solver).unwrap());
        check_windows(&volume, volume.substrate().ct_method(CtMethod::Uct).with_solver(solver).unwrap());
    }
}

fn check_windows<const D: usize>(
    store: &FieldStore<D, 3, HostMemory, f64>,
    kernels: impl KernelSet<D, 3, HostMemory, f64>,
) {
    kernels.c2p(store);
    kernels.ghost_fill(store);
    let split = kernels.split_flux(store).expect("static Cartesian MHD");
    let cells = &store.geom.interior;
    let mhd = store.fields.mhd.as_ref().unwrap();
    let pre = store.fields.prim.pre_field().unwrap();
    let inputs = [pre, &mhd.bcell[0], &mhd.bcell[1], &mhd.bcell[2]];
    let originals = inputs.map(|field| field.download().unwrap());
    for dd in 0..D {
        let gas = &store.fields.flux[dd];
        let magnetic = &mhd.bflux[dd];
        let outputs = [
            &gas.den,
            &gas.mom[0],
            &gas.mom[1],
            &gas.mom[2],
            gas.nrg.as_ref().unwrap(),
            &magnetic[0],
            &magnetic[1],
            &magnetic[2],
        ];
        let clear = || {
            for field in outputs {
                field
                    .upload(&vec![f64::NAN; field.domain().volume()])
                    .unwrap();
            }
        };
        clear();
        kernels.flux(store, dd);
        let expected = outputs.map(|field| field.download().unwrap());
        for early in [true, false] {
            clear();
            for (field, original) in inputs.iter().zip(&originals) {
                let mut values = original.clone();
                if early {
                    for cell in field.domain().iter().filter(|&cell| !cells.contains(cell)) {
                        values[field.domain().flat_index(cell)] = f64::NAN;
                    }
                }
                field.upload(&values).unwrap();
            }
            if early {
                (split.interior)(store, dd);
            } else {
                (split.boundary)(store, dd);
            }
            // a CT edge reads fluxes one transverse row beyond the tile.
            let mut faces = cells.extend(dd, 0, 1);
            for tt in 0..D {
                if tt != dd {
                    faces = faces.expand(tt, 1);
                }
            }
            for (field, full) in outputs.iter().zip(&expected) {
                let actual = field.download().unwrap();
                let mut count = 0;
                for face in faces.iter() {
                    let ii = field.domain().flat_index(face);
                    let local = cells.contains(face)
                        && face[dd] >= cells.spaces[dd].lo + 2
                        && face[dd] <= cells.spaces[dd].lo + cells.spaces[dd].size() as isize - 2;
                    assert!(
                        full[ii].is_finite(),
                        "missing full sweep output on {dd} at {face:?}"
                    );
                    if local == early {
                        assert_eq!(
                            actual[ii].to_bits(),
                            full[ii].to_bits(),
                            "axis {dd} at {face:?}"
                        );
                        count += 1;
                    } else {
                        assert!(actual[ii].is_nan(), "duplicate face on {dd} at {face:?}");
                    }
                }
                assert!(count > 0 && count < faces.volume());
            }
        }
    }
    check_edges(store, &kernels);
}

fn check_edges<const D: usize>(
    store: &FieldStore<D, 3, HostMemory, f64>,
    kernels: &impl KernelSet<D, 3, HostMemory, f64>,
) {
    let mhd = store.fields.mhd.as_ref().unwrap();
    let faces = kernels.split_flux(store).unwrap();
    let edges = kernels.split_efield(store).expect("partitionable edges");
    let active = if D == 2 { 1 } else { 3 };
    let fields = &mhd.efield.e[..active];
    let clear = || {
        for field in fields {
            field
                .upload(&vec![f64::NAN; field.domain().volume()])
                .unwrap();
        }
    };
    clear();
    for dd in 0..D {
        kernels.flux(store, dd);
    }
    let speeds = if kernels.runs_speed_pass(store) {
        (0..D).flat_map(|dd| [&mhd.wave_speed_l[dd], &mhd.wave_speed_r[dd]]).collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    kernels.wave_speeds(store);
    let reference: Vec<_> = speeds.iter().map(|field| field.download().unwrap()).collect();
    kernels.efield(store);
    for field in &speeds {
        field.upload(&vec![f64::NAN; field.domain().volume()]).unwrap();
    }
    let expected: Vec<_> = fields
        .iter()
        .map(|field| field.download().unwrap())
        .collect();
    for dd in 0..D {
        for field in
            std::iter::once(&store.fields.flux[dd].den).chain((0..3).map(|kk| &mhd.bflux[dd][kk]))
        {
            field
                .upload(&vec![f64::NAN; field.domain().volume()])
                .unwrap();
        }
        (faces.interior)(store, dd);
    }
    for early in [true, false] {
        clear();
        if early {
            let pressure = store.fields.prim.pre_field().unwrap();
            let saved = pressure.download().unwrap();
            let mut masked = saved.clone();
            for cell in pressure.domain().iter().filter(|&cell| !store.geom.interior.contains(cell)) {
                masked[pressure.domain().flat_index(cell)] = f64::NAN;
            }
            pressure.upload(&masked).unwrap();
            (edges.interior)(store);
            pressure.upload(&saved).unwrap();
        } else {
            for dd in 0..D {
                (faces.boundary)(store, dd);
            }
            (edges.boundary)(store);
        }
        for (field, full) in speeds.iter().zip(&reference) {
            let actual = field.download().unwrap();
            for cell in field.domain().iter() {
                let ii = field.domain().flat_index(cell);
                assert!(full[ii].is_finite());
                if early && !store.geom.interior.contains(cell) {
                    assert!(actual[ii].is_nan(), "early halo speed at {cell:?}");
                } else {
                    assert_eq!(actual[ii].to_bits(), full[ii].to_bits(), "cell speed at {cell:?}");
                }
            }
        }
        for (slot, field) in fields.iter().enumerate() {
            let actual = field.download().unwrap();
            let mut checked = 0;
            for edge in field.domain().iter() {
                // both transverse face pairs need two cells on each side.
                let local = (0..D).all(|dd| {
                    let cells = &store.geom.interior.spaces[dd];
                    (D == 3 && dd == slot)
                        || (edge[dd] >= cells.lo + 2
                            && edge[dd] <= cells.lo + cells.size() as isize - 2)
                });
                let ii = field.domain().flat_index(edge);
                let want = expected[slot][ii];
                assert!(want.is_finite());
                if local == early {
                    assert_eq!(
                        actual[ii].to_bits(),
                        want.to_bits(),
                        "edge {slot} at {edge:?}"
                    );
                    checked += 1;
                } else {
                    assert!(actual[ii].is_nan(), "duplicate edge {slot} at {edge:?}");
                }
            }
            assert!(checked > 0 && checked < field.domain().volume());
        }
    }
}

#[test]
fn a_flux_hook_keeps_the_edge_solve_after_the_last_face_write() {
    if in_worker_role() {
        worker_main();
    }
    let test = "overlap::a_flux_hook_keeps_the_edge_solve_after_the_last_face_write";
    let arm = Arm {
        cuts0: vec![29],
        cuts1: vec![35],
        owner: vec![0, 0, 1, 1],
    };
    let run = |mode: &str, change: bool| {
        let mut env = vec![
            ("SYMBI_TILE_SCHEDULE", mode.into()),
            ("RAYON_NUM_THREADS", "2".into()),
        ];
        if change {
            env.push(("W_ALTER_FLUX", "1".into()));
        }
        let workers = run_arm(test, mode, &arm, &env);
        assert_all_ok(&workers, mode);
        let grid = assemble(&workers, mode);
        assert!(assembled_div(&grid) < DIV_TOL);
        grid.faces
    };
    let ordered = run("order", true);
    assert!(
        ordered != run("order", false),
        "hook did not change any face"
    );
    assert!(ordered == run("auto", true), "edge used a stale face flux");
}
