// =============================================================================
// flux.rs
//
// flux checks for kernel builders.
//
// usage:
//   cargo test -p symbi-discretize --lib tests::flux
// =============================================================================

use super::*;

#[test]
fn adiabatic_flux_traces_recon_plus_hlle_to_a_kernel() {
    // the first gv flux: PLM reconstruction (a stencil -> LoadAt) composed with the
    // carrier-generic riemann::hlle (-> Select branches). proves cx.field_shifted +
    // symbi-hydro's hlle build a dispatchable face-flux kernel — no rhd_side-style
    // hand-written per-component U/F. manifest + writes match the substrate hlle_flux.
    let program = adiabatic_flux_gv::<1>(0, Recon::Plm, crate::coords::FaceMotion::Moving);
    let k = program.kernel();
    let writes = program.writes();
    assert_eq!(
        k.field_inputs()
            .iter()
            .map(|(k, b)| (k.as_str().to_string(), b.name()))
            .collect::<Vec<_>>(),
        vec![
            ("prim_rho".to_string(), FieldRef::PrimRho.name()),
            ("prim_v0".to_string(), "prim.vel[0]".to_string()),
            ("prim_pre".to_string(), FieldRef::PrimPre.name()),
        ]
    );
    assert_eq!(
        k.scalar_params(),
        vec![
            "gamma".to_string(),
            "theta".to_string(),
            "mesh_adot_0".to_string(),
            "x_lo_0".to_string(),
            "dx_0".to_string(),
            "idx_off_0".to_string(),
            "map_kind_0".to_string(),
            "map_param_0".to_string(),
            "mesh_vtrans_0".to_string(),
        ]
    );
    assert_eq!(k.coord_components(), vec![0]);
    let write_paths: Vec<String> = writes
        .iter()
        .map(|write| write.destination.name())
        .collect();
    assert_eq!(write_paths, vec!["flux.den", "flux.mom_0", "flux.nrg"]);
    assert!(
        !k.graph().has_errors(),
        "graph errors: {:?}",
        k.graph().errors()
    );

    let has_load_at = (0..k.graph().len())
        .any(|i| matches!(&k.graph().node(NodeId(i as u32)).op, Op::LoadAt(..)));
    let has_select = (0..k.graph().len())
        .any(|i| matches!(&k.graph().node(NodeId(i as u32)).op, Op::Select(..)));
    assert!(
        has_load_at,
        "reconstruction should emit LoadAt stencil nodes"
    );
    assert!(has_select, "HLLE should emit Select branches");
}

#[test]
fn rhd_flux_traces_the_relativistic_hlle_to_a_kernel() {
    // same PLM + riemann::hlle pattern at the Rhd regime (relativistic U/F/wave speeds).
    // the only change from adiabatic is the regime — one HLLE source, two physics.
    let program = rhd_flux_gv::<1>(0, EosArm::IdealGamma);
    let k = program.kernel();
    let writes = program.writes();
    assert_eq!(
        k.field_inputs()
            .iter()
            .map(|(k, b)| (k.as_str().to_string(), b.name()))
            .collect::<Vec<_>>(),
        vec![
            ("prim_rho".to_string(), FieldRef::PrimRho.name()),
            ("prim_v0".to_string(), "prim.vel[0]".to_string()),
            ("prim_pre".to_string(), FieldRef::PrimPre.name()),
        ]
    );
    assert_eq!(
        k.scalar_params(),
        vec![
            "gamma".to_string(),
            "theta".to_string(),
            "mesh_adot_0".to_string(),
            "x_lo_0".to_string(),
            "dx_0".to_string(),
            "idx_off_0".to_string(),
            "map_kind_0".to_string(),
            "map_param_0".to_string(),
            "mesh_vtrans_0".to_string(),
        ]
    );
    let write_paths: Vec<String> = writes
        .iter()
        .map(|write| write.destination.name())
        .collect();
    assert_eq!(write_paths, vec!["flux.den", "flux.mom_0", "flux.nrg"]);
    assert!(
        !k.graph().has_errors(),
        "graph errors: {:?}",
        k.graph().errors()
    );
}

#[test]
fn iso_flux_traces_the_newtonian_hlle_minus_energy() {
    // the iso flux is the newtonian flux at gamma->1 (sound speed sqrt(p/rho) from the
    // reconstructed prim.pre = cs^2(x)*rho — locally isothermal) minus the energy flux.
    // so it reconstructs prim.pre and writes only den + mom. it is gamma-independent (the
    // sound speed comes from the reconstructed pressure), so the only scalar is
    // the PLM limiter `theta`.
    let program = iso_flux_gv::<1>(0);
    let k = program.kernel();
    let writes = program.writes();
    assert_eq!(
        k.field_inputs()
            .iter()
            .map(|(k, b)| (k.as_str().to_string(), b.name()))
            .collect::<Vec<_>>(),
        vec![
            ("prim_rho".to_string(), FieldRef::PrimRho.name()),
            ("prim_v0".to_string(), "prim.vel[0]".to_string()),
            ("prim_pre".to_string(), FieldRef::PrimPre.name()),
        ]
    );
    assert_eq!(
        k.scalar_params(),
        vec![
            "theta".to_string(),
            "mesh_adot_0".to_string(),
            "x_lo_0".to_string(),
            "dx_0".to_string(),
            "idx_off_0".to_string(),
            "map_kind_0".to_string(),
            "map_param_0".to_string(),
            "mesh_vtrans_0".to_string(),
        ]
    );
    let write_paths: Vec<String> = writes
        .iter()
        .map(|write| write.destination.name())
        .collect();
    assert_eq!(
        write_paths,
        vec!["flux.den", "flux.mom_0"],
        "iso has no energy flux"
    );
    assert!(
        !k.graph().has_errors(),
        "graph errors: {:?}",
        k.graph().errors()
    );
}

#[test]
fn rmhd_flux_traces_the_mhd_hlle_to_a_kernel() {
    // RMHD flux: theta-MC PLM (the free-theta limiter) over rho/vel(3)/pre/mag(3),
    // composed with riemann::hlle_with_speeds at the Rmhd regime. the flux reads the
    // per-cell quartic wave_speed_l/r (ws_l/ws_r, bound after the 8 prim) and forms the
    // davis fan. 8 conserved fluxes (D, S_k, tau, B_k).
    let program = rmhd_flux_gv(1, 0, 0);
    let k = program.kernel();
    let writes = program.writes();
    assert_eq!(
        k.scalar_params(),
        vec!["gamma".to_string(), "theta".to_string()]
    );
    assert_eq!(
        k.field_inputs()
            .iter()
            .map(|(key, _)| key.as_str())
            .collect::<Vec<_>>(),
        vec![
            "prim_rho", "prim_v0", "prim_v1", "prim_v2", "prim_pre", "prim_b0", "prim_b1",
            "prim_b2",
            "bface_n", // <- the staggered normal-B face field (Gardiner-Stone CT coupling)
            "ws_l", "ws_r", // <- the materialized per-cell wave speeds, read for the fan
        ]
    );
    let write_paths: Vec<String> = writes
        .iter()
        .map(|write| write.destination.name())
        .collect();
    assert_eq!(
        write_paths,
        vec![
            "flux.den",
            "flux.mom_0",
            "flux.mom_1",
            "flux.mom_2",
            "flux.nrg",
            "flux.mag_0",
            "flux.mag_1",
            "flux.mag_2",
        ]
    );
    assert!(
        !k.graph().has_errors(),
        "graph errors: {:?}",
        k.graph().errors()
    );
    // the quartic's resolvent-cubic transcendentals are absent from the flux — they live
    // only in rmhd_wave_speeds_cell_gv, computed once per cell.
    use symbi_ir::graph::ElementWiseOp as E;
    let has_transcendental = (0..k.graph().len()).any(|i| {
        matches!(
            &k.graph().node(NodeId(i as u32)).op,
            Op::ElementWise(E::Asinh | E::Acosh | E::Cosh | E::Cos | E::Sin | E::Pow, _)
        )
    });
    assert!(
        !has_transcendental,
        "flux must NOT carry the quartic's transcendentals anymore"
    );
}

#[test]
fn field_shifted_traces_a_stencil_load_at() {
    // the stencil cap (foundation for the gv flux / PLM reconstruction): a shifted field
    // read builds a LoadAt at `_coord + offset` and records the field + the coord axis in
    // the manifest; offset 0 dedups to the direct cell read of the same buffer.
    let (k, qm1_id) = trace(|cx| {
        let _q0 = cx.field_shifted("prim_rho", FieldRef::PrimRho, 1, 0, 0); // direct cell read
        let qm1 = cx.field_shifted("prim_rho", FieldRef::PrimRho, 1, 0, -1); // left neighbor
        qm1.node()
    });
    assert!(
        matches!(&k.graph().node(qm1_id).op, Op::LoadAt(..)),
        "shifted read should be a LoadAt, got {:?}",
        k.graph().node(qm1_id).op
    );
    assert_eq!(
        k.field_inputs()
            .iter()
            .map(|(k, b)| (k.as_str().to_string(), b.name()))
            .collect::<Vec<_>>(),
        vec![("prim_rho".to_string(), FieldRef::PrimRho.name())],
    );
    assert_eq!(
        k.coord_components(),
        vec![0],
        "axis 0's _coord recorded once"
    );
}

#[test]
fn iterate_vec_host_runs_a_coupled_recurrence() {
    // f64 multi-state iterate: a 2-state bracketed mean — converge x to the average
    // of the bounds. state=[lo, hi]; body=[(lo+hi)/2, hi]; converged when hi-lo small.
    // checks the host loop advances the whole state + early-breaks on convergence.
    let r = f64::iterate_vec(
        [0.0, 1.0],
        100,
        |[lo, hi]| [(lo + hi) * 0.5, hi],
        |[lo, _], [lo_n, _]| (lo_n - lo).abs().cmp_lt(1e-15),
        0,
    );
    assert!(
        (r - 1.0).abs() < 1e-12,
        "lo should climb toward hi=1.0, got {r}"
    );
}

#[test]
fn iterate_vec_traces_to_multi_acc_iterate_inline() {
    // the bracketed-iterate cap: a 2-component coupled step traces to a single
    // multi-accumulator IterateInline (body + per-component freeze recorded once).
    let (k, root) = trace(|cx| {
        let a0 = cx.param("a0");
        let b0 = cx.param("b0");
        let r = Gv::iterate_vec(
            [a0, b0],
            7,
            |[a, b]| [b, a + b],              // fibonacci-style coupling
            |_, _| Gv::ZERO.cmp_lt(Gv::ZERO), // false mask: run the fixed count
            0,
        );
        r.node()
    });
    let g = k.graph();
    match &g.node(root).op {
        Op::IterateInline {
            accs,
            inits,
            steps,
            count,
            result,
            ..
        } => {
            assert_eq!(*count, 7);
            assert_eq!(*result, 0);
            assert_eq!(accs.len(), 2, "two accumulators");
            assert_eq!(inits.len(), 2);
            assert_eq!(steps.len(), 2);
        }
        other => panic!("expected multi-acc IterateInline, got {other:?}"),
    }
}

#[test]
fn iterate_traces_to_iterate_inline() {
    let (k, root) = trace(|cx| {
        let x0 = cx.param("x0");
        // x_{n+1} = x_n * 0.5, a fixed 3 steps. the convergence predicate traces on Gv as
        // well: scalar iterate lowers to a single-accumulator IterateInline whose step is a
        // Select(converged, old, new) — the keep-old freeze (carrier equivalence with the
        // host early-break).
        let r = x0.iterate(
            3,
            |x| x * Gv::from_f64(0.5),
            |prev, cur| (cur - prev).cmp_lt(Gv::from_f64(1e-9)),
        );
        r.node()
    });
    let g = k.graph();
    match &g.node(root).op {
        Op::IterateInline {
            accs,
            steps,
            count,
            result,
            ..
        } => {
            assert_eq!(*count, 3, "fixed bound preserved");
            assert_eq!(accs.len(), 1, "single value accumulator");
            assert_eq!(*result, 0, "result is the value component");
            assert!(
                matches!(&g.node(steps[0]).op, Op::Select(..)),
                "the step must be the keep-OLD freeze Select, got {:?}",
                g.node(steps[0]).op
            );
        }
        other => panic!("expected IterateInline(count=3, 1 acc, Select step), got {other:?}"),
    }
}
