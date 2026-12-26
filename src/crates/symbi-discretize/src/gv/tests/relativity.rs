// =============================================================================
// relativity.rs
//
// relativity checks for kernel builders.
//
// usage:
//   cargo test -p symbi-discretize --lib tests::relativity
// =============================================================================

use super::*;

#[test]
fn rhd_wave_speed_map_traces_the_real_physics() {
    // symbi-hydro's Rhd::wave_speeds_axis (mignone-bodo, normal velocity only) at S=Gv,
    // folded with the in-kernel cartesian-uniform widths into one timestep kernel — the same
    // physics the RHD flux's HLLE uses. cartesian 2D: reads rho + the gridded normal
    // velocities (v0, v1) + pre; the dead v2 stays a zero constant outside the graph.
    let program = rhd_wave_speed_map_gv(
        Coords::Cartesian,
        Spacetime::Minkowski,
        &[Spacing::Uniform; 2],
        &[0, 1],
        2,
        2,
        EosArm::IdealGamma,
    );
    let k = program.kernel();
    let writes = program.writes();
    assert_eq!(writes.len(), 1, "one scratch lambda write");
    assert_eq!(writes[0].destination.name(), "scratch");
    assert_eq!(
        k.scalar_params(),
        vec![
            "gamma".to_string(),
            "map_kind_0".to_string(),
            "x_lo_0".to_string(),
            "dx_0".to_string(),
            "idx_off_0".to_string(),
            "map_param_0".to_string(),
            "inv_dx_0".to_string(),
            "map_kind_1".to_string(),
            "x_lo_1".to_string(),
            "dx_1".to_string(),
            "idx_off_1".to_string(),
            "map_param_1".to_string(),
            "inv_dx_1".to_string(),
            "mesh_adot_0".to_string(),
            "mesh_vtrans_0".to_string(),
            "mesh_adot_1".to_string(),
            "mesh_vtrans_1".to_string(),
        ]
    );
    let keys: Vec<&str> = k
        .field_inputs()
        .iter()
        .map(|(key, _)| key.as_str())
        .collect();
    assert_eq!(
        keys,
        vec!["prim_rho", "prim_v0", "prim_v1", "prim_pre"],
        "RHD CFL reads rho + the gridded normal velocities + pre (no dead v2)"
    );
    assert!(
        !k.graph().has_errors(),
        "graph errors: {:?}",
        k.graph().errors()
    );
}

#[test]
fn coord_is_the_index_to_physical_bridge() {
    // cx.coord(ax) is the integer cell index, usable in arithmetic against the f64 grid
    // scalars (auto-promotes) — the foundation for in-kernel geometry. a physical position
    // x = x_lo + coord*dx traces cleanly and records the axis + scalars in the manifest.
    let (k, ()) = trace(|cx| {
        let _x = cx.coord(0) * cx.scalar("dx_0") + cx.scalar("x_lo_0");
    });
    assert_eq!(
        k.coord_components(),
        vec![0],
        "axis 0's _coord recorded once"
    );
    assert!(
        k.scalar_params()
            .iter()
            .any(|param| param.as_str() == "dx_0")
    );
    assert!(
        k.scalar_params()
            .iter()
            .any(|param| param.as_str() == "x_lo_0")
    );
    assert!(
        !k.graph().has_errors(),
        "graph errors: {:?}",
        k.graph().errors()
    );
}

#[test]
fn cell_inv_phys_widths_gv_match_the_geometry_per_coords() {
    // the gv metric: cartesian has scale factor 1 (no angular term); spherical's phi axis
    // carries h = r*sin(theta) -> a Sin node. proves the geometry traces in Gv from the
    // cell index, the foundation the curvilinear CFL / divergence / sources will use.
    let (kc, inv_len) = trace(|cx| {
        let inv = cell_inv_phys_widths_gv(
            cx,
            Coords::Cartesian,
            &[Spacing::Uniform, Spacing::Uniform],
            &[0, 1],
            2,
        );
        let _r: Vec<NodeId> = inv.iter().map(|g| g.node()).collect();
        inv.len()
    });
    assert_eq!(inv_len, 2);
    assert!(
        !kc.graph().has_errors(),
        "graph errors: {:?}",
        kc.graph().errors()
    );
    let has_sin = |g: &Graph| {
        (0..g.len()).any(|i| {
            matches!(
                &g.node(NodeId(i as u32)).op,
                Op::ElementWise(ElementWiseOp::Sin, _)
            )
        })
    };
    assert!(
        !has_sin(kc.graph()),
        "cartesian has no angular scale factor"
    );

    let (ks, ()) = trace(|cx| {
        let inv = cell_inv_phys_widths_gv(
            cx,
            Coords::Spherical,
            &[Spacing::Uniform, Spacing::Uniform, Spacing::Uniform],
            &[0, 1, 2],
            3,
        );
        let _r: Vec<NodeId> = inv.iter().map(|g| g.node()).collect();
    });
    assert!(
        !ks.graph().has_errors(),
        "graph errors: {:?}",
        ks.graph().errors()
    );
    assert!(
        has_sin(ks.graph()),
        "spherical phi axis needs h = r*sin(theta)"
    );
}

#[test]
fn rmhd_wave_speed_map_traces_the_magnetosonic_bound() {
    // symbi-hydro's rmhd_magnetosonic_cfl_speeds (the cheap c_f^2 = c_s^2 + c_A^2 -
    // c_s^2 c_A^2 upper bound) at S=Gv, folded into one timestep kernel. it reads the full
    // 3-vector prim + gamma (vsq/bsq), and is ~25x cheaper than the exact quartic. proves
    // the CFL pays no resolvent cubic (asinh/acosh/cos/cosh) — the mignone & del zanna
    // quartic's transcendentals stay on the riemann/flux path only.
    let program =
        rmhd_wave_speed_map_gv(Coords::Cartesian, &[Spacing::Uniform; 3], &[0, 1, 2], 3);
    let k = program.kernel();
    let writes = program.writes();
    assert_eq!(writes.len(), 1);
    assert_eq!(
        k.scalar_params(),
        vec![
            "gamma".to_string(),
            "map_kind_0".to_string(),
            "x_lo_0".to_string(),
            "dx_0".to_string(),
            "idx_off_0".to_string(),
            "map_param_0".to_string(),
            "inv_dx_0".to_string(),
            "map_kind_1".to_string(),
            "x_lo_1".to_string(),
            "dx_1".to_string(),
            "idx_off_1".to_string(),
            "map_param_1".to_string(),
            "inv_dx_1".to_string(),
            "map_kind_2".to_string(),
            "x_lo_2".to_string(),
            "dx_2".to_string(),
            "idx_off_2".to_string(),
            "map_param_2".to_string(),
            "inv_dx_2".to_string(),
        ]
    );
    let keys: Vec<&str> = k
        .field_inputs()
        .iter()
        .map(|(key, _)| key.as_str())
        .collect();
    assert_eq!(
        keys,
        vec![
            "prim_rho", "prim_v0", "prim_v1", "prim_v2", "prim_pre", "prim_b0", "prim_b1",
            "prim_b2"
        ]
    );
    assert!(
        !k.graph().has_errors(),
        "graph errors: {:?}",
        k.graph().errors()
    );
    // the magnetosonic bound is free of resolvent-cubic transcendentals.
    //
    // the trigonometric and hyperbolic family alone is a complete signature of the resolvent,
    // even though the resolvent's depressed-cubic branch reaches its root through a cube root:
    // tracing materializes each arm of every conditional, so a resolvent in this graph would
    // carry its `acos`/`cos` and `acosh`/`cosh` branches alongside that cube root. `Pow` is
    // therefore redundant here, and it is separately emitted by the axis map -- a logarithmic
    // axis places its faces at `start*10^(i*slope)` -- so forbidding it would flag the geometry
    // rather than the wave-speed physics.
    use symbi_ir::graph::ElementWiseOp as E;
    let expensive = [
        E::Sin,
        E::Cos,
        E::Acos,
        E::Sinh,
        E::Cosh,
        E::Asinh,
        E::Acosh,
    ];
    let has_transcendental = (0..k.graph().len()).any(|i| {
        matches!(&k.graph().node(NodeId(i as u32)).op,
            Op::ElementWise(op, _) if expensive.contains(op))
    });
    assert!(
        !has_transcendental,
        "CFL bound must not emit the quartic's transcendentals"
    );
    // it still computes a single sqrt (the relativistic-addition discriminant).
    let n_sqrt = (0..k.graph().len())
        .filter(|&i| {
            matches!(
                &k.graph().node(NodeId(i as u32)).op,
                Op::ElementWise(E::Sqrt, _)
            )
        })
        .count();
    assert!(
        n_sqrt >= 1,
        "magnetosonic bound needs the discriminant sqrt"
    );
}

#[test]
fn rmhd_wave_speeds_cell_traces_the_exact_quartic() {
    // the per-cell wave-speed kernel: the exact mignone & del zanna quartic per cell, one
    // (lambda_min, lambda_max) pair per direction -> wave_speed_l[d] / wave_speed_r[d].
    // proves it reads the full prim + gamma, writes 6, and carries the resolvent-cubic
    // transcendentals, being the exact quartic — the cost lifted off the flux.
    let program = rmhd_wave_speeds_cell_gv(3, &[0, 1, 2]);
    let k = program.kernel();
    let writes = program.writes();
    assert_eq!(writes.len(), 6, "lambda_min/max per 3 directions");
    let out_paths: Vec<String> = writes
        .iter()
        .map(|write| write.destination.name())
        .collect();
    assert_eq!(
        out_paths,
        vec![
            "wave_speed_l[0]",
            "wave_speed_r[0]",
            "wave_speed_l[1]",
            "wave_speed_r[1]",
            "wave_speed_l[2]",
            "wave_speed_r[2]",
        ]
    );
    assert_eq!(k.scalar_params(), vec!["gamma".to_string()]);
    let keys: Vec<&str> = k
        .field_inputs()
        .iter()
        .map(|(key, _)| key.as_str())
        .collect();
    assert_eq!(
        keys,
        vec![
            "prim_rho", "prim_v0", "prim_v1", "prim_v2", "prim_pre", "prim_b0", "prim_b1",
            "prim_b2"
        ]
    );
    assert!(
        !k.graph().has_errors(),
        "graph errors: {:?}",
        k.graph().errors()
    );
    // being the exact quartic, this graph carries the resolvent cubic's transcendentals
    // (the whole point: this kernel pays them once per cell, the flux pays none).
    use symbi_ir::graph::ElementWiseOp as E;
    let has_resolvent = (0..k.graph().len()).any(|i| {
        matches!(
            &k.graph().node(NodeId(i as u32)).op,
            Op::ElementWise(E::Acosh, _)
        )
    });
    assert!(
        has_resolvent,
        "per-cell kernel must carry the exact quartic (resolvent cubic)"
    );
}

#[test]
fn snapshot_gv_traces_a_pure_copy() {
    // u_n = cons: each write root is the read field param (a direct buffer copy), scalar-free
    // and geometry-free. ncomp=2 + energy -> cons den/mom_0/mom_1/nrg -> u_n.*.
    let program = snapshot_gv(2, true);
    let k = program.kernel();
    let writes = program.writes();
    assert!(k.scalar_params().is_empty(), "snapshot takes no scalars");
    assert!(
        k.coord_components().is_empty(),
        "snapshot is pointwise (no stencil)"
    );
    let in_rt: Vec<String> = k.field_inputs().iter().map(|(_, rt)| rt.name()).collect();
    assert_eq!(
        in_rt,
        vec!["cons.den", "cons.mom_0", "cons.mom_1", "cons.nrg"]
    );
    let out_rt: Vec<String> = writes
        .iter()
        .map(|write| write.destination.name())
        .collect();
    assert_eq!(out_rt, vec!["u_n.den", "u_n.mom_0", "u_n.mom_1", "u_n.nrg"]);
    assert!(
        !k.graph().has_errors(),
        "graph errors: {:?}",
        k.graph().errors()
    );
}

#[test]
fn schwarzschild_wave_speed_map_wires_the_lapse_mass_scalar() {
    // the schwarzschild wave-speed map threads the banyuls-font coordinate correction
    // (lapse + radial proper-width -> the `schwarzschild_mass` scalar) into the DAG. the flat
    // spherical map omits that scalar and stays bit-identical to the lapse-free form.
    let program_gr = rhd_wave_speed_map_gv(
        Coords::Spherical,
        Spacetime::SchwarzschildKS,
        &[Spacing::Uniform],
        &[0],
        1,
        1,
        EosArm::IdealGamma,
    );
    let k_gr = program_gr.kernel();
    assert!(
        k_gr.scalar_params()
            .iter()
            .any(|s| s == "schwarzschild_mass"),
        "Schwarzschild wave-speed map must carry the lapse mass scalar; got {:?}",
        k_gr.scalar_params(),
    );
    let program_flat = rhd_wave_speed_map_gv(
        Coords::Spherical,
        Spacetime::Minkowski,
        &[Spacing::Uniform],
        &[0],
        1,
        1,
        EosArm::IdealGamma,
    );
    let k_flat = program_flat.kernel();
    assert!(
        !k_flat
            .scalar_params()
            .iter()
            .any(|s| s == "schwarzschild_mass"),
        "flat spherical wave-speed map must NOT carry the lapse mass scalar",
    );
}

#[test]
fn schwarzschild_stage_wires_the_lapse_mass_scalar() {
    // the GR lapse wiring: a schwarzschild-spacetime stage threads the lapse
    // alpha = sqrt(1 - 2M/r) into the DAG, so the host scalar `schwarzschild_mass` appears in
    // the kernel manifest. the flat (minkowski) stage on the same spherical grid omits it and
    // stays bit-identical to the lapse-free flat result. proves the (spherical, schwarzschild) -> metric.lapse path.
    let program_gr = godunov_stage_gv(
        Coords::Spherical,
        Spacetime::SchwarzschildKS,
        &[Spacing::Uniform],
        &[0],
        1,
        1,
        true,
        GeoSource::Hydro { inertial: false },
    );
    let k_gr = program_gr.kernel();
    assert!(
        k_gr.scalar_params()
            .iter()
            .any(|s| s == "schwarzschild_mass"),
        "Schwarzschild stage must carry the lapse mass scalar; got {:?}",
        k_gr.scalar_params(),
    );

    let program_flat = godunov_stage_gv(
        Coords::Spherical,
        Spacetime::Minkowski,
        &[Spacing::Uniform],
        &[0],
        1,
        1,
        true,
        GeoSource::Hydro { inertial: false },
    );
    let k_flat = program_flat.kernel();
    assert!(
        !k_flat
            .scalar_params()
            .iter()
            .any(|s| s == "schwarzschild_mass"),
        "flat stage must NOT carry the lapse mass scalar (densitization is a no-op)",
    );
}
