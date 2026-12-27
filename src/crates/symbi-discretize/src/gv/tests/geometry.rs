// =============================================================================
// geometry.rs
//
// geometry checks for kernel builders.
//
// usage:
//   cargo test -p symbi-discretize --lib tests::geometry
// =============================================================================

use super::*;

#[test]
fn godunov_stage_gv_traces_the_ssp_combine() {
    // in-place `cons = a0*u_n + ac*(u - dt*div(F))`: cartesian-uniform 2D, ncomp=2 + energy
    // (no geometric source). declares dt + the SSP coefficients a0/ac + the per-axis dx; reads
    // the snapshot `u_n` + the conserved fields + the per-direction fluxes (a +e_i stencil, so
    // coord axes recorded); writes the conserved set in place.
    let program = godunov_stage_gv(
        Coords::Cartesian,
        Spacetime::Minkowski,
        &[Spacing::Uniform; 2],
        &[0, 1],
        2,
        2,
        true,
        GeoSource::Hydro { inertial: false },
    );
    let k = program.kernel();
    let writes = program.writes();
    assert_eq!(
        k.scalar_params(),
        vec![
            "dt".to_string(),
            "a0".to_string(),
            "ac".to_string(),
            "mesh_hdil".to_string(),
            "map_kind_0".to_string(),
            "x_lo_0".to_string(),
            "dx_0".to_string(),
            "idx_off_0".to_string(),
            "map_param_0".to_string(),
            "map_kind_1".to_string(),
            "x_lo_1".to_string(),
            "dx_1".to_string(),
            "idx_off_1".to_string(),
            "map_param_1".to_string(),
        ],
    );
    assert_eq!(
        k.coord_components(),
        vec![0, 1],
        "the +e_i divergence stencil records both axes"
    );
    let out_rt: Vec<String> = writes
        .iter()
        .map(|write| write.destination.name())
        .collect();
    assert_eq!(
        out_rt,
        vec!["cons.den", "cons.mom_0", "cons.mom_1", "cons.nrg"],
        "in place"
    );
    let in_rt: Vec<String> = k.field_inputs().iter().map(|(_, rt)| rt.name()).collect();
    // the snapshot reads the SSP `a0*u_n` term needs (held by `snapshot_gv`).
    for rt in ["u_n.den", "u_n.mom_0", "u_n.mom_1", "u_n.nrg"] {
        assert!(
            in_rt.iter().any(|x| x == rt),
            "missing snapshot input {rt}; got {in_rt:?}"
        );
    }
    // the flux components the divergence reads (mass + per-momentum + energy, both axes).
    for rt in [
        "mass_flux[0]",
        "mass_flux[1]",
        "mom_flux_0[0]",
        "mom_flux_1[1]",
        "nrg_flux[0]",
    ] {
        assert!(
            in_rt.iter().any(|x| x == rt),
            "missing flux input {rt}; got {in_rt:?}"
        );
    }
    assert!(
        !k.graph().has_errors(),
        "graph errors: {:?}",
        k.graph().errors()
    );
}

#[test]
fn fused_built_core_matches_spec_adapter_trace() {
    // the SourceSpec entry (`godunov_stage_gv_with_fused_sources`) and the SourceProgram core
    // (`godunov_stage_gv_with_fused_bodies`) emit an identical godunov+source kernel — same
    // ABI manifest, same writes, same lowered source. the AOT spec path and the runtime
    // SourceProgram path share a single trace, so they stay in lockstep. a family depending on
    // both position and energy (mom + nrg) exercises the centroid `x_k` binding and the energy
    // overlay, the parts most likely to diverge under a bad split.
    use symbi_ir::emit::{Precision, Target, TargetConfig};
    use symbi_ir::{KernelEmitInputs, emit_kernel_from_lowering};

    let specs = symbi_source_compile::source_spec::point_mass_gravity_sources(2, true);
    let spec_refs: Vec<&symbi_source_compile::source_spec::SourceSpec> = specs.iter().collect();
    let admitted = symbi_source_compile::AdmittedSources::admit_specs(
        &spec_refs,
        &symbi_hydro::regime_spec::NEWTONIAN_SPEC,
        2,
    )
    .expect("gravity on its signature");
    let (coords, spacing, axes) = (Coords::Cartesian, [Spacing::Uniform; 2], [0usize, 1]);
    let geo = GeoSource::Hydro { inertial: false };

    // the body-free bake entry.
    let program_spec = godunov_stage_gv_with_fused_sources(
        coords,
        Spacetime::Minkowski,
        &spacing,
        &axes,
        2,
        2,
        true,
        geo,
        &admitted,
        false,
    );
    let k_spec = program_spec.kernel();
    let w_spec = program_spec.writes();

    // the core (what `RuntimeSource` feeds), body-free.
    let program_built = godunov_stage_gv_with_fused_bodies(
        coords,
        Spacetime::Minkowski,
        &spacing,
        &axes,
        2,
        2,
        true,
        geo,
        &admitted,
        false,
        0,
    );
    let k_built = program_built.kernel();
    let w_built = program_built.writes();

    // the ABI manifest + writes are identical (NodeIds match because both trace the same op
    // sequence — building the SourceProgram values outside the trace leaves the node allocation
    // untouched).
    assert_eq!(
        k_spec.field_inputs(),
        k_built.field_inputs(),
        "field_inputs drift"
    );
    assert_eq!(
        k_spec.scalar_params(),
        k_built.scalar_params(),
        "scalar_params drift"
    );
    assert_eq!(
        k_spec.coord_components(),
        k_built.coord_components(),
        "coord_components drift"
    );
    assert_eq!(w_spec, w_built, "writes drift");

    // the lowered source is byte-identical — the strongest structural equality available
    // (`Graph` has no `PartialEq`; the emitted source captures the full computation).
    let emit = |k: &symbi_ir::GvKernel, w: &symbi_ir::KernelWrites| {
        let spec = KernelEmitInputs {
            kernel_name: "fused_eq",
            coalesce_layout: false,
            ndim: 2,
            target: TargetConfig {
                target: Target::Cuda,
                precision: Precision::F64,
            },
            field_inputs: &k.field_inputs(),
            scalar_params: &k.scalar_params(),
            field_writes: w,
            coord_components: &k.coord_components(),
            device_preamble: &[],
            tile_spec: None,
        };
        emit_kernel_from_lowering(k.graph(), &spec).source
    };
    assert_eq!(
        emit(&k_spec, &w_spec),
        emit(&k_built, &w_built),
        "lowered source drift"
    );
}

/// the extremum-preserving interface pair at S = f64 on smooth data: fed exact cell
/// averages of sin(2 pi x), the corrected interfaces must converge to the profile's
/// interface point values at 4th order (the unlimited stencil's order), i.e. halving
/// h cuts the error ~16x. a limiter arm that engages spuriously on smooth data (or a
/// mis-centered stencil) shows up as a collapsed ratio here, independent of any
/// kernel emission or dispatch machinery.
#[test]
fn ppm_ep_interfaces_are_fourth_order_on_smooth_averages() {
    let tau = std::f64::consts::TAU;
    // exact cell average of sin over [x-h/2, x+h/2]
    let avg = |x: f64, h: f64| (tau * x).sin() * (tau * h / 2.0).sin() / (tau * h / 2.0);
    // max interface error over cells centered at x0 + k h, k in a period
    let max_err = |h: f64| -> f64 {
        let mut worst = 0.0_f64;
        let n = (1.0 / h) as usize;
        for kk in 0..n {
            let xc = (kk as f64 + 0.5) * h;
            let v: Vec<f64> = (-2..=2).map(|o| avg(xc + o as f64 * h, h)).collect();
            let (a_l, a_r) = crate::reconstruction::ppm_cell_interfaces_ep(v[0], v[1], v[2], v[3], v[4]);
            worst = worst
                .max((a_l - (tau * (xc - h / 2.0)).sin()).abs())
                .max((a_r - (tau * (xc + h / 2.0)).sin()).abs());
        }
        worst
    };
    let e1 = max_err(1.0 / 64.0);
    let e2 = max_err(1.0 / 128.0);
    let ratio = e1 / e2;
    assert!(
        ratio > 12.0,
        "extremum-preserving ppm interfaces are not ~4th order on smooth averages: \
         err(1/64)={e1:.3e}, err(1/128)={e2:.3e}, ratio={ratio:.2} (expect ~16)"
    );
}
