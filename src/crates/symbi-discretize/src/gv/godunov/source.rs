// =============================================================================
// source.rs
//
// bind field reads for source and boundary prescriptions.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use super::{
    AdmittedSources, BoundaryPrescription, Coords, FieldRef, Gv, KernelProgram, KernelWrite,
    Spacing, cell_geometry_gv, is_cartesian_uniform, splice_fused_sources_to_contribs,
    trace_kernel,
};

/// the standalone additive source pass: `cons += dt * \sum S(prim, x; params)`, in place, per
/// conserved slot, for a list of spec sources. the general source executor — it runs any composed
/// source as a separate per-stage kernel (the `body_source_gv` mechanism, generalized to
/// `SourceSpec`s); the fused path folds the same source into the godunov stage.
///
/// it splices the same `splice_fused_sources_to_contribs` the fused godunov uses, so a plain
/// `godunov_stage_gv` (flux + geometric source, no user sources) followed by this pass is the
/// proven-equivalent decomposition of `godunov_stage_gv_with_fused_sources`. the driver passes
/// `dt = ac*dt` (the SSP shu-osher stage weight — identical to how `body_source` is invoked), so
/// `S` lands with the same `ac*dt` weight the fused stage applies inside its `ac*fe` combine.
///
// =============================================================================
// the unified DAG-application operator.
//
// `apply_dag_core_gv` is the single kernel builder behind both the interior source pass and
// the driven-boundary pass. it factors out the decisions a source/boundary
// makes: where the DAG reads state (`StateEnv`), and how its result lands in
// the target field (`WriteMode`). the iteration domain + target-field binding are the dispatch's job
// (the same `dispatch_runtime_ir` + `resolve_path` serve cons.* and prim.*), so this builder is the
// whole difference between a source and a boundary prescription. doc 32's user `combine` projects
// onto `WriteMode`: add/relax -> Accumulate (differ only in the constructed expression), overwrite ->
// Assign.
// =============================================================================

/// the state vocabulary the DAG reads `rho`/`vel_k` from. `Stage` binds them from the SSP stage
/// snapshot `u_stage` (an interior source evaluates at its stage input — the stage-input invariant); `Coord`
/// is a pure coordinate prescription — a driven boundary, whose DAG outputs the state and reads
/// coordinates alone. `x_k` (centroid) + scalar params bind regardless of this.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StateEnv {
    Stage,
    Coord,
}

/// how the DAG result lands in the target field. `Accumulate` is the RHS form `target = read(target)
/// + dt * \sum contrib` (in place; the `dt` scalar is the SSP stage weight) — sources. `Assign` is the
/// prescription `target = expr` (write-only; the expression is the whole value) — driven
/// boundaries. doc 32's `combine`: add + relax both map to `Accumulate`, overwrite to `Assign`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WriteMode {
    Accumulate,
    Assign,
}

/// the unified core: trace a kernel that evaluates each `(slot, SourceProgram)` DAG per cell and writes
/// it to the slot's field under `mode`. `slot` names the structural conserved slot (`"den"` mass /
/// `"mom"` momentum-vector / `"nrg"` energy); `mode` + the slot pick the runtime path (Accumulate ->
/// `cons.{den,mom_k,nrg}`; Assign -> `prim.{rho,vel_k,pre}`). shared: trace, geometry, the
/// `splice_fused_sources_to_contribs` primitive (leaf binding + per-DAG lowering).
fn apply_dag_core_gv(
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
    ndim: u8,
    ncomp: usize,
    has_energy: bool,
    state: StateEnv,
    sources: &[(String, symbi_source_compile::source_spec::SourceProgram)],
    mode: WriteMode,
) -> KernelProgram {
    trace_kernel(|cx| {
        let geo = (!is_cartesian_uniform(coords, spacing))
            .then(|| cell_geometry_gv(cx, coords, spacing, axes, ndim as usize));

        // bind the state vocabulary the DAG reads from. `Stage` reads the stage-input snapshot `u_stage`
        // in place of the post-godunov `cons`: the fused stage evaluates at its stage input, so this
        // standalone pass matches it, giving `plain + this == fused` bit-for-bit. `Coord` reads
        // coordinates alone.
        let state_vocab: Option<(Gv, Vec<Gv>)> = match state {
            StateEnv::Stage => {
                let rho = cx.field("rho", FieldRef::ustage_den());
                let mom = (0..ncomp)
                    .map(|k| cx.field(&format!("mom_{k}"), FieldRef::ustage_mom(k as u8)))
                    .collect();
                Some((rho, mom))
            }
            StateEnv::Coord => None,
        };
        let state_ref = state_vocab.as_ref().map(|(r, m)| (*r, m.as_slice()));

        let contribs = splice_fused_sources_to_contribs(
            cx, coords, spacing, axes, ndim, ncomp, has_energy, &geo, state_ref, sources,
        );

        let writes = match mode {
            WriteMode::Accumulate => {
                // RHS in place: `cons_slot = cons_slot + \sum dt*contrib`, accumulated exactly as the fused
                // stage's `with_sources` — so fused and (plain godunov + this pass) agree bit-for-bit.
                let dt = cx.scalar("dt"); // the driver fills this with ac*dt (the SSP stage weight)
                let cons_den = cx.field("cons_den", FieldRef::cons_den());
                let mut rho_new = cons_den;
                for c in &contribs.den {
                    rho_new = rho_new + dt * cx.gv(*c);
                }
                let mut writes = vec![KernelWrite::new(
                    "rho",
                    FieldRef::cons_den(),
                    rho_new.node(),
                )];
                for k in 0..ncomp {
                    let cons_mom = cx.field(&format!("cons_mom_{k}"), FieldRef::cons_mom(k as u8));
                    let mut mom_new = cons_mom;
                    for c in &contribs.mom[k] {
                        mom_new = mom_new + dt * cx.gv(*c);
                    }
                    writes.push(KernelWrite::new(
                        format!("mom_{k}"),
                        FieldRef::cons_mom(k as u8),
                        mom_new.node(),
                    ));
                }
                if has_energy {
                    let cons_nrg = cx.field("cons_nrg", FieldRef::cons_nrg());
                    let mut nrg_new = cons_nrg;
                    for c in &contribs.nrg {
                        nrg_new = nrg_new + dt * cx.gv(*c);
                    }
                    writes.push(KernelWrite::new(
                        "nrg",
                        FieldRef::cons_nrg(),
                        nrg_new.node(),
                    ));
                }
                // the godunov-source (accumulate) path targets den/mom/nrg alone — the safe
                // conservation-law lifts touch those slots, and `raw` is gated to them. a bcell contrib
                // here means a mis-routed source; fail loud so it surfaces at once.
                debug_assert!(
                    contribs.mag.iter().all(|m| m.is_empty()),
                    "accumulate (godunov source) path does not support a `bcell` target",
                );
                // the dye is advected by the mass flux alone, so a chi contrib here is a mis-routed
                // prescription. fail loud so it surfaces at once.
                debug_assert!(
                    contribs.chi.is_empty(),
                    "accumulate (godunov source) path does not support a `chi` target",
                );
                writes
            }
            WriteMode::Assign => {
                // prescription: `prim_slot = expr` (write-only; the expression is the whole value). a
                // prescription is a complete state — a single DAG per slot, taken whole.
                assert_eq!(
                    contribs.den.len(),
                    1,
                    "Assign: prim.rho needs exactly one source DAG"
                );
                let mut writes = vec![KernelWrite::new("rho", FieldRef::PrimRho, contribs.den[0])];
                for k in 0..ncomp {
                    assert_eq!(
                        contribs.mom[k].len(),
                        1,
                        "Assign: prim.vel_{k} needs exactly one source DAG"
                    );
                    writes.push(KernelWrite::new(
                        format!("vel_{k}"),
                        FieldRef::PrimVel(k as u8),
                        contribs.mom[k][0],
                    ));
                }
                if has_energy {
                    assert_eq!(
                        contribs.nrg.len(),
                        1,
                        "Assign: prim.pre needs exactly one source DAG"
                    );
                    writes.push(KernelWrite::new("pre", FieldRef::PrimPre, contribs.nrg[0]));
                }
                // MHD driven boundary: prescribe the cell-B vector (prim.mag). out-of-plane B_phi
                // (cell-centered, flux-evolved) is the safe toroidal case; in-plane components are
                // the user's responsibility to keep div-compatible (=0 for a purely toroidal field).
                // absent for a hydro prescription (no bcell slot -> empty mag buckets).
                if contribs.mag.iter().any(|m| !m.is_empty()) {
                    for k in 0..ncomp {
                        assert_eq!(
                            contribs.mag[k].len(),
                            1,
                            "Assign: prim.mag_{k} needs exactly one source DAG"
                        );
                        writes.push(KernelWrite::new(
                            format!("mag_{k}"),
                            FieldRef::PrimMag(k as u8),
                            contribs.mag[k][0],
                        ));
                    }
                }
                // the dye of injected fluid. absent for an undyed prescription (no chi slot -> empty
                // bucket), in which case the face's dye ghosts stay whatever the scalar pullback left.
                if !contribs.chi.is_empty() {
                    assert_eq!(
                        contribs.chi.len(),
                        1,
                        "Assign: prim.chi needs exactly one source DAG"
                    );
                    writes.push(KernelWrite::new("chi", FieldRef::PrimChi, contribs.chi[0]));
                }
                writes
            }
        };
        writes
    })
}

/// the in-place source-apply kernel `cons += dt*S` over admitted sources — the AOT bake feeds
/// admitted specs per (regime, ndim), the runtime feeds `RuntimeSource`'s admitted programs
/// loaded from a `SourceConfig` at sim startup. the `(Stage, Accumulate)` instance of
/// [`apply_dag_core_gv`].
pub fn source_apply_gv(
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
    ndim: u8,
    ncomp: usize,
    has_energy: bool,
    sources: &AdmittedSources,
) -> KernelProgram {
    apply_dag_core_gv(
        coords,
        spacing,
        axes,
        ndim,
        ncomp,
        has_energy,
        StateEnv::Stage,
        sources.pairs(),
        WriteMode::Accumulate,
    )
}

/// driven-boundary entry: prescribe the primitive state from coordinate DAGs — the
/// `(Coord, Assign)` instance of [`apply_dag_core_gv`]. the prescription pairs a slot
/// `"den"`/`"mom"`/`"nrg"` (mapping to `prim.rho`/`prim.vel_k`/`prim.pre`) with the DAG that
/// reads only `x_k`/`t`/`p_i` and outputs the prescribed value. dispatched over a face's
/// ghost band.
pub fn boundary_fill_from_prescription_gv(
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
    ndim: u8,
    ncomp: usize,
    has_energy: bool,
    prescription: &BoundaryPrescription,
) -> KernelProgram {
    apply_dag_core_gv(
        coords,
        spacing,
        axes,
        ndim,
        ncomp,
        has_energy,
        StateEnv::Coord,
        prescription.pairs(),
        WriteMode::Assign,
    )
}
