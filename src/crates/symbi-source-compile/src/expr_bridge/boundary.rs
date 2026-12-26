// =============================================================================
// boundary.rs
//
// build masked boundary prescriptions from expressions.
//
// usage:
//   cargo check -p symbi-source-compile
// =============================================================================

use super::{SourceProgram, lower_dag_to_program};

/// splice `field` into a fresh trace, strip the trailing region chi (when
/// present), and multiply the outputs indexed by `idxs` by it. the lifts are
/// linear in these outputs, so this masks the final conserved contribution.
/// `idxs` selects which outputs carry the maskable quantity (e.g., relax
/// masks the rate `kappa` alone, leaving the reference velocity at full
/// strength). without a region the field passes through unchanged.
pub(super) fn strip_and_mask(
    field: &SourceProgram,
    has_region: bool,
    idxs: std::ops::Range<usize>,
) -> SourceProgram {
    if !has_region {
        return field.clone();
    }
    SourceProgram::trace(|cx| {
        let mut outs = cx.splice_source_as_scalars(field);
        let chi = outs.pop().expect("region output");
        for slot in outs[idxs.clone()].iter_mut() {
            *slot = *slot * chi;
        }
        outs
    })
}

/// the boundary front door: compile a `SourceConfig` into a driven-boundary
/// prescription — a complete primitive state `[rho, vel_0..vel_{D-1}, pre]` the ghost cells are set
/// to (Dirichlet), `combine = overwrite`. returns `(slot, SourceProgram)` in the structural-slot
/// convention `den`/`mom`/`nrg` that [`symbi_discretize::boundary_fill_from_prescription_gv`] writes to
/// `prim.rho`/`prim.vel_k`/`prim.pre`. each slot is an independent lowering of the user DAG over its
/// output subset, so the velocity vector lands as the `ncomp`-output `mom` slot.
///
/// validation (regime-driven via `spec`, at attach time):
/// - **regime-agnostic across hydro and MHD.** a prim prescription assigns `prim` outright, which
///   keeps it valid for RHD too (`is_relativistic` allowed). MHD additionally prescribes the cell-B
///   vector (`bcell` slot -> `prim.mag`): the out-of-plane component (B_phi in a 2.5D axisymmetric
///   grid) is cell-centered + flux-evolved, so prescribing it is a plain Dirichlet; the CT
///   tangential-EMF sub-problem belongs to a prescribed poloidal/in-plane face field.
///   the in-plane cell-B components are the user's responsibility to keep div-compatible (=0 for a
///   purely toroidal field) — `raw`-style: garbage in, garbage out.
/// - **complete prim state.** the DAG must output exactly the regime's primitive components:
///   `1 (rho) + d (vel) + has_energy (pre) + is_mhd*d (cell B)` where `d = cfg.dim` is the vector
///   component count (= DOF). a partial prescription is rejected.
/// (the `dim == sim DOF` cross-check is the const-generic dispatch's, where DOF is known.)
/// the number of outputs a driven-boundary prescription carries for `spec` at vector-component
/// count `d`: the complete primitive state, `rho` + `d` velocities + pressure (energy regimes) +
/// `d` cell-B components (MHD). a run carrying the passive scalar appends exactly one more, the dye
/// concentration of the injected fluid, so its prescription has arity `n + 1`.
///
/// the single definition of that count: `build_boundary_dag` validates against it, and the config
/// layer sizes its dye requirement from it.
pub fn boundary_prim_arity(spec: &symbi_hydro::regime_spec::RegimeSpec, d: usize) -> usize {
    1 + d + usize::from(spec.has_energy) + if spec.is_mhd { d } else { 0 }
}

/// a driven-boundary prescription that passed [`build_boundary_dag`]: one program per
/// primitive slot (`den`/`mom`/`nrg`, `bcell` on MHD, `chi` with a dye), each reading
/// coordinates and time alone and assigning the ghost state. a prescription adds to no
/// conserved slot, so it is attached through its own constructor, apart from the source
/// contributions.
#[derive(Clone)]
pub struct BoundaryPrescription(Vec<(String, SourceProgram)>);

impl BoundaryPrescription {
    /// the `(slot, program)` pairs.
    pub fn pairs(&self) -> &[(String, SourceProgram)] {
        &self.0
    }

    /// the pairs by value, for a holder that stores them.
    pub fn into_pairs(self) -> Vec<(String, SourceProgram)> {
        self.0
    }
}

impl std::ops::Deref for BoundaryPrescription {
    type Target = [(String, SourceProgram)];
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<'a> IntoIterator for &'a BoundaryPrescription {
    type Item = &'a (String, SourceProgram);
    type IntoIter = std::slice::Iter<'a, (String, SourceProgram)>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl std::fmt::Debug for BoundaryPrescription {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list()
            .entries(
                self.0
                    .iter()
                    .map(|(slot, built)| (slot.as_str(), built.outputs().len())),
            )
            .finish()
    }
}

pub fn build_boundary_dag(
    cfg: &symbi_expr::SourceConfig,
    spec: &symbi_hydro::regime_spec::RegimeSpec,
) -> Result<BoundaryPrescription, String> {
    let nodes = symbi_expr::nodes_from_descs(&cfg.nodes).map_err(|e| format!("dag load: {e}"))?;
    let (nodes, reduced_outputs) = symbi_expr::strength_reduce(&nodes, &cfg.outputs);
    let d = cfg.dim;
    // MHD prescribes the cell-B vector too. the out-of-plane component (B_phi in a 2.5D
    // axisymmetric grid: cell-centered, flux-evolved) is the safe toroidal case — div-free
    // by axisymmetry. the in-plane components are the user's responsibility to keep
    // div-compatible (=0 for a purely toroidal field); they enter as cell-centered values,
    // so the tangential-EMF sub-problem stays with the CT face prescription, which is where
    // a poloidal (in-plane face) field would be set.
    let n_prim = boundary_prim_arity(spec, d);
    // a run carrying the passive scalar prescribes one more output, the dye concentration of the
    // injected fluid, appended after the prim state. optional here because the dye is a run-level
    // opt-in outside the regime spec's view; the config layer knows whether a dye is allocated
    // and is what rejects a driven face that omits it.
    let has_dye = cfg.outputs.len() == n_prim + 1;
    if cfg.outputs.len() != n_prim && !has_dye {
        return Err(format!(
            "driven boundary must prescribe the full prim state [rho, vel_0..vel_{}{}{}]: outputs.len() \
             = {}, expected {n_prim} (or {} with a trailing dye concentration)",
            d.saturating_sub(1),
            if spec.has_energy { ", pre" } else { "" },
            if spec.is_mhd {
                format!(", B_0..B_{}", d.saturating_sub(1))
            } else {
                String::new()
            },
            cfg.outputs.len(),
            n_prim + 1,
        ));
    }
    // split the user DAG into per-slot prescriptions: den <- rho, mom <- the d-vector vel,
    // nrg <- pre, bcell <- the d-vector cell B. each is an independent lowering over its
    // output subset, building its own graph.
    let lower =
        |outs: &[usize]| lower_dag_to_program(&nodes, outs).map_err(|e| format!("bridge: {e:?}"));
    let mut out = vec![
        ("den".to_string(), lower(&reduced_outputs[0..1])?),
        ("mom".to_string(), lower(&reduced_outputs[1..1 + d])?),
    ];
    let mut next = 1 + d;
    if spec.has_energy {
        out.push(("nrg".to_string(), lower(&reduced_outputs[next..next + 1])?));
        next += 1;
    }
    if spec.is_mhd {
        out.push((
            "bcell".to_string(),
            lower(&reduced_outputs[next..next + d])?,
        ));
        next += d;
    }
    if has_dye {
        out.push(("chi".to_string(), lower(&reduced_outputs[next..next + 1])?));
    }
    Ok(BoundaryPrescription(out))
}
