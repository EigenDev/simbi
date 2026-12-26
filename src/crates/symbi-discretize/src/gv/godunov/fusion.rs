// =============================================================================
// fusion.rs
//
// splice admitted sources into stage contributions.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use super::{CellGeometryGv, Coords, FieldRef, Gv, NodeId, Spacing, TraceCx, cell_geometry_gv};

/// per-field NodeId contributions from a list of spec sources, bucketed by
/// `target_field`. consumed by `godunov_stage_gv_with_fused_sources` — the spec
/// vocabulary is spliced once, then each conserved law adds its bucket inside the
/// forward-euler stage.
///
/// **structural shape contract**: spliced outputs carry the expected per-target
/// arity (1 for den/nrg, D for mom); a violating spec panics, which prevents
/// a silent wrong-component write.
pub(super) struct FusedContribs {
    /// each entry is a `S_den` NodeId to add to `rho_new`.
    pub(super) den: Vec<NodeId>,
    /// `mom[k]` is the list of `S_mom_k` NodeIds for momentum component k.
    pub(super) mom: Vec<Vec<NodeId>>,
    /// each entry is a `S_nrg` NodeId to add to `nrg_new`.
    pub(super) nrg: Vec<NodeId>,
    /// `mag[k]` is the per-component cell-B prescription, only for a driven-boundary
    /// (`WriteMode::Assign`) MHD `bcell` slot. empty for hydro and for the
    /// accumulate (godunov source) path — the conservation-law lifts target den/mom/nrg alone.
    pub(super) mag: Vec<Vec<NodeId>>,
    /// the dye concentration prescription, only for a driven-boundary (`WriteMode::Assign`)
    /// `chi` slot: injected fluid carries a concentration supplied by the boundary itself. empty
    /// for the accumulate path, where the dye moves by the mass flux alone.
    pub(super) chi: Vec<NodeId>,
}

/// fused-source splice helper. runs inside an open Gv trace
/// (the caller holds the open trace via its `TraceCx`). builds the shared primitive
/// vocabulary (`rho`, `vel_k`, lazy `x_k` <-> centroid), then splices every
/// spec into the trace and buckets the outputs by `target_field`. on an empty overlay list it
/// returns empty buckets and leaves the trace untouched — so the no-source `godunov_stage_gv`
/// wrapper traces exactly the plain SSP stage, keeping only live `mom/rho` vocabulary nodes.
pub(super) fn splice_fused_sources_to_contribs<'t>(
    cx: TraceCx<'t>,
    coords: Coords,
    spacing: &[Spacing],
    axes: &[usize],
    ndim: u8,
    ncomp: usize,
    has_energy: bool,
    geo: &Option<CellGeometryGv<'t>>,
    // the state vocabulary the DAG reads `rho`/`vel_k` from (`StateEnv`). `Some((rho,
    // mom))` binds them (sources read the stage/conserved state); `None` is a pure coordinate
    // prescription — a driven boundary, whose DAG outputs the state and reads coordinates alone.
    // `x_k` (centroid) + scalar params are bound regardless.
    state: Option<(Gv<'t>, &[Gv<'t>])>,
    // (target_field, built) pairs — the programs an admission witness (`AdmittedSources`, or
    // `BoundaryPrescription` for a coordinate prescription) carries, so this serves the AOT
    // bake and the runtime paths from one shape.
    sources: &[(String, symbi_source_compile::source_spec::SourceProgram)],
) -> FusedContribs {
    use std::collections::HashMap;

    if sources.is_empty() {
        return FusedContribs {
            den: Vec::new(),
            mom: vec![Vec::new(); ncomp],
            nrg: Vec::new(),
            mag: vec![Vec::new(); ncomp],
            chi: Vec::new(),
        };
    }

    // ----- shared primitive vocabulary, declared once; CSE collapses the
    // `mom_k / rho` divisions across every overlay that uses them. bound only when the DAG reads
    // state (`StateEnv::Stage`); a coordinate prescription (`StateEnv::Coord`) skips it.
    let mut shared_params: HashMap<String, NodeId> = HashMap::new();
    if let Some((rho, mom)) = state {
        shared_params.insert("rho".to_string(), rho.node());
        for k in 0..ncomp {
            let v_k = mom[k] / rho;
            shared_params.insert(format!("vel_{k}"), v_k.node());
        }
        // pressure-reading sources (e.g., radiative cooling Lambda(rho, T), T = pre/rho): bind `pre`
        // to the c2p-computed `prim.pre` field. at source-apply / fused-godunov time prim still holds
        // the SSP stage input, so this is consistent with rho/vel above. energy-bearing
        // regimes only — the `prim.pre` field exists there. bound when a source actually references
        // `pre` (mirrors `needs_position`): an unconditional bind adds a manifest `prim.pre` read that
        // duplicates the adiabatic godunov's own flux-reconstruction read -> input/output aliasing.
        let needs_pre = sources
            .iter()
            .any(|(_, b)| b.params().iter().any(|p| p == "pre"));
        if has_energy && needs_pre {
            shared_params.insert("pre".to_string(), cx.field("pre", FieldRef::PrimPre).node());
        }
    }
    // lazy centroid binding. `x_k` <-> cell centroid for specs
    // that declare position params (gravity, immersed bodies). walk the
    // spec params first to detect which axes are needed, then call
    // `cell_geometry_gv` (which declares `x_lo_k` / `dx_k` scalars in the
    // trace) only if at least one axis is referenced. position-free specs
    // keep the prior scalar manifest unchanged.
    let needs_position = sources.iter().any(|(_, built)| {
        built
            .params()
            .iter()
            .any(|p| (0..(ndim as usize)).any(|k| *p == format!("x_{k}")))
    });
    if needs_position {
        let centroid_geo = geo
            .clone()
            .unwrap_or_else(|| cell_geometry_gv(cx, coords, spacing, axes, ndim as usize));
        for k in 0..(ndim as usize) {
            shared_params.insert(format!("x_{k}"), centroid_geo.centroid[k].node());
        }
    }

    // scalar-leaf cache so the same spec param across multiple overlays
    // (e.g., `g_ext_0` in the mom + nrg specs of uniform_acceleration)
    // resolves to a single Gv leaf — runtime fills one scalar, CSE collapses.
    let mut scalar_leaves: HashMap<String, NodeId> = HashMap::new();
    let mut out = FusedContribs {
        den: Vec::new(),
        mom: vec![Vec::new(); ncomp],
        nrg: Vec::new(),
        mag: vec![Vec::new(); ncomp],
        chi: Vec::new(),
    };
    for (target_field, built) in sources {
        let mut name_to_node = shared_params.clone();
        for pname in built.params() {
            if name_to_node.contains_key(pname) {
                continue;
            }
            let nid = *scalar_leaves
                .entry(pname.clone())
                .or_insert_with(|| cx.scalar(pname).node());
            name_to_node.insert(pname.clone(), nid);
        }
        let spliced = cx.with_trace(|t| built.splice_into(t.graph(), &name_to_node));
        match target_field.as_str() {
            "den" => {
                assert_eq!(
                    spliced.len(),
                    1,
                    "splice_fused_sources: den overlay must emit 1 scalar, got {}",
                    spliced.len()
                );
                out.den.push(spliced[0]);
            }
            "mom" => {
                assert_eq!(
                    spliced.len(),
                    ncomp,
                    "splice_fused_sources: mom overlay must emit {ncomp} components, got {}",
                    spliced.len()
                );
                for k in 0..ncomp {
                    out.mom[k].push(spliced[k]);
                }
            }
            "nrg" => {
                assert!(
                    has_energy,
                    "splice_fused_sources: nrg overlay requires has_energy=true"
                );
                assert_eq!(
                    spliced.len(),
                    1,
                    "splice_fused_sources: nrg overlay must emit 1 scalar, got {}",
                    spliced.len()
                );
                out.nrg.push(spliced[0]);
            }
            // cell-B prescription (MHD driven boundary): the ncomp-component bcell vector.
            // only valid in the Assign (prescription) mode — the conservation-law source lifts
            // target den/mom/nrg alone, so the accumulate path asserts mag stays empty.
            "bcell" => {
                assert_eq!(
                    spliced.len(),
                    ncomp,
                    "splice_fused_sources: bcell overlay must emit {ncomp} components, got {}",
                    spliced.len()
                );
                for k in 0..ncomp {
                    out.mag[k].push(spliced[k]);
                }
            }
            // dye prescription (driven boundary): one scalar concentration for the injected fluid.
            // Assign mode only — the dye rides the mass flux, which is its whole transport.
            "chi" => {
                assert_eq!(
                    spliced.len(),
                    1,
                    "splice_fused_sources: chi overlay must emit 1 scalar, got {}",
                    spliced.len()
                );
                out.chi.push(spliced[0]);
            }
            other => panic!("splice_fused_sources: unsupported target_field {other:?}"),
        }
    }
    out
}
