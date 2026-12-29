// =============================================================================
// edges.rs
//
// select and launch the edge EMF kernel for the active chart.
//
// usage:
//   efield(sim, ct_method, solver, prefix, gamma, theta);
// =============================================================================

use super::ct_edges;
use crate::regimes::substrate_kernels::{
    EosParam, ScalarBind, Solver, bind_by_manifest, ct_role, dispatch_fields_each, dispatch_named,
    geom_scalar, kernel_geom,
    mhd_geom_suffix, scalars_for, spacetime_slug,
};
use symbi_algebra::{Domain, OrderedNumeric};
use symbi_sim::substrate_seam::SplitEdges;
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_ir::{CtCellCt, CtEdgeCt, CtFaceCt, CtScratch, FieldBind, ScalarRef, Transverse};
use symbi_sim::state::{CtMethod, FieldStore};
use symbi_xpu::MemorySpace;

/// flat relativistic HLLE supplies the four two-wave fans of the continuous blend.
pub(crate) fn continuous_contact<const D: usize>(solver: Solver, prefix: &str, st: &str, sfx: &str) -> bool {
    D == 2 && prefix == "rmhd" && st.is_empty() && sfx.is_empty() && matches!(solver, Solver::Hlle)
}

/// the AOT name of the corner edge-EMF kernel `efield` dispatches for edge `name_k`: the
/// constrained-transport method, the gas Riemann solver (the UCT coefficient family), the regime
/// prefix, the spacetime slug `st` and the chart suffix `sfx` all ride the name.
fn edge_emf_kernel_name<const D: usize>(
    ct_method: CtMethod,
    solver: Solver,
    prefix: &str,
    st: &str,
    sfx: &str,
    name_k: usize,
) -> String {
    match ct_method {
        // GR-UCT: the densitized master-form corner EMF. HLLD gas -> the orthonormal-frame
        // MUB09 wave-sum EMF (the sharp Alfven-resolving one, telescopes to the coordinate B_t
        // flux); everything else -> the regime-generic HLL corner EMF.
        CtMethod::Uct if !st.is_empty() && matches!(solver, Solver::Hlld) => {
            format!("rmhd_edge_emf_uct_hlld{sfx}{st}_{D}d_{}", name_k)
        }
        CtMethod::Uct if !st.is_empty() => {
            format!("rmhd_edge_emf_uct{sfx}{st}_{D}d_{}", name_k)
        }
        CtMethod::Contact if !st.is_empty() => {
            format!("rmhd_edge_emf{sfx}{st}_{D}d_{}", name_k)
        }
        // the newtonian gases on a cartesian grid decide each face's upwind direction against
        // the roundoff of its mass flux
        CtMethod::Contact if sfx.is_empty() && matches!(prefix, "nmhd" | "imhd") => {
            format!("{prefix}_edge_emf_{D}d_{}", name_k)
        }
        CtMethod::Contact if continuous_contact::<D>(solver, prefix, st, sfx) => {
            format!("rmhd_edge_emf_continuous_{D}d_{name_k}")
        }
        CtMethod::Contact => format!("rmhd_edge_emf_{D}d_{}", name_k),
        // UCT EMF family follows the gas solver: HLLD gas -> the five-wave HLLD EMF (the genuine
        // less-diffusive one, classical NMHD only); everything else -> the regime-generic HLL
        // EMF (which is the EMF's HLLC for B_x != 0 — the contact doesn't resolve B_t, p.11).
        CtMethod::Uct => match (solver, prefix) {
            (Solver::Hlld, "nmhd") => {
                format!("nmhd_edge_emf_uct_hlld_{D}d_{}", name_k)
            }
            // isothermal HLLD: M&DZ Appendix A (no contact mode; chi~ from the HLL central state).
            (Solver::Hlld, "imhd") => {
                format!("imhd_edge_emf_uct_hlld_{D}d_{}", name_k)
            }
            // relativistic HLLD: the MUB09 five-wave fan (the genuine less-diffusive RMHD EMF).
            (Solver::Hlld, "rmhd") => {
                format!("rmhd_edge_emf_uct_hlld_{D}d_{}", name_k)
            }
            _ => format!("rmhd_edge_emf_uct_{D}d_{}", name_k),
        },
    }
}

/// the metric seen by the magnetic transport operator. the cartesian
/// kerr-schild perturbation is proportional to the geometric mass, including
/// for finite spin. other coordinate systems retain their chart factors.
pub(crate) fn transport_metric<const D: usize>(
    geom: &symbi_sim::state::PartitionGeometry<D>,
) -> symbi_geometry::Spacetime {
    use symbi_geometry::{Geometry, Spacetime};
    if geom.coords == Geometry::Cartesian
        && matches!(
            geom.spacetime,
            Spacetime::SchwarzschildKS | Spacetime::KerrKS
        )
        && geom
            .spacetime_scalars
            .iter()
            .any(|(name, mass)| name == "schwarzschild_mass" && *mass == 0.0)
    {
        Spacetime::Minkowski
    } else {
        geom.spacetime
    }
}

/// the refusal of a constrained-transport method on a chart: the message naming the method, the
/// chart and the first edge whose EMF kernel `built` does not hold, or `None` when every edge of
/// the chart has one. `built` answers whether a kernel of the given name was emitted; production
/// asks the kernel registry.
pub fn unbuilt_edge_emf<const D: usize>(
    coords: symbi_geometry::Geometry,
    axes: &[usize],
    spacetime: &str,
    ct_method: CtMethod,
    solver: Solver,
    prefix: &str,
    built: impl Fn(&str) -> bool,
) -> Option<String> {
    let sfx = mhd_geom_suffix(coords, axes);
    ct_edges::<D>(axes).into_iter().find_map(|edge| {
        let name = edge_emf_kernel_name::<D>(
            ct_method,
            solver,
            prefix,
            spacetime,
            sfx,
            edge.name_k.index(),
        );
        (!built(&name)).then(|| {
            format!(
                "{ct_method:?} constrained transport is not built for the {coords:?} chart on grid \
                 axes {axes:?}: its edge {} has no EMF kernel '{name}'; select CtMethod::Contact",
                edge.name_k.index()
            )
        })
    })
}

/// refuse a constrained-transport method with an edge of this chart whose EMF kernel was never
/// emitted, naming the method, the chart and the missing kernel. the kernel set checks at its
/// first CFL, before any stage runs.
pub(crate) fn refuse_unbuilt_edge_emf<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    ct_method: CtMethod,
    solver: Solver,
    prefix: &str,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let st = spacetime_slug(transport_metric(&sim.geom));
    let refusal = unbuilt_edge_emf::<D>(
        sim.geom.coords,
        &sim.geom.axes,
        &st,
        ct_method,
        solver,
        prefix,
        symbi_aot::kernel_exists,
    );
    if let Some(message) = refusal {
        panic!("{message}");
    }
}

/// the CT edge EMF over each edge of the staggered complex. one code path for every
/// D: loop the `StaggerComplex` edges (3 in 3D, 1 in 2.5D, none in 1.5D). each edge's
/// E is the contact-formula EMF from its two in-plane neighbors' vel/bcell/bflux/fden.
pub(crate) fn efield<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    ct_method: CtMethod,
    solver: Solver,
    prefix: &str,
    gamma: f64,
    theta: f64,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    efield_on(sim, ct_method, solver, prefix, gamma, theta, None);
}

/// the full tile and its local and halo windows share one speed kernel.
pub(crate) fn flat_wave_kernel<const D: usize, Mem, Sc>(
    sim: &FieldStore<D, 3, Mem, Sc>,
    prefix: &str,
    eos: EosParam,
) -> (String, Vec<Sc>)
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    // the fan of slot d follows the component grid axis d carries; the r-z chart lifts its
    // second axis onto z and takes its own kernel, named like its face fluxes
    let fsfx = symbi_discretize::kernel_slug::mhd_flux_suffix(sim.geom.coords, &sim.geom.axes);
    let wsname = format!("{}_wave_speeds_cell{fsfx}_{D}d", prefix);
    let scalars = scalars_for(&wsname, |bind| match bind {
        ScalarBind::Ref(sref @ (ScalarRef::Gamma | ScalarRef::Cs)) => {
            crate::regimes::substrate_kernels::eos_scalar(eos, *sref, "wave_speeds")
        }
        o => panic!(
            "{} wave_speeds: unexpected scalar {o:?}",
            prefix
        ),
    });
    (wsname, scalars)
}

/// each edge gathers from both plane directions.
/// a face pair is local when the edge lies inside both sweep intervals.
/// the coordinate along the edge keeps its full extent.
pub(crate) fn split_edges<const D: usize, Mem, Sc>(
    sim: &FieldStore<D, 3, Mem, Sc>,
    ct_method: CtMethod,
    solver: Solver,
    prefix: &'static str,
    eos: EosParam,
    theta: f64,
    reach: usize,
) -> Option<SplitEdges<D, 3, Mem, Sc>>
where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let fields = &sim.fields.mhd.as_ref()?.efield;
    let mut interior = Vec::new();
    let mut boundary = Vec::new();
    for edge in ct_edges::<D>(&sim.geom.axes) {
        let full = fields[edge.slot].domain();
        let plane = [edge.g1.index(), edge.g2.index()];
        if plane.iter().any(|&dd| full.spaces[dd].size() <= 2 * reach) {
            interior.push(Vec::new());
            boundary.push(vec![full.clone()]);
            continue;
        }
        let inner = full.contract_axis(plane[0], reach as isize)
            .contract_axis(plane[1], reach as isize);
        boundary.push(full.guillotine_difference(&inner));
        interior.push(vec![inner]);
    }
    if interior.iter().all(Vec::is_empty) {
        return None;
    }
    // UCT takes the signal speeds of the cells around each edge. the
    // face stencil places all four inside the tile for every local edge.
    let speeds = (ct_method == CtMethod::Uct).then(|| flat_wave_kernel(sim, prefix, eos));
    let bind = |regions: Vec<Vec<Domain<D>>>, local: bool| {
        let speed_pass = speeds.as_ref().map(|(name, scalars)| {
            let cells = if local {
                vec![sim.geom.interior.clone()]
            } else {
                sim.geom.allocated.guillotine_difference(&sim.geom.interior)
            };
            (name.clone(), scalars.clone(), cells)
        });
        let spaces = sim.geom.interior.spaces.clone();
        let ghosts = sim.geom.ng;
        let axes = sim.geom.axes;
        Box::new(move |store: &FieldStore<D, 3, Mem, Sc>| {
            assert_eq!(store.geom.interior.spaces, spaces);
            assert_eq!(store.geom.axes, axes);
            assert_eq!(store.geom.ng, ghosts);
            if let Some((name, scalars, cells)) = &speed_pass {
                let pre = store.fields.prim.pre_field().expect("adiabatic UCT pressure");
                for region in cells {
                    dispatch_named(store, pre, None, 0, name, region, &[], scalars);
                }
            }
            efield_on(store, ct_method, solver, prefix, eos.value(), theta, Some(&regions));
        })
    };
    Some(SplitEdges { interior: bind(interior, true), boundary: bind(boundary, false) })
}

fn efield_on<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    ct_method: CtMethod,
    solver: Solver,
    prefix: &str,
    gamma: f64,
    theta: f64,
    windows: Option<&[Vec<Domain<D>>]>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    // the RMHD UCT-HLLD edge EMF declares the EOS scalar (gamma); the UCT edge EMFs declare the PLM
    // slope limiter (theta, for the transverse R+/- reconstruction of the staggered fields); the rest
    // have an empty scalar manifest. resolve by manifest so one call serves all.
    let st = spacetime_slug(transport_metric(&sim.geom));
    let sfx = mhd_geom_suffix(sim.geom.coords, &sim.geom.axes);
    // the GR EMF reads the metric mass (+ spin) and the log-aware face-position scalars.
    let (x_lo_k, dx_k) = kernel_geom(
        &sim.geom.x_lo,
        &sim.geom.dx,
        &sim.geom.maps,
        sim.geom.coords,
        sim.motion.a,
    );
    let scalar = |bind: &ScalarBind| -> Sc {
        match bind {
            ScalarBind::Ref(ScalarRef::Gamma | ScalarRef::Cs) => Sc::from_f64(gamma),
            ScalarBind::Ref(ScalarRef::Theta) => Sc::from_f64(theta),
            ScalarBind::Ref(ScalarRef::RoundoffUnit) => {
                Sc::from_f64(if std::mem::size_of::<Sc>() == 4 {
                    f64::from(f32::EPSILON)
                } else {
                    f64::EPSILON
                })
            }
            ScalarBind::Ref(ScalarRef::SchwarzschildMass) => Sc::from_f64(
                sim.geom
                    .spacetime_scalars
                    .iter()
                    .find(|(n, _)| n == "schwarzschild_mass")
                    .map(|(_, v)| *v)
                    .expect("GR edge EMF needs schwarzschild_mass"),
            ),
            ScalarBind::Ref(ScalarRef::KerrSpin) => Sc::from_f64(
                sim.geom
                    .spacetime_scalars
                    .iter()
                    .find(|(n, _)| n == "kerr_spin")
                    .map(|(_, v)| *v)
                    .expect("GR edge EMF needs kerr_spin"),
            ),
            ScalarBind::Ref(other) => Sc::from_f64(
                geom_scalar(
                    &x_lo_k,
                    &dx_k,
                    &sim.geom.maps,
                    &sim.geom.index_offset,
                    *other,
                )
                .unwrap_or_else(|| panic!("mhd efield: unexpected scalar {other:?}")),
            ),
            o => panic!("mhd efield: unexpected scalar {o:?}"),
        }
    };
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    let axes = sim.geom.axes;

    for edge in ct_edges::<D>(&axes) {
        let regions = match windows {
            Some(slots) => slots[edge.slot].as_slice(),
            None => std::slice::from_ref(mhd.efield[edge.slot].domain()),
        };
        if regions.is_empty() {
            continue;
        }
        // p1/p2 = in-plane physical components (vel/bcell, cyclic for sign);
        // g1/g2 = the grid axes carrying them (flux / bflux-outer / stencil offsets).
        let (p1, p2, g1, g2) = (
            edge.p1.index(),
            edge.p2.index(),
            edge.g1.index(),
            edge.g2.index(),
        );
        // out-of-plane B component (the third of {0,1,2}), for the HLLC |B|^2 momentum flux.
        let p_out = 3 - p1 - p2;
        // UCT swaps the contact's mass-flux soft-sign blend for the master-formula edge EMF; the
        // coefficient family follows the gas Riemann solver. HLL is regime-generic; HLLC needs the
        // classical ideal-gas lambda* kernel (NMHD only). the kernel manifest declares the
        // slots it reads (bface_a/b, wsr/wsl, + rho/pre/bcell for HLLC), bound below.
        let name =
            edge_emf_kernel_name::<D>(ct_method, solver, prefix, &st, sfx, edge.name_k.index());
        // bind by manifest: the kernel declares component-agnostic generic slots (`vel_p1`,
        // `bflux_a`, `emf`, ...); map each to this edge's actual field, then order inputs/outputs
        // by the recorded manifest so the bind cannot drift from the producer's slot sequence (a
        // missing/extra slot panics). per-buffer layout (`dispatch_fields_each` -> `Field::domain()`)
        // binds the staggered `efield` output and the cell inputs each in its own domain; the exec
        // windows partition the edge field's own domain.
        let slot = |b: &FieldBind| -> &Field<Sc, D, Mem> {
            use symbi_ir::PlaneComp as Pc;
            match ct_role(b) {
                Some(CtScratch::Cell(CtCellCt::Vel(Pc::P1))) => &sim.fields.prim.vel[p1],
                Some(CtScratch::Cell(CtCellCt::Vel(Pc::P2))) => &sim.fields.prim.vel[p2],
                // out-of-plane velocity (rmhd-hlld: the full relativistic prim for the MUB09 fan).
                Some(CtScratch::Cell(CtCellCt::Vel(Pc::Out))) => &sim.fields.prim.vel[p_out],
                Some(CtScratch::Cell(CtCellCt::BCell(Pc::P1))) => &mhd.bcell[p1],
                Some(CtScratch::Cell(CtCellCt::BCell(Pc::P2))) => &mhd.bcell[p2],
                Some(CtScratch::Face(CtFaceCt::BFlux(Transverse::A))) => &mhd.bflux[g1][p2],
                Some(CtScratch::Face(CtFaceCt::BFlux(Transverse::B))) => &mhd.bflux[g2][p1],
                Some(CtScratch::Face(CtFaceCt::FDen(Transverse::A))) => &sim.fields.flux[g1].den,
                Some(CtScratch::Face(CtFaceCt::FDen(Transverse::B))) => &sim.fields.flux[g2].den,
                // UCT-only slots: the staggered face B (for the resistive jumps) and the per-face
                // Riemann wave speeds in both transverse grid directions (for the HLL weights).
                Some(CtScratch::Face(CtFaceCt::BFace(Transverse::A))) => &mhd.bface[g1],
                Some(CtScratch::Face(CtFaceCt::BFace(Transverse::B))) => &mhd.bface[g2],
                Some(CtScratch::Face(CtFaceCt::WaveR(Transverse::A))) => &mhd.wave_speed_r[g1],
                Some(CtScratch::Face(CtFaceCt::WaveL(Transverse::A))) => &mhd.wave_speed_l[g1],
                Some(CtScratch::Face(CtFaceCt::WaveR(Transverse::B))) => &mhd.wave_speed_r[g2],
                Some(CtScratch::Face(CtFaceCt::WaveL(Transverse::B))) => &mhd.wave_speed_l[g2],
                // uct-hllc-only slots: the full cell prim (rho/pre + the out-of-plane B) for the
                // in-kernel classical contact speed lambda* = m_n^hll/rho^hll.
                Some(CtScratch::Cell(CtCellCt::Rho)) => &sim.fields.prim.rho,
                Some(CtScratch::Cell(CtCellCt::Pre)) => sim
                    .fields
                    .prim
                    .pre_field()
                    .expect("UCT-HLLC needs prim.pre (ideal gas)"),
                Some(CtScratch::Cell(CtCellCt::BCell(Pc::Out))) => &mhd.bcell[p_out],
                Some(CtScratch::Edge(CtEdgeCt::Emf)) => &mhd.efield[edge.slot],
                _ if matches!(b, FieldBind::Ref(symbi_ir::FieldRef::IsoCs2)) => {
                    sim.fields.cs2.as_ref().expect("isothermal closure field")
                }
                _ => panic!("rmhd_edge_emf: unknown manifest slot '{}'", b.name()),
            }
        };
        let (inputs, outputs) = bind_by_manifest(&name, slot);
        let scalars = scalars_for(&name, &scalar);
        for region in regions {
            dispatch_fields_each::<Sc, Mem, D>(&name, region, &inputs, &outputs, &[], &scalars);
        }
    }
}
