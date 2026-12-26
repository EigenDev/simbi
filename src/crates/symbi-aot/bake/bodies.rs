// =============================================================================
// bodies.rs
//
// generate body source and feedback kernels.
//
// usage:
//   cargo build -p symbi-aot
// =============================================================================

use super::{
    Coords, Geom, MAX_SOURCE_BODIES, body_feedback_drain_gv, body_feedback_grav_gv,
    body_feedback_gv, body_feedback_iso_gv, body_source_gv, body_source_iso_gv, coords_suffix,
    emit_gv, fofc_select_with_body_gv,
};

// immersed-body forward source: the cons->cons kernel — softened
// Newtonian gravity + Bondi-Hoyle mass accretion from MAX_SOURCE_BODIES point masses. in-place
// writes cons.den (accretion removes mass) / cons.mom_* / cons.nrg; body params arrive as
// scalar params packed by the runtime (MAX_SOURCE_BODIES imported from symbi-ib).
// the well-balanced body source: gravity as the (curvilinear: area-weighted) difference of
// equilibrium pressures at the cell faces, paired with the balanced reconstruction. per
// chart, gravity only.
pub(super) fn gen_body_source_wb(out_dir: &str, ndim: u8, coords: Coords) {
    let g = Geom::identity(coords, ndim);
    // one variant per reconstruction reach (plm 2, ppm 3): the source's fade weight is
    // the flux's, bitwise, so the pair telescopes at every weight for either recon.
    for reach in [2i64, 3] {
        let name = format!("body_source_wb{}_{ndim}d_r{reach}", coords_suffix(coords));
        let program = symbi_discretize::body_source_wb_gv(
            MAX_SOURCE_BODIES,
            coords,
            ndim as usize,
            g.ncomp as usize,
            &g.axes,
            reach,
        );
        emit_gv(out_dir, &name, ndim, &program);
    }
}

pub(super) fn gen_body_source(out_dir: &str, ndim: u8, coords: Coords) {
    let g = Geom::identity(coords, ndim);
    // two variants: the plain body pass, and a `_dyed` twin that also drains the conserved passive
    // scalar. a run without a dye has no `cons.chi` to bind, so the write stays conditional on `has_dye`.
    for has_dye in [false, true] {
        let name = format!(
            "body_source{}{}_{ndim}d",
            coords_suffix(coords),
            if has_dye { "_dyed" } else { "" }
        );
        let program = body_source_gv(
            MAX_SOURCE_BODIES,
            coords,
            ndim as usize,
            g.ncomp as usize,
            &g.axes,
            has_dye,
        );
        emit_gv(out_dir, &name, ndim, &program);
    }
}

// the FOFC freeze-tier select with the immersed-body source composed inline (`has_bodies` variant):
// `{prefix}_fofc_select_with_body{coords}_{ndim}d`. baked per coord system since the body gravity is
// projected onto the physical momentum components; the freeze parachute becomes the body-evolved
// (guarded) stage input in place of the bare one. dispatched in place of the plain
// `{prefix}_fofc_select` whenever the sim carries immersed bodies. `has_energy` picks the adiabatic
// (gamma, energy) vs isothermal (cs, no energy) body evolution.
pub(super) fn gen_fofc_body_select(out_dir: &str, ndim: u8, coords: Coords, prefix: &str, has_energy: bool) {
    let g = Geom::identity(coords, ndim);
    let program = fofc_select_with_body_gv(
        g.ncomp as usize,
        MAX_SOURCE_BODIES,
        coords,
        ndim as usize,
        &g.axes,
        has_energy,
    );
    emit_gv(
        out_dir,
        &format!(
            "{prefix}_fofc_select_with_body{}_{ndim}d",
            coords_suffix(coords)
        ),
        ndim,
        &program,
    );
}

// immersed-body backward feedback: per cell, per body, the force /
// torque / accreted-mass contributions -> scratch fields a device reduction sums into
// each body's BodyDelta. reads cons (pure); writes MAX_SOURCE_BODIES*(ndim+4) scratch outputs.
// the dyed twins of the penalize families, adiabatic and isothermal. a dyed run binds `cons.chi` and the
// kernel drains it by the same factor it drains the density, so the concentration of the gas the
// sink leaves behind is unchanged. an undyed run keeps the plain kernels, which carry no dye
// binding at all. the dye is orthogonal to the energy slot, so isothermal carries one too.
// the six penalize surface x regime builders (drain / porous / torque-free, each with
// an isothermal twin) share one (coords, ndim, dof, axes, has_dye) signature, so every
// chart/dof block below is a (name-stem, builder) table. per-block arrays keep each
// block's registration order (the registry records kernels in emission order).
type PenalizeBuilder = fn(Coords, usize, usize, &[usize], bool) -> symbi_ir::KernelProgram;

pub(super) fn gen_penalize_dyed(out_dir: &str, ndim: u8) {
    use symbi_discretize::coords::Coords;
    use symbi_discretize::kernel_slug::penalize_name;
    let cart = Coords::Cartesian.to_geometry();
    let nd = ndim as usize;
    let ax = &[0, 1, 2][..nd];
    for (base, builder) in [
        (
            "penalize_drain_dyed",
            symbi_discretize::penalize_drain_gv as PenalizeBuilder,
        ),
        ("penalize_porous_dyed", symbi_discretize::penalize_porous_gv),
        (
            "penalize_torque_free_dyed",
            symbi_discretize::penalize_torque_free_gv,
        ),
        (
            "penalize_drain_iso_dyed",
            symbi_discretize::penalize_drain_iso_gv,
        ),
        (
            "penalize_porous_iso_dyed",
            symbi_discretize::penalize_porous_iso_gv,
        ),
        (
            "penalize_torque_free_iso_dyed",
            symbi_discretize::penalize_torque_free_iso_gv,
        ),
    ] {
        let program = builder(Coords::Cartesian, nd, nd, ax, true);
        let name = penalize_name(base, cart, nd, ax);
        emit_gv(out_dir, &name, ndim, &program);
    }
}

pub(super) fn gen_penalize(out_dir: &str, ndim: u8) {
    use symbi_discretize::coords::Coords;
    use symbi_discretize::kernel_slug::penalize_name;
    use symbi_ir::KernelId;
    let nd = ndim as usize;
    let ax = &[0, 1, 2][..nd];
    // cartesian, dof == ndim (hydro / full 3D MHD): the four KernelId-named surfaces —
    // KernelId is the same source the dispatch reads, so the registry key and the
    // lookup key stay in lockstep.
    for (id, builder) in [
        (
            KernelId::PenalizeDrain { ndim },
            symbi_discretize::penalize_drain_gv as PenalizeBuilder,
        ),
        (
            KernelId::PenalizeDrainIso { ndim },
            symbi_discretize::penalize_drain_iso_gv,
        ),
        (
            KernelId::PenalizePorous { ndim },
            symbi_discretize::penalize_porous_gv,
        ),
        (
            KernelId::PenalizeTorqueFreeIso { ndim },
            symbi_discretize::penalize_torque_free_iso_gv,
        ),
    ] {
        let program = builder(Coords::Cartesian, nd, nd, ax, false);
        emit_gv(out_dir, id.name(), ndim, &program);
    }
    // the regime twins fill the (surface, regime) matrix: isothermal porous +
    // adiabatic torque-free (named via penalize_name — no KernelId variant).
    let cart = Coords::Cartesian.to_geometry();
    for (base, builder) in [
        (
            "penalize_porous_iso",
            symbi_discretize::penalize_porous_iso_gv as PenalizeBuilder,
        ),
        (
            "penalize_torque_free",
            symbi_discretize::penalize_torque_free_gv,
        ),
    ] {
        let program = builder(Coords::Cartesian, nd, nd, ax, false);
        emit_gv(
            out_dir,
            &penalize_name(base, cart, nd, ax),
            ndim,
            &program,
        );
    }
    // curvilinear variants (spherical + cylindrical): the mask distance maps the
    // coordinate centroid to Cartesian, and porous / torque-free rotate the surface
    // normal into the physical frame + book the lab-frame torque.
    for coords in [Coords::Spherical, Coords::Cylindrical] {
        let geom = coords.to_geometry();
        for (base, builder) in [
            (
                "penalize_drain",
                symbi_discretize::penalize_drain_gv as PenalizeBuilder,
            ),
            (
                "penalize_drain_iso",
                symbi_discretize::penalize_drain_iso_gv,
            ),
            ("penalize_porous", symbi_discretize::penalize_porous_gv),
            (
                "penalize_torque_free_iso",
                symbi_discretize::penalize_torque_free_iso_gv,
            ),
            (
                "penalize_porous_iso",
                symbi_discretize::penalize_porous_iso_gv,
            ),
            (
                "penalize_torque_free",
                symbi_discretize::penalize_torque_free_gv,
            ),
        ] {
            let program = builder(coords, nd, nd, ax, false);
            emit_gv(
                out_dir,
                &penalize_name(base, geom, nd, ax),
                ndim,
                &program,
            );
        }
    }
    // the dof-aware 2.5D MHD variants (ndim=2 grid, dof=3 momentum): a 2.5D MHD sink drains the
    // out-of-plane momentum too. named `<base>_dof3` (the dispatch appends `_dof{DOF}` when DOF != D).
    // cartesian all six surfaces; curvilinear only the drain (porous/torque-free stay cartesian-only:
    // their physical-frame normal is baked for the identity chart alone).
    if ndim == 2 {
        let dof = 3;
        let n =
            |base: &str, geom| format!("{}_dof3", penalize_name(base, geom, nd, &[0, 1, 2][..nd]));
        // the six surfaces at dof = 3, paired regime twins adjacent.
        let surfaces: [(&str, PenalizeBuilder); 6] = [
            ("penalize_drain", symbi_discretize::penalize_drain_gv),
            (
                "penalize_drain_iso",
                symbi_discretize::penalize_drain_iso_gv,
            ),
            ("penalize_porous", symbi_discretize::penalize_porous_gv),
            (
                "penalize_porous_iso",
                symbi_discretize::penalize_porous_iso_gv,
            ),
            (
                "penalize_torque_free",
                symbi_discretize::penalize_torque_free_gv,
            ),
            (
                "penalize_torque_free_iso",
                symbi_discretize::penalize_torque_free_iso_gv,
            ),
        ];
        for (base, builder) in surfaces {
            let program = builder(Coords::Cartesian, nd, dof, ax, false);
            emit_gv(out_dir, &n(base, cart), ndim, &program);
        }
        for coords in [Coords::Spherical, Coords::Cylindrical] {
            let geom = coords.to_geometry();
            for (base, builder) in [
                (
                    "penalize_drain",
                    symbi_discretize::penalize_drain_gv as PenalizeBuilder,
                ),
                (
                    "penalize_drain_iso",
                    symbi_discretize::penalize_drain_iso_gv,
                ),
            ] {
                let program = builder(coords, nd, dof, ax, false);
                emit_gv(out_dir, &n(base, geom), ndim, &program);
            }
        }
        // the (r, z) axisymmetric section (axes [0, 2]): identity section frame,
        // on-axis bodies, ring-cancelled radial receipts, axis torque r*f_phi.
        // all six surfaces at dof = 2 (no swirl) and dof = 3 (swirl slot).
        let rz: &[usize] = &[0, 2];
        let cylg = Coords::Cylindrical.to_geometry();
        for dof_rz in [2usize, 3usize] {
            let nm = |base: &str| -> String {
                let base_name = penalize_name(base, cylg, nd, rz);
                if dof_rz == nd {
                    base_name
                } else {
                    format!("{base_name}_dof{dof_rz}")
                }
            };
            for (base, builder) in surfaces {
                let program = builder(Coords::Cylindrical, nd, dof_rz, rz, false);
                emit_gv(out_dir, &nm(base), ndim, &program);
            }
        }
    }
}

pub(super) fn gen_body_feedback(out_dir: &str, ndim: u8, coords: Coords) {
    let name = format!("body_feedback{}_{ndim}d", coords_suffix(coords));
    let g = Geom::identity(coords, ndim);
    let program = body_feedback_gv(
        MAX_SOURCE_BODIES,
        coords,
        ndim as usize,
        g.ncomp as usize,
        &g.axes,
    );
    emit_gv(out_dir, &name, ndim, &program);
    // the split single-body halves: the gravity reaction reduces
    // globally over one streamed field; the drain-weighted quantities reduce over the
    // sink support box only. the combined kernel above stays registered (iso + the
    // full-domain fallback for curvilinear grids where the box loses index-alignment).
    let gname = format!("body_feedback_grav{}_{ndim}d", coords_suffix(coords));
    let program = body_feedback_grav_gv(coords, ndim as usize, &g.axes);
    emit_gv(out_dir, &gname, ndim, &program);
    let dname = format!("body_feedback_drain{}_{ndim}d", coords_suffix(coords));
    let program = body_feedback_drain_gv(coords, ndim as usize, g.ncomp as usize, &g.axes);
    emit_gv(out_dir, &dname, ndim, &program);
}

// immersed-body isothermal forward/backward: identical physics, but cs comes from
// prim.pre (= cs^2(x)*rho) and there is no energy slot. emitted as `body_source_iso`
// / `body_feedback_iso` so the iso substrate dispatches them by name.
pub(super) fn gen_body_source_iso(out_dir: &str, ndim: u8, coords: Coords) {
    let name = format!("body_source_iso{}_{ndim}d", coords_suffix(coords));
    let g = Geom::identity(coords, ndim);
    let program = body_source_iso_gv(
        MAX_SOURCE_BODIES,
        coords,
        ndim as usize,
        g.ncomp as usize,
        &g.axes,
    );
    emit_gv(out_dir, &name, ndim, &program);
}

// the isothermal forward source of a gas that stores no pressure (isothermal MHD): the sound speed
// comes from the closure field `iso.cs2`. cartesian, the charts magnetized body gravity runs on.
pub(super) fn gen_body_source_iso_closure(out_dir: &str, ndim: u8) {
    let name = format!("body_source_iso_closure_{ndim}d");
    let g = Geom::identity(Coords::Cartesian, ndim);
    let program = symbi_discretize::body_source_iso_closure_gv(
        MAX_SOURCE_BODIES,
        Coords::Cartesian,
        ndim as usize,
        g.ncomp as usize,
        &g.axes,
    );
    emit_gv(out_dir, &name, ndim, &program);
}

pub(super) fn gen_body_feedback_iso(out_dir: &str, ndim: u8, coords: Coords) {
    let name = format!("body_feedback_iso{}_{ndim}d", coords_suffix(coords));
    let g = Geom::identity(coords, ndim);
    let program = body_feedback_iso_gv(
        MAX_SOURCE_BODIES,
        coords,
        ndim as usize,
        g.ncomp as usize,
        &g.axes,
    );
    emit_gv(out_dir, &name, ndim, &program);
}
