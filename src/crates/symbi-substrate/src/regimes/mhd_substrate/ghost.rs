// =============================================================================
// ghost.rs
//
// fill periodic, physical, and correction halos for MHD stages.
//
// usage:
//   flag_ghost_fill(sim, flag, bc);
// =============================================================================

use super::{derive_pole_faces, exec_layout, field_layout};
use crate::kernels::support::{GhostFillDriver, to_bc_array};
use crate::regimes::substrate_kernels::{
    ScalarBind, dispatch_named, geom_scalar, kernel_geom, spacetime_slug,
};
use symbi_algebra::OrderedNumeric;
use symbi_aot::{Buf, KernelInvocation};
use symbi_carrier::Scalar;
use symbi_exec::engine::resolve_baked;
use symbi_grid::Field;
use symbi_grid::ghost::BcType;
use symbi_sim::state::FieldStore;
use symbi_xpu::{MemorySpace, MemoryStorage};

/// fill the ghost cells where a periodic axis of a refined level meets a coarse-fine side of
/// another axis: the periodic pass of the physical ghost fill wraps the interior rows alone and the
/// coarse-fine side is skipped there, its ghost rows taken from the parent before the fill. each
/// primitive component and each cell magnetic field component copies from the coarse-fine ghost
/// row across the seam, the periodic image a stencil reaching the corner reads. a level without a
/// periodic axis beside a coarse-fine side is left as it is
pub fn wrap_periodic_corner_ghosts<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    use symbi_sim::state::BoundaryType;
    let b = &sim.boundaries;
    let periodic =
        |ax: usize| b.lo(ax) == BoundaryType::Periodic && b.hi(ax) == BoundaryType::Periodic;
    let coarse_fine =
        |ax: usize| b.lo(ax) == BoundaryType::CoarseFine || b.hi(ax) == BoundaryType::CoarseFine;
    if !(0..D).any(|ax| periodic(ax) && (0..D).any(|other| other != ax && coarse_fine(other))) {
        return;
    }
    let (allocated, interior) = (&sim.geom.allocated, &sim.geom.interior);
    let rows = symbi_algebra::Domain::new(std::array::from_fn(|ax| {
        let side = |s: BoundaryType, ghost: isize, inner: isize| {
            if s == BoundaryType::CoarseFine {
                ghost
            } else {
                inner
            }
        };
        symbi_algebra::Space {
            name: interior.spaces[ax].name,
            lo: side(b.lo(ax), allocated.spaces[ax].lo, interior.spaces[ax].lo),
            hi: side(b.hi(ax), allocated.spaces[ax].hi, interior.spaces[ax].hi),
        }
    }));
    let bc: [[BcType; 2]; D] = std::array::from_fn(|ax| {
        if periodic(ax) {
            [BcType::Periodic; 2]
        } else {
            [BcType::Skip; 2]
        }
    });
    let prim = &sim.fields.prim;
    scalar_ghost_fill_over(sim, &prim.rho, bc, &rows);
    for k in 0..DOF {
        scalar_ghost_fill_over(sim, &prim.vel[k], bc, &rows);
    }
    if let Some(pre) = prim.pre_field() {
        scalar_ghost_fill_over(sim, pre, bc, &rows);
    }
    if let Some(chi) = prim.chi_field() {
        scalar_ghost_fill_over(sim, chi, bc, &rows);
    }
    if let Some(mhd) = sim.fields.mhd.as_ref() {
        for k in 0..DOF {
            scalar_ghost_fill_over(sim, &mhd.bcell[k], bc, &rows);
        }
    }
}

/// carry the conserved cells across the seam of every periodic axis of `sim` into its ghost
/// band, component by component, through the scalar lattice pullback: a periodic face identifies
/// the ghost cell with the interior cell across the seam, so each conserved component copies
/// unchanged on every chart. the other faces are left as they are
pub fn wrap_periodic_conserved_ghosts<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    use symbi_sim::state::BoundaryType;
    let periodic = |ax: usize| {
        sim.boundaries.lo(ax) == BoundaryType::Periodic
            && sim.boundaries.hi(ax) == BoundaryType::Periodic
    };
    if !(0..D).any(periodic) {
        return;
    }
    let bc: [[BcType; 2]; D] = std::array::from_fn(|ax| {
        if periodic(ax) {
            [BcType::Periodic; 2]
        } else {
            [BcType::Skip; 2]
        }
    });
    let cons = &sim.fields.cons;
    flag_ghost_fill(sim, &cons.den, bc);
    for k in 0..DOF {
        flag_ghost_fill(sim, &cons.mom[k], bc);
    }
    if let Some(nrg) = cons.nrg_field() {
        flag_ghost_fill(sim, nrg, bc);
    }
    if let Some(chi) = cons.chi_field() {
        flag_ghost_fill(sim, chi, bc);
    }
}

/// fill the ghost band of a single scalar field via the lattice pullback
/// (`scalar_ghost_fill_{D}d`) with reflect sign +1 (a true scalar copies on a reflect wall):
/// periodic wraps to the opposite interior, reflect/outflow copy the nearest interior. drives over
/// the cell-centered (allocated, interior) domain pair.
///
/// the caller supplies the face map, because the two scalars carried alongside the prim state want
/// different treatment on the faces an external pass owns. the FOFC fallback flag takes the prim
/// table, so a face straddling the periodic wrap takes one first-order decision from both sides and
/// the flux splice stays conservative. the dye takes the scalar table, where a gradient face is a
/// zero-derivative copy rather than a skip.
pub(crate) fn flag_ghost_fill<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    flag: &Field<Sc, D, Mem>,
    bc: [[BcType; 2]; D],
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    scalar_ghost_fill_over(sim, flag, bc, &sim.geom.interior);
}

/// `flag_ghost_fill` with the sweep's transverse extent set by `interior`: each axis pass fills
/// the ghosts of its own axis over `interior` on the axes after it
fn scalar_ghost_fill_over<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    flag: &Field<Sc, D, Mem>,
    bc: [[BcType; 2]; D],
    interior: &symbi_algebra::Domain<D>,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let name = format!("scalar_ghost_fill_{D}d");
    let (flo, fext, _) = field_layout(flag);
    GhostFillDriver::<D>::new(&sim.geom.allocated, interior, bc)
        .with_chart(sim.geom.coords, &sim.geom.interior)
        .drive_sweep(|region, p| {
            let (grid, dlo) = exec_layout(&region.domain);
            let (ints, scalars) = scalar_ghost_params::<D, Sc>(&name, p, 1.0);
            let inv = KernelInvocation {
                buffers: vec![Buf {
                    // safety: the ghost flag is a distinct writable allocation retained by the
                    // stage through dispatch.
                    handle: unsafe { symbi_exec::policy::bind_output(flag) },
                    lo: &flo,
                    extent: &fext,
                }],
                grid: &grid,
                dom_lo: &dlo,
                ints: &ints,
                scalars: &scalars,
            };
            let launch = resolve_baked::<Sc, Mem>(&name);
            launch(inv);
        });
}

/// the lattice-map pullback ghost fill: prim rho/vel/pre + bcell, in-place
/// read-at-source / write-at-cell, per boundary region.
/// the lattice-map params of a single-scalar ghost fill, routed by the kernel's manifest: the
/// per-axis map ints (kind, arg, half-turn, window) and the one float `sign` the copied value
/// is multiplied by.
pub(super) fn scalar_ghost_params<const D: usize, Sc: Scalar + OrderedNumeric>(
    name: &str,
    p: &crate::kernels::support::GhostMapParams<D>,
    sign: f64,
) -> (Vec<i32>, Vec<Sc>) {
    crate::regimes::substrate_kernels::resolve_params(
        name,
        |bind| match bind {
            ScalarBind::Ref(symbi_ir::ScalarRef::MapType(ax)) => p.map_type[*ax as usize] as i32,
            ScalarBind::Ref(symbi_ir::ScalarRef::Arg(ax)) => p.arg[*ax as usize],
            ScalarBind::Ref(symbi_ir::ScalarRef::Turn(ax)) => p.turn[*ax as usize],
            ScalarBind::Ref(symbi_ir::ScalarRef::TurnLo(ax)) => p.turn_lo[*ax as usize],
            o => panic!("scalar ghost fill: unexpected int param {o:?}"),
        },
        |bind| match bind {
            ScalarBind::Spec(s) if &**s == "sign" => Sc::from_f64(sign),
            o => panic!("scalar ghost fill: unexpected scalar {o:?}"),
        },
    )
}

pub(crate) fn ghost_fill<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    has_energy: bool,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let bc = to_bc_array::<D>(&sim.boundaries);
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    // the pole faces of a seeded or restored state, ahead of the halos that copy them
    derive_pole_faces(sim);

    // spinning kerr: the frame-dragging ghost (velocity w = v^phi + q v^r and cell B^phi w_B copy),
    // which reads the metric mass/spin + the radial grid map beyond the generic vel_sign reflect.
    // spherical-azimuth only: the cartesian kerr chart has no coordinate azimuth and copies raw prims.
    let is_kerr = matches!(sim.geom.spacetime, symbi_geometry::Spacetime::KerrKS)
        && sim.geom.coords == symbi_geometry::Geometry::Spherical;
    // the state's basis decides the azimuthal parity across a polar axis face.
    let basis = sim.geom.spacetime.component_basis();
    let gname = if is_kerr {
        format!("rmhd_ghost_fill{}_{D}d", spacetime_slug(sim.geom.spacetime))
    } else if has_energy {
        format!("rmhd_ghost_fill_{D}d")
    } else {
        format!("imhd_ghost_fill_{D}d")
    };
    let (x_lo_g, dx_g) = kernel_geom(
        &sim.geom.x_lo,
        &sim.geom.dx,
        &sim.geom.maps,
        sim.geom.coords,
        sim.motion.a,
    );
    GhostFillDriver::<D>::new(&sim.geom.allocated, &sim.geom.interior, bc)
        .with_chart(sim.geom.coords, &sim.geom.interior)
        .drive_sweep(|region, p| {
            // both instances route their params by manifest: the kerr instance adds the metric
            // mass/spin and the log-aware grid floats to the lattice-map ints and signs.
            let (ints, scalars): (Vec<i32>, Vec<Sc>) = if is_kerr {
                crate::regimes::substrate_kernels::resolve_params(
                    &gname,
                    |bind| match bind {
                        ScalarBind::Ref(symbi_ir::ScalarRef::MapType(ax)) => {
                            p.map_type[*ax as usize] as i32
                        }
                        ScalarBind::Ref(symbi_ir::ScalarRef::Arg(ax)) => p.arg[*ax as usize],
                        ScalarBind::Ref(symbi_ir::ScalarRef::Turn(ax)) => p.turn[*ax as usize],
                        ScalarBind::Ref(symbi_ir::ScalarRef::TurnLo(ax)) => p.turn_lo[*ax as usize],
                        o => panic!("mhd kerr ghost: unexpected int param {o:?}"),
                    },
                    |bind| match bind {
                        ScalarBind::Ref(symbi_ir::ScalarRef::VelSign(ax)) => Sc::from_f64(
                            crate::kernels::support::axis_vel_sign(p, *ax as usize, basis),
                        ),
                        ScalarBind::Ref(symbi_ir::ScalarRef::OopSign(ax)) => Sc::from_f64(
                            crate::kernels::support::axis_oop_sign(p, *ax as usize, basis),
                        ),
                        ScalarBind::Ref(symbi_ir::ScalarRef::SchwarzschildMass) => Sc::from_f64(
                            sim.geom
                                .spacetime_scalars
                                .iter()
                                .find(|(n, _)| n == "schwarzschild_mass")
                                .map(|(_, v)| *v)
                                .expect("kerr ghost fill needs schwarzschild_mass"),
                        ),
                        ScalarBind::Ref(symbi_ir::ScalarRef::KerrSpin) => Sc::from_f64(
                            sim.geom
                                .spacetime_scalars
                                .iter()
                                .find(|(n, _)| n == "kerr_spin")
                                .map(|(_, v)| *v)
                                .expect("kerr ghost fill needs kerr_spin"),
                        ),
                        ScalarBind::Ref(other) => Sc::from_f64(
                            geom_scalar(
                                &x_lo_g,
                                &dx_g,
                                &sim.geom.maps,
                                &sim.geom.index_offset,
                                *other,
                            )
                            .unwrap_or_else(|| {
                                panic!("mhd kerr ghost: unexpected scalar {other:?}")
                            }),
                        ),
                        o => panic!("mhd kerr ghost: unexpected scalar {o:?}"),
                    },
                )
            } else {
                // the generic ghost: map_type/arg ints, and the per-axis reflect sign plus the
                // axis (out-of-plane) sign as floats, each routed by the manifest.
                crate::regimes::substrate_kernels::resolve_params(
                    &gname,
                    |bind| match bind {
                        ScalarBind::Ref(symbi_ir::ScalarRef::MapType(ax)) => {
                            p.map_type[*ax as usize] as i32
                        }
                        ScalarBind::Ref(symbi_ir::ScalarRef::Arg(ax)) => p.arg[*ax as usize],
                        ScalarBind::Ref(symbi_ir::ScalarRef::Turn(ax)) => p.turn[*ax as usize],
                        ScalarBind::Ref(symbi_ir::ScalarRef::TurnLo(ax)) => p.turn_lo[*ax as usize],
                        o => panic!("mhd ghost: unexpected int param {o:?}"),
                    },
                    |bind| match bind {
                        ScalarBind::Ref(symbi_ir::ScalarRef::VelSign(ax)) => Sc::from_f64(
                            crate::kernels::support::axis_vel_sign(p, *ax as usize, basis),
                        ),
                        ScalarBind::Ref(symbi_ir::ScalarRef::OopSign(ax)) => Sc::from_f64(
                            crate::kernels::support::axis_oop_sign(p, *ax as usize, basis),
                        ),
                        o => panic!("mhd ghost: unexpected scalar {o:?}"),
                    },
                )
            };
            // bind by manifest: the in-place prim.{rho,vel,pre?} + bcell writes (read-at-source /
            // write-at-cell, over all DOF B-components). prim.pre is a real output for energy; iso
            // passes a dummy. no hand-ordered list.
            let pre_bind = if has_energy {
                sim.fields.prim.pre_field().expect("prim.pre")
            } else {
                &sim.fields.cons.den
            };
            dispatch_named(
                sim,
                pre_bind,
                None,
                0,
                &gname,
                &region.domain,
                &ints,
                &scalars,
            );
        });

    // the staggered bface transverse-halo fill. bface[d] carries a +/-1 halo on
    // every axis t != d, read by the transversely-extended flux sweep (the
    // Gardiner-Stone normal-B override at ghost-row faces) and hence by the
    // boundary-edge EMFs. nothing else writes it — without this fill it stays
    // at its allocation zeros, the boundary EMFs are wrong from the first step,
    // and the two periodic wrap copies of every face drift apart (the
    // single-level mass leak the amr budget probe surfaced). the driver runs
    // over the face field's own (owned, owned+halo) domain pair, so only the
    // transverse halo slabs produce regions; the component is tangential to
    // every halo wall it crosses, so a reflect map contributes the component's
    // own axis sign (vel_sign[dir]), exactly as the cell-B fill does.
    let scalar_ghost = format!("scalar_ghost_fill_{D}d");
    for dir in 0..D {
        let owned = sim.geom.interior.extend(dir, 0, 1);
        let face_alloc = mhd.bface[dir].domain().clone();
        let (flo, fext, _) = field_layout(&mhd.bface[dir]);
        GhostFillDriver::<D>::new(&face_alloc, &owned, bc)
            .with_chart(sim.geom.coords, &sim.geom.interior)
            .drive_sweep(|region, p| {
                let (grid, dlo) = exec_layout(&region.domain);
                // the component is tangential to every halo wall it crosses, so it carries its own
                // axis's sign; along a rotated azimuth that sign includes the azimuthal parity.
                let (ints, scalars) = scalar_ghost_params::<D, Sc>(
                    &scalar_ghost,
                    p,
                    crate::kernels::support::axis_vel_sign(p, dir, basis),
                );
                let inv = KernelInvocation {
                    buffers: vec![Buf {
                        // safety: the sweep owns the selected staggered component as one in-place
                        // output. the other bindings use distinct allocations.
                        handle: unsafe { symbi_exec::policy::bind_output(&mhd.bface[dir]) },
                        lo: &flo,
                        extent: &fext,
                    }],
                    grid: &grid,
                    dom_lo: &dlo,
                    ints: &ints,
                    scalars: &scalars,
                };
                let launch = resolve_baked::<Sc, Mem>(&scalar_ghost);
                launch(inv);
            });
    }
}
