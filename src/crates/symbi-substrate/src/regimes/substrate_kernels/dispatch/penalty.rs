// =============================================================================
// penalty.rs
//
// bind wall and body penalization to the active domain.
//
// usage:
//   dispatch_penalize(sim, dt, gamma, c_drain);
// =============================================================================

use super::super::binding::{bind_by_manifest, resolve_path, resolve_penalize_slot};
use super::super::exec::dispatch_fields;
use super::super::layout::penalize_name;
use super::super::params::{ScalarBind, body_scalar, geom_scalar, kernel_geom, scalars_for};
use super::cfl::gas_plane_suffix;
use super::feedback::{feedback_scratch, feedback_sum};
use super::shapes::dispatch_penalize_shaped_body;
use super::{dispatch_named, planar_torque_axis};
use symbi_algebra::{Domain, OrderedNumeric};
use symbi_carrier::Scalar;
use symbi_ir::{FieldBind, ScalarRef};
use symbi_sim::state::FieldStore;
use symbi_xpu::{MemorySpace, MemoryStorage};

/// the outward-only wall on grid axis `axis`, the high wall when `high`, over its face plane, after
/// the stage's flux on that axis. a tile whose interior stops short of the wall dispatches nothing
pub fn dispatch_outward_wall<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    axis: usize,
    high: bool,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let g = &sim.geom;
    let (lo, hi) = (g.interior.spaces[axis].lo, g.interior.spaces[axis].hi);
    let whole = g.whole_interior(axis);
    let face = if high { hi } else { lo };
    let on_wall = if high {
        hi + g.index_offset[axis] == whole.1
    } else {
        lo + g.index_offset[axis] == whole.0
    };
    if !on_wall {
        return;
    }
    let mut plane = g.interior.clone();
    plane.spaces[axis].lo = face;
    plane.spaces[axis].hi = face + 1;
    let name = format!(
        "outward_wall_{axis}_{}{}_{D}d",
        if high { "high" } else { "low" },
        gas_plane_suffix(g, DOF)
    );
    let pre = sim
        .fields
        .prim
        .pre_field()
        .expect("the outward-only wall reads the adiabatic pressure");
    dispatch_named(sim, pre, None, axis, &name, &plane, &[], &[]);
}

/// dispatch the `Drain`-stack immersed-boundary penalization: per accreting
/// body, run `penalize_drain_{D}d` over the kernel's
/// declared support ball (evaluated with this body's scalar table, clamped to
/// the interior), in place on cons, with the per-cell exchange deltas reduced
/// into the diagnostics accumulator — the same feedback stream the sink path
/// feeds, so Mdot(t)/F_acc(t) land in the body history unchanged. cartesian +
/// adiabatic only (the baked envelope). `c_drain` is the dimensionless acoustic
/// crossing factor; spherical drains additionally enforce the free-fall-rate floor.
pub fn dispatch_penalize<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    dt: f64,
    gamma: f64,
    c_drain: f64,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    // the hydrodynamic path: no magnetic field, so the Alfven stiffness is zero.
    let sim = sim.host_only("the immersed-body drain");
    dispatch_penalize_with_stiffness(
        sim,
        dt,
        gamma,
        c_drain,
        symbi_sim::state::local_c_a2_max(sim),
    );
}

/// the penalization with the domain's Alfven stiffness `max |B|^2 / rho` supplied by the caller,
/// the magnetized kernel set having reduced it in the store's memory space; a decomposed run's
/// cross-tile override takes precedence.
pub fn dispatch_penalize_with_stiffness<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    dt: f64,
    gamma: f64,
    c_drain: f64,
    c_a2: f64,
) where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    symbi_sim::driver::prof("penalize", || {
        dispatch_penalize_inner(
            sim.host_only("the immersed-body drain"),
            dt,
            gamma,
            c_drain,
            c_a2,
        );
    });
}

fn dispatch_penalize_inner<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    dt: f64,
    gamma: f64,
    c_drain: f64,
    c_a2: f64,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let Some(im) = sim.immersed.as_ref() else {
        return;
    };
    // the drain surface is baked for every chart (the mask distance maps the cell
    // centroid to Cartesian); porous / torque-free stay Cartesian until the
    // physical-frame normal is baked off-chart. no blanket curvilinear early return.
    let nrg = sim.fields.cons.nrg_field();
    let geom = &sim.geom;
    // the (r, z) axisymmetric section admits on-axis sphere bodies only: the
    // ring radius (slot 0 of the cartesian position/velocity) must be zero —
    // an off-axis "point" is a ring, a different object — and a CSG shape in
    // the section is a surface of revolution, a separate mask story.
    let rz =
        D == 2 && geom.coords == symbi_geometry::Geometry::Cylindrical && geom.axes[..2] == [0, 2];
    if rz {
        let bodies_chk = &im.bodies;
        for b in 0..bodies_chk.len() {
            assert!(
                im.shapes.get(b).and_then(|s| s.as_ref()).is_none(),
                "immersed body {b}: shaped CSG masks on the cylindrical r-z plane are unsupported \
                 (a section shape is a surface of revolution)",
            );
            let body = bodies_chk.get(b);
            assert!(
                body.position[0] == 0.0 && body.velocity[0] == 0.0,
                "immersed body {b} on the r-z plane must sit ON the symmetry axis with no radial \
                 motion: position[0] = {}, velocity[0] = {} (note: the cylindrical 2d DEFAULT \
                 plane is the r-z section — an (r, phi) disk sim must declare cyl_plane(RPhi))",
                body.position[0],
                body.velocity[0],
            );
        }
    }
    let n_delta = if nrg.is_some() { D + 2 } else { D + 1 };
    // the torque receipt slots after mass/force/energy: the moment of the
    // force receipt about the body center. rotation needs a plane, so 1d
    // books none and 2d only the z component.
    let n_torque = match D {
        3 => 3,
        2 => 1,
        _ => 0,
    };
    let bodies = &im.bodies;
    // the max Alfven speed squared c_a^2 = |B|^2 / rho over the interior lifts the wall relaxation
    // from the sound speed to the fast magnetosonic speed (bound to the kernel's `c_a2` scalar), so
    // the wall stays a signal-crossing stiff in the low-beta regions a magnetized body accumulates.
    // a magnetized sink's drain reads its local Alfven speed instead (the midpoint kernel below).
    // 0 off MHD, where the rate reduces to c_s exactly and a hydro run is unchanged.
    // under domain decomposition the max is a global property: the decomposed loop reduces the
    // per-tile maxima and publishes the global value (a per-tile local max would relax the same
    // wall cell at a different rate than the monolithic run). unset (the monolithic / single-gpu
    // path) => this grid's local max, which is the global max on a single grid.
    let c_a2_max: f64 = im.c_a2_override().unwrap_or(c_a2);
    // the mask centroid and widths read face positions through the runtime axis map, so a graded
    // axis binds the map's face-0 start and its decade slope or first width; the positions are
    // comoving (a = 1), the grid's own values on an axis without a map
    let (x_lo_k, dx_k) = kernel_geom(&geom.x_lo, &geom.dx, &geom.maps, geom.coords, 1.0);
    let bind_value = |bind: &ScalarBind, b: usize| -> f64 {
        let surface = bodies.get(b).spec.surface;
        match bind {
            ScalarBind::Ref(sref) => match *sref {
                ScalarRef::Dt => dt,
                ScalarRef::Gamma | ScalarRef::Cs => gamma,
                ScalarRef::Body { idx: 0, field } => body_scalar::<D>(Some(bodies), b as u8, field),
                other => geom_scalar(&x_lo_k, &dx_k, &geom.maps, &geom.index_offset, other)
                    .unwrap_or_else(|| panic!("penalize: unexpected scalar param {other:?}")),
            },
            ScalarBind::Spec(spec) if &**spec == "c_drain" => c_drain,
            ScalarBind::Spec(spec) if &**spec == "c_a2" => c_a2_max,
            // the porous dials, from the body's declared surface stack.
            ScalarBind::Spec(spec) => match (&**spec, surface) {
                ("porosity", symbi_ib::SurfaceSpec::Porous { porosity, .. }) => porosity,
                ("k_eta_n", symbi_ib::SurfaceSpec::Porous { k_eta_n, .. }) => k_eta_n,
                ("k_eta_t", symbi_ib::SurfaceSpec::Porous { k_eta_t, .. }) => k_eta_t,
                ("xi", symbi_ib::SurfaceSpec::TorqueFree { xi }) => xi,
                other => panic!("penalize: unexpected spec scalar {other:?}"),
            },
        }
    };
    // the force-normal receipt (form-drag / pressure) is appended after mass/force/energy/torque so
    // no existing slot index shifts: D slots at [n_delta + n_torque .. + D]. the kernels write it
    // last; the drain writes zero (no wall normal). the tangential (skin-friction) part is derived
    // downstream as force - force_normal.
    let scratch = feedback_scratch(sim, n_delta + n_torque + D);
    if sim.has_tracers() {
        im.reset_accretion_receipts(geom.interior.volume());
    }
    for b in 0..bodies.len() {
        // penalize every body that runs a surface stack (accretor or rigid wall); a body
        // with no mask (passive / purely gravitational) contributes no penalization.
        if bodies.get(b).mask_radius().is_none() {
            continue;
        }
        // an arbitrary-shape body runs the runtime-JIT'd shaped kernel (built + cached per distinct
        // geometry); a body with no shape is the analytic sphere via the AOT kernel below.
        if let Some(shape) = im.shapes.get(b).and_then(|s| s.as_ref()) {
            dispatch_penalize_shaped_body(
                sim,
                im,
                b,
                shape,
                n_delta,
                n_torque,
                scratch,
                &bind_value,
            );
            continue;
        }
        // A non-gravitating spherical surface has mass zero, so its free-fall
        // arm is zero and the same law reduces exactly to the acoustic rate.
        // the body's surface stack picks the baked kernel. the regime picks
        // the eos flavor: adiabatic recovers c_s from cons; iso reads the
        // constant `cs` param and carries the pressure in `prim.pre`. the porous
        // stack is baked for the adiabatic regime alone — an iso request fails
        // loud, so a run gets the surface physics it asked for.
        // the kernel name carries the chart suffix ("" / "_sph" / "_cyl"); Cartesian
        // reproduces the KernelId name exactly. the drain is the piece baked off-chart.
        let cart = symbi_geometry::Geometry::Cartesian;
        let coords_g = geom.coords;
        // a dyed run selects the twin that also drains `cons.chi`.
        let dye = if sim.has_passive_scalar() {
            "_dyed"
        } else {
            ""
        };
        // a magnetized sink's material drain runs the local-Alfven midpoint rate (second-order in
        // time), which reads the cell's own `bcell`. the drain leaves the field in place, so a rate
        // keyed on the domain-wide c_a2 max relaxes every sink cell at the emptiest cell's rate and
        // the whole interior evacuates in finite time; the local rate lets the inflow feed the
        // interior. the midpoint kernel is baked for the cartesian 3D grid and the 2.5D x-y grid: a
        // magnetic-slip body requires it, a magnetized drain on another chart is refused, and the
        // porous and torque-free surfaces keep the global-rate kernels.
        let has_slip = matches!(
            bodies.get(b).spec.magnetic,
            symbi_ib::MagneticSpec::Slip { .. }
        );
        let midpoint_baked = coords_g == cart && DOF == 3 && (D == 3 || D == 2);
        if has_slip {
            assert!(
                midpoint_baked,
                "the magnetic-slip midpoint drain is a cartesian kernel on a 3D grid or a 2.5D x-y \
                 grid; got coords {coords_g:?} D={D} DOF={DOF}"
            );
        }
        let magnetized_drain = sim.fields.mhd.is_some()
            && matches!(bodies.get(b).spec.surface, symbi_ib::SurfaceSpec::Drain);
        assert!(
            !magnetized_drain || midpoint_baked,
            "immersed body {b}: a magnetized drain relaxes at its local Alfven rate, a kernel baked \
             for the cartesian 3D grid and the 2.5D x-y grid; got coords {coords_g:?} D={D} DOF={DOF}"
        );
        let local_rate = has_slip || magnetized_drain;
        // the midpoint drain is baked with all three momentum components on either grid, so its
        // name carries the grid dimension alone; the isothermal twin reads the prescribed sound
        // speed and binds no energy slot.
        let name_owned: String = if local_rate {
            let closure = if nrg.is_some() { "" } else { "_iso" };
            format!("penalize_drain_midpoint{closure}{dye}_{D}d")
        } else {
            match (bodies.get(b).spec.surface, nrg.is_some()) {
                (symbi_ib::SurfaceSpec::Drain, true) => {
                    penalize_name(&format!("penalize_drain{dye}"), coords_g, D, &geom.axes)
                }
                (symbi_ib::SurfaceSpec::Drain, false) => {
                    penalize_name(&format!("penalize_drain_iso{dye}"), coords_g, D, &geom.axes)
                }
                (symbi_ib::SurfaceSpec::Porous { .. }, true) => {
                    penalize_name(&format!("penalize_porous{dye}"), coords_g, D, &geom.axes)
                }
                (symbi_ib::SurfaceSpec::Porous { .. }, false) => penalize_name(
                    &format!("penalize_porous_iso{dye}"),
                    coords_g,
                    D,
                    &geom.axes,
                ),
                (symbi_ib::SurfaceSpec::TorqueFree { .. }, false) => penalize_name(
                    &format!("penalize_torque_free_iso{dye}"),
                    coords_g,
                    D,
                    &geom.axes,
                ),
                (symbi_ib::SurfaceSpec::TorqueFree { .. }, true) => penalize_name(
                    &format!("penalize_torque_free{dye}"),
                    coords_g,
                    D,
                    &geom.axes,
                ),
            }
        };
        // 2.5D MHD (DOF > D) selects the DOF-aware `_dof{DOF}` kernel that drains all momentum
        // components; hydro / full 3D MHD (DOF == D) keep the base name. the baked matrix covers
        // cartesian all-surfaces + curvilinear drain; anything else fails loud as an unbaked kernel.
        let name_owned = if DOF != D && !local_rate {
            format!("{name_owned}_dof{DOF}")
        } else {
            name_owned
        };
        let name: &str = &name_owned;
        // the reduction/dispatch box. on a Cartesian grid the kernel's declared
        // support ball clamps to an index box (identical to the feedback
        // drain). off Cartesian the support ball is a coordinate ball
        // spanning a non-rectangular index region (a centered accretor masks a full
        // phi-ring, whose index extent spans every phi cell), so dispatch
        // over the full interior — the mask is an exact zero outside the physical
        // ball by tanh saturation, so this is correct, just unoptimized.
        let names = super::super::binding::kernel_scalar_names(name);
        // the index box assumes uniform spacing, so a graded axis also dispatches over the full
        // interior
        let bbox = if coords_g != cart || geom.maps.is_some() {
            Some(geom.interior.clone())
        } else {
            super::super::binding::kernel_output_support(name)
                .and_then(|support| {
                    support.eval_ball(&|pname: &str| {
                        let (_, bind) = names
                            .iter()
                            .find(|(n, _)| n == pname)
                            .unwrap_or_else(|| panic!("support param '{pname}' not in '{name}'"));
                        bind_value(bind, b)
                    })
                })
                .and_then(|(center, r_cut)| {
                    let spaces: [symbi_algebra::Space; D] = std::array::from_fn(|a| {
                        let s = &geom.interior.spaces[a];
                        // whole-grid bounds, shifted onto the tile by its offset
                        let off = geom.index_offset[a];
                        let lo_x = (center[a] - r_cut - geom.x_lo[a]) / geom.dx[a];
                        let hi_x = (center[a] + r_cut - geom.x_lo[a]) / geom.dx[a];
                        let lo = (lo_x.floor() as isize - off).clamp(s.lo, s.hi);
                        let hi = (hi_x.ceil() as isize + 1 - off).clamp(s.lo, s.hi);
                        symbi_algebra::Space {
                            name: s.name,
                            lo,
                            hi,
                        }
                    });
                    spaces
                        .iter()
                        .all(|sp| sp.lo < sp.hi)
                        .then(|| Domain::new(spaces))
                })
        };
        let Some(bbox) = bbox else { continue };

        // bound by manifest. the cons fields are in-place (read + write), so the manifest carries
        // them as outputs: den, mom over all DOF (the `_dof{DOF}` kernel drains every momentum
        // component), nrg on an energy regime, the drained `cons.chi` on a dyed run, then the
        // `pen_0_*` receipt slots (mass, in-plane force, energy, torque, normal force).
        let (inputs, outputs) = bind_by_manifest(name, |b| match b {
            FieldBind::Ref(fref) => resolve_path(sim, None, None, 0, *fref),
            other => resolve_penalize_slot(other, nrg.is_some(), scratch),
        });
        let scalars = scalars_for(name, |bind| Sc::from_f64(bind_value(bind, b)));
        dispatch_fields::<Sc, Mem, D>(
            name,
            &geom.allocated,
            &bbox,
            &inputs,
            &outputs,
            &[],
            &scalars,
        );

        let mut delta = symbi_ib::ExactBodyDelta::<D>::new(b);
        delta.mass = feedback_sum(&scratch[0], &bbox);
        if sim.has_tracers() && bodies.get(b).has_accretion() {
            crate::regimes::substrate_gpu::device_sync::<Mem>();
            im.record_accretion_receipt(
                b,
                geom.interior.iter().map(|coord| {
                    if bbox.contains(coord) {
                        scratch[0].view().at(coord).to_f64()
                    } else {
                        0.0
                    }
                }),
            );
        }
        for a in 0..D {
            delta.force[a] = feedback_sum(&scratch[1 + a], &bbox);
        }
        if nrg.is_some() {
            delta.energy = feedback_sum(&scratch[D + 1], &bbox);
        }
        // torque: the 3d slots are (x, y, z); the single 2d slot is the moment about the axis
        // normal to the grid plane (y on the meridional x-z section of the spherical chart).
        for k in 0..n_torque {
            let axis = if n_torque == 1 {
                planar_torque_axis(geom.coords)
            } else {
                k
            };
            delta.torque[axis] = feedback_sum(&scratch[n_delta + k], &bbox);
        }
        // the appended form-drag (normal-projected) force: D slots after the torque block.
        for a in 0..D {
            delta.force_normal[a] = feedback_sum(&scratch[n_delta + n_torque + a], &bbox);
        }
        im.diagnostics.accumulate_exact(&delta);
    }
}
