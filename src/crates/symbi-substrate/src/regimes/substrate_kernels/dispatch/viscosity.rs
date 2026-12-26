// =============================================================================
// viscosity.rs
//
// evaluate viscous stresses and the explicit shear timestep limit.
//
// usage:
//   azimuthal_shear_limit(sim, model, scratch);
// =============================================================================

use super::super::params::{ScalarBind, kernel_geom};
use super::cfl::gas_plane_suffix;
use super::{composite_max_reduce, dispatch_named};
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_ir::ScalarRef;
use symbi_sim::state::FieldStore;
use symbi_xpu::{MemorySpace, MemoryStorage};

pub fn dispatch_viscous<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    dt: f64,
    nu: f64,
) where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    // the viscous stencils are 3-point centered differences carrying a single width per axis, so
    // they require uniform spacing. on a graded axis a centered difference over unequal intervals
    // drops to first order and the second derivative it feeds is inconsistent, which a per-cell
    // width substitution leaves standing; an unequal-spacing stencil is what recovers it.
    assert!(
        sim.geom.maps.is_none(),
        "viscosity on a graded mesh: the shear stencil is a centered difference over a single \
         per-axis width, which is inconsistent on non-uniform spacing; use uniform spacing or an \
         unequal-spacing viscous stencil"
    );
    let geom = &sim.geom;
    // cartesian uses the flat face-difference kernel (2D/3D); every curvilinear
    // chart routes through the single general orthogonal kernel (scale-factor form),
    // which reads the cell geometry, so the geom scalars resolve as usual.
    // the adiabatic regime (has_energy) books the viscous heating too (div(tau.v) onto nrg), so it
    // selects the energy-carrying kernel; the isothermal regime keeps the momentum-only iso kernel.
    let has_energy = sim.fields.cons.nrg_field().is_some();
    let name: String = match geom.coords {
        symbi_geometry::Geometry::Cartesian => {
            assert!(D == 2 || D == 3, "cartesian viscosity is baked for 2D/3D");
            let base = if has_energy {
                format!("viscous_adiabatic_{D}d")
            } else {
                symbi_ir::KernelId::ViscousIso { ndim: D as u8 }
                    .name()
                    .to_string()
            };
            // 2.5D MHD (DOF=3 momentum on a 2-axis grid) selects the DOF-aware `_dof3` kernel, which
            // diffuses all three momentum components (the toroidal velocity) + the energy heating;
            // hydro / full 3D MHD (DOF==D) keep the base name.
            if DOF != D {
                assert!(
                    D == 2 && DOF == 3,
                    "the only DOF>ndim viscous case is 2.5D MHD (D=2, DOF=3)"
                );
                format!("{base}_dof{DOF}")
            } else {
                base
            }
        }
        symbi_geometry::Geometry::Cylindrical | symbi_geometry::Geometry::Spherical => {
            // the energy regime carries the div(tau . u) heating through the same
            // orthogonal scale-factor operator; iso keeps the momentum-only kernel.
            // DOF == D == 2: the in-plane 2D operator (the r-phi disk / r-theta
            // meridian). DOF = 3 on a 2-axis grid: the 2.5D plane family keyed on
            // the grid-axis set (cyl r-phi / cyl r-z / spherical meridian), all
            // three physical momenta. D == 3: the full 3D chart operator.
            let base = if has_energy { "adiabatic" } else { "iso" };
            match (D, DOF) {
                // the plane the grid declares: the disk, the meridian, or the (r, z) section
                // of a state storing (v_r, v_z)
                (2, 2) => format!("viscous_{base}_ortho{}_2d", gas_plane_suffix(geom, DOF)),
                (2, 3) => format!(
                    "viscous_{base}_ortho{}_2d_dof3",
                    super::super::layout::mhd_geom_suffix(geom.coords, &geom.axes)
                ),
                (3, 3) => format!(
                    "viscous_{base}_ortho{}_3d",
                    super::super::layout::mhd_geom_suffix(geom.coords, &geom.axes)
                ),
                _ => panic!("curvilinear viscosity: unsupported (D = {D}, DOF = {DOF})"),
            }
        }
    };
    let name: &str = &name;
    let scalars = super::super::params::scalars_for(name, |bind| match bind {
        ScalarBind::Ref(ScalarRef::Dt) => Sc::from_f64(dt),
        ScalarBind::Spec(s) if &**s == "nu" => Sc::from_f64(nu),
        ScalarBind::Ref(sref) => Sc::from_f64(
            super::super::params::geom_scalar(
                &geom.x_lo,
                &geom.dx,
                &geom.maps,
                &geom.index_offset,
                *sref,
            )
            .unwrap_or_else(|| panic!("viscous: unexpected scalar {sref:?}")),
        ),
        other => panic!("viscous: unexpected scalar {other:?}"),
    });
    // the kernel reads no prim.pre; pass cons.den as the (unused) pre override.
    dispatch_named(
        sim,
        &sim.fields.cons.den,
        None,
        0,
        name,
        &geom.interior,
        &[],
        &scalars,
    );
}

/// the integer arguments of the azimuthal shear kernels: the local index of each domain face
/// closed with zero torque (`want = ZeroTorque`, an axis included) or passing a continued stress
/// (`want = ContinuedShear`), and an index no cell holds elsewhere. a cut or a periodic seam
/// is an interior face
fn azimuthal_face_ints<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    model: &symbi_hydro::viscous::AzimuthalShear,
    want: symbi_hydro::viscous::ViscousFace,
) -> [i32; 4]
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    use symbi_hydro::viscous::ViscousFace;
    use symbi_sim::state::BoundaryType;
    const NOWHERE: i32 = i32::MIN;
    let edge = |axis: usize, high: bool| -> i32 {
        let span = &sim.geom.interior.spaces[axis];
        let kind = if high {
            sim.boundaries.hi(axis)
        } else {
            sim.boundaries.lo(axis)
        };
        let local = if high { span.hi - 1 } else { span.lo } as i32;
        match kind {
            BoundaryType::CoarseFine | BoundaryType::Periodic => NOWHERE,
            BoundaryType::Axis if want == ViscousFace::ZeroTorque => local,
            BoundaryType::Axis => NOWHERE,
            _ if model.faces[axis][usize::from(high)] == want => local,
            _ => NOWHERE,
        }
    };
    [edge(0, false), edge(0, true), edge(1, false), edge(1, true)]
}

/// the integer and float arguments of one azimuthal shear kernel, each named by its manifest
fn azimuthal_params<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    name: &str,
    model: &symbi_hydro::viscous::AzimuthalShear,
    dt: f64,
) -> (Vec<i32>, Vec<Sc>)
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    use symbi_hydro::viscous::ViscousFace;
    let geom = &sim.geom;
    let law = &model.law;
    // a graded axis binds the map's face-0 start and its decade slope or first width
    let (x_lo, dx) = kernel_geom(&geom.x_lo, &geom.dx, &geom.maps, geom.coords, sim.motion.a);
    let zero = azimuthal_face_ints(sim, model, ViscousFace::ZeroTorque);
    let open = azimuthal_face_ints(sim, model, ViscousFace::ContinuedShear);
    super::super::params::resolve_params(
        name,
        |bind| match bind {
            ScalarBind::Spec(s) => match &**s {
                "zero_lo_0" => zero[0],
                "zero_hi_0" => zero[1],
                "zero_lo_1" => zero[2],
                "zero_hi_1" => zero[3],
                "open_lo_0" => open[0],
                "open_hi_0" => open[1],
                "open_lo_1" => open[2],
                "open_hi_1" => open[3],
                other => panic!("azimuthal shear: unexpected int param {other}"),
            },
            other => panic!("azimuthal shear: unexpected int param {other:?}"),
        },
        |bind| match bind {
            ScalarBind::Ref(ScalarRef::Dt) => Sc::from_f64(dt),
            ScalarBind::Spec(s) => Sc::from_f64(match &**s {
                "mu_scale" => law.scale,
                "mu_radius" => law.radius,
                "mu_radius_power" => law.radius_power,
                "mu_density" => law.density,
                "mu_density_power" => law.density_power,
                other => panic!("azimuthal shear: unexpected scalar {other}"),
            }),
            ScalarBind::Ref(sref) => Sc::from_f64(
                super::super::params::geom_scalar(
                    &x_lo,
                    &dx,
                    &geom.maps,
                    &geom.index_offset,
                    *sref,
                )
                .unwrap_or_else(|| panic!("azimuthal shear: unexpected scalar {sref:?}")),
            ),
        },
    )
}

/// the azimuthal shear's post-step update: momentum and, on an energy closure, total energy
pub fn dispatch_viscous_azimuthal<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    model: &symbi_hydro::viscous::AzimuthalShear,
    dt: f64,
) where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let sfx = gas_plane_suffix(&sim.geom, DOF);
    let closure = if sim.fields.cons.nrg_field().is_some() {
        "adiabatic"
    } else {
        "iso"
    };
    let name = format!("viscous_azimuthal_{closure}{sfx}_{D}d");
    let (ints, scalars) = azimuthal_params(sim, &name, model, dt);
    dispatch_named(
        sim,
        &sim.fields.cons.den,
        None,
        0,
        &name,
        &sim.geom.interior,
        &ints,
        &scalars,
    );
}

/// the largest inverse timestep bound of the azimuthal shear over this tile, `max sum K / (rho
/// R_c^2 V)`. an exact maximum reduction, independent of the partition
pub fn azimuthal_viscous_rate<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    model: &symbi_hydro::viscous::AzimuthalShear,
    scratch: &Field<Sc, D, Mem>,
) -> f64
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let name = format!(
        "viscous_azimuthal_rate{}_{D}d",
        gas_plane_suffix(&sim.geom, DOF)
    );
    let (ints, scalars) = azimuthal_params(sim, &name, model, 0.0);
    dispatch_named(
        sim,
        &sim.fields.cons.den,
        Some(scratch),
        0,
        &name,
        &sim.geom.interior,
        &ints,
        &scalars,
    );
    composite_max_reduce(sim, scratch)
}

/// the torque and the stress work rate entering this tile through its continued domain faces,
/// read from the same stresses the update applies. run ahead of the update, whose primitives
/// they share. each sum is the exact reduction of the tile's cells, which merges with the other
/// tiles' before it rounds
pub fn azimuthal_boundary_rates<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    model: &symbi_hydro::viscous::AzimuthalShear,
    scratch: &Field<Sc, D, Mem>,
) -> (symbi_algebra::ExactSum, symbi_algebra::ExactSum)
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let sfx = gas_plane_suffix(&sim.geom, DOF);
    let channel = |which: &str| {
        let name = format!("viscous_azimuthal_{which}{sfx}_{D}d");
        let (ints, scalars) = azimuthal_params(sim, &name, model, 0.0);
        dispatch_named(
            sim,
            &sim.fields.cons.den,
            Some(scratch),
            0,
            &name,
            &sim.geom.interior,
            &ints,
            &scalars,
        );
        symbi_exec::engine::device_sync::<Mem>();
        symbi_exec::engine::field_sum_exact(scratch, &sim.geom.interior)
    };
    (channel("boundary_torque"), channel("boundary_work"))
}

/// the fraction of the forward euler maximum-principle bound the azimuthal shear steps at. the
/// gate measures the operator stable at the bound itself; the margin leaves room for the frozen
/// density the bound assumes
pub const AZIMUTHAL_SHEAR_SAFETY: f64 = 0.5;

/// the azimuthal shear's maximum-principle step bound, `None` without a shear model or at a zero
/// viscous rate
pub fn azimuthal_shear_limit<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    model: Option<&symbi_hydro::viscous::AzimuthalShear>,
    scratch: &Field<Sc, D, Mem>,
) -> Option<f64>
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    let rate = azimuthal_viscous_rate(sim, model?, scratch);
    (rate > 0.0).then(|| AZIMUTHAL_SHEAR_SAFETY / rate)
}

/// `dt` capped by the azimuthal shear's maximum-principle bound; without the model, `dt`
pub fn azimuthal_shear_limited_dt<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    model: Option<&symbi_hydro::viscous::AzimuthalShear>,
    scratch: &Field<Sc, D, Mem>,
    dt: f64,
) -> f64
where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    azimuthal_shear_limit(sim, model, scratch).map_or(dt, |limit| dt.min(limit))
}

/// the azimuthal shear's post-step operator: the boundary ledger's rates from the stresses
/// about to act, then the update
pub fn apply_azimuthal_shear<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    model: &symbi_hydro::viscous::AzimuthalShear,
    scratch: &Field<Sc, D, Mem>,
    ledger: &std::sync::Mutex<(f64, f64)>,
    rate_sums: Option<
        &std::sync::Mutex<Option<(symbi_algebra::ExactSum, symbi_algebra::ExactSum)>>,
    >,
    dt: f64,
) where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    use symbi_hydro::viscous::ViscousFace;
    if model
        .faces
        .iter()
        .flatten()
        .any(|f| *f == ViscousFace::ContinuedShear)
    {
        let (torque, work) = azimuthal_boundary_rates(sim, model, scratch);
        let mut held = ledger.lock().expect("viscous ledger");
        held.0 += torque.value() * dt;
        held.1 += work.value() * dt;
        // this application's exact rates, for a receipt merged across the tiles of a grid, where
        // the kernel set keeps them
        if let Some(rate_sums) = rate_sums {
            *rate_sums.lock().expect("viscous rate sums") = Some((torque, work));
        }
    }
    dispatch_viscous_azimuthal(sim, model, dt);
}

/// dispatch the alpha viscous operator (`viscous_iso_alpha_2d`):
/// like `dispatch_viscous` but with a spatially varying `nu(x) = alpha cs^2 /
/// Omega_k(r)` about the central body. resolves the body position/mass (body 0),
/// the sound speed (the `cs`/`gamma` eos slot), and `alpha`. requires a body.
/// nu_max for the adiabatic alpha viscous CFL cap: nu(x) = alpha (gamma p/rho) / Omega_K(r)
/// is bounded by alpha gamma (p/rho)_max / Omega_K(r_max) — the largest sound speed anywhere
/// times the slowest orbit (the farthest domain corner from body 0, matching the kernel's
/// radial law). the (p/rho) maximum is a host interior scan (the alpha kernels are host-only);
/// returns 0 (cap inert) with no body or a device-resident state.
pub fn adiabatic_alpha_nu_max<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    alpha: f64,
    gamma: f64,
) -> f64
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    if !Mem::IS_HOST_ACCESSIBLE {
        return 0.0;
    }
    let Some(im) = sim.immersed.as_ref() else {
        return 0.0;
    };
    if im.bodies.is_empty() {
        return 0.0;
    }
    let b = im.bodies.get(0);
    if b.mass <= 0.0 {
        return 0.0;
    }
    let Some(pre) = sim.fields.prim.pre_field() else {
        return 0.0;
    };
    let geom = &sim.geom;
    let mut ratio_max = 0.0_f64;
    for region in sim.composite_ownership.evolution_regions(&geom.interior) {
        for c in region.iter() {
            let p = pre.view().at(c).to_f64();
            let r = sim.fields.prim.rho.view().at(c).to_f64();
            if !p.is_finite() || !r.is_finite() || r <= 0.0 {
                return f64::INFINITY;
            }
            ratio_max = ratio_max.max(p / r);
        }
    }
    // the farthest in-plane corner from the body (Omega_K is set by the in-plane radius alone).
    let plane = D.min(2);
    let mut r_max = 0.0_f64;
    for corner in 0..(1usize << D) {
        let mut d2 = 0.0;
        for a in 0..plane {
            // the whole grid's corners: the slowest orbit is the grid's, whichever tile holds it
            let (lo, hi) = geom.whole_interior(a);
            let idx = if corner & (1 << a) != 0 { hi } else { lo };
            let x = geom.x_lo[a] + geom.dx[a] * (idx as f64);
            let d = x - b.position[a];
            d2 += d * d;
        }
        r_max = r_max.max(d2.sqrt());
    }
    if r_max <= 0.0 {
        return 0.0;
    }
    let omega_min = (b.mass / (r_max * r_max * r_max)).sqrt();
    alpha * gamma * ratio_max / omega_min
}

pub fn dispatch_viscous_alpha<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    dt: f64,
    alpha: f64,
    cs: f64,
) where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    // the viscous stencils are 3-point centered differences carrying a single width per axis, so
    // they require uniform spacing. on a graded axis a centered difference over unequal intervals
    // drops to first order and the second derivative it feeds is inconsistent, which a per-cell
    // width substitution leaves standing; an unequal-spacing stencil is what recovers it.
    assert!(
        sim.geom.maps.is_none(),
        "viscosity on a graded mesh: the shear stencil is a centered difference over a single \
         per-axis width, which is inconsistent on non-uniform spacing; use uniform spacing or an \
         unequal-spacing viscous stencil"
    );
    let im = sim
        .immersed
        .as_ref()
        .expect("alpha viscosity requires a central body");
    assert!(
        !im.bodies.is_empty(),
        "alpha viscosity requires a central body"
    );
    let bodies = &im.bodies;
    let geom = &sim.geom;
    // cartesian forms nu from the body-position distance; cylindrical uses R itself
    // (the central mass is on the axis), so the two kernels share every scalar apart
    // from body_0_pos, which the cartesian kernel alone declares.
    // the adiabatic (energy-carrying) gas reads the local cs^2 = gamma p / rho per
    // stencil cell; the isothermal kernels read the closure field cs^2 per stencil cell. the 2.5D
    // magnetized gas (DOF = 3 on a 2-axis grid) selects the DOF-aware variant.
    let has_energy = sim.fields.cons.nrg_field().is_some();
    let name: String = match geom.coords {
        symbi_geometry::Geometry::Cartesian if has_energy => {
            assert!(
                D == 2 || D == 3,
                "adiabatic alpha viscosity is baked for cartesian 2D/3D"
            );
            if DOF == 3 && D == 2 {
                "viscous_adiabatic_alpha_2d_dof3".to_string()
            } else {
                format!("viscous_adiabatic_alpha_{D}d")
            }
        }
        symbi_geometry::Geometry::Cartesian => {
            assert!(
                D == 2 || D == 3,
                "cartesian alpha viscosity is baked for 2D/3D"
            );
            symbi_ir::KernelId::ViscousIsoAlpha { ndim: D as u8 }
                .name()
                .to_string()
        }
        // every curvilinear chart routes through the single general orthogonal alpha
        // kernel; nu(R) is formed from the radial coordinate the cell already carries.
        symbi_geometry::Geometry::Cylindrical | symbi_geometry::Geometry::Spherical => {
            let base = if has_energy { "adiabatic" } else { "iso" };
            match (D, DOF) {
                (2, 2) => format!(
                    "viscous_{base}_alpha_ortho{}_2d",
                    gas_plane_suffix(geom, DOF)
                ),
                (2, 3) => format!(
                    "viscous_{base}_alpha_ortho{}_2d_dof3",
                    super::super::layout::mhd_geom_suffix(geom.coords, &geom.axes)
                ),
                (3, 3) => format!(
                    "viscous_{base}_alpha_ortho{}_3d",
                    super::super::layout::mhd_geom_suffix(geom.coords, &geom.axes)
                ),
                _ => panic!("curvilinear alpha viscosity: unsupported (D = {D}, DOF = {DOF})"),
            }
        }
    };
    let name: &str = &name;
    let scalars = super::super::params::scalars_for(name, |bind| match bind {
        ScalarBind::Ref(ScalarRef::Dt) => Sc::from_f64(dt),
        ScalarBind::Ref(ScalarRef::Gamma) | ScalarBind::Ref(ScalarRef::Cs) => Sc::from_f64(cs),
        ScalarBind::Ref(ScalarRef::Body { idx, field }) => Sc::from_f64(
            super::super::params::body_scalar::<D>(Some(bodies), *idx, *field),
        ),
        ScalarBind::Ref(sref) => Sc::from_f64(
            super::super::params::geom_scalar(
                &geom.x_lo,
                &geom.dx,
                &geom.maps,
                &geom.index_offset,
                *sref,
            )
            .unwrap_or_else(|| panic!("viscous alpha: unexpected scalar {sref:?}")),
        ),
        ScalarBind::Spec(s) if &**s == "alpha" => Sc::from_f64(alpha),
        other => panic!("viscous alpha: unexpected spec scalar {other:?}"),
    });
    // the adiabatic kernels read the pressure through `prim.pre` for the local cs^2 = gamma p / rho;
    // the isothermal kernels read the closure field and bind no pressure
    let pre = sim.fields.prim.pre_field().unwrap_or(&sim.fields.cons.den);
    dispatch_named(sim, pre, None, 0, name, &geom.interior, &[], &scalars);
}
