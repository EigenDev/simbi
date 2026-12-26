// =============================================================================
// stage.rs
//
// bind the conservative MHD stage to the gas and magnetic field buffers.
//
// usage:
//   fused_save_buffers(pairs);
// =============================================================================

use crate::regimes::substrate_gpu::field_reduce;
use crate::regimes::substrate_kernels::{
    ScalarBind, dispatch_fields_each, dispatch_named, geom_scalar, mhd_geom_suffix, scalars_for,
};
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_ir::ScalarRef;
use symbi_ir::emit::ReductionOp;
use symbi_sim::state::FieldStore;
use symbi_xpu::{MemorySpace, MemoryStorage};

// =============================================================================
// fused buffer-copy helpers (Tier 2A) — bypass the substrate dispatch for the
// rmhd_save_efield / rmhd_average_efield pointwise copies (the rayon par_iter
// setup ~100 us dwarfs the ~5 us memcpy; 9 such calls per RK2 step). single-
// threaded copy_from_slice -> memcpy.
// =============================================================================

#[inline]
pub(super) fn fused_save_buffers<const D: usize, Sc, Mem>(
    pairs: &[(&Field<Sc, D, Mem>, &Field<Sc, D, Mem>)],
) where
    Sc: Scalar + OrderedNumeric,
    Mem: MemoryStorage,
{
    // the CPU executor's copy: the storage is host-resident, host memory or its opaque stand-in
    assert!(
        Mem::IS_HOST_RESIDENT && !Mem::IS_DEVICE_ACCESSIBLE,
        "fused_save_buffers: device storage copies on the device"
    );
    for (src, dst) in pairs {
        let n = src.domain().volume();
        debug_assert_eq!(
            n,
            dst.domain().volume(),
            "fused_save_buffers: length mismatch"
        );
        unsafe {
            let s = std::slice::from_raw_parts(src.as_ptr(), n);
            let d = std::slice::from_raw_parts_mut(dst.as_mut_ptr(), n);
            d.copy_from_slice(s);
        }
    }
}

#[inline]
pub(super) fn fused_avg_buffers<const D: usize, Sc, Mem>(
    pairs: &[(&Field<Sc, D, Mem>, &Field<Sc, D, Mem>)],
) where
    Sc: Scalar + OrderedNumeric,
    Mem: MemorySpace,
{
    let half = Sc::from_f64(0.5);
    for (e_field, en_field) in pairs {
        let n = e_field.view().len();
        debug_assert_eq!(
            n,
            en_field.view().len(),
            "fused_avg_buffers: length mismatch"
        );
        unsafe {
            let e = std::slice::from_raw_parts_mut(e_field.as_mut_ptr(), n);
            let en = std::slice::from_raw_parts(en_field.as_ptr(), n);
            for (e_ref, &en_val) in e.iter_mut().zip(en.iter()) {
                *e_ref = half * (*e_ref + en_val);
            }
        }
    }
}

/// the magnetic-energy sandwich around the material drain: `E += sign |B_cell|^2 / 2` over every
/// stored cell, `sign = -1` stripping the cell magnetic energy so the hydrodynamic drain acts on
/// the gas energy alone, `+1` restoring it. the drain leaves `B_cell` untouched, so the sandwich
/// is exact; a store without an energy field carries no magnetic energy to shift. runs in the
/// store's memory space.
pub(crate) fn shift_magnetic_energy<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    sign: f64,
) where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    let (Some(nrg), Some(mhd)) = (sim.fields.cons.nrg_field(), sim.fields.mhd.as_ref()) else {
        return;
    };
    let inputs: Vec<&Field<Sc, D, Mem>> = (0..DOF).map(|k| &mhd.bcell[k]).collect();
    dispatch_fields_each::<Sc, Mem, D>(
        &format!("mhd_energy_shift_{D}d"),
        &sim.geom.allocated,
        &inputs,
        &[nrg],
        &[],
        &[Sc::from_f64(0.5 * sign)],
    );
}

/// the domain maximum of the local Alfven stiffness `|B_cell|^2 / rho` over the interior, the
/// fast-magnetosonic lift of the drain rate. the pointwise field lands in `scratch` (a cell field
/// on the allocated domain) and the reduction folds it in the store's memory space. zero without
/// a magnetic field.
pub fn alfven_stiffness_max<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    scratch: &Field<Sc, D, Mem>,
) -> f64
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    let Some(mhd) = sim.fields.mhd.as_ref() else {
        return 0.0;
    };
    let interior = &sim.geom.interior;
    let mut inputs: Vec<&Field<Sc, D, Mem>> = vec![&sim.fields.cons.den];
    inputs.extend((0..DOF).map(|k| &mhd.bcell[k]));
    dispatch_fields_each::<Sc, Mem, D>(
        &format!("mhd_alfven_stiffness_{D}d"),
        interior,
        &inputs,
        &[scratch],
        &[],
        &[],
    );
    field_reduce(scratch, interior, ReductionOp::Max)
}

// =============================================================================
// the shared MHD KernelSet methods, regime-generic over `R: Regime<Sc, 3>`.
// =============================================================================

/// the MHD gas stage (D/S_k/tau via the runtime-coefficient `_stage` kernel:
/// `cons = a0*u_n + ac*fe`) fused or not with the CT cell-B predictor. cell B
/// evolves through the CT path; this owns only the gas + the bcell flux-evolve.
/// curvilinear adds the geometric momentum source (reads prim + bcell ahead of
/// the fluxes); Cartesian is pure area-weighted divergence (regime-agnostic).
pub(crate) fn godunov_stage<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    // the regime's compile-time energy flag (`R::SPEC.has_energy`), threaded from the caller.
    // not derived from `sim.fields.cons.has_energy()`: the MHD cons buffer carries an `nrg` slot
    // even for the isothermal regime, so storage allocation != the regime's energy semantics.
    has_energy: bool,
    gas_prefix: &str,
    gamma: f64,
    dt: f64,
    a0: f64,
    ac: f64,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    godunov_stage_impl(sim, has_energy, gas_prefix, gamma, dt, a0, ac, None);
}

/// replay the GRMHD gas stage with a per-cell multiplier on the geometric (metric) source. the
/// flux divergence, the mesh dilution, and every additive source are bit-identical to the ordinary
/// stage; only the pointwise, non-conservative metric source is scaled. this is the
/// physical-constraint-preserving (`pcp`) stage the FOFC source limiter replays through: weight 0
/// forms the source-free low-order anchor, weight `theta` the largest admissible source fraction.
pub(crate) fn godunov_stage_pcp<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    gamma: f64,
    dt: f64,
    a0: f64,
    ac: f64,
    source_weight: &Field<Sc, D, Mem>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    godunov_stage_impl(sim, true, "rmhd", gamma, dt, a0, ac, Some(source_weight));
}

/// assign one constant over the cell interior using the carrier-generic fill kernel.
pub(crate) fn fill_cell_field<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    field: &Field<Sc, D, Mem>,
    value: f64,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let name = format!("field_fill_{D}d");
    dispatch_fields_each::<Sc, Mem, D>(
        &name,
        &sim.geom.interior,
        &[],
        &[field],
        &[],
        &[Sc::from_f64(value)],
    );
}

#[allow(clippy::too_many_arguments)]
fn godunov_stage_impl<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    has_energy: bool,
    gas_prefix: &str,
    gamma: f64,
    dt: f64,
    a0: f64,
    ac: f64,
    source_weight: Option<&Field<Sc, D, Mem>>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    // mhd_geom_suffix keys on the grid-axis set (sim.geom.axes): cyl r-z [0,2] -> "_cyl_rz",
    // r-phi disk [0,1] -> "_cyl_rphi", identity geometries -> "" / "_sph" / "_cyl". a curved
    // spacetime appends the spacing + spacetime slugs on both the gas stage and the bcell
    // predictor (each carries the covariant measure).
    let base_sfx = mhd_geom_suffix(sim.geom.coords, &sim.geom.axes);
    let st = crate::regimes::substrate_kernels::spacetime_slug(sim.geom.spacetime);
    // the geometry / spacing / spacetime slugs all ride the name — a log-radial grid selects the
    // geometric-mean cell geometry (`_logr`), exactly like the GR and hydro stages. uniform grids
    // get sp = "" so the name is unchanged; a log-radial flat MHD run selects the `_logr` kernel
    // (baked for the curvilinear charts); silently reusing the uniform-geometry one would mis-weight it.
    let sfx = format!("{base_sfx}{st}");

    // the gas + bcell stages all bind by manifest (dispatch_named) — no hand-built buffer list.
    // `kernel_geom` gives the log-aware per-axis scalars (face-0 start + linear width / log decade-
    // slope keyed on each axis map), which the in-kernel `gv_axis_face_at` reads via `map_kind`; on a
    // uniform static grid it reproduces the raw linear (x_lo, dx) bit-identically.
    let (x_lo_k, dx_k) = crate::regimes::substrate_kernels::kernel_geom(
        &sim.geom.x_lo,
        &sim.geom.dx,
        &sim.geom.maps,
        sim.geom.coords,
        sim.motion.a,
    );
    let scalar = |bind: &ScalarBind| -> Sc {
        let ScalarBind::Ref(sref) = bind else {
            panic!("mhd godunov_stage: unexpected spec scalar {bind:?}");
        };
        match *sref {
            ScalarRef::Dt => Sc::from_f64(dt),
            ScalarRef::A0 => Sc::from_f64(a0),
            ScalarRef::Ac => Sc::from_f64(ac),
            // gamma (adiabatic) and cs (isothermal) both map to the EOS param arg.
            ScalarRef::Gamma | ScalarRef::Cs => Sc::from_f64(gamma),
            ScalarRef::SchwarzschildMass => Sc::from_f64(
                sim.geom
                    .spacetime_scalars
                    .iter()
                    .find(|(n, _)| n == "schwarzschild_mass")
                    .map(|(_, v)| *v)
                    .expect("mhd godunov_stage: GR kernel needs schwarzschild_mass"),
            ),
            ScalarRef::KerrSpin => Sc::from_f64(
                sim.geom
                    .spacetime_scalars
                    .iter()
                    .find(|(n, _)| n == "kerr_spin")
                    .map(|(_, v)| *v)
                    .expect("mhd godunov_stage: GR kernel needs kerr_spin"),
            ),
            // the shared stage builder declares the mesh-motion dilution; the mhd
            // substrates run static (asserted at evolve entry), so this binds 0.
            other => Sc::from_f64(
                crate::regimes::substrate_kernels::motion_scalar(
                    &sim.motion,
                    sim.geom.coords,
                    sim.geom.dx.len(),
                    other,
                )
                .or_else(|| {
                    geom_scalar(
                        &x_lo_k,
                        &dx_k,
                        &sim.geom.maps,
                        &sim.geom.index_offset,
                        other,
                    )
                })
                .unwrap_or_else(|| panic!("mhd godunov_stage: unexpected scalar {other:?}")),
            ),
        }
    };
    const EPS: f64 = 1e-12;
    let is_euler = a0.abs() < EPS && (ac - 1.0).abs() < EPS;
    let is_rk2 = (a0 - 0.5).abs() < EPS && (ac - 0.5).abs() < EPS;
    // constrained transport supports only forward-Euler (0,1) and SSP-RK2 (1/2,1/2) stages (the CT
    // curl time-averages the rk2 EMF; SSP-RK3 + CT is unimplemented). reject anything else up front.
    assert!(
        is_euler || is_rk2,
        "MHD constrained transport supports only forward-Euler (0,1) and SSP-RK2 (1/2,1/2) stages; \
         got (a0,ac)=({a0},{ac})."
    );

    // the gas conserved update (D/S_k/tau or D/S_k) via the runtime-coefficient stage kernel, bound
    // by manifest through `dispatch_named`. the in-plane cell B is a derived quantity — after the CT
    // curl, `bcell_from_bface` overwrites it with `interp(bface)` — but the gas energy flux F_tau
    // carries the magnetic energy (the Poynting term), so tau is conserved by the flux without any
    // magnetic-energy patch. the curvilinear geo-source prim reads are regime-specific (RMHD
    // rho/vel/pre/mag, NMHD/IMHD vel/mag/pre), so the buffer layout tracks the kernel artifact (a
    // hand-built list would scramble NMHD/IMHD when DOF != D).
    let weighted = source_weight.is_some();
    assert!(
        !weighted || gas_prefix == "rmhd",
        "the geometric-source-weighted stage is defined only for GRMHD"
    );
    assert!(
        !weighted || sim.geom.spacetime != symbi_geometry::Spacetime::Minkowski,
        "the geometric-source-weighted stage requires a curved spacetime"
    );
    let gname = if weighted {
        format!("{gas_prefix}_godunov_stage_pcp{sfx}_{D}d")
    } else {
        format!("{gas_prefix}_godunov_stage{sfx}_{D}d")
    };
    let gscalars = scalars_for(&gname, &scalar);
    let pre_bind = if has_energy {
        sim.fields.prim.pre_field().expect("prim.pre")
    } else {
        &sim.fields.cons.den // iso geo-source reads cs^2*rho (there is no prim.pre); pass a dummy.
    };
    dispatch_named(
        sim,
        pre_bind,
        source_weight,
        0,
        &gname,
        &sim.geom.interior,
        &[],
        &gscalars,
    );

    // the cell-B induction-flux predictor for the out-of-plane (non-CT) magnetic components: By,Bz in
    // 1.5D and Bz in 2.5D (curvilinear: Bphi) have no staggered face to curl and are cell-centered
    // conserved variables evolved here by the induction-flux divergence. the in-plane
    // components are re-derived by `bcell_from_bface` and are not touched by the predictor — flux-
    // evolving them would poison the FOFC/c2p recoverability probe now that the magnetic-energy patch
    // is gone. a fully-gridded chart (D == DOF, i.e. 3D) has no
    // out-of-plane component, so the predictor is a no-op and is not dispatched. forward-Euler (0,1)
    // steps bcell; SSP-RK2 (1/2,1/2) combines with bcell_n (both guaranteed by the assert above). the
    // predictor is always the rmhd_* kernel (Faraday induction is regime-agnostic); its name carries
    // the same geometry/spacetime slug `sfx` as the gas stage. bound by manifest.
    if D < DOF {
        let bname = if is_euler {
            format!("rmhd_bcell_godunov_euler{sfx}_{D}d")
        } else {
            format!("rmhd_bcell_godunov_rk2{sfx}_{D}d")
        };
        let bscalars = scalars_for(&bname, &scalar);
        dispatch_named(
            sim,
            &sim.fields.cons.den,
            None,
            0,
            &bname,
            &sim.geom.interior,
            &[],
            &bscalars,
        );
    }
}
