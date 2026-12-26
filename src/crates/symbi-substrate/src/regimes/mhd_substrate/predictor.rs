// =============================================================================
// predictor.rs
//
// combine predictor and corrector edge fields for the constrained transport update.
//
// usage:
//   save_predictor_emf(sim);
// =============================================================================

use super::stage::{fused_avg_buffers, fused_save_buffers};
use super::{
    apply_resistive_emf, bcell_from_bface, body_resistive_emf, ct_curl, ct_edges,
    derive_pole_faces, field_layout, fofc_copy_fields,
};
use symbi_algebra::OrderedNumeric;
use symbi_aot::{Buf, KernelInvocation};
use symbi_carrier::Scalar;
use symbi_exec::engine::resolve_baked;
use symbi_grid::Field;
use symbi_sim::state::FieldStore;
use symbi_xpu::MemorySpace;

/// the device kernels that save and time-average the RK2 predictor edge EMF on a grid with grid
/// axes `axes`, as (save, average); none on a grid with no constrained-transport edge (1.5D, where
/// the out-of-plane field rides the induction flux and the in-plane field holds its initial value).
/// the save and the average act edge by edge, so on an empty edge set both are the identity, the
/// same empty fold the host branch runs
pub fn predictor_emf_kernels<const D: usize>(axes: &[usize]) -> Option<(String, String)> {
    if ct_edges::<D>(axes).is_empty() {
        return None;
    }
    Some((
        format!("rmhd_save_efield_{D}d"),
        format!("rmhd_average_efield_{D}d"),
    ))
}

/// the accepted predictor EMF: `efield_n <- efield`, the first term of the RK2 average
/// `B^{n+1} = B^n - dt/2 curl(E_1 + E_2)`. it must be the EMF the predictor faces were curled
/// from, so the predictor's redo saves again after it splices. device uses the pointwise copy
/// kernel, host the fused memcpy; both loop the complex's edges.
pub(crate) fn save_predictor_emf<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    let edges = ct_edges::<D>(&sim.geom.axes);
    let Some((sname, _)) = predictor_emf_kernels::<D>(&sim.geom.axes) else {
        return;
    };
    if Mem::IS_DEVICE_ACCESSIBLE {
        let launch = resolve_baked::<Sc, Mem>(&sname);
        for e in &edges {
            let (l, ext, _) = field_layout(&mhd.efield[e.slot]);
            let inv = KernelInvocation {
                buffers: vec![
                    Buf {
                        handle: unsafe { symbi_exec::policy::bind_input(&mhd.efield[e.slot]) },
                        lo: &l,
                        extent: &ext,
                    },
                    Buf {
                        handle: unsafe { symbi_exec::policy::bind_output(&mhd.efield_n[e.slot]) },
                        lo: &l,
                        extent: &ext,
                    },
                ],
                grid: &ext,
                dom_lo: &l,
                ints: &[],
                scalars: &[],
            };
            launch(inv);
        }
    } else {
        let pairs: Vec<_> = edges
            .iter()
            .map(|e| (&mhd.efield[e.slot], &mhd.efield_n[e.slot]))
            .collect();
        fused_save_buffers(&pairs);
    }
}

/// the RK2 time average on every edge: `efield <- 1/2 (efield + efield_n)`, the corrector-stage
/// EMF with the accepted predictor EMF. applied once to whichever stage EMF `efield` holds.
pub(crate) fn average_with_predictor_emf<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    let edges = ct_edges::<D>(&sim.geom.axes);
    let Some((_, aname)) = predictor_emf_kernels::<D>(&sim.geom.axes) else {
        return;
    };
    if Mem::IS_DEVICE_ACCESSIBLE {
        let launch = resolve_baked::<Sc, Mem>(&aname);
        for e in &edges {
            let (l, ext, _) = field_layout(&mhd.efield[e.slot]);
            let inv = KernelInvocation {
                buffers: vec![
                    Buf {
                        handle: unsafe { symbi_exec::policy::bind_input(&mhd.efield_n[e.slot]) },
                        lo: &l,
                        extent: &ext,
                    },
                    Buf {
                        handle: unsafe { symbi_exec::policy::bind_output(&mhd.efield[e.slot]) },
                        lo: &l,
                        extent: &ext,
                    },
                ],
                grid: &ext,
                dom_lo: &l,
                ints: &[],
                scalars: &[],
            };
            launch(inv);
        }
    } else {
        let pairs: Vec<_> = edges
            .iter()
            .map(|e| (&mhd.efield[e.slot], &mhd.efield_n[e.slot]))
            .collect();
        fused_avg_buffers(&pairs);
    }
}

/// the stage's complete edge EMF: the ideal EMF of its sweep plus the ohmic `eta * J` and the
/// body-localized `eta * chi * J`, the current taken from the live faces, which hold the stage
/// input here (B^n in the predictor and the forward-Euler stage, B* in the corrector); the RK2
/// corrector then time-averages it with the saved predictor EMF. `eta * J` carries the resistive
/// diffusion `eta * lap(B)` through the same curl, div-B-clean; chart routing (cartesian
/// 2.5D/3D, cyl r-z/r-phi, sph r-theta, 3D sph/cyl) lives in apply_resistive_emf, which refuses
/// any chart without an adjoint-verified resistive curl. ohmic heating is automatic and
/// energy-conserving: nrg is the total energy, and `bcell_from_bface` reconciles it with the
/// resistively-decayed B, so the dissipated 1/2 B^2 becomes internal energy to machine precision.
/// the edges on a coordinate axis are reconciled between this and `curl_stage_emf`.
pub(crate) fn complete_stage_emf<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    stage: u8,
    eta: f64,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    if eta > 0.0 {
        apply_resistive_emf::<D, DOF, Mem, Sc>(sim, eta);
    }
    body_resistive_emf::<D, DOF, Mem, Sc>(sim);
    if stage == 2 {
        average_with_predictor_emf(sim);
    }
}

/// the CT update from the stage's complete (reconciled) edge EMF, one code path for every D,
/// driven by the `StaggerComplex` table:
///   RK2 predictor  save the EMF as the history, anchor B^n in bface_n (also the FOFC anchor),
///                  curl to B* = B^n - dt curl(E^n); the corrector's godunov then evaluates
///                  E* = E(B*), so the averaged EMF is a true midpoint
///   RK2 corrector  restore the anchor B^n the predictor saved, curl the averaged EMF once from it
///   forward Euler  anchor B^n in bface_n (the FOFC redo anchor), curl directly
/// then the pole faces of a store holding its rings whole, and the face->cell B interpolation with the 1/2|B|^2 magnetic-energy correction.
pub(crate) fn curl_stage_emf<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    has_energy: bool,
    dt: f64,
    stage: u8,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    if stage == 1 {
        save_predictor_emf(sim);
    }
    let pairs: Vec<(&Field<Sc, D, Mem>, &Field<Sc, D, Mem>)> = if stage == 2 {
        (0..D).map(|d| (&mhd.bface_n[d], &mhd.bface[d])).collect()
    } else {
        (0..D).map(|d| (&mhd.bface[d], &mhd.bface_n[d])).collect()
    };
    fofc_copy_fields(&pairs);
    ct_curl::<D, DOF, Mem, Sc>(sim, dt);
    derive_pole_faces(sim);
    bcell_from_bface::<D, DOF, Mem, Sc>(sim, has_energy);
}
