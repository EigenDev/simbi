// =============================================================================
// predictor.rs
//
// accumulate accepted edge fields with the gas stage weights. the curl
// always starts from the step-entry faces.
//
// usage:
//   complete_stage_emf(sim, args.ac, eta);
//   curl_stage_emf(sim, has_energy, args);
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

/// pointwise edge history kernels for the active edges of this grid.
pub fn predictor_emf_kernels<const D: usize>(axes: &[usize]) -> Option<(String, String)> {
    if ct_edges::<D>(axes).is_empty() {
        return None;
    }
    Some((
        format!("rmhd_save_efield_{D}d"),
        format!("rmhd_average_efield_{D}d"),
    ))
}

/// copy the accepted integral to the history read by the following stage.
pub(crate) fn save_stage_emf<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    let edges = ct_edges::<D>(&sim.geom.axes);
    if Mem::IS_DEVICE_ACCESSIBLE {
        let Some((sname, _)) = predictor_emf_kernels::<D>(&sim.geom.axes) else {
            return;
        };
        let launch = resolve_baked::<Sc, Mem>(&sname);
        for e in &edges {
            let (l, ext, _) = field_layout(&mhd.efield[e.slot]);
            let inv = KernelInvocation {
                buffers: vec![
                    Buf {
                        // safety: the stage retains this read-only field for the launch and writes
                        // a separate bank.
                        handle: unsafe { symbi_exec::policy::bind_input(&mhd.efield[e.slot]) },
                        lo: &l,
                        extent: &ext,
                    },
                    Buf {
                        // safety: the destination bank is distinct from each input and this stage
                        // owns its writes until completion.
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

/// for B_i = B_n - dt curl(W_i), the Shu-Osher update gives
/// W_i = ac_i (E_i + W_prev). the first row starts a fresh history.
pub(crate) fn accumulate_emf<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    ac: f64,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    if ac == 1.0 {
        return;
    }
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    let edges = ct_edges::<D>(&sim.geom.axes);
    let weight = Sc::from_f64(ac);
    if Mem::IS_DEVICE_ACCESSIBLE {
        let Some((_, aname)) = predictor_emf_kernels::<D>(&sim.geom.axes) else {
            return;
        };
        let launch = resolve_baked::<Sc, Mem>(&aname);
        for e in &edges {
            let (l, ext, _) = field_layout(&mhd.efield[e.slot]);
            let inv = KernelInvocation {
                buffers: vec![
                    Buf {
                        // safety: the stage retains this read-only field for the launch and writes
                        // a separate bank.
                        handle: unsafe { symbi_exec::policy::bind_input(&mhd.efield_n[e.slot]) },
                        lo: &l,
                        extent: &ext,
                    },
                    Buf {
                        // safety: the destination bank is distinct from each input and this stage
                        // owns its writes until completion.
                        handle: unsafe { symbi_exec::policy::bind_output(&mhd.efield[e.slot]) },
                        lo: &l,
                        extent: &ext,
                    },
                ],
                grid: &ext,
                dom_lo: &l,
                ints: &[],
                scalars: &[weight],
            };
            launch(inv);
        }
    } else {
        let pairs: Vec<_> = edges
            .iter()
            .map(|e| (&mhd.efield[e.slot], &mhd.efield_n[e.slot]))
            .collect();
        fused_avg_buffers(&pairs, weight);
    }
}

/// the ideal and resistive contributions use the same stage-entry faces.
pub(crate) fn complete_stage_emf<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    ac: f64,
    eta: f64,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    if eta > 0.0 {
        apply_resistive_emf::<D, DOF, Mem, Sc>(sim, eta);
    }
    body_resistive_emf::<D, DOF, Mem, Sc>(sim);
    accumulate_emf(sim, ac);
}

/// save the anchor once per attempt, then restore it for each later curl.
pub(crate) fn curl_stage_emf<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    has_energy: bool,
    args: symbi_sim::stage::StageArgs,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    let pairs: Vec<(&Field<Sc, D, Mem>, &Field<Sc, D, Mem>)> = if args.stage > 0 {
        (0..D).map(|d| (&mhd.bface_n[d], &mhd.bface[d])).collect()
    } else {
        (0..D).map(|d| (&mhd.bface[d], &mhd.bface_n[d])).collect()
    };
    fofc_copy_fields(&pairs);
    ct_curl::<D, DOF, Mem, Sc>(sim, args.dt);
    derive_pole_faces(sim);
    bcell_from_bface::<D, DOF, Mem, Sc>(sim, has_energy);
}
