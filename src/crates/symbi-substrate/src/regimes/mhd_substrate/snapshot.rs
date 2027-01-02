// =============================================================================
// snapshot.rs
//
// save and restore field buffers at step and stage boundaries.
//
// usage:
//   snapshot_retry(sim);
// =============================================================================

use super::stage::fused_save_buffers;
use super::{alloc_layout, exec_layout, field_layout};
use crate::regimes::substrate_kernels::dispatch_named;
use symbi_algebra::OrderedNumeric;
use symbi_aot::{Buf, KernelInvocation};
use symbi_carrier::Scalar;
use symbi_exec::engine::resolve_baked;
use symbi_grid::Field;
use symbi_sim::state::FieldStore;
use symbi_xpu::{MemorySpace, MemoryStorage};

/// snapshot the ssp step-entry state used by the scheme's convex combination.
pub(crate) fn snapshot<'s, const D: usize, const DOF: usize, Mem, Sc>(
    sim: &'s FieldStore<D, DOF, Mem, Sc>,
    has_energy: bool,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let (alo, aext, _) = alloc_layout(&sim.geom.allocated);
    let (grid, dlo) = exec_layout(&sim.geom.allocated);

    let inb = |f: &'s Field<Sc, D, Mem>| Buf {
        // safety: the stage retains this read-only field for the launch and writes a separate
        // bank.
        handle: unsafe { symbi_exec::policy::bind_input(f) },
        lo: &alo,
        extent: &aext,
    };
    let outb = |f: &'s Field<Sc, D, Mem>| Buf {
        // safety: the destination bank is distinct from each input and this stage owns its writes
        // until completion.
        handle: unsafe { symbi_exec::policy::bind_output(f) },
        lo: &alo,
        extent: &aext,
    };
    // the gas snapshot binds by manifest: cons.{den,mom,(nrg)} reads -> u_n.{den,mom,(nrg)}
    // writes (State{Cons}/State{UN}). no hand-ordered list; reads no prim.pre (dummy override).
    let sname = if has_energy {
        format!("rmhd_snapshot_{D}d")
    } else {
        format!("imhd_snapshot_{D}d")
    };
    dispatch_named(
        sim,
        &sim.fields.cons.den,
        None,
        0,
        &sname,
        &sim.geom.allocated,
        &[],
        &[],
    );

    // the scalar riding the conserved vector (the dual-energy entropy) joins the step-start state
    if let (Some(live), Some(kept)) = (sim.fields.cons.chi_field(), sim.workspace.u_n.chi_field()) {
        fused_save_buffers(&[(live, kept)]);
    }
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    if Mem::IS_DEVICE_ACCESSIBLE {
        // device path: a pointwise GPU copy avoids the unified-pointer page-migration that a
        // host memcpy triggers (Tier 2A). the copy kernel's index ABI is per-D, so launch the
        // _{D}d instance (a 3d copy on a 2d/1d field reads a garbage stride -> illegal access).
        let sname = format!("rmhd_save_efield_{D}d");
        let launch = resolve_baked::<Sc, Mem>(&sname);
        for c in 0..DOF {
            let b_inv = KernelInvocation {
                buffers: vec![inb(&mhd.bcell[c]), outb(&mhd.bcell_n[c])],
                grid: &grid,
                dom_lo: &dlo,
                ints: &[],
                scalars: &[],
            };
            launch(b_inv);
        }
    } else {
        let pairs: Vec<_> = (0..DOF).map(|c| (&mhd.bcell[c], &mhd.bcell_n[c])).collect();
        fused_save_buffers(&pairs);
    }
}

/// the `(live, saved)` field pairing of the step-entry rollback snapshot: the gas conserved
/// vector plus both magnetic representations. rolling `bface` back exactly is what keeps
/// `div(B) = 0` across a rejection — the replay re-curls from the step-entry face field rather
/// than compounding the rejected curl. empty where the regime cannot reject a step, in which
/// case the snapshot storage was never allocated.
fn step_snapshot_pairs<'a, const D: usize, const DOF: usize, Mem, Sc>(
    sim: &'a FieldStore<D, DOF, Mem, Sc>,
) -> Vec<(&'a Field<Sc, D, Mem>, &'a Field<Sc, D, Mem>)>
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    let Some(mhd) = sim.fields.mhd.as_ref() else {
        return Vec::new();
    };
    let Some(saved) = mhd.step_snapshot.as_ref() else {
        return Vec::new();
    };
    let cons = &sim.fields.cons;
    let mut pairs = vec![(&cons.den, &saved.cons.den)];
    for cc in 0..DOF {
        pairs.push((&cons.mom[cc], &saved.cons.mom[cc]));
    }
    if let Some(live) = cons.nrg_field() {
        pairs.push((
            live,
            saved
                .cons
                .nrg_field()
                .expect("the rollback snapshot carries the energy slot"),
        ));
    }
    if let Some(live) = cons.chi_field() {
        pairs.push((
            live,
            saved
                .cons
                .chi_field()
                .expect("the rollback snapshot carries the passive-scalar slot"),
        ));
    }
    for cc in 0..DOF {
        pairs.push((&mhd.bcell[cc], &saved.bcell[cc]));
    }
    for dd in 0..D {
        pairs.push((&mhd.bface[dd], &saved.bface[dd]));
    }
    pairs
}

/// save the step-entry state a rejected step is replayed from. a no-op for the regimes that
/// accept every step and therefore carry no snapshot storage.
pub(crate) fn snapshot_retry<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    fofc_copy_fields(&step_snapshot_pairs(sim));
}

/// restore the step-entry gas + magnetic state after a rejected explicit step.
pub(crate) fn restore_step<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let pairs: Vec<_> = step_snapshot_pairs(sim)
        .into_iter()
        .map(|(live, saved)| (saved, live))
        .collect();
    assert!(
        !pairs.is_empty(),
        "a step was rejected on a regime that carries no step-entry rollback snapshot: the \
         replay would restart from the rejected state"
    );
    fofc_copy_fields(&pairs);
}

/// snapshot the stage-input gas conserved (den, mom, [nrg]) into `u_stage`, the
/// pre-godunov state the additive `source_apply` evaluates `S` at, the same state the fused
/// path evaluates it at. gas-only: B is not a source target, so bcell is not
/// captured here. mirrors `snapshot` (which targets u_n) but writes u_stage.
pub(crate) fn snapshot_stage<'s, const D: usize, const DOF: usize, Mem, Sc>(
    sim: &'s FieldStore<D, DOF, Mem, Sc>,
    has_energy: bool,
) where
    Mem: MemorySpace + Sync,
    Sc: Scalar + OrderedNumeric,
{
    let (alo, aext, _) = alloc_layout(&sim.geom.allocated);
    let (grid, dlo) = exec_layout(&sim.geom.allocated);
    let inb = |f: &'s Field<Sc, D, Mem>| Buf {
        // safety: the stage retains this read-only field for the launch and writes a separate
        // bank.
        handle: unsafe { symbi_exec::policy::bind_input(f) },
        lo: &alo,
        extent: &aext,
    };
    let outb = |f: &'s Field<Sc, D, Mem>| Buf {
        // safety: the destination bank is distinct from each input and this stage owns its writes
        // until completion.
        handle: unsafe { symbi_exec::policy::bind_output(f) },
        lo: &alo,
        extent: &aext,
    };

    let u = &sim.workspace.u_stage;
    let mut pairs: Vec<(&Field<Sc, D, Mem>, &Field<Sc, D, Mem>)> =
        vec![(&sim.fields.cons.den, &u.den)];
    for k in 0..DOF {
        pairs.push((&sim.fields.cons.mom[k], &u.mom[k]));
    }
    if has_energy {
        pairs.push((
            sim.fields
                .cons
                .nrg_field()
                .expect("MHD with energy requires cons.nrg"),
            u.nrg_field().expect("u_stage with energy requires nrg"),
        ));
    }
    if let (Some(live), Some(kept)) = (sim.fields.cons.chi_field(), u.chi_field()) {
        pairs.push((live, kept));
    }
    // the stage-input cell B -> bcell_stage: the face-based FOFC CT redo restores bcell from it so
    // the recomputed edge EMF reads the stage-input field and the cell-B predictor combines from the
    // correct base (the DOF-vector cell B lives on the same allocated domain as the gas cons).
    let mhd = sim.fields.mhd.as_ref().expect("MHD requires mhd fields");
    for k in 0..DOF {
        pairs.push((&mhd.bcell[k], &mhd.bcell_stage[k]));
    }

    if Mem::IS_DEVICE_ACCESSIBLE {
        let sname = format!("rmhd_save_efield_{D}d");
        let launch = resolve_baked::<Sc, Mem>(&sname);
        for (src, dst) in &pairs {
            let inv = KernelInvocation {
                buffers: vec![inb(src), outb(dst)],
                grid: &grid,
                dom_lo: &dlo,
                ints: &[],
                scalars: &[],
            };
            launch(inv);
        }
    } else {
        fused_save_buffers(&pairs);
    }
}

/// copy a list of (src, dst) field pairs (host memcpy / device pointwise-copy), each by its own
/// layout — so it serves cell-centered (bcell/bflux) and staggered (bface/efield) fields.
pub(crate) fn fofc_copy_fields<const D: usize, Sc, Mem>(
    pairs: &[(&Field<Sc, D, Mem>, &Field<Sc, D, Mem>)],
) where
    Sc: Scalar + OrderedNumeric,
    Mem: MemoryStorage,
{
    if Mem::IS_DEVICE_ACCESSIBLE {
        let sname = format!("rmhd_save_efield_{D}d");
        let launch = resolve_baked::<Sc, Mem>(&sname);
        for (src, dst) in pairs {
            let (l, ext, _) = field_layout(*src);
            let inv = KernelInvocation {
                buffers: vec![
                    Buf {
                        // safety: the stage retains this read-only field for the launch and writes
                        // a separate bank.
                        handle: unsafe { symbi_exec::policy::bind_input(*src) },
                        lo: &l,
                        extent: &ext,
                    },
                    Buf {
                        // safety: the destination bank is distinct from each input and this stage
                        // owns its writes until completion.
                        handle: unsafe { symbi_exec::policy::bind_output(*dst) },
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
        fused_save_buffers(pairs);
    }
}
