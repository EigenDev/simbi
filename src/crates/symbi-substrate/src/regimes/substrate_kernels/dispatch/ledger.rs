// =============================================================================
// ledger.rs
//
// reduce cell ledger fields over the requested domain.
//
// usage:
//   ledger_reduce(sim, scratch, channel, domain, target, sign, op);
// =============================================================================

use super::super::binding::{bind_by_manifest, free_payload, resolve_path};
use super::super::params::{ScalarBind, body_scalar, geom_scalar, kernel_geom, scalars_for};
use super::cfl::gas_plane_suffix;
use super::dispatch_named;
use symbi_algebra::{Domain, OrderedNumeric};
use symbi_carrier::Scalar;
use symbi_grid::Field;
use symbi_ir::{FieldBind, ScalarRef};
use symbi_sim::state::FieldStore;
use symbi_xpu::MemoryStorage;

/// how a ledger channel's integrand reduces over its domain
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LedgerReduce {
    /// the exact sum, the same for every visit order and memory
    Sum,
    /// the minimum, exact in any order
    Min,
}

/// one conservation-ledger channel (`symbi_discretize::ledger_gv`) on the axisymmetric plane with
/// the azimuthal velocity: its integrand into `scratch` over `domain`, then the reduction where the
/// data lives. `target` binds the locate channels' value and `sign` the wall's outward sign
pub fn ledger_reduce<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    scratch: &Field<Sc, D, Mem>,
    channel: symbi_discretize::LedgerChannel,
    domain: &Domain<D>,
    target: f64,
    sign: f64,
    op: LedgerReduce,
) -> f64
where
    Mem: MemoryStorage + Sync,
    Sc: Scalar + OrderedNumeric,
{
    use symbi_discretize::LedgerChannel as C;
    let name = format!(
        "{}{}_{D}d",
        channel.stem(),
        gas_plane_suffix(&sim.geom, DOF)
    );
    let g = &sim.geom;
    let (x_lo, dx) = kernel_geom(&g.x_lo, &g.dx, &g.maps, g.coords, 1.0);
    let bodies = sim.immersed.as_ref().map(|im| &im.bodies);
    let scalars = scalars_for(&name, |bind| {
        Sc::from_f64(match bind {
            ScalarBind::Spec(s) => match &**s {
                "ledger_target" => target,
                "outward_sign" => sign,
                other => panic!("ledger kernel '{name}': unexpected scalar {other}"),
            },
            ScalarBind::Ref(ScalarRef::Body { idx, field }) => {
                body_scalar::<D>(bodies, *idx, *field)
            }
            ScalarBind::Ref(sref) => geom_scalar(&x_lo, &dx, &g.maps, &g.index_offset, *sref)
                .unwrap_or_else(|| panic!("ledger kernel '{name}': unexpected scalar {sref:?}")),
        })
    });
    let axis = match channel {
        C::WallMass { axis }
        | C::WallMassIn { axis }
        | C::WallEnergy { axis }
        | C::WallPotential { axis }
        | C::WallAngular { axis } => axis,
        _ => 0,
    };
    dispatch_named(
        sim,
        &sim.fields.cons.den,
        Some(scratch),
        axis,
        &name,
        domain,
        &[],
        &scalars,
    );
    symbi_exec::engine::device_sync::<Mem>();
    match op {
        LedgerReduce::Sum => symbi_exec::engine::field_sum_exact(scratch, domain).value(),
        LedgerReduce::Min => {
            symbi_exec::engine::field_reduce(scratch, domain, symbi_ir::emit::ReductionOp::Min)
        }
    }
}

/// one batch of conservation-ledger channels (`symbi_discretize::ledger_batch_gv`) on the
/// axisymmetric plane with the azimuthal velocity: every channel's integrand over `domain` into
/// `slots[k]`, the scratch field of the batch's slot `lb_{k}`, in one launch. the launch enters the
/// same in-order queue as the reductions that read the slots, so the reductions' own
/// synchronization orders the host read after it. `targets` binds the locate channels' values and
/// `sign` the wall's outward sign
pub fn ledger_batch_dispatch<const D: usize, const DOF: usize, Mem, Sc>(
    sim: &FieldStore<D, DOF, Mem, Sc>,
    slots: &[Field<Sc, D, Mem>],
    batch: symbi_discretize::LedgerBatch,
    domain: &Domain<D>,
    targets: [f64; 2],
    sign: f64,
) where
    Mem: MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    use symbi_discretize::LedgerBatch as B;
    let name = format!("{}{}_{D}d", batch.stem(), gas_plane_suffix(&sim.geom, DOF));
    let g = &sim.geom;
    let (x_lo, dx) = kernel_geom(&g.x_lo, &g.dx, &g.maps, g.coords, 1.0);
    let bodies = sim.immersed.as_ref().map(|im| &im.bodies);
    let scalars = scalars_for(&name, |bind| {
        Sc::from_f64(match bind {
            ScalarBind::Spec(s) => match &**s {
                "ledger_target_density" => targets[0],
                "ledger_target_specific" => targets[1],
                "outward_sign" => sign,
                other => panic!("ledger kernel '{name}': unexpected scalar {other}"),
            },
            ScalarBind::Ref(ScalarRef::Body { idx, field }) => {
                body_scalar::<D>(bodies, *idx, *field)
            }
            ScalarBind::Ref(sref) => geom_scalar(&x_lo, &dx, &g.maps, &g.index_offset, *sref)
                .unwrap_or_else(|| panic!("ledger kernel '{name}': unexpected scalar {sref:?}")),
        })
    });
    let axis = match batch {
        B::Wall { axis, .. } => axis,
        _ => 0,
    };
    assert!(
        slots.len() >= batch.channels().len(),
        "ledger kernel '{name}': {} slots for {} channels",
        slots.len(),
        batch.channels().len()
    );
    let (inputs, outputs) = bind_by_manifest(&name, |b| match b {
        FieldBind::Ref(fref) => resolve_path(sim, Some(&sim.fields.cons.den), None, axis, *fref),
        other => {
            let slot = free_payload("ledger batch", other);
            let k: usize = slot
                .strip_prefix("lb_")
                .and_then(|k| k.parse().ok())
                .unwrap_or_else(|| {
                    panic!("ledger kernel '{name}': unknown manifest slot '{slot}'")
                });
            &slots[k]
        }
    });
    super::super::exec::dispatch_fields_each::<Sc, Mem, D>(
        &name,
        domain,
        &inputs,
        &outputs,
        &[],
        &scalars,
    );
}
