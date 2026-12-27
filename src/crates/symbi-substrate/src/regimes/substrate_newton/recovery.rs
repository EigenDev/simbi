// =============================================================================
// recovery.rs
//
// select gas and dye recovery for one interior. calibration reads the seeded
// conserved fields and directs every write to a disposable field.
// usage:
//   kernels.prepare_recovery(&sim, &mut plans, rounds)?;
// =============================================================================

use std::borrow::Cow;
use std::num::NonZeroUsize;
use std::time::Instant;

use symbi_exec::fusion::select;
use symbi_exec::plan::{Choice, HostPlan, HostPlans};
use symbi_geometry::Geometry;
use symbi_ir::{FieldRef, StateSlot};
use symbi_sim::stage::{FieldSet, PhaseKind};
use symbi_sim::stage_readiness::{Part, StageInput, Version};
use symbi_xpu::HostMemory;

use super::{
    AdiabaticSubstrateKernelSet, Field, FieldStore, MemoryStorage, OrderedNumeric, Scalar,
    ScalarBind, ScalarRef, dispatch_named, scalars_for,
};
use crate::regimes::substrate_kernels::{
    bind_manifest, dispatch_fields_each, kernel_bindings, resolve_path,
};

const FUSED: &str = "adiabatic_dye_c2p_2d";

pub(super) struct Recovery {
    gas: Cow<'static, str>,
    dye: Option<String>,
}

impl Recovery {
    fn separate<
        Mem: MemoryStorage,
        Sc: Scalar + OrderedNumeric,
        const D: usize,
        const DOF: usize,
    >(
        sim: &FieldStore<D, DOF, Mem, Sc>,
    ) -> Self {
        let suffix = symbi_discretize::kernel_slug::newtonian_lift_suffix(sim.geom.coords, DOF, D);
        Self {
            gas: Cow::Owned(format!("adiabatic_c2p{suffix}_{D}d")),
            dye: sim.has_passive_scalar().then(|| format!("chi_c2p_{D}d")),
        }
    }

    fn fused() -> Self {
        Self {
            gas: Cow::Borrowed(FUSED),
            dye: None,
        }
    }

    pub(super) fn for_store<
        Mem: MemoryStorage,
        Sc: Scalar + OrderedNumeric,
        const D: usize,
        const DOF: usize,
    >(
        sim: &FieldStore<D, DOF, Mem, Sc>,
        plan: Option<&HostPlan<D>>,
    ) -> Self {
        if let Some(plan) = plan
            && D == 2
            && DOF == 2
            && sim.geom.coords == Geometry::Cartesian
            && sim.has_passive_scalar()
            && plan.fused_kernel::<Sc>(&sim.geom.allocated, &sim.geom.interior) == Some(FUSED)
        {
            return Self::fused();
        }
        Self::separate(sim)
    }

    pub(super) fn inputs(&self) -> Option<Vec<StageInput>> {
        let conserved = std::iter::once(self.gas.as_ref())
            .chain(self.dye.as_deref())
            .all(|name| {
                kernel_bindings(name).iter().all(|(field, written)| {
                    *written
                        || matches!(
                            field,
                            FieldRef::State {
                                slot: StateSlot::Cons,
                                ..
                            }
                        )
                })
            });
        conserved.then(|| {
            vec![StageInput {
                field: FieldSet::CONS,
                part: Part::Interior,
                version: Version::AfterHook(PhaseKind::C2p),
                reach: 0,
            }]
        })
    }

    fn launch<Sc: Scalar + OrderedNumeric>(
        &self,
        gamma: f64,
        mut dispatch: impl FnMut(&str, &[Sc]),
    ) {
        let scalars = scalars_for(&self.gas, |bind| match bind {
            ScalarBind::Ref(ScalarRef::Gamma) => Sc::from_f64(gamma),
            other => panic!("adiabatic c2p: unexpected scalar {other:?}"),
        });
        dispatch(&self.gas, &scalars);
        if let Some(name) = &self.dye {
            dispatch(name, &[]);
        }
    }

    pub(super) fn run<
        Mem: MemoryStorage,
        Sc: Scalar + OrderedNumeric,
        const D: usize,
        const DOF: usize,
    >(
        &self,
        sim: &FieldStore<D, DOF, Mem, Sc>,
        gamma: f64,
    ) {
        sim.mark_primitives_recovered();
        let pre = sim
            .fields
            .prim
            .pre_field()
            .expect("Newtonian requires prim.pre");
        self.launch(gamma, |name, scalars| {
            dispatch_named(
                sim,
                pre,
                Some(&sim.fields.c2p_error),
                0,
                name,
                &sim.geom.interior,
                &[],
                scalars,
            );
        });
    }
}

impl<Sc: Scalar + OrderedNumeric> AdiabaticSubstrateKernelSet<HostMemory, Sc, 2> {
    /// prepare once before marching. a cache hit attaches the existing decision.
    /// ordinary builds, undyed gas and curvilinear grids retain separate recovery.
    pub fn prepare_recovery(
        &mut self,
        sim: &FieldStore<2, 2, HostMemory, Sc>,
        plans: &mut HostPlans<2>,
        rounds: NonZeroUsize,
    ) -> symbi_xpu::Result<Choice> {
        self.recovery_plan = None;
        if sim.geom.coords != Geometry::Cartesian
            || !sim.has_passive_scalar()
            || !symbi_aot::kernel_exists(FUSED)
        {
            return Ok(Choice::Separate);
        }
        let plan =
            plans.prepare::<Sc, _>(FUSED, &sim.geom.allocated, &sim.geom.interior, || {
                calibrate(sim, self.gamma, rounds)
            })?;
        self.recovery_plan = Some(plan);
        Ok(plan.choice())
    }
}

fn calibrate<Sc: Scalar + OrderedNumeric>(
    sim: &FieldStore<2, 2, HostMemory, Sc>,
    gamma: f64,
    rounds: NonZeroUsize,
) -> symbi_xpu::Result<Choice> {
    // both schedules write the same set of primitive and status fields.
    let separate = Recovery::separate(sim);
    for name in [
        FUSED,
        &separate.gas,
        separate.dye.as_deref().expect("dyed gas"),
    ] {
        for &(field, written) in kernel_bindings(name).iter() {
            assert_eq!(
                written,
                !matches!(
                    field,
                    FieldRef::State {
                        slot: StateSlot::Cons,
                        ..
                    }
                ),
                "recovery calibration requires read-only conserved inputs and write-only outputs"
            );
        }
    }
    let mut scratch = Vec::new();
    for &(field, written) in kernel_bindings(FUSED).iter() {
        if written {
            scratch.push((field, Field::zeros(&sim.geom.allocated)?));
        }
    }
    let run = |choice| {
        let recovery = match choice {
            Choice::Separate => Recovery::separate(sim),
            Choice::Fused => Recovery::fused(),
        };
        recovery.launch(gamma, |name, scalars| {
            let bindings = kernel_bindings(name);
            let (inputs, outputs) = bind_manifest(&bindings, |field| match field {
                FieldRef::State {
                    slot: StateSlot::Cons,
                    ..
                } => resolve_path(sim, None, None, 0, field),
                _ => {
                    &scratch
                        .iter()
                        .find(|(output, _)| *output == field)
                        .expect("recovery scratch")
                        .1
                }
            });
            dispatch_fields_each(name, &sim.geom.interior, &inputs, &outputs, &[], scalars);
        });
    };
    run(Choice::Separate);
    run(Choice::Fused);
    Ok(select(
        Choice::Separate,
        Some(Choice::Fused),
        rounds.get(),
        |choice| {
            let start = Instant::now();
            run(choice);
            start.elapsed()
        },
    ))
}
