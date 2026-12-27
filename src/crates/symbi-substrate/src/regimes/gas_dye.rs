// =============================================================================
// gas_dye.rs
//
// select cellwise gas and dye launches. recovery covers the interior, while
// the step-start copy includes ghosts. calibration writes to disposable fields.
// usage:
//   kernels.prepare_snapshot(&sim, &mut plans, rounds)?;
// =============================================================================

use std::borrow::Cow;
use std::num::NonZeroUsize;
use std::time::Instant;

use symbi_algebra::{Domain, OrderedNumeric};
use symbi_carrier::Scalar;
use symbi_exec::fusion::select;
use symbi_exec::plan::{Choice, HostPlan, HostPlans};
use symbi_geometry::Geometry;
use symbi_grid::Field;
use symbi_ir::{FieldRef, ScalarRef, StateSlot};
use symbi_sim::state::FieldStore;
use symbi_xpu::{HostMemory, MemoryStorage};

use super::substrate_kernels::{
    ScalarBind, bind_manifest, dispatch_fields_each, dispatch_named, kernel_bindings, resolve_path,
    scalars_for,
};

#[derive(Clone, Copy)]
pub(super) enum Operation {
    Recover { gamma: f64 },
    HoldAdiabatic,
    HoldIsothermal,
}

impl Operation {
    pub(super) fn candidate(self) -> &'static str {
        match self {
            Self::Recover { .. } => "adiabatic_dye_c2p_2d",
            Self::HoldAdiabatic => "adiabatic_dye_snapshot_2d",
            Self::HoldIsothermal => "iso_dye_snapshot_2d",
        }
    }

    fn domain<const D: usize, const DOF: usize, Mem: MemoryStorage, Sc: Scalar + OrderedNumeric>(
        self,
        sim: &FieldStore<D, DOF, Mem, Sc>,
    ) -> &Domain<D> {
        match self {
            Self::Recover { .. } => &sim.geom.interior,
            Self::HoldAdiabatic | Self::HoldIsothermal => &sim.geom.allocated,
        }
    }

    pub(super) fn prepare<Sc: Scalar + OrderedNumeric>(
        self,
        slot: &mut Option<HostPlan<2>>,
        sim: &FieldStore<2, 2, HostMemory, Sc>,
        plans: &mut HostPlans<2>,
        rounds: NonZeroUsize,
    ) -> symbi_xpu::Result<Choice> {
        *slot = None;
        if sim.geom.coords != Geometry::Cartesian
            || !sim.has_passive_scalar()
            || !symbi_aot::kernel_exists(self.candidate())
        {
            return Ok(Choice::Separate);
        }
        let plan = plans.prepare::<Sc, _>(
            self.candidate(),
            &sim.geom.allocated,
            self.domain(sim),
            || self.calibrate(sim, rounds),
        )?;
        *slot = Some(plan);
        Ok(plan.choice())
    }

    pub(super) fn launches<
        const D: usize,
        const DOF: usize,
        Mem: MemoryStorage,
        Sc: Scalar + OrderedNumeric,
    >(
        self,
        sim: &FieldStore<D, DOF, Mem, Sc>,
        plan: Option<&HostPlan<D>>,
    ) -> Launches {
        if let Some(plan) = plan
            && D == 2
            && DOF == 2
            && sim.geom.coords == Geometry::Cartesian
            && sim.has_passive_scalar()
            && plan.fused_kernel::<Sc>(&sim.geom.allocated, self.domain(sim))
                == Some(self.candidate())
        {
            return self.fused();
        }
        let suffix = symbi_discretize::kernel_slug::newtonian_lift_suffix(sim.geom.coords, DOF, D);
        let (gas, dye) = match self {
            Self::Recover { .. } => ("adiabatic_c2p", "chi_c2p"),
            Self::HoldAdiabatic => ("adiabatic_snapshot", "chi_snapshot"),
            Self::HoldIsothermal => ("iso_snapshot", "chi_snapshot"),
        };
        Launches {
            operation: self,
            gas: Cow::Owned(format!("{gas}{suffix}_{D}d")),
            dye: sim.has_passive_scalar().then(|| format!("{dye}_{D}d")),
        }
    }

    fn fused(self) -> Launches {
        Launches {
            operation: self,
            gas: Cow::Borrowed(self.candidate()),
            dye: None,
        }
    }

    fn calibrate<Sc: Scalar + OrderedNumeric>(
        self,
        sim: &FieldStore<2, 2, HostMemory, Sc>,

        rounds: NonZeroUsize,
    ) -> symbi_xpu::Result<Choice> {
        let candidate = self.candidate();
        let separate = self.launches(sim, None);
        for name in [
            candidate,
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
                    "gas and dye calibration requires read-only conserved inputs and write-only outputs"
                );
            }
        }
        let mut scratch = Vec::new();
        for &(field, written) in kernel_bindings(candidate).iter() {
            if written {
                scratch.push((field, Field::zeros(&sim.geom.allocated)?));
            }
        }
        let run = |choice| {
            let pair = match choice {
                Choice::Separate => self.launches(sim, None),
                Choice::Fused => self.fused(),
            };
            pair.launch(|name, scalars| {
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
                            .expect("gas and dye scratch")
                            .1
                    }
                });
                dispatch_fields_each(name, self.domain(sim), &inputs, &outputs, &[], scalars);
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
}

pub(super) struct Launches {
    operation: Operation,
    gas: Cow<'static, str>,
    dye: Option<String>,
}

impl Launches {
    pub(super) fn names(&self) -> impl Iterator<Item = &str> {
        std::iter::once(self.gas.as_ref()).chain(self.dye.as_deref())
    }

    fn launch<Sc: Scalar + OrderedNumeric>(&self, mut dispatch: impl FnMut(&str, &[Sc])) {
        match self.operation {
            Operation::Recover { gamma } => {
                let scalars = scalars_for(&self.gas, |bind| match bind {
                    ScalarBind::Ref(ScalarRef::Gamma) => Sc::from_f64(gamma),
                    other => panic!("adiabatic c2p: unexpected scalar {other:?}"),
                });
                dispatch(&self.gas, &scalars);
            }
            Operation::HoldAdiabatic | Operation::HoldIsothermal => dispatch(&self.gas, &[]),
        }
        if let Some(name) = &self.dye {
            dispatch(name, &[]);
        }
    }

    pub(super) fn run<
        const D: usize,
        const DOF: usize,
        Mem: MemoryStorage,
        Sc: Scalar + OrderedNumeric,
    >(
        &self,
        sim: &FieldStore<D, DOF, Mem, Sc>,
        pre: &Field<Sc, D, Mem>,
    ) {
        let status = match self.operation {
            Operation::Recover { .. } => {
                sim.mark_primitives_recovered();
                Some(&sim.fields.c2p_error)
            }
            Operation::HoldAdiabatic | Operation::HoldIsothermal => None,
        };
        self.launch(|name, scalars| {
            dispatch_named(
                sim,
                pre,
                status,
                0,
                name,
                self.operation.domain(sim),
                &[],
                scalars,
            );
        });
    }
}
