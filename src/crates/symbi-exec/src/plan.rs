// =============================================================================
// plan.rs
//
// reuse host fusion choices across stores with matching launch layouts.
// usage:
//   let mut plans = symbi_exec::plan::HostPlans::<2>::default();
// =============================================================================

use std::any::TypeId;
use std::collections::{HashMap, hash_map::Entry};

use symbi_algebra::Domain;

use crate::layout::exec_layout;
use crate::policy::{ExecPolicy, policy_for, pool_of_caller};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Choice {
    Separate,
    Fused,
}

type Window<const D: usize> = ([u32; D], [i32; D]);

/// the layout seen by the CPU kernel, independent of field addresses and domain IDs.
#[derive(Clone, Copy, Debug, Hash, PartialEq, Eq)]
struct Launch<const D: usize> {
    scalar: TypeId,
    allocated: Window<D>,
    interior: Window<D>,
    pool: (usize, bool),
    cover: Option<[usize; D]>,
}

impl<const D: usize> Launch<D> {
    fn current<Sc: 'static>(allocated: &Domain<D>, interior: &Domain<D>) -> Self {
        Self {
            scalar: TypeId::of::<Sc>(),
            allocated: exec_layout(allocated),
            interior: exec_layout(interior),
            pool: pool_of_caller(),
            cover: match policy_for(interior, false) {
                ExecPolicy::Whole => None,
                ExecPolicy::Cover(block) => Some(block),
            },
        }
    }
}

/// immutable decision attached to a driver. each dispatch binds its own fields and scalars.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostPlan<const D: usize> {
    candidate: &'static str,
    launch: Launch<D>,
    choice: Choice,
}

impl<const D: usize> HostPlan<D> {
    pub fn choice(&self) -> Choice {
        self.choice
    }

    /// a different launch uses the separate operators until prepared for that context.
    pub fn fused_kernel<Sc: 'static>(
        &self,
        allocated: &Domain<D>,
        interior: &Domain<D>,
    ) -> Option<&'static str> {
        (self.choice == Choice::Fused && self.launch == Launch::current::<Sc>(allocated, interior))
            .then_some(self.candidate)
    }
}

/// caller-owned decisions for this process's baked candidates. drop the cache to retune.
#[derive(Default)]
pub struct HostPlans<const D: usize> {
    choices: HashMap<(&'static str, Launch<D>), Choice>,
}

impl<const D: usize> HostPlans<D> {
    /// each candidate identifies one ordered operator pair in the loaded registry.
    /// allocate scratch and time the pair on a miss. a setup error leaves the entry vacant.
    pub fn prepare<Sc: 'static, E>(
        &mut self,
        candidate: &'static str,
        allocated: &Domain<D>,
        interior: &Domain<D>,
        calibrate: impl FnOnce() -> Result<Choice, E>,
    ) -> Result<HostPlan<D>, E> {
        let launch = Launch::current::<Sc>(allocated, interior);
        let choice = match self.choices.entry((candidate, launch)) {
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(entry) => *entry.insert(calibrate()?),
        };
        Ok(HostPlan {
            candidate,
            launch,
            choice,
        })
    }
}

#[cfg(test)]
mod tests;
