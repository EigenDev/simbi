// =============================================================================
// continuous.rs
//
// manage continuous particle storage, records, and retry snapshots.
//
// usage:
//   use crate::tracers::ContinuousTracerSet;
// =============================================================================

use super::TracerSet;
use super::advection::particle_blocks;

/// continuous-position passive tracers in execution-space-accessible soa storage.
///
/// position and its ssp step snapshot are authoritative. ownership is derived
/// after advancement for migration and material-reservoir accounting.
pub struct ContinuousTracerSet<const D: usize, Mem: symbi_xpu::MemoryStorage> {
    pub order: crate::mass_transport::ItoOrder,
    pub x: [symbi_xpu::MemoryBlock<Mem>; D],
    pub step_x: [symbi_xpu::MemoryBlock<Mem>; D],
    pub id: symbi_xpu::MemoryBlock<Mem>,
    pub cohort: symbi_xpu::MemoryBlock<Mem>,
    pub owner: symbi_xpu::MemoryBlock<Mem>,
    pub escaped: symbi_xpu::MemoryBlock<Mem>,
    pub crossed_sink: symbi_xpu::MemoryBlock<Mem>,
    pub crossing_time: symbi_xpu::MemoryBlock<Mem>,
    pub random_counter: symbi_xpu::MemoryBlock<Mem>,
    pub len: usize,
    pub capacity: usize,
    pub weight: f64,
    pub run_seed: u64,
    pub next_id: u64,
    pub injection_remainder: f64,
}

/// complete move-only payload for relocation between storage partitions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContinuousTracerRecord<const D: usize> {
    pub x: [f64; D],
    pub step_x: [f64; D],
    pub id: u64,
    pub cohort: u16,
    pub owner: crate::mass_transport::ContainerId,
    pub escaped: u8,
    pub crossed_sink: u8,
    pub crossing_time: f64,
    pub random_counter: u64,
}

#[derive(Clone, Debug)]
pub struct ContinuousTracerSnapshot<const D: usize> {
    pub(super) records: Vec<ContinuousTracerRecord<D>>,
    next_id: u64,
    injection_remainder: f64,
}

impl<const D: usize, Mem: symbi_xpu::MemorySpace> ContinuousTracerSet<D, Mem> {
    /// Complete retry snapshot. Hierarchy tracer transport is host-or-unified by construction;
    /// copying the records also preserves migrations between levels, which a per-level `step_x`
    /// rewind cannot undo.
    pub fn snapshot_retry(&self) -> Result<ContinuousTracerSnapshot<D>, String> {
        if !Mem::IS_HOST_ACCESSIBLE {
            return Err("continuous tracer retry snapshots require host-accessible memory".into());
        }
        let mut records = Vec::with_capacity(self.len);
        // safety: the active count bounds every initialized host column during the retry snapshot.
        unsafe {
            for index in 0..self.len {
                records.push(ContinuousTracerRecord {
                    x: std::array::from_fn(|dd| *self.x[dd].as_ptr::<f64>().add(index)),
                    step_x: std::array::from_fn(|dd| *self.step_x[dd].as_ptr::<f64>().add(index)),
                    id: *self.id.as_ptr::<u64>().add(index),
                    cohort: *self.cohort.as_ptr::<u16>().add(index),
                    owner: *self
                        .owner
                        .as_ptr::<crate::mass_transport::ContainerId>()
                        .add(index),
                    escaped: *self.escaped.as_ptr::<u8>().add(index),
                    crossed_sink: *self.crossed_sink.as_ptr::<u8>().add(index),
                    crossing_time: *self.crossing_time.as_ptr::<f64>().add(index),
                    random_counter: *self.random_counter.as_ptr::<u64>().add(index),
                });
            }
        }
        Ok(ContinuousTracerSnapshot {
            records,
            next_id: self.next_id,
            injection_remainder: self.injection_remainder,
        })
    }

    pub fn restore_retry(&mut self, snapshot: &ContinuousTracerSnapshot<D>) -> Result<(), String> {
        if !Mem::IS_HOST_ACCESSIBLE {
            return Err("continuous tracer retry restore requires host-accessible memory".into());
        }
        self.len = 0;
        self.reserve_host(snapshot.records.len())?;
        for record in &snapshot.records {
            self.push_host(*record)?;
        }
        self.next_id = snapshot.next_id;
        self.injection_remainder = snapshot.injection_remainder;
        Ok(())
    }

    pub fn allocate(
        capacity: usize,
        order: crate::mass_transport::ItoOrder,
    ) -> Result<Self, String> {
        Ok(Self {
            order,
            x: particle_blocks::<D, Mem, f64>(capacity)?,
            step_x: particle_blocks::<D, Mem, f64>(capacity)?,
            id: symbi_xpu::MemoryBlock::<Mem>::for_elements::<u64>(capacity)
                .map_err(|err| err.to_string())?,
            cohort: symbi_xpu::MemoryBlock::<Mem>::for_elements::<u16>(capacity)
                .map_err(|err| err.to_string())?,
            owner:
                symbi_xpu::MemoryBlock::<Mem>::for_elements::<crate::mass_transport::ContainerId>(
                    capacity,
                )
                .map_err(|err| err.to_string())?,
            escaped: symbi_xpu::MemoryBlock::<Mem>::for_elements::<u8>(capacity)
                .map_err(|err| err.to_string())?,
            crossed_sink: symbi_xpu::MemoryBlock::<Mem>::for_elements::<u8>(capacity)
                .map_err(|err| err.to_string())?,
            crossing_time: symbi_xpu::MemoryBlock::<Mem>::for_elements::<f64>(capacity)
                .map_err(|err| err.to_string())?,
            random_counter: symbi_xpu::MemoryBlock::<Mem>::for_elements::<u64>(capacity)
                .map_err(|err| err.to_string())?,
            len: 0,
            capacity,
            weight: 0.0,
            run_seed: 0,
            next_id: 0,
            injection_remainder: 0.0,
        })
    }

    pub fn from_discrete(
        seed: &TracerSet<D>,
        order: crate::mass_transport::ItoOrder,
    ) -> Result<Self, String> {
        if !Mem::IS_HOST_ACCESSIBLE {
            return Err("continuous tracer seeding requires host-accessible memory".to_string());
        }
        let mut set = Self::allocate(seed.len(), order)?;
        set.len = seed.len();
        set.weight = seed.weight;
        set.run_seed = seed.run_seed;
        set.next_id = seed.next_id;
        set.injection_remainder = seed.injection_remainder;
        // safety: both populations have matching live prefixes and the new continuous columns are
        // exclusive during conversion.
        unsafe {
            for dd in 0..D {
                let position =
                    std::slice::from_raw_parts_mut(set.x[dd].as_mut_ptr::<f64>(), set.len);
                let step_position =
                    std::slice::from_raw_parts_mut(set.step_x[dd].as_mut_ptr::<f64>(), set.len);
                for ii in 0..set.len {
                    position[ii] = seed.x[ii][dd];
                    step_position[ii] = seed.x[ii][dd];
                }
            }
            std::ptr::copy_nonoverlapping(seed.id.as_ptr(), set.id.as_mut_ptr(), set.len);
            std::ptr::copy_nonoverlapping(seed.cohort.as_ptr(), set.cohort.as_mut_ptr(), set.len);
            std::ptr::copy_nonoverlapping(seed.owner.as_ptr(), set.owner.as_mut_ptr(), set.len);
            let escaped = std::slice::from_raw_parts_mut(set.escaped.as_mut_ptr::<u8>(), set.len);
            let crossed_sink =
                std::slice::from_raw_parts_mut(set.crossed_sink.as_mut_ptr::<u8>(), set.len);
            let crossing_time =
                std::slice::from_raw_parts_mut(set.crossing_time.as_mut_ptr::<f64>(), set.len);
            let random_counter =
                std::slice::from_raw_parts_mut(set.random_counter.as_mut_ptr::<u64>(), set.len);
            for ii in 0..set.len {
                escaped[ii] = seed.flags[ii].escaped as u8;
                crossed_sink[ii] = seed.flags[ii].crossed_sink as u8;
                crossing_time[ii] = seed.flags[ii].crossing_time;
                random_counter[ii] = 0;
            }
        }
        Ok(set)
    }

    fn reserve_host(&mut self, required: usize) -> Result<(), String> {
        if required <= self.capacity {
            return Ok(());
        }
        if !Mem::IS_HOST_ACCESSIBLE {
            return Err("host tracer growth requires host-accessible memory".to_string());
        }
        let capacity = required.max(self.capacity.saturating_mul(2)).max(1);
        fn grow<Mem: symbi_xpu::MemorySpace, T>(
            block: &mut symbi_xpu::MemoryBlock<Mem>,
            len: usize,
            capacity: usize,
        ) -> Result<(), String> {
            let mut replacement = symbi_xpu::MemoryBlock::<Mem>::for_elements::<T>(capacity)
                .map_err(|err| err.to_string())?;
            if len > 0 {
                assert!(len <= capacity && len <= block.count::<T>());
                // safety: the old initialized prefix fits the new capacity. the two aligned
                // allocations are distinct and the old block stays live through the copy.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        block.as_ptr::<T>(),
                        replacement.as_mut_ptr::<T>(),
                        len,
                    );
                }
            }
            *block = replacement;
            Ok(())
        }
        for dd in 0..D {
            grow::<Mem, f64>(&mut self.x[dd], self.len, capacity)?;
            grow::<Mem, f64>(&mut self.step_x[dd], self.len, capacity)?;
        }
        grow::<Mem, u64>(&mut self.id, self.len, capacity)?;
        grow::<Mem, u16>(&mut self.cohort, self.len, capacity)?;
        grow::<Mem, crate::mass_transport::ContainerId>(&mut self.owner, self.len, capacity)?;
        grow::<Mem, u8>(&mut self.escaped, self.len, capacity)?;
        grow::<Mem, u8>(&mut self.crossed_sink, self.len, capacity)?;
        grow::<Mem, f64>(&mut self.crossing_time, self.len, capacity)?;
        grow::<Mem, u64>(&mut self.random_counter, self.len, capacity)?;
        self.capacity = capacity;
        Ok(())
    }

    pub fn swap_remove_host(&mut self, index: usize) -> Result<ContinuousTracerRecord<D>, String> {
        if !Mem::IS_HOST_ACCESSIBLE {
            return Err("host tracer removal requires host-accessible memory".to_string());
        }
        if index >= self.len {
            return Err(format!(
                "continuous tracer index {index} exceeds length {}",
                self.len
            ));
        }
        let last = self.len - 1;
        // safety: the checked slot and last live slot belong to every host column. exclusive
        // ownership covers the swap and length update.
        unsafe {
            let record = ContinuousTracerRecord {
                x: std::array::from_fn(|dd| *self.x[dd].as_ptr::<f64>().add(index)),
                step_x: std::array::from_fn(|dd| *self.step_x[dd].as_ptr::<f64>().add(index)),
                id: *self.id.as_ptr::<u64>().add(index),
                cohort: *self.cohort.as_ptr::<u16>().add(index),
                owner: *self
                    .owner
                    .as_ptr::<crate::mass_transport::ContainerId>()
                    .add(index),
                escaped: *self.escaped.as_ptr::<u8>().add(index),
                crossed_sink: *self.crossed_sink.as_ptr::<u8>().add(index),
                crossing_time: *self.crossing_time.as_ptr::<f64>().add(index),
                random_counter: *self.random_counter.as_ptr::<u64>().add(index),
            };
            if index != last {
                for dd in 0..D {
                    *self.x[dd].as_mut_ptr::<f64>().add(index) =
                        *self.x[dd].as_ptr::<f64>().add(last);
                    *self.step_x[dd].as_mut_ptr::<f64>().add(index) =
                        *self.step_x[dd].as_ptr::<f64>().add(last);
                }
                *self.id.as_mut_ptr::<u64>().add(index) = *self.id.as_ptr::<u64>().add(last);
                *self.cohort.as_mut_ptr::<u16>().add(index) =
                    *self.cohort.as_ptr::<u16>().add(last);
                *self
                    .owner
                    .as_mut_ptr::<crate::mass_transport::ContainerId>()
                    .add(index) = *self
                    .owner
                    .as_ptr::<crate::mass_transport::ContainerId>()
                    .add(last);
                *self.escaped.as_mut_ptr::<u8>().add(index) =
                    *self.escaped.as_ptr::<u8>().add(last);
                *self.crossed_sink.as_mut_ptr::<u8>().add(index) =
                    *self.crossed_sink.as_ptr::<u8>().add(last);
                *self.crossing_time.as_mut_ptr::<f64>().add(index) =
                    *self.crossing_time.as_ptr::<f64>().add(last);
                *self.random_counter.as_mut_ptr::<u64>().add(index) =
                    *self.random_counter.as_ptr::<u64>().add(last);
            }
            self.len = last;
            Ok(record)
        }
    }

    /// the record at `index`, read in place
    pub fn record_host(&self, index: usize) -> Result<ContinuousTracerRecord<D>, String> {
        if !Mem::IS_HOST_ACCESSIBLE {
            return Err("host tracer reads require host-accessible memory".to_string());
        }
        if index >= self.len {
            return Err(format!(
                "continuous tracer index {index} exceeds length {}",
                self.len
            ));
        }
        // safety: the checked index belongs to the initialized host prefix of every column, read
        // under a shared borrow.
        unsafe {
            Ok(ContinuousTracerRecord {
                x: std::array::from_fn(|dd| *self.x[dd].as_ptr::<f64>().add(index)),
                step_x: std::array::from_fn(|dd| *self.step_x[dd].as_ptr::<f64>().add(index)),
                id: *self.id.as_ptr::<u64>().add(index),
                cohort: *self.cohort.as_ptr::<u16>().add(index),
                owner: *self
                    .owner
                    .as_ptr::<crate::mass_transport::ContainerId>()
                    .add(index),
                escaped: *self.escaped.as_ptr::<u8>().add(index),
                crossed_sink: *self.crossed_sink.as_ptr::<u8>().add(index),
                crossing_time: *self.crossing_time.as_ptr::<f64>().add(index),
                random_counter: *self.random_counter.as_ptr::<u64>().add(index),
            })
        }
    }

    /// overwrite the position of the tracer at `index`
    pub fn set_position_host(&mut self, index: usize, position: [f64; D]) -> Result<(), String> {
        if !Mem::IS_HOST_ACCESSIBLE || index >= self.len {
            return Err(format!(
                "continuous tracer position write at {index} of {}",
                self.len
            ));
        }
        for dd in 0..D {
            // safety: the host and index checks select a live coordinate slot under exclusive
            // access.
            unsafe { *self.x[dd].as_mut_ptr::<f64>().add(index) = position[dd] };
        }
        Ok(())
    }

    /// overwrite the owner of the tracer at `index`
    pub fn set_owner_host(
        &mut self,
        index: usize,
        owner: crate::mass_transport::ContainerId,
    ) -> Result<(), String> {
        if !Mem::IS_HOST_ACCESSIBLE || index >= self.len {
            return Err(format!(
                "continuous tracer owner write at {index} of {}",
                self.len
            ));
        }
        // safety: the checked host slot holds a ContainerId and the mutable population borrow
        // excludes competing writes.
        unsafe {
            *self
                .owner
                .as_mut_ptr::<crate::mass_transport::ContainerId>()
                .add(index) = owner
        };
        Ok(())
    }

    pub fn push_host(&mut self, record: ContinuousTracerRecord<D>) -> Result<(), String> {
        self.reserve_host(self.len + 1)?;
        let index = self.len;
        // safety: reserve_host ensures every host column has a free slot at len. the new record is
        // initialized before the length grows.
        unsafe {
            for dd in 0..D {
                *self.x[dd].as_mut_ptr::<f64>().add(index) = record.x[dd];
                *self.step_x[dd].as_mut_ptr::<f64>().add(index) = record.step_x[dd];
            }
            *self.id.as_mut_ptr::<u64>().add(index) = record.id;
            *self.cohort.as_mut_ptr::<u16>().add(index) = record.cohort;
            *self
                .owner
                .as_mut_ptr::<crate::mass_transport::ContainerId>()
                .add(index) = record.owner;
            *self.escaped.as_mut_ptr::<u8>().add(index) = record.escaped;
            *self.crossed_sink.as_mut_ptr::<u8>().add(index) = record.crossed_sink;
            *self.crossing_time.as_mut_ptr::<f64>().add(index) = record.crossing_time;
            *self.random_counter.as_mut_ptr::<u64>().add(index) = record.random_counter;
        }
        self.len += 1;
        Ok(())
    }
}
