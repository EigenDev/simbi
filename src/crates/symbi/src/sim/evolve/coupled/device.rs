// =============================================================================
// device.rs
//
// launch the two passes of the coupled RMHD predictor on a periodic square.
// all scratch belongs to the plan. the host reads two status words before
// publishing a correction, and commits the carry only on step acceptance.
//
// usage:
//   let plan = Plan::new(sim, program)?;
// =============================================================================
mod dispatch;
mod seam;
pub(super) use seam::Seam;
mod emit;
#[cfg(test)]
mod model;
#[cfg(test)]
mod tests;

use super::{OrderedNumeric, PredictionCounts, Scalar, StageArgs, Store, refusal};
use dispatch::{Pass, Program};
use symbi_exec::engine::device_sync;
use symbi_grid::Field;
use symbi_ir::emit::Precision;
use symbi_xpu::{MemoryBlock, MemorySpace, Result};

const CELL_WORDS: usize = 118;

#[derive(Clone, Copy)]
#[repr(C)]
struct View {
    data: *mut u8,
    origin: u32,
    pitch: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct Frame {
    field: [View; 40],
    cells: *mut u8,
    spans: *mut u8,
    pool: *mut u8,
    status: *mut u8,
    capacity: u64,
    scale: f64,
    weight: f64,
    side: i32,
    stage: i32,
    slot: i32,
    warm: i32,
    jobs: *mut u8,
    values: *mut u8,
}
const _: () = assert!(size_of::<Frame>() == 728);

fn views<Mem: MemorySpace, Sc: Scalar + OrderedNumeric>(s: &Store<Mem, Sc>) -> Result<[View; 40]> {
    let fields = &s.fields;
    let gas = &fields.cons;
    let p = &fields.prim;
    let m = fields
        .mhd
        .as_ref()
        .ok_or_else(|| refusal("missing magnetic fields"))?;
    let energy = m
        .poynting
        .as_ref()
        .ok_or_else(|| refusal("missing CT energy fields"))?;
    let [nx, ny] = s.geom.interior.shape().map(|n| n as isize);
    let mut result = [View {
        data: std::ptr::null_mut(),
        origin: 0,
        pitch: 0,
    }; 40];
    let mut bind = |index: usize, field: &Field<Sc, 2, Mem>| {
        let domain = field.domain();
        let (x, y) = match index {
            20 | 33 => (nx, ny),
            21..=26 | 34 => (nx, ny - 1),
            27..=32 | 35 => (nx - 1, ny),
            _ => (nx - 1, ny - 1),
        };
        if domain.strides()[0] != 1
            || domain.volume() > u32::MAX as usize
            || !domain.contains([0, 0])
            || !domain.contains([x, y])
        {
            return Err(refusal(&format!("invalid device view {index}")));
        }
        result[index] = View {
            data: field.as_mut_ptr().cast(),
            origin: domain.flat_index([0, 0]) as u32,
            pitch: domain.strides()[1] as u32,
        };
        Ok(())
    };
    bind(0, &gas.den)?;
    bind(1, gas.nrg_field().unwrap())?;
    bind(5, &m.bcell[2])?;
    bind(6, &p.rho)?;
    bind(7, p.pre_field().unwrap())?;
    for cc in 0..3 {
        bind(2 + cc, &gas.mom[cc])?;
        bind(8 + cc, &p.vel[cc])?;
        bind(11 + cc, &m.bcell[cc])?;
    }
    bind(20, &m.efield[0])?;
    bind(33, &energy.efield_own[0])?;
    for dd in 0..2 {
        bind(14 + dd, &m.bface[dd])?;
        bind(16 + dd * 2, &m.wave_speed_l[dd])?;
        bind(17 + dd * 2, &m.wave_speed_r[dd])?;
        let flux = &fields.flux[dd];
        let base = 21 + dd * 6;
        bind(base, &flux.den)?;
        bind(base + 1, flux.nrg_field().unwrap())?;
        for cc in 0..3 {
            bind(base + 2 + cc, &flux.mom[cc])?;
        }
        bind(base + 5, &m.bflux[dd][2])?;
        bind(34 + dd, &energy.face_nrg[dd])?;
        bind(36 + dd * 2, &m.bflux[dd][1 - dd])?;
        bind(37 + dd * 2, &energy.face_mag[dd][1 - dd])?;
    }
    Ok(result)
}

pub(super) struct Plan<Mem: MemorySpace> {
    program: Program,
    owner: i32,
    side: u32,
    cells: MemoryBlock<Mem>,
    spans: MemoryBlock<Mem>,
    pool: MemoryBlock<Mem>,
    status: MemoryBlock<Mem>,
    slot: i32,
    warm: bool,
    pub(super) counts: PredictionCounts,
    pub(super) corrected: bool,
    pub(super) predicted: bool,
}

fn precision<Sc: Scalar>() -> Precision {
    if size_of::<Sc>() == 4 {
        Precision::F32
    } else {
        Precision::F64
    }
}

impl<Mem: MemorySpace> Plan<Mem> {
    #[cfg(all(feature = "gpu", feature = "coupled-device"))]
    pub(super) fn managed<Sc: Scalar + OrderedNumeric>(s: &Store<Mem, Sc>) -> Result<Self> {
        let program = dispatch::gpu::compile(precision::<Sc>())?;
        Self::new(s, program)
    }

    fn new<Sc: Scalar + OrderedNumeric>(s: &Store<Mem, Sc>, program: Program) -> Result<Self> {
        let area = s.geom.interior.volume();
        if area > i32::MAX as usize / 6 {
            return Err(refusal("device history exceeds the signed index range"));
        }
        views(s)?;
        // six traces per cell. a face needs 50 header words and 51 per interval.
        // a corner needs 25 and 26. the trial pass also partitions at the midpoint.
        let minimum = 2 * (2 * 50 + 25) + 3 * (2 * 51 + 26);
        Ok(Self {
            program,
            owner: ordinal(),
            side: s.geom.interior.shape()[0] as u32,
            cells: MemoryBlock::for_elements::<[Sc; CELL_WORDS]>(area)?,
            spans: MemoryBlock::for_elements::<[u64; 2]>(6 * area)?,
            pool: MemoryBlock::for_elements::<f64>(area * minimum)?,
            status: MemoryBlock::for_elements::<u64>(2)?,
            slot: 0,
            warm: false,
            corrected: false,
            predicted: false,
            counts: PredictionCounts::default(),
        })
    }

    pub(super) fn check_device(&self) -> Result<()> {
        if Mem::IS_DEVICE_ACCESSIBLE && self.owner != ordinal() {
            return Err(refusal("the predictor belongs to another device"));
        }
        Ok(())
    }

    fn frame<Sc: Scalar + OrderedNumeric>(
        &self,
        s: &Store<Mem, Sc>,
        args: StageArgs,
    ) -> Result<Frame> {
        Ok(Frame {
            field: views(s)?,
            jobs: std::ptr::null_mut(),
            values: std::ptr::null_mut(),
            cells: self.cells.raw(),
            spans: self.spans.raw(),
            pool: self.pool.raw(),
            status: self.status.raw(),
            capacity: (self.pool.bytes() / 8) as u64,
            scale: args.dt / s.geom.dx[0],
            weight: args.ac,
            side: self.side as i32,
            stage: args.stage as i32,
            slot: self.slot,
            warm: self.warm as i32,
        })
    }

    fn outcome(&self) -> Result<[u64; 2]> {
        device_sync::<Mem>();
        let mut words = [0_u64; 2];
        // the status block holds two counters. the producer stream has completed.
        // safety: the status allocation holds the complete word array. the backend copies after
        // the producer, into a separate host array.
        unsafe {
            Mem::copy_to_host(
                words.as_mut_ptr().cast(),
                self.status.raw(),
                size_of_val(&words),
            )?;
        }
        Ok(words)
    }

    pub(super) fn transfer<Sc: Scalar + OrderedNumeric>(
        &mut self,
        s: &Store<Mem, Sc>,
        args: StageArgs,
    ) -> Result<bool> {
        use Pass::*;
        let area = self.side * self.side;
        if args.stage == 0 {
            self.corrected = false;
            self.predicted = false;
        }
        if self.corrected {
            return Ok(false);
        }
        if args.stage < 2 {
            self.program.run(self.frame(s, args)?, area, Capture)?;
            return Ok(false);
        }
        loop {
            let frame = self.frame(s, args)?;
            for (pass, lanes) in [
                (Reset, 1),
                (Chord, area),
                (TrialFaces, 2 * area),
                (TrialCorners, area),
                (Mid, area),
                (RecoverMid, area),
                (End, area),
                (RecoverEnd, area),
                (Faces, 2 * area),
                (Corners, area),
                (Edges, area),
                (Transfers, area),
            ] {
                self.program.run(frame, lanes, pass)?;
            }
            let [required, invalid] = self.outcome()?;
            if invalid != 0 {
                return Ok(false);
            }
            if required <= frame.capacity {
                self.program.run(frame, (self.side + 1).pow(2), Publish)?;
                return Ok(true);
            }
            let capacity = required.max(frame.capacity * 2);
            self.pool = MemoryBlock::for_elements::<f64>(capacity as usize)?;
        }
    }

    pub(super) fn accumulate<Sc: Scalar + OrderedNumeric>(
        &self,
        s: &Store<Mem, Sc>,
        args: StageArgs,
    ) -> Result<()> {
        self.program.run(
            self.frame(s, args)?,
            self.side * self.side,
            Pass::Accumulate,
        )
    }

    // Cell in the forecast ABI ends with two six-component carry banks.
    // callers synchronize the managed allocation before a checkpoint transfer.
    fn carry_slot<Sc: Scalar>(&self, ii: usize) -> *mut Sc {
        const BANK: usize = 6;
        assert!(Mem::IS_HOST_ACCESSIBLE);
        let area = self.side as usize * self.side as usize;
        assert_eq!(self.cells.count::<Sc>(), area * CELL_WORDS);
        let offset = (ii + 1) * CELL_WORDS - (2 - self.slot as usize) * BANK;
        assert!(offset + BANK <= self.cells.count::<Sc>());
        self.cells.raw().cast::<Sc>().wrapping_add(offset)
    }

    pub(super) fn carry<Sc: Scalar>(&self) -> Vec<Sc> {
        let mut data = vec![Sc::ZERO; 6 * self.side as usize * self.side as usize];
        if self.warm {
            for (ii, row) in data.chunks_exact_mut(6).enumerate() {
                // the last accepted launch initialized this bank. the destination
                // belongs to an independent host vector.
                // safety: a warm bank holds six initialized values of this plan's precision per
                // cell. the completed bank and host vector are disjoint.
                unsafe {
                    self.carry_slot::<Sc>(ii)
                        .copy_to_nonoverlapping(row.as_mut_ptr(), 6)
                };
            }
        }
        data
    }

    pub(super) fn restore_carry<Sc: Scalar>(&mut self, data: &[Sc]) {
        assert_eq!(data.len(), 6 * self.side as usize * self.side as usize);
        for (ii, row) in data.chunks_exact(6).enumerate() {
            // the validated checkpoint and new plan own disjoint allocations.
            // safety: the length check supplies exactly six values per slot. the plan exclusively
            // owns the destination bank for this restore.
            unsafe {
                row.as_ptr()
                    .copy_to_nonoverlapping(self.carry_slot::<Sc>(ii), 6)
            };
        }
        self.warm = true;
    }

    pub(super) fn commit(&mut self) {
        self.warm = self.predicted && !self.corrected;
        if self.warm {
            self.slot ^= 1;
            self.counts.predicted += 1;
        } else if self.corrected {
            self.counts.corrected += 1;
        } else {
            self.counts.ordinary += 1;
        }
    }
}

fn ordinal() -> i32 {
    #[cfg(feature = "gpu")]
    {
        symbi_xpu::current_device()
    }
    #[cfg(not(feature = "gpu"))]
    {
        0
    }
}
