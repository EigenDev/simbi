// =============================================================================
// packets.rs
//
// bind independent quadrature samples to generated point operators.
// a worker owns a bounded set of disjoint field buffers for all panels in a
// level. the execution order within every face and corner stays deterministic.
//
// usage:
//   let packets = Packets::new(local_cells)?;
// =============================================================================
use super::panels::Trace;
use rayon::prelude::*;
use std::sync::Mutex;
use symbi_algebra::{Domain, OrderedNumeric, index};
use symbi_carrier::Scalar;
use symbi_discretize::gv::sampled::{self, SampleKernel};
use symbi_exec::{layout::expect_manifest, policy::dispatch_fields};
use symbi_grid::Field;
use symbi_xpu::{HostMemory, MemoryStorage, Result};

// the widest operator consumes 44 columns and writes 12. the point
// operators share one set of columns per lane across the entire step.
// wave-speed queries use a separate two-dimensional point layout.
const LANES: usize = 256;
const COLUMNS: usize = 56;
const TRACES: usize = 64;

struct Binding {
    op: SampleKernel,
    reads: Vec<usize>,
    writes: Vec<usize>,
}

impl Binding {
    fn new(op: SampleKernel) -> Self {
        let (input, output) = op.shape();
        assert!(input + output <= COLUMNS);
        let manifest = expect_manifest(op.name());
        assert_eq!(
            manifest.scalars.len(),
            usize::from(op.parameter().is_some())
        );
        let mut reads = Vec::new();
        let mut writes = Vec::new();
        for (port, out) in &manifest.fields {
            if *out {
                let ii = (0..output)
                    .find(|&ii| sampled::output(ii) == *port)
                    .expect("sample output");
                writes.push(input + ii);
            } else {
                let ii = (0..input)
                    .find(|&ii| sampled::input(ii) == *port)
                    .expect("sample input");
                reads.push(ii);
            }
        }
        assert_eq!((reads.len(), writes.len()), (input, output));
        Self { op, reads, writes }
    }
}

struct Packet<Sc = f64, Mem: MemoryStorage = HostMemory> {
    domain: Domain<1>,
    columns: Vec<Field<Sc, 1, Mem>>,
    waves: super::projection::Projection<Sc, Mem>,
}
impl<Sc: Scalar + OrderedNumeric, Mem: MemoryStorage> Packet<Sc, Mem> {
    fn new() -> Result<Self> {
        let domain = Domain::new([index("sample").over(LANES)]);
        let columns = (0..COLUMNS)
            .map(|_| Field::zeros(&domain))
            .collect::<Result<_>>()?;
        Ok(Self {
            domain,
            columns,
            waves: super::projection::Projection::new(LANES)?,
        })
    }
    fn launch(&mut self, binding: &Binding, count: usize, parameter: Sc) {
        let active = self.domain.slab(0, (0usize, count));
        let columns = |order: &[usize]| {
            order
                .iter()
                .map(|&ii| &self.columns[ii])
                .collect::<Vec<_>>()
        };
        let scalars = if binding.op.parameter().is_none() {
            &[][..]
        } else {
            std::slice::from_ref(&parameter)
        };
        dispatch_fields(
            binding.op.name(),
            &self.domain,
            &active,
            &columns(&binding.reads),
            &columns(&binding.writes),
            &[],
            scalars,
        );
        symbi_exec::engine::device_sync::<Mem>();
    }
}

pub(super) struct Lane<
    'a,
    Mem: symbi_xpu::MemorySpace = HostMemory,
    Sc: Scalar + OrderedNumeric = f64,
> {
    kernels: &'a [Binding; SampleKernel::ALL.len()],
    packet: &'a mut Packet<Sc, Mem>,
}

impl<Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric> Lane<'_, Mem, Sc> {
    pub fn speeds(&self, points: &mut [super::fan::Point]) {
        self.packet.waves.speeds(points)
    }

    // the host interpolates quadrature samples in clock precision. field
    // operators consume and produce the same scalar as the stage fields.
    pub fn evaluate<const N: usize, const M: usize>(
        &mut self,
        op: SampleKernel,
        rows: &[[f64; N]],
    ) -> Option<Vec<[f64; M]>> {
        let binding = &self.kernels[op as usize];
        assert_eq!(binding.op, op);
        assert_eq!((binding.reads.len(), binding.writes.len()), (N, M));
        let mut output = Vec::with_capacity(rows.len());
        for block in rows.chunks(LANES) {
            for (ii, row) in block.iter().enumerate() {
                for (field, &value) in self.packet.columns.iter().zip(row) {
                    field.set([ii as isize], Sc::from_f64(value));
                }
            }
            let parameter = match op {
                SampleKernel::Reconstruct => super::THETA,
                _ => super::EOS.gamma,
            };
            self.packet
                .launch(binding, block.len(), Sc::from_f64(parameter));
            for ii in 0..block.len() {
                let row = std::array::from_fn(|kk| {
                    self.packet.columns[N + kk].at([ii as isize]).to_f64()
                });
                if !row.iter().all(|x| x.is_finite()) {
                    return None;
                }
                output.push(row);
            }
        }
        Some(output)
    }
}

pub(super) struct Packets<
    Mem: symbi_xpu::MemorySpace = HostMemory,
    Sc: Scalar + OrderedNumeric = f64,
> {
    kernels: [Binding; SampleKernel::ALL.len()],
    scratch: Vec<Mutex<Packet<Sc, Mem>>>,
}

impl<Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric> Packets<Mem, Sc> {
    pub fn new(count: usize) -> Result<Self> {
        // a device submission stays on the thread holding the selected context.
        let workers = if Mem::IS_DEVICE_ACCESSIBLE {
            1
        } else {
            rayon::current_num_threads()
        };
        let n = count.max(1).div_ceil(TRACES).min(workers);
        Ok(Self {
            kernels: SampleKernel::ALL.map(Binding::new),
            scratch: (0..n)
                .map(|_| Packet::new().map(Mutex::new))
                .collect::<Result<_>>()?,
        })
    }
    /// read a bounded group of independent sites, run its point operator
    /// and publish the results before the scratch columns are reused.
    pub(super) fn apply<const INPUT: usize, const OUTPUT: usize, State, Key: Copy>(
        &self,
        op: SampleKernel,
        state: &mut State,
        mut sites: impl Iterator<Item = Key>,
        read: impl Fn(&State, Key) -> [Sc; INPUT],
        mut write: impl FnMut(&mut State, Key, [Sc; OUTPUT]),
    ) {
        let binding = &self.kernels[op as usize];
        assert!(op.parameter().is_none());
        assert_eq!(op.shape(), (INPUT, OUTPUT));
        let mut packet = self.scratch[0].lock().unwrap();
        let mut keys = Vec::with_capacity(LANES);
        loop {
            keys.clear();
            keys.extend(sites.by_ref().take(LANES));
            if keys.is_empty() {
                return;
            }
            for (ii, &key) in keys.iter().enumerate() {
                for (field, value) in packet.columns.iter().zip(read(state, key)) {
                    field.set([ii as isize], value);
                }
            }
            packet.launch(binding, keys.len(), Sc::ZERO);
            for (ii, &key) in keys.iter().enumerate() {
                let row = std::array::from_fn(|kk| *packet.columns[INPUT + kk].at([ii as isize]));
                write(state, key, row);
            }
        }
    }

    pub fn integrate<const N: usize>(
        &self,
        count: usize,
        site: impl Fn(usize) -> usize + Sync,
        solve: impl Fn(&mut Lane<'_, Mem, Sc>, &[usize]) -> Option<Vec<Option<Trace<N>>>> + Sync,
    ) -> Option<Vec<Option<Trace<N>>>> {
        if count == 0 {
            return Some(Vec::new());
        }
        let width = count.div_ceil(self.scratch.len());
        let integrate = |(ii, scratch): (usize, &Mutex<Packet<Sc, Mem>>)| {
            let mut packet = scratch.lock().unwrap();
            let mut lane = Lane {
                kernels: &self.kernels,
                packet: &mut packet,
            };
            let start = ii * width;
            let stop = (start + width).min(count);
            let mut result = Vec::with_capacity(stop.saturating_sub(start));
            for first in (start..stop).step_by(TRACES) {
                let ids: Vec<_> = (first..(first + TRACES).min(stop)).map(&site).collect();
                let rows = solve(&mut lane, &ids)?;
                assert_eq!(rows.len(), ids.len());
                result.extend(rows);
            }
            Some(result)
        };
        if self.scratch.len() == 1 {
            return integrate((0, &self.scratch[0]));
        }
        let pieces: Option<Vec<_>> = self.scratch.par_iter().enumerate().map(integrate).collect();
        Some(pieces?.into_iter().flatten().collect())
    }
}

#[cfg(test)]
mod tests;
