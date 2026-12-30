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

// the widest operator has 46 inputs and five outputs. each 256-lane
// packet reuses 102 KiB of f64 columns across the five sample operators.
// wave-speed queries use a separate two-dimensional point layout.
const LANES: usize = 256;
const COLUMNS: usize = 51;
const TRACES: usize = 64;

struct Binding {
    op: SampleKernel,
    reads: Vec<usize>,
    writes: Vec<usize>,
}

impl Binding {
    fn new(op: SampleKernel) -> Self {
        let (input, output) = op.shape();
        let manifest = expect_manifest(op.name());
        assert_eq!(
            manifest.scalars.len(),
            usize::from(op != SampleKernel::Corner)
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
        let scalars = if binding.op == SampleKernel::Corner {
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

pub(super) struct Lane<'a, Mem: symbi_xpu::MemorySpace = HostMemory> {
    kernels: &'a [Binding; SampleKernel::ALL.len()],
    packet: &'a mut Packet<f64, Mem>,
}

impl<Mem: symbi_xpu::MemorySpace> Lane<'_, Mem> {
    pub fn speeds(&self, points: &mut [super::fan::Point]) {
        self.packet.waves.speeds(points)
    }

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
                    field.set([ii as isize], value);
                }
            }
            let parameter = match op {
                SampleKernel::Reconstruct => super::THETA,
                _ => super::EOS.gamma,
            };
            self.packet.launch(binding, block.len(), parameter);
            for ii in 0..block.len() {
                let row = std::array::from_fn(|kk| *self.packet.columns[N + kk].at([ii as isize]));
                if !row.iter().all(|x| x.is_finite()) {
                    return None;
                }
                output.push(row);
            }
        }
        Some(output)
    }
}

pub(super) struct Packets {
    kernels: [Binding; SampleKernel::ALL.len()],
    scratch: Vec<Mutex<Packet>>,
}

impl Packets {
    pub fn new(count: usize) -> Result<Self> {
        let n = count.div_ceil(TRACES).min(rayon::current_num_threads());
        Ok(Self {
            kernels: SampleKernel::ALL.map(Binding::new),
            scratch: (0..n)
                .map(|_| Packet::new().map(Mutex::new))
                .collect::<Result<_>>()?,
        })
    }
    pub fn integrate<const N: usize>(
        &self,
        count: usize,
        site: impl Fn(usize) -> usize + Sync,
        solve: impl Fn(&mut Lane<'_>, &[usize]) -> Option<Vec<Option<Trace<N>>>> + Sync,
    ) -> Option<Vec<Option<Trace<N>>>> {
        if count == 0 {
            return Some(Vec::new());
        }
        let width = count.div_ceil(self.scratch.len());
        let pieces: Option<Vec<_>> = self
            .scratch
            .par_iter()
            .enumerate()
            .map(|(ii, scratch)| {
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
            })
            .collect();
        Some(pieces?.into_iter().flatten().collect())
    }
}

#[cfg(test)]
mod tests;
