// =============================================================================
// projection.rs
//
// project independent forecast samples through the Cartesian RMHD kernels.
// the time integrator owns the sample positions and the decision to fall back.
//
// usage:
//   projection.recover(count, read, publish)?;
//   projection.speeds(points);
// =============================================================================
use super::{
    EOS,
    fan::Point,
    geometry::{Conserved, Pair, Primitive},
    valid,
};
use symbi_algebra::{Domain, OrderedNumeric, index};
use symbi_carrier::Scalar;
use symbi_exec::policy::dispatch_fields;
use symbi_grid::Field;
use symbi_ir::{FieldRef, StateComp, StateSlot};
use symbi_substrate::regimes::substrate_kernels::kernel_bindings;
use symbi_xpu::{HostMemory, MemoryStorage, Result};

// keep the working set bounded independently of the local mesh size.
// every lane runs the same point operators, including the short last block.
const LANES: usize = 1024;

pub(super) struct Projection<Sc = f64, Mem: MemoryStorage = HostMemory> {
    layout: Domain<2>,
    conserved: Vec<Field<Sc, 2, Mem>>,
    gas: Vec<Field<Sc, 2, Mem>>,
    status: Field<Sc, 2, Mem>,
    waves: Vec<Field<Sc, 2, Mem>>,
}

impl<Sc: Scalar + OrderedNumeric, Mem: MemoryStorage> Projection<Sc, Mem> {
    pub fn new(size: usize) -> Result<Self> {
        let layout = Domain::new([
            index("sample").over(size.clamp(1, LANES)),
            index("row").over(1),
        ]);
        let allocate = |count| {
            (0..count)
                .map(|_| Field::zeros(&layout))
                .collect::<Result<Vec<_>>>()
        };
        Ok(Self {
            conserved: allocate(8)?,
            gas: allocate(5)?,
            status: Field::zeros(&layout)?,
            waves: allocate(4)?,
            layout,
        })
    }

    // the magnetic field passes through the inverse unchanged. the conserved
    // and primitive magnetic ports therefore read the same three columns.
    fn column(&self, role: FieldRef) -> &Field<Sc, 2, Mem> {
        match role {
            FieldRef::State {
                slot: StateSlot::Cons,
                comp,
            } => {
                &self.conserved[match comp {
                    StateComp::Den => 0,
                    StateComp::Nrg => 1,
                    StateComp::Mom(cc) => 2 + cc as usize,
                    StateComp::Chi => unreachable!("passive scalar in a source-free RMHD sample"),
                }]
            }
            FieldRef::ConsMag(cc) | FieldRef::PrimMag(cc) => &self.conserved[5 + cc as usize],
            FieldRef::PrimRho => &self.gas[0],
            FieldRef::PrimPre => &self.gas[1],
            FieldRef::PrimVel(cc) => &self.gas[2 + cc as usize],
            FieldRef::Scratch => &self.status,
            FieldRef::WaveSpeedL(dd) => &self.waves[2 * dd as usize],
            FieldRef::WaveSpeedR(dd) => &self.waves[2 * dd as usize + 1],
            other => panic!("unexpected RMHD sample role {other:?}"),
        }
    }

    fn launch(&self, name: &str, len: usize, gamma: Sc) {
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        for &(role, writes) in kernel_bindings(name).iter() {
            let slots = if writes { &mut outputs } else { &mut inputs };
            slots.push(self.column(role));
        }
        let active = self.layout.slab(0, (0usize, len));
        dispatch_fields(
            name,
            &self.layout,
            &active,
            &inputs,
            &outputs,
            &[],
            &[gamma],
        );
        symbi_exec::engine::device_sync::<Mem>();
    }
}

impl<Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric> Projection<Sc, Mem> {
    /// the density guard precedes the bracket search. the kernel supplies
    /// the recovery status, and the forecast requires finite magnetic data.
    pub fn recover(
        &self,
        count: usize,
        read: impl Fn(usize) -> (Conserved<Sc>, Pair<Sc>),
        mut publish: impl FnMut(usize, Primitive<Sc>),
    ) -> Option<()> {
        let width = self.layout.volume();
        for base in (0..count).step_by(width) {
            let len = width.min(count - base);
            for ii in 0..len {
                let (u, [bx, by]) = read(base + ii);
                if !(u[0].to_f64().is_finite() && u[0] > Sc::ZERO) {
                    return None;
                }
                let row = [u[0], u[1], u[2], u[3], u[4], bx, by, u[5]];
                for (field, x) in self.conserved.iter().zip(row) {
                    field.set([ii as isize, 0], x);
                }
            }
            self.launch("rmhd_c2p_2d", len, Sc::from_f64(EOS.gamma));
            for ii in 0..len {
                let at = [ii as isize, 0];
                if *self.status.at(at) != Sc::ZERO {
                    return None;
                }
                let q = std::array::from_fn(|kk| {
                    let src = if kk < 5 {
                        &self.gas[kk]
                    } else {
                        &self.conserved[kk]
                    };
                    *src.at(at)
                });
                if !valid(&q.map(Scalar::to_f64)) {
                    return None;
                }
                publish(base + ii, q);
            }
        }
        Some(())
    }

    /// work in bounded groups in worker-local order, including imported neighbors.
    pub fn node_speeds(&self, rows: &mut super::fan::Nodes<Mem, Sc>) {
        let mut keys = rows.keys();
        let mut block = Vec::with_capacity(self.layout.volume());
        let mut points = Vec::with_capacity(self.layout.volume());
        loop {
            block.clear();
            points.clear();
            block.extend(keys.by_ref().take(self.layout.volume()));
            if block.is_empty() {
                return;
            }
            points.extend(block.iter().map(|&ii| rows[ii]));
            self.speeds(&mut points);
            for (&ii, &point) in block.iter().zip(&points) {
                rows.set(ii, point);
            }
        }
    }

    /// the quartic uses the prolonged primitive at the sampled clock.
    /// inactive corners carry NaN characteristics to the fan guard.
    pub fn speeds<T: Scalar>(&self, points: &mut [Point<T>]) {
        for batch in points.chunks_mut(self.layout.volume()) {
            for (ii, point) in batch.iter().enumerate() {
                for (field, x) in self.gas.iter().chain(&self.conserved[5..]).zip(point.q) {
                    field.set([ii as isize, 0], Sc::from_f64(x.to_f64()));
                }
            }
            self.launch(
                "rmhd_wave_speeds_cell_2d",
                batch.len(),
                Sc::from_f64(EOS.gamma),
            );
            for (ii, point) in batch.iter_mut().enumerate() {
                point.w = if valid(&point.q.map(Scalar::to_f64)) {
                    std::array::from_fn(|dd| {
                        std::array::from_fn(|side| {
                            T::from_f64(self.waves[2 * dd + side].at([ii as isize, 0]).to_f64())
                        })
                    })
                } else {
                    [[T::NAN; 2]; 2]
                };
            }
        }
    }
}

#[cfg(test)]
mod tests;
