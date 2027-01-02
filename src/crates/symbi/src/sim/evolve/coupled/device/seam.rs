// =============================================================================
// seam.rs
//
// bind coincident fine and coarse staggered sites to an indexed batch.
// gather from the unique owner before scattering into adjacent tile copies.
// the batch borrows its fields until both launches have synchronized.
//
// usage:
//   seam.share(interface, tiles, parent, child, team)?;
// =============================================================================
mod stage;
use super::super::{
    Store, Tree,
    exchange::Team,
    interface::{Interface, adjacent, touching},
    routes::Route,
    tiles::Layout,
};
use super::{Frame, Pass, Program, device_sync, precision, refusal};
use symbi_algebra::{Domain, index};
use symbi_grid::Field;
use symbi_sim::distributed_checkpoint::BlockScalar;
use symbi_xpu::{ExecutionSpace, MemorySpace, Result};

type Cell = [isize; 2];

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Job {
    input: [usize; 5],
    output: [usize; 8],
    kind: usize,
}
const _: () = assert!(size_of::<Job>() == 112);

// safety: the job contains fourteen contiguous machine words. zero is a valid
// integer in each slot and packing supplies the addresses before dispatch.
unsafe impl symbi_algebra::FieldElement for Job {
    type Scalar = usize;
}

fn address<Sc: BlockScalar, Mem: MemorySpace>(field: &Field<Sc, 2, Mem>, c: Cell) -> usize {
    let domain = field.domain();
    assert!(domain.contains(c));
    field.as_mut_ptr().wrapping_add(domain.flat_index(c)) as usize
}

fn transfers<Sc: BlockScalar, Mem: MemorySpace>(
    store: &Store<Mem, Sc>,
    dd: usize,
    c: Cell,
) -> [usize; 6] {
    let gas = &store.fields.flux[dd];
    let field = &store.fields.mhd.as_ref().unwrap().bflux[dd][2];
    [
        &gas.den,
        gas.nrg_field().unwrap(),
        &gas.mom[0],
        &gas.mom[1],
        &gas.mom[2],
        field,
    ]
    .map(|column| address(column, c))
}

impl Job {
    fn add(&mut self, pointer: usize) {
        let next = self
            .output
            .iter_mut()
            .find(|dest| **dest == 0)
            .expect("at most four adjoining tiles");
        *next = pointer;
    }
}

pub(in super::super) struct Seam<Sc: BlockScalar, Mem: MemorySpace> {
    program: Program,
    #[cfg(test)]
    pub(in super::super) fail_scatter: bool,
    jobs: Field<Job, 1, Mem>,
    values: Field<Sc, 1, Mem>,
}

impl<Sc: BlockScalar, Mem: MemorySpace> Seam<Sc, Mem> {
    #[cfg(all(feature = "gpu", feature = "coupled-device"))]
    pub(in super::super) fn managed(boundary: Option<&Interface>) -> Result<Self> {
        Self::new(boundary, super::dispatch::gpu::compile(precision::<Sc>())?)
    }

    #[cfg(test)]
    pub(in super::super) fn replay(boundary: Option<&Interface>) -> Result<Self> {
        Self::new(boundary, super::model::Module::program(precision::<Sc>()))
    }

    fn new(interface: Option<&Interface>, program: Program) -> Result<Self> {
        // tile publications stream through bounded scratch. directed
        // exchanges retain a complete local seam until the sends finish.
        let mut lanes = 1024;
        if let Some(boundary) = interface {
            lanes = lanes
                .max(boundary.corners.len())
                .max(boundary.footprint.len());
            for dd in 0..2 {
                lanes = lanes
                    .max(boundary.transverse[dd].len())
                    .max(boundary.normal[dd].len().saturating_mul(6));
            }
        }
        if lanes > i32::MAX as usize {
            return Err(refusal("coupled interface exceeds device lane range"));
        }
        let domain = Domain::new([index("transfer").over(lanes)]);
        Ok(Self {
            program,
            #[cfg(test)]
            fail_scatter: false,
            jobs: Field::zeros(&domain)?,
            values: Field::zeros(&domain)?,
        })
    }

    fn submit(&self, count: usize, pass: Pass, scale: f64, weight: f64) -> Result<()> {
        #[cfg(test)]
        if self.fail_scatter && pass == Pass::ScatterSeam {
            return Err(refusal("injected launch failure"));
        }
        if count == 0 {
            Ok(())
        } else {
            // this frame uses the indexed fields only. the remaining members
            // are scalars and raw pointers whose zero bits are valid.
            let frame = Frame {
                scale,
                weight,
                jobs: self.jobs.as_mut_ptr().cast(),
                values: self.values.as_mut_ptr().cast(),
                // safety: the remaining C descriptor members are numeric slots and raw pointers.
                // zero represents an unused binding.
                ..unsafe { std::mem::zeroed() }
            };
            let result = self.program.run(frame, count as u32, pass);
            device_sync::<Mem>();
            result
        }
    }

    // halo multiplicity varies by tile. flush full batches locally and
    // agree once after every worker has finished its own footprint.
    pub(in super::super) fn sample(
        &self,
        window: super::super::forecast::Window<Sc, Mem>,
        buffer: &super::super::buffer::Buffer<Sc, Mem>,
        time: f64,
    ) -> Result<()> {
        let z = 0.5 * (window.half as f64 + time);
        let mut count = 0;
        let mut result = Ok(());
        for &cell in window.footprint {
            let ii = window.mesh.index(cell);
            if !window.path[0].contains(ii) {
                continue;
            }
            let path = window.path.map(|row| row.pointer(ii));
            buffer.copies(cell, |block, c| {
                // pointer formation borrows the three live point arrays.
                // addr_of computes the field offsets without a host read.
                let mut primitive = Job {
                    kind: 8,
                    ..Default::default()
                };
                let mut faces = Job {
                    kind: 2,
                    ..Default::default()
                };
                for (jj, node) in path.into_iter().enumerate() {
                    // the point addresses are bounds checked by Rows::pointer.
                    // safety: the node address selects an allocated record. raw field addresses
                    // preserve its layout without reading device memory.
                    unsafe {
                        primitive.input[jj] = (&raw const (*node).q) as usize;
                        faces.input[jj] = (&raw const (*node).b) as usize;
                    }
                }
                for (kk, field) in block.fields.iter().enumerate() {
                    primitive.output[kk] = address(field, c);
                }
                for dd in 0..2 {
                    faces.output[dd] = address(&block.faces[dd], c);
                }
                for job in [primitive, faces] {
                    if result.is_err() {
                        return;
                    }
                    self.jobs.set([count as isize], job);
                    count += 1;
                    if count == self.jobs.domain().volume() {
                        result = self.submit(count, Pass::SampleWindow, 0., z);
                        count = 0;
                    }
                }
            });
            result?;
            result = Ok(());
        }
        self.submit(count, Pass::SampleWindow, 0., z)
    }

    fn batch<const N: usize>(
        &self,
        team: &mut Team,
        cells: &[Cell],
        route: Route,
        bind: impl Fn(Cell) -> [Job; N],
    ) -> Result<()> {
        let count = cells.len() * N;
        assert!(count <= self.jobs.domain().volume());
        let mut missing = false;
        for (ii, &cell) in cells.iter().enumerate() {
            let donor = !team.distributed() || route.local.contains(&ii);
            for (kk, job) in bind(cell).into_iter().enumerate() {
                missing |= donor && job.input[0] == 0;
                self.jobs.set([(ii * N + kk) as isize], job);
            }
        }
        let gathered = if missing {
            Err(refusal("missing local seam donor"))
        } else {
            self.submit(count, Pass::GatherSeam, 0., 0.0)
        };
        team.ready(gathered)?;
        let remote = team.remote::<N, Sc>(&route, |ii| {
            std::array::from_fn(|kk| *self.values.at([(ii * N + kk) as isize]))
        })?;
        for (ii, row) in remote {
            for (kk, value) in row.into_iter().enumerate() {
                self.values.set([(ii * N + kk) as isize], value);
            }
        }
        team.ready(self.submit(count, Pass::ScatterSeam, 0., 0.0))
    }

    pub(in super::super) fn share(
        &self,
        boundary: &Interface,
        tiles: &[Tree<Sc, impl ExecutionSpace, Mem>],
        parent: &Layout,
        child: &Layout,
        team: &mut Team,
    ) -> Result<()> {
        self.batch(
            team,
            &boundary.corners,
            boundary.corners_route(parent, child),
            |site| {
                let mut job = Job::default();
                if let Some((store, c)) = child.local(tiles, site.map(|x| 2 * x)) {
                    job.input[0] = address(&store.fields.mhd.as_ref().unwrap().efield[0], c);
                }
                parent.visit(tiles, site, touching(site), |store, c| {
                    let coarse = store.fields.mhd.as_ref().unwrap();
                    job.add(address(&coarse.efield[0], c));
                    job.add(address(&coarse.poynting.as_ref().unwrap().efield_own[0], c));
                });
                [job]
            },
        )?;
        for dd in 0..2 {
            self.batch(
                team,
                &boundary.transverse[dd],
                boundary.transverse_route(parent, dd),
                |site| {
                    let mut job = Job {
                        kind: 2 + dd,
                        ..Default::default()
                    };
                    if let Some((store, c)) = parent.local(tiles, site) {
                        let coarse = store.fields.mhd.as_ref().unwrap();
                        let energy = coarse.poynting.as_ref().unwrap();
                        let mut high = c;
                        high[1 - dd] += 1;
                        job.input = [
                            address(&energy.face_nrg[dd], c),
                            address(&coarse.efield[0], c),
                            address(&coarse.efield[0], high),
                            address(&coarse.bflux[dd][1 - dd], c),
                            address(&energy.face_mag[dd][1 - dd], c),
                        ];
                    }
                    parent.visit(tiles, site, adjacent(site, dd), |store, c| {
                        job.add(address(store.fields.flux[dd].nrg_field().unwrap(), c));
                    });
                    [job]
                },
            )?;
            self.batch(
                team,
                &boundary.normal[dd],
                boundary.normal_route(parent, child, dd),
                |site| {
                    let mut jobs = [Job {
                        kind: 1,
                        ..Default::default()
                    }; 6];
                    if let Some((store, lo)) = child.local(tiles, site.map(|x| 2 * x)) {
                        let mut hi = lo;
                        hi[1 - dd] += 1;
                        let low = transfers(store, dd, lo);
                        let high = transfers(store, dd, hi);
                        for (kk, job) in jobs.iter_mut().enumerate() {
                            job.input[..2].copy_from_slice(&[low[kk], high[kk]]);
                        }
                    }
                    parent.visit(tiles, site, adjacent(site, dd), |store, c| {
                        for (job, dest) in jobs.iter_mut().zip(transfers(store, dd, c)) {
                            job.add(dest);
                        }
                    });
                    jobs
                },
            )?;
        }
        Ok(())
    }
}
