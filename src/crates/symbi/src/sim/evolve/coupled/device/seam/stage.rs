// =============================================================================
// stage.rs
//
// publish predicted face and corner transfers and accumulate the six gas
// and induction slots on a rectangular tile. sparse rows include cut halos.
//
// usage:
//   seam.publish(work,store,offset)?;
// =============================================================================
use super::super::super::{StageArgs, Workspace};
use super::{Cell, Job, Pass, Seam, Store, address, transfers};
use symbi_sim::distributed_checkpoint::BlockScalar;
use symbi_xpu::{MemorySpace, Result};

impl<Sc: BlockScalar, Mem: MemorySpace> Seam<Sc, Mem> {
    pub(in super::super::super) fn copy<'a>(
        &self,
        moves: impl Iterator<
            Item = (
                (&'a symbi_grid::Field<Sc, 2, Mem>, Cell),
                (&'a symbi_grid::Field<Sc, 2, Mem>, Cell),
            ),
        >,
    ) -> Result<()> {
        self.apply(
            Pass::CopyHalo,
            0.,
            0.,
            moves.map(|((dst, to), (src, from))| {
                let mut job = Job::default();
                job.input[0] = address(src, from);
                job.output[0] = address(dst, to);
                job
            }),
        )
    }

    fn apply(
        &self,
        pass: Pass,
        scale: f64,
        weight: f64,
        sites: impl Iterator<Item = Job>,
    ) -> Result<()> {
        let mut used = 0;
        for job in sites {
            self.jobs.set([used as isize], job);
            used += 1;
            if used == self.jobs.domain().volume() {
                self.submit(used, pass, scale, weight)?;
                used = 0;
            }
        }
        self.submit(used, pass, scale, weight)
    }

    pub(in super::super::super) fn publish(
        &self,
        w: &Workspace<Mem, Sc>,
        s: &Store<Mem, Sc>,
        offset: Cell,
    ) -> Result<()> {
        let field = s.fields.mhd.as_ref().unwrap();
        let energy = field.poynting.as_ref().unwrap();
        let cells = &s.geom.interior;
        let index = |c: Cell| w.mesh.index(std::array::from_fn(|dd| c[dd] + offset[dd]));
        let vertices = cells.extend(0, 0, 1).extend(1, 0, 1);
        let corners = vertices.iter().map(|c| {
            let mut job = Job::default();
            job.input[0] = w.edges.pointer(index(c)) as usize;
            job.output[0] = address(&field.efield[0], c);
            job.output[1] = address(&energy.efield_own[0], c);
            job
        });
        self.apply(Pass::PublishTile, 0., 0., corners)?;
        for dd in 0..2 {
            let faces = cells.extend(dd, 0, 1);
            self.apply(
                Pass::PublishTile,
                0.,
                0.,
                faces.iter().map(|c| {
                    let ii = index(c) + dd * w.mesh.size;
                    let mut job = Job {
                        kind: 1,
                        ..Default::default()
                    };
                    job.input[0] = w.faces.pointer(ii) as usize;
                    job.input[1] = w.intercept.pointer(ii) as usize;
                    job.output[..6].copy_from_slice(&transfers(s, dd, c));
                    job.output[6] = address(&energy.face_nrg[dd], c);
                    job
                }),
            )?;
        }
        Ok(())
    }

    pub(in super::super::super) fn accumulate(
        &self,
        w: &mut Workspace<Mem, Sc>,
        s: &Store<Mem, Sc>,
        args: StageArgs,
        offset: Cell,
    ) -> Result<()> {
        let gas = &s.fields.cons;
        let columns = [
            &gas.den,
            gas.nrg_field().unwrap(),
            &gas.mom[0],
            &gas.mom[1],
            &gas.mom[2],
            &s.fields.mhd.as_ref().unwrap().bcell[2],
        ];
        let mesh = w.mesh;
        let cells = s.geom.interior.iter().map(|c| {
            let ii = mesh.index(std::array::from_fn(|dd| c[dd] + offset[dd]));
            let mut job = Job::default();
            for dd in 0..2 {
                let base = dd * mesh.size;
                job.input[dd * 2] = w.faces.pointer(base + ii) as usize;
                job.input[dd * 2 + 1] = w.faces.pointer(base + mesh.above(ii, dd)) as usize;
            }
            job.input[4] = w.start.pointer(ii) as usize;
            job.output[..6].copy_from_slice(&columns.map(|field| address(field, c)));
            job.output[6] = w.prior().pointer(ii) as usize;
            job.output[7] = w.pending.pointer(ii) as usize;
            job
        });
        self.apply(Pass::AccumulateTile, args.dt / s.geom.dx[0], args.ac, cells)
    }
}
