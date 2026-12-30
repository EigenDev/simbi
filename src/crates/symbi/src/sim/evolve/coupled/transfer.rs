// =============================================================================
// transfer.rs
//
// map the predicted interval integrals onto the RK3 corrector. each periodic
// face and corner has one owner. both neighbors read its stored transfer.
//
// usage:
//   call transfer after the EMF phase, then accumulate after the gas update.
// =============================================================================
use super::{
    PredictionCounts, StageArgs, Store, Tree,
    exchange::Team,
    fan::{Nodes, Point},
    geometry::{Conserved, Staggered},
    history::{View, predict},
    mesh::Mesh,
    storage::{Rows, Sites},
    tiles::Layout,
};
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_discretize::gv::sampled::SampleKernel;
use symbi_sim::distributed_checkpoint::BlockScalar;

fn stored<Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric>(
    s: &Store<Mem, Sc>,
    c: [isize; 2],
    ii: usize,
    mesh: Mesh,
) -> Staggered<Sc> {
    let u = &s.fields.cons;
    let m = s.fields.mhd.as_ref().unwrap();
    // gas is cell-centered. each staggered component owns one
    // additional high face and only a transverse halo.
    let mut q = [Sc::ZERO; 8];
    for dd in 0..2 {
        if mesh.face(ii + dd * mesh.size, false) {
            q[6 + dd] = *m.bface[dd].at(c);
        }
    }
    if !mesh.interior(ii) {
        return q;
    }
    [
        *u.den.at(c),
        *u.nrg_field().unwrap().at(c),
        *u.mom[0].at(c),
        *u.mom[1].at(c),
        *u.mom[2].at(c),
        *m.bcell[2].at(c),
        q[6],
        q[7],
    ]
}
fn input<Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric>(
    s: &Store<Mem, Sc>,
    c: [isize; 2],
    ii: usize,
    mesh: Mesh,
) -> Point<Sc> {
    let p = &s.fields.prim;
    let m = s.fields.mhd.as_ref().unwrap();
    let q = [
        *p.rho.at(c),
        *p.pre_field().unwrap().at(c),
        *p.vel[0].at(c),
        *p.vel[1].at(c),
        *p.vel[2].at(c),
        *m.bcell[0].at(c),
        *m.bcell[1].at(c),
        *m.bcell[2].at(c),
    ];
    let b = [0, 1].map(|dd| {
        if mesh.face(ii + dd * mesh.size, true) {
            *m.bface[dd].at(c)
        } else {
            Sc::ZERO
        }
    });
    let w = [0, 1].map(|dd| [*m.wave_speed_l[dd].at(c), *m.wave_speed_r[dd].at(c)]);
    Point { q, b, w }
}

pub(super) fn flux<Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric>(
    s: &Store<Mem, Sc>,
    dd: usize,
    c: [isize; 2],
) -> Conserved<Sc> {
    let f = &s.fields.flux[dd];
    [
        *f.den.at(c),
        *f.nrg_field().unwrap().at(c),
        *f.mom[0].at(c),
        *f.mom[1].at(c),
        *f.mom[2].at(c),
        *s.fields.mhd.as_ref().unwrap().bflux[dd][2].at(c),
    ]
}

pub(super) fn set_flux<Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric>(
    s: &Store<Mem, Sc>,
    dd: usize,
    c: [isize; 2],
    v: Conserved<Sc>,
) {
    let f = &s.fields.flux[dd];
    f.den.set(c, v[0]);
    f.nrg_field().unwrap().set(c, v[1]);
    for kk in 0..3 {
        f.mom[kk].set(c, v[2 + kk]);
    }
    s.fields.mhd.as_ref().unwrap().bflux[dd][2].set(c, v[5]);
}

// one canonical sample contains the entry, the recovered node, the
// corner EMF and both six-component face transfers in axis order.
type Sample<Sc> = [Sc; 35];
fn sample<Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric>(
    s: &Store<Mem, Sc>,
    c: [isize; 2],
    ii: usize,
    mesh: Mesh,
    entry: bool,
) -> Sample<Sc> {
    let mut row = [Sc::ZERO; 35];
    if entry {
        row[..8].copy_from_slice(&stored(s, c, ii, mesh));
    }
    let p = input(s, c, ii, mesh);
    row[8..16].copy_from_slice(&p.q);
    row[16..18].copy_from_slice(&p.b);
    row[18..22].copy_from_slice(p.w.as_flattened());
    if mesh.corner(ii) {
        row[22] = *s.fields.mhd.as_ref().unwrap().efield[0].at(c);
    }
    for dd in 0..2 {
        if mesh.face(ii + dd * mesh.size, false) {
            row[23 + dd * 6..29 + dd * 6].copy_from_slice(&flux(s, dd, c));
        }
    }
    row
}

fn induction<Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric>(
    s: &Store<Mem, Sc>,
    c: [isize; 2],
    dd: usize,
) -> [Sc; 2] {
    let m = s.fields.mhd.as_ref().unwrap();
    let p = m.poynting.as_ref().unwrap();
    [*m.bflux[dd][1 - dd].at(c), *p.face_mag[dd][1 - dd].at(c)]
}

pub(super) struct Workspace<
    Mem: symbi_xpu::MemorySpace = symbi_xpu::HostMemory,
    Sc: Scalar + OrderedNumeric = f64,
> {
    pub(super) mesh: Mesh,
    pub(super) start: Rows<Staggered<Sc>, Mem>,
    pub(super) packets: super::packets::Packets<Mem, Sc>,
    pub(super) projection: super::projection::Projection<Sc, Mem>,
    forecast: Option<super::history::Forecast<Mem, Sc>>,
    pub(super) nodes: [Nodes<Mem, Sc>; 2],
    pub(super) faces: Rows<Conserved<Sc>, Mem>,
    pub(super) edges: Rows<Sc, Mem>,
    pub(super) intercept: Rows<Sc, Mem>,
    pub(super) carry: Rows<Conserved<Sc>, Mem>,
    // substeps rotate two trial buffers. the published carry stays
    // immutable until every worker accepts the entire root interval.
    trial: Rows<Conserved<Sc>, Mem>,
    has_trial: bool,
    pub(super) pending: Rows<Conserved<Sc>, Mem>,
    pub(super) corrected: bool,
    pub(super) predicted: bool,
    pub(super) counts: PredictionCounts,
}

impl<Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric> Workspace<Mem, Sc> {
    pub(super) fn new(mesh: Mesh) -> symbi_xpu::Result<Self> {
        let sites = Sites::all(mesh.size);
        let forecast = super::history::Forecast::new(&sites)?;
        Self::bind(mesh, sites, Some(forecast))
    }
}

impl<Mem: symbi_xpu::MemorySpace, Sc: BlockScalar> Workspace<Mem, Sc> {
    pub(super) fn on(layout: &Layout) -> symbi_xpu::Result<Self> {
        Self::bind(layout.mesh, Sites::on(layout), None)
    }
}

impl<Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric> Workspace<Mem, Sc> {
    fn bind(
        mesh: Mesh,
        sites: Sites,
        forecast: Option<super::history::Forecast<Mem, Sc>>,
    ) -> symbi_xpu::Result<Self> {
        Ok(Self {
            packets: super::packets::Packets::new(sites.count())?,
            projection: super::projection::Projection::new(sites.count())?,
            mesh,
            start: sites.allocate(1)?,
            forecast,
            nodes: [sites.allocate(1)?, sites.allocate(1)?],
            faces: sites.allocate(2)?,
            edges: sites.allocate(1)?,
            intercept: sites.allocate(2)?,
            trial: sites.allocate(1)?,
            has_trial: false,
            carry: sites.allocate(1)?,
            pending: sites.allocate(1)?,
            corrected: false,
            predicted: false,
            counts: PredictionCounts::default(),
        })
    }

    pub(super) fn transfer(&mut self, s: &Store<Mem, Sc>, args: StageArgs) -> bool {
        let mesh = self.mesh;
        if args.stage < 2 {
            self.capture(args, s.geom.dx[0], |c| (s, c));
            return false;
        }
        if self.corrected {
            return false;
        }
        let [a, b] = &self.nodes;
        let Some(mean) = predict(
            a,
            b,
            &self.start,
            mesh,
            args.dt / s.geom.dx[0],
            &self.projection,
            &self.packets,
            self.forecast.as_mut().expect("single-grid forecast"),
        ) else {
            return false;
        };
        if !self.prepare(|c| (s, c), mean.view(None)) {
            return false;
        }
        self.install(s, [0; 2]);
        true
    }

    pub(super) fn capture<'a>(
        &mut self,
        args: StageArgs,
        dx: f64,
        at: impl Fn([isize; 2]) -> (&'a Store<Mem, Sc>, [isize; 2]),
    ) {
        let mesh = self.mesh;
        self.read_samples(
            args,
            dx,
            None,
            (0..mesh.size).map(|ii| {
                let (s, c) = at(mesh.cell(ii));
                (ii, sample(s, c, ii, mesh, args.stage == 0))
            }),
        );
    }
}

impl<Mem: symbi_xpu::MemorySpace, Sc: BlockScalar> Workspace<Mem, Sc> {
    pub(super) fn collect(
        &mut self,
        args: StageArgs,
        map: &Layout,
        tiles: &[Tree<Sc, impl symbi_xpu::ExecutionSpace, Mem>],
        team: &mut Team,
    ) -> symbi_xpu::Result<()> {
        symbi_exec::engine::device_sync::<Mem>();
        if !team.distributed() {
            self.capture(args, map.dx, |c| map.at(tiles, c));
            return Ok(());
        }
        let mesh = self.mesh;
        let rows = team.rows(mesh.size, &map.routes.samples, |ii| {
            let (s, c) = map.local(tiles, mesh.cell(ii))?;
            Some(sample(s, c, ii, mesh, args.stage == 0))
        })?;
        self.read_samples(args, map.dx, Some(map), rows);
        Ok(())
    }
}

impl<Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric> Workspace<Mem, Sc> {
    fn read_samples(
        &mut self,
        args: StageArgs,
        dx: f64,
        map: Option<&Layout>,
        rows: impl IntoIterator<Item = (usize, Sample<Sc>)>,
    ) {
        let mesh = self.mesh;
        if args.stage == 0 {
            self.corrected = false;
        }
        if self.corrected {
            return;
        }
        debug_assert!(args.stage < 2);
        let points = &mut self.nodes[args.stage];
        let start = &mut self.start;
        let mut state = (&mut self.edges, &mut self.faces);
        let samples = rows.into_iter().map(|(ii, row)| {
            if args.stage == 0 {
                start.set(ii, row[..8].try_into().unwrap());
            }
            points.set(
                ii,
                Point {
                    q: row[8..16].try_into().unwrap(),
                    b: [row[16], row[17]],
                    w: [[row[18], row[19]], [row[20], row[21]]],
                },
            );
            (ii, <[Sc; 13]>::try_from(&row[22..]).unwrap())
        });
        type History<'a, M, Sc> = (&'a mut Rows<Sc, M>, &'a mut Rows<Conserved<Sc>, M>);
        let publish =
            |state: &mut History<'_, Mem, Sc>, (ii, _): (usize, [Sc; 13]), row: [Sc; 13]| {
                if mesh.corner(ii) {
                    state.0.set(ii, row[0]);
                }
                for dd in 0..2 {
                    let id = ii + dd * mesh.size;
                    if mesh.face(id, false) {
                        state
                            .1
                            .set(id, std::array::from_fn(|kk| row[1 + 6 * dd + kk]));
                    }
                }
            };
        if args.stage == 0 {
            for sample in samples {
                publish(&mut state, sample, sample.1);
            }
            return;
        }
        self.packets.apply(
            SampleKernel::History,
            &mut state,
            samples,
            |history, (ii, current)| {
                let mut row = [Sc::ZERO; 26];
                row[0] = history.0[ii];
                for dd in 0..2 {
                    row[1 + 6 * dd..7 + 6 * dd].copy_from_slice(&history.1[ii + dd * mesh.size]);
                }
                row[13..].copy_from_slice(&current);
                row
            },
            publish,
        );

        let scale = args.dt / dx;
        let sites = self
            .pending
            .keys()
            .filter(|&ii| mesh.interior(ii) && map.is_none_or(|m| m.owns(ii)));
        self.packets.apply(
            SampleKernel::Divergence,
            &mut self.pending,
            sites,
            |_, ii| {
                let mut row = [Sc::ZERO; 25];
                gather_faces(|face| self.faces[face], mesh, ii, &mut row);
                row[24] = Sc::from_f64(scale);
                row
            },
            |pending, ii, value: Conserved<Sc>| pending.set(ii, value),
        );
    }

    // with RK3 weights (1,1,4)/6 the last sample is 3/2 times the
    // forecast mean minus a quarter of each earlier transfer. prepare
    // every slot before publishing any change to the stage fields.
    pub(super) fn prepare<'a>(
        &mut self,
        at: impl Fn([isize; 2]) -> (&'a Store<Mem, Sc>, [isize; 2]),
        mean: View<'_>,
    ) -> bool {
        let mesh = self.mesh;
        self.correct(mean, None, |ii, dd| {
            let (s, c) = at(mesh.cell(ii));
            induction(s, c, dd)
        })
    }
}

impl<Mem: symbi_xpu::MemorySpace, Sc: BlockScalar> Workspace<Mem, Sc> {
    pub(super) fn resolve(
        &mut self,
        map: &Layout,
        tiles: &[Tree<Sc, impl symbi_xpu::ExecutionSpace, Mem>],
        team: &mut Team,
        mean: View<'_>,
    ) -> symbi_xpu::Result<bool> {
        symbi_exec::engine::device_sync::<Mem>();
        if !team.distributed() {
            return Ok(self.prepare(|c| map.at(tiles, c), mean));
        }
        let mesh = self.mesh;
        let rows = team.rows(2 * mesh.size, &map.routes.induction, |ii| {
            let (s, c) = map.local(tiles, mesh.cell(ii))?;
            Some(if mesh.face(ii, false) {
                induction(s, c, ii / mesh.size)
            } else {
                [Sc::ZERO; 2]
            })
        })?;
        let rows: std::collections::HashMap<_, _> = rows.into_iter().collect();
        Ok(self.correct(mean, Some(map), |ii, dd| rows[&(ii + dd * mesh.size)]))
    }
}

impl<Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric> Workspace<Mem, Sc> {
    fn correct(
        &mut self,
        mean: View<'_>,
        map: Option<&Layout>,
        read: impl Fn(usize, usize) -> [Sc; 2],
    ) -> bool {
        let mesh = self.mesh;

        let corners = self
            .edges
            .keys()
            .filter(|&ii| mesh.corner(ii) && map.is_none_or(|m| m.routes.corners.contains(&ii)));
        let mut finite = true;
        self.packets.apply(
            SampleKernel::EdgeTransfer,
            &mut self.edges,
            corners,
            |edges, ii| [Sc::from_f64(mean.edge(ii)[0]), edges[ii]],
            |edges, ii, [value]| {
                finite &= value.to_f64().is_finite();
                edges.set(ii, value);
            },
        );
        if !finite {
            return false;
        }
        let faces = self
            .faces
            .keys()
            .filter(|&ii| mesh.face(ii, false) && map.is_none_or(|m| m.touches(ii)));
        self.packets.apply(
            SampleKernel::FaceTransfer,
            &mut self.faces,
            faces,
            |history, ii| {
                let dd = ii / mesh.size;
                let jj = ii % mesh.size;
                let [flux, resolved] = read(jj, dd);
                let mut row = [Sc::ZERO; 17];
                row[..6].copy_from_slice(&mean.flux(ii).map(Sc::from_f64));
                row[6..12].copy_from_slice(&history[ii]);
                row[12..].copy_from_slice(&[
                    self.edges[jj],
                    self.edges[mesh.above(jj, 1 - dd)],
                    flux,
                    resolved,
                    Sc::from_f64(if dd == 0 { -0.5 } else { 0.5 }),
                ]);
                row
            },
            |history, ii, row: [Sc; 7]| {
                finite &= row.iter().all(|value| value.to_f64().is_finite());
                self.intercept.set(ii, row[6]);
                history.set(ii, row[..6].try_into().unwrap());
            },
        );
        finite
    }

    pub(super) fn install(&self, s: &Store<Mem, Sc>, offset: [isize; 2]) {
        let mesh = self.mesh;
        let m = s.fields.mhd.as_ref().unwrap();
        let p = m.poynting.as_ref().unwrap();
        for c in s.geom.interior.extend(0, 0, 1).extend(1, 0, 1).iter() {
            let ii = mesh.index(std::array::from_fn(|dd| c[dd] + offset[dd]));
            m.efield[0].set(c, self.edges[ii]);
            p.efield_own[0].set(c, self.edges[ii]);
            for dd in 0..2 {
                if c[1 - dd] == s.geom.interior.spaces[1 - dd].hi {
                    continue;
                }
                let jj = ii + dd * mesh.size;
                p.face_nrg[dd].set(c, self.intercept[jj]);
                set_flux(s, dd, c, self.faces[jj]);
            }
        }
    }

    // compensate the addition to the step entry. a rejected attempt
    // overwrites scratch only. the face curl remains owned by CT.
    pub(super) fn accumulate(&mut self, s: &Store<Mem, Sc>, args: StageArgs, offset: [isize; 2]) {
        let mesh = self.mesh;
        let m = s.fields.mhd.as_ref().unwrap();
        let u = &s.fields.cons;
        let fields = [
            &u.den,
            u.nrg_field().unwrap(),
            &u.mom[0],
            &u.mom[1],
            &u.mom[2],
            &m.bcell[2],
        ];
        let scale = args.dt / s.geom.dx[0];
        let cells = s.geom.interior.iter().map(|cell| {
            let ii = mesh.index(std::array::from_fn(|dd| cell[dd] + offset[dd]));
            (cell, ii)
        });
        symbi_exec::engine::device_sync::<Mem>();
        let prior = if self.has_trial {
            &self.trial
        } else {
            &self.carry
        };
        self.packets.apply(
            SampleKernel::Accumulate,
            &mut self.pending,
            cells,
            |pending, (_, ii)| {
                let mut row = [Sc::ZERO; 44];
                gather_faces(|face| self.faces[face], mesh, ii, &mut row);
                row[24..30].copy_from_slice(&pending[ii]);
                row[30..36].copy_from_slice(&prior[ii]);
                row[36..42].copy_from_slice(&self.start[ii][..6]);
                row[42] = Sc::from_f64(scale);
                row[43] = Sc::from_f64(args.ac);
                row
            },
            |pending, (cell, ii), result: [Sc; 12]| {
                for (field, value) in fields.iter().zip(result) {
                    field.set(cell, value);
                }
                pending.set(ii, result[6..].try_into().unwrap());
            },
        );
    }

    #[cfg(any(test, all(feature = "gpu", feature = "coupled-device")))]
    pub(super) fn prior(&self) -> &Rows<Conserved<Sc>, Mem> {
        if self.has_trial {
            &self.trial
        } else {
            &self.carry
        }
    }

    pub(super) fn begin_attempt(&mut self) {
        self.has_trial = false;
    }

    pub(super) fn finish_substep(&mut self) {
        std::mem::swap(&mut self.pending, &mut self.trial);
        self.has_trial = true;
    }

    pub(super) fn publish_interval(&mut self) {
        assert!(self.has_trial);
        std::mem::swap(&mut self.trial, &mut self.carry);
        self.has_trial = false;
    }

    pub(super) fn commit(&mut self) {
        if self.predicted && !self.corrected {
            std::mem::swap(&mut self.pending, &mut self.carry);
            self.counts.predicted += 1;
        } else {
            self.carry.fill([Sc::ZERO; 6]);
            if self.corrected {
                self.counts.corrected += 1;
            } else {
                self.counts.ordinary += 1;
            }
        }
    }
}

// the low face of the next cell owns the high transfer at a periodic cut.
pub(super) fn gather_faces<Sc: Copy>(
    flux: impl Fn(usize) -> Conserved<Sc>,
    mesh: Mesh,
    ii: usize,
    row: &mut [Sc],
) {
    for dd in 0..2 {
        let base = dd * mesh.size;
        let offset = 12 * dd;
        row[offset..offset + 6].copy_from_slice(&flux(base + ii));
        row[offset + 6..offset + 12].copy_from_slice(&flux(base + mesh.above(ii, dd)));
    }
}
