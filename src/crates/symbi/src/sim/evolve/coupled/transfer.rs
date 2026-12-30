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

fn stored(s: &Store, c: [isize; 2], ii: usize, mesh: Mesh) -> Staggered {
    let u = &s.fields.cons;
    let m = s.fields.mhd.as_ref().unwrap();
    // gas is cell-centered. each staggered component owns one
    // additional high face and only a transverse halo.
    let mut q = [0.; 8];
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
fn input(s: &Store, c: [isize; 2], ii: usize, mesh: Mesh) -> Point {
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
            0.
        }
    });
    let w = [0, 1].map(|dd| [*m.wave_speed_l[dd].at(c), *m.wave_speed_r[dd].at(c)]);
    Point { q, b, w }
}

pub(super) fn flux(s: &Store, dd: usize, c: [isize; 2]) -> Conserved {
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

pub(super) fn set_flux(s: &Store, dd: usize, c: [isize; 2], v: Conserved) {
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
type Sample = [f64; 35];
fn sample(s: &Store, c: [isize; 2], ii: usize, mesh: Mesh, entry: bool) -> Sample {
    let mut row = [0.; 35];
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

fn induction(s: &Store, c: [isize; 2], dd: usize) -> [f64; 2] {
    let m = s.fields.mhd.as_ref().unwrap();
    let p = m.poynting.as_ref().unwrap();
    [*m.bflux[dd][1 - dd].at(c), *p.face_mag[dd][1 - dd].at(c)]
}

pub(super) struct Workspace {
    pub(super) mesh: Mesh,
    pub(super) start: Rows<Staggered>,
    pub(super) packets: super::packets::Packets,
    pub(super) projection: super::projection::Projection,
    pub(super) nodes: [Nodes; 2],
    pub(super) faces: Rows<Conserved>,
    pub(super) edges: Rows<f64>,
    intercept: Rows<f64>,
    pub(super) carry: Rows<Conserved>,
    entry_carry: Rows<Conserved>,
    pending: Rows<Conserved>,
    pub(super) corrected: bool,
    pub(super) predicted: bool,
    pub(super) counts: PredictionCounts,
}

impl Workspace {
    pub(super) fn new(mesh: Mesh) -> symbi_xpu::Result<Self> {
        Self::bind(mesh, Sites::all(mesh.size))
    }
    pub(super) fn on(layout: &Layout) -> symbi_xpu::Result<Self> {
        Self::bind(layout.mesh, Sites::on(layout))
    }
    fn bind(mesh: Mesh, sites: Sites) -> symbi_xpu::Result<Self> {
        Ok(Self {
            packets: super::packets::Packets::new(sites.count())?,
            projection: super::projection::Projection::new(sites.count())?,
            mesh,
            start: sites.allocate(1),
            nodes: std::array::from_fn(|_| sites.allocate(1)),
            faces: sites.allocate(2),
            edges: sites.allocate(1),
            intercept: sites.allocate(2),
            entry_carry: sites.allocate(0),
            carry: sites.allocate(1),
            pending: sites.allocate(1),
            corrected: false,
            predicted: false,
            counts: PredictionCounts::default(),
        })
    }

    pub(super) fn transfer(&mut self, s: &Store, args: StageArgs) -> bool {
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
            self.start.resident(),
            mesh,
            args.dt / s.geom.dx[0],
            &self.projection,
            &self.packets,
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
        at: impl Fn([isize; 2]) -> (&'a Store, [isize; 2]),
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

    pub(super) fn collect(
        &mut self,
        args: StageArgs,
        map: &Layout,
        tiles: &[Tree],
        team: &mut Team,
    ) -> symbi_xpu::Result<()> {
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

    fn read_samples(
        &mut self,
        args: StageArgs,
        dx: f64,
        map: Option<&Layout>,
        rows: impl IntoIterator<Item = (usize, Sample)>,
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
        let join = |x: f64, y: f64| if args.stage == 0 { y } else { 0.25 * (x + y) };
        for (ii, row) in rows {
            if args.stage == 0 {
                self.start[ii] = row[..8].try_into().unwrap();
            }
            points[ii] = Point {
                q: row[8..16].try_into().unwrap(),
                b: [row[16], row[17]],
                w: [[row[18], row[19]], [row[20], row[21]]],
            };
            if mesh.corner(ii) {
                self.edges[ii] = join(self.edges[ii], row[22]);
            }
            for dd in 0..2 {
                let id = ii + dd * mesh.size;
                if mesh.face(id, false) {
                    let f = &mut self.faces[id];
                    *f = std::array::from_fn(|kk| join(f[kk], row[23 + 6 * dd + kk]));
                }
            }
        }
        // retain the first two conservative increments before the
        // forecast replaces the face scratch in the last stage.
        if args.stage == 0 {
            return;
        }
        let scale = args.dt / dx;
        for (ii, du) in self.pending.iter_mut() {
            if !mesh.interior(ii) || map.is_some_and(|m| !m.owns(ii)) {
                continue;
            }
            *du = std::array::from_fn(|kk| {
                let difference = |dd: usize| {
                    let base = dd * mesh.size;
                    self.faces[base + ii][kk] - self.faces[base + mesh.above(ii, dd)][kk]
                };
                scale * difference(0) + scale * difference(1)
            });
        }
        return;
    }

    // with RK3 weights (1,1,4)/6 the last sample is 3/2 times the
    // forecast mean minus a quarter of each earlier transfer. prepare
    // every slot before publishing any change to the stage fields.
    pub(super) fn prepare<'a>(
        &mut self,
        at: impl Fn([isize; 2]) -> (&'a Store, [isize; 2]),
        mean: View<'_>,
    ) -> bool {
        let mesh = self.mesh;
        self.correct(mean, None, |ii, dd| {
            let (s, c) = at(mesh.cell(ii));
            induction(s, c, dd)
        })
    }

    pub(super) fn resolve(
        &mut self,
        map: &Layout,
        tiles: &[Tree],
        team: &mut Team,
        mean: View<'_>,
    ) -> symbi_xpu::Result<bool> {
        if !team.distributed() {
            return Ok(self.prepare(|c| map.at(tiles, c), mean));
        }
        let mesh = self.mesh;
        let rows = team.rows(2 * mesh.size, &map.routes.induction, |ii| {
            let (s, c) = map.local(tiles, mesh.cell(ii))?;
            Some(if mesh.face(ii, false) {
                induction(s, c, ii / mesh.size)
            } else {
                [0.; 2]
            })
        })?;
        let rows: std::collections::HashMap<_, _> = rows.into_iter().collect();
        Ok(self.correct(mean, Some(map), |ii, dd| rows[&(ii + dd * mesh.size)]))
    }

    fn correct(
        &mut self,
        mean: View<'_>,
        map: Option<&Layout>,
        read: impl Fn(usize, usize) -> [f64; 2],
    ) -> bool {
        let mesh = self.mesh;

        for (ii, edge) in self.edges.iter_mut() {
            if !mesh.corner(ii) || map.is_some_and(|m| !m.routes.corners.contains(&ii)) {
                continue;
            }
            let e = mean.edge(ii);
            *edge = 1.5 * e[0] - *edge;
            if !edge.is_finite() {
                return false;
            }
        }
        for (ii, f) in self.faces.iter_mut() {
            if !mesh.face(ii, false) || map.is_some_and(|m| !m.touches(ii)) {
                continue;
            }
            let dd = ii / mesh.size;
            let jj = ii % mesh.size;
            let [flux, resolved] = read(jj, dd);
            let avg = mean.flux(ii);
            *f = std::array::from_fn(|kk| 1.5 * avg[kk] - f[kk]);
            // the intercept includes the covariance of EMF and resolved
            // field. a replacement corner changes the energy by its change
            // in mean EMF times the standing face's resolved field.
            let emf = 0.5 * (self.edges[jj] + self.edges[mesh.above(jj, 1 - dd)]);
            let oriented = if dd == 0 { -emf } else { emf };
            let change = (oriented - flux) * resolved;
            self.intercept[ii] = f[1] - change;
            f[1] = self.intercept[ii] + change;
            if !f.iter().all(|x| x.is_finite()) {
                return false;
            }
        }
        true
    }

    pub(super) fn install(&self, s: &Store, offset: [isize; 2]) {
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
    pub(super) fn accumulate(&mut self, s: &Store, args: StageArgs, offset: [isize; 2]) {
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
        for c in s.geom.interior.iter() {
            let ii = mesh.index(std::array::from_fn(|dd| c[dd] + offset[dd]));
            for (kk, field) in fields.iter().enumerate() {
                let mut value = self.pending[ii][kk];
                for dd in 0..2 {
                    let base = dd * mesh.size;
                    value += scale
                        * (self.faces[base + ii][kk] - self.faces[base + mesh.above(ii, dd)][kk]);
                }
                let y = args.ac * value - self.carry[ii][kk];
                let start = self.start[ii][kk];
                let total = start + y;
                self.pending[ii][kk] = (total - start) - y;
                field.set(c, total);
            }
        }
    }

    pub(super) fn save_carry(&mut self) {
        self.entry_carry.clone_from(&self.carry);
    }
    pub(super) fn restore_carry(&mut self) {
        self.carry.clone_from(&self.entry_carry);
    }
    pub(super) fn advance_carry(&mut self) {
        std::mem::swap(&mut self.pending, &mut self.carry);
    }

    pub(super) fn commit(&mut self) {
        if self.predicted && !self.corrected {
            self.advance_carry();
            self.counts.predicted += 1;
        } else {
            self.carry.fill([0.; 6]);
            if self.corrected {
                self.counts.corrected += 1;
            } else {
                self.counts.ordinary += 1;
            }
        }
    }
}
