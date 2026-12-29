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
    PredictionCounts, StageArgs, Store,
    fan::Point,
    geometry::{Q, U},
    history::{View, predict},
    mesh::Mesh,
};

fn stored(s: &Store, ii: usize, mesh: Mesh) -> Q {
    let c = mesh.cell(ii);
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
fn input(s: &Store, ii: usize, mesh: Mesh) -> Point {
    let c = mesh.cell(ii);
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

fn flux(s: &Store, dd: usize, c: [isize; 2]) -> U {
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

pub(super) struct Workspace {
    pub(super) mesh: Mesh,
    pub(super) start: Vec<Q>,
    pub(super) nodes: [Vec<Point>; 2],
    pub(super) faces: Vec<U>,
    pub(super) edges: Vec<f64>,
    intercept: Vec<f64>,
    carry: Vec<U>,
    entry_carry: Vec<U>,
    pending: Vec<U>,
    pub(super) corrected: bool,
    pub(super) predicted: bool,
    pub(super) counts: PredictionCounts,
}

impl Workspace {
    pub(super) fn new(mesh: Mesh) -> Self {
        let size = mesh.size;
        Self {
            mesh,
            start: Vec::with_capacity(size),
            nodes: std::array::from_fn(|_| Vec::with_capacity(size)),
            faces: vec![[0.; 6]; size * 2],
            edges: vec![0.; size],
            intercept: vec![0.; size * 2],
            entry_carry: Vec::new(),
            carry: vec![[0.; 6]; size],
            pending: vec![[0.; 6]; size],
            corrected: false,
            predicted: false,
            counts: PredictionCounts::default(),
        }
    }

    pub(super) fn transfer(&mut self, s: &Store, args: StageArgs) -> bool {
        let mesh = self.mesh;
        if args.stage == 0 {
            self.start.clear();
            self.start
                .extend((0..mesh.size).map(|ii| stored(s, ii, mesh)));
            self.corrected = false;
        }
        if self.corrected {
            return false;
        }
        if args.stage < 2 {
            let points = &mut self.nodes[args.stage];
            points.clear();
            points.extend((0..mesh.size).map(|ii| input(s, ii, mesh)));
            let emf = &s.fields.mhd.as_ref().unwrap().efield[0];
            let join = |x: f64, y: f64| if args.stage == 0 { y } else { 0.25 * (x + y) };
            for (ii, e) in self.edges.iter_mut().enumerate() {
                if !mesh.corner(ii) {
                    continue;
                }
                *e = join(*e, *emf.at(mesh.cell(ii)));
            }
            for (ii, f) in self.faces.iter_mut().enumerate() {
                if !mesh.face(ii, false) {
                    continue;
                }
                let a = flux(s, ii / mesh.size, mesh.cell(ii));
                *f = std::array::from_fn(|jj| join(f[jj], a[jj]));
            }
            // retain the first two conservative increments before the
            // forecast replaces the face scratch in the last stage.
            if args.stage == 0 {
                return false;
            }
            let scale = args.dt / s.geom.dx[0];
            for (ii, du) in self.pending.iter_mut().enumerate() {
                if !mesh.interior(ii) {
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
            return false;
        }
        let [a, b] = &self.nodes;
        let Some(mean) = predict(a, b, &self.start, mesh, args.dt / s.geom.dx[0]) else {
            return false;
        };
        if !self.prepare(s, mean.view(None)) {
            return false;
        }
        self.install(s);
        true
    }

    // with RK3 weights (1,1,4)/6 the last sample is 3/2 times the
    // forecast mean minus a quarter of each earlier transfer. prepare
    // every slot before publishing any change to the stage fields.
    pub(super) fn prepare(&mut self, s: &Store, mean: View<'_>) -> bool {
        let mesh = self.mesh;
        let m = s.fields.mhd.as_ref().unwrap();
        let p = m.poynting.as_ref().unwrap();
        for (ii, edge) in self.edges.iter_mut().enumerate() {
            if !mesh.corner(ii) {
                continue;
            }
            let e = mean.edge(ii);
            *edge = 1.5 * e[0] - *edge;
            if !edge.is_finite() {
                return false;
            }
        }
        for (ii, f) in self.faces.iter_mut().enumerate() {
            if !mesh.face(ii, false) {
                continue;
            }
            let dd = ii / mesh.size;
            let jj = ii % mesh.size;
            let c = mesh.cell(jj);
            let avg = mean.flux(ii);
            *f = std::array::from_fn(|kk| 1.5 * avg[kk] - f[kk]);
            // the intercept includes the covariance of EMF and resolved
            // field. a replacement corner changes the energy by its change
            // in mean EMF times the standing face's resolved field.
            let emf = 0.5 * (self.edges[jj] + self.edges[mesh.above(jj, 1 - dd)]);
            let oriented = if dd == 0 { -emf } else { emf };
            let change = (oriented - m.bflux[dd][1 - dd].at(c)) * p.face_mag[dd][1 - dd].at(c);
            self.intercept[ii] = f[1] - change;
            f[1] = self.intercept[ii] + change;
            if !f.iter().all(|x| x.is_finite()) {
                return false;
            }
        }
        true
    }

    pub(super) fn install(&self, s: &Store) {
        let mesh = self.mesh;
        let m = s.fields.mhd.as_ref().unwrap();
        let p = m.poynting.as_ref().unwrap();
        for c in s.geom.interior.extend(0, 0, 1).extend(1, 0, 1).iter() {
            let ii = mesh.index(c);
            m.efield[0].set(c, self.edges[ii]);
            p.efield_own[0].set(c, self.edges[ii]);
            for dd in 0..2 {
                if c[1 - dd] == s.geom.interior.spaces[1 - dd].hi {
                    continue;
                }
                let jj = ii + dd * mesh.size;
                let v = self.faces[jj];
                let f = &s.fields.flux[dd];
                p.face_nrg[dd].set(c, self.intercept[jj]);
                f.den.set(c, v[0]);
                f.nrg_field().unwrap().set(c, v[1]);
                for kk in 0..3 {
                    f.mom[kk].set(c, v[2 + kk]);
                }
                m.bflux[dd][2].set(c, v[5]);
            }
        }
    }

    // compensate the addition to the step entry. a rejected attempt
    // overwrites scratch only. the face curl remains owned by CT.
    pub(super) fn accumulate(&mut self, s: &Store, args: StageArgs) {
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
        for ii in 0..mesh.size {
            if !mesh.interior(ii) {
                continue;
            }
            let c = mesh.cell(ii);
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
