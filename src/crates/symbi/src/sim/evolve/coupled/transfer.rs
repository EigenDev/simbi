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
    geometry::{Q, U, above, cell},
    history::{Grid, predict},
};

fn stored(s: &Store, ii: usize, n: usize) -> Q {
    let c = cell(ii, n);
    let u = &s.fields.cons;
    let m = s.fields.mhd.as_ref().unwrap();
    [
        *u.den.at(c),
        *u.nrg_field().unwrap().at(c),
        *u.mom[0].at(c),
        *u.mom[1].at(c),
        *u.mom[2].at(c),
        *m.bcell[2].at(c),
        *m.bface[0].at(c),
        *m.bface[1].at(c),
    ]
}
fn input(s: &Store, ii: usize, n: usize) -> Point {
    let c = cell(ii, n);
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
    let b = [0, 1].map(|dd| *m.bface[dd].at(c));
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
    n: usize,
    start: Vec<Q>,
    nodes: [Vec<Point>; 2],
    faces: Vec<U>,
    edges: Vec<f64>,
    intercept: Vec<f64>,
    carry: Vec<U>,
    pending: Vec<U>,
    pub(super) corrected: bool,
    pub(super) predicted: bool,
    pub(super) counts: PredictionCounts,
}

impl Workspace {
    pub(super) fn new(n: usize) -> Self {
        let size = n * n;
        Self {
            n,
            start: Vec::with_capacity(size),
            nodes: std::array::from_fn(|_| Vec::with_capacity(size)),
            faces: vec![[0.; 6]; size * 2],
            edges: vec![0.; size],
            intercept: vec![0.; size * 2],
            carry: vec![[0.; 6]; size],
            pending: vec![[0.; 6]; size],
            corrected: false,
            predicted: false,
            counts: PredictionCounts::default(),
        }
    }

    pub(super) fn transfer(&mut self, s: &Store, args: StageArgs) -> bool {
        let n = self.n;
        if args.stage == 0 {
            self.start.clear();
            self.start.extend((0..n * n).map(|ii| stored(s, ii, n)));
            self.corrected = false;
        }
        if self.corrected {
            return false;
        }
        if args.stage < 2 {
            let points = &mut self.nodes[args.stage];
            points.clear();
            points.extend((0..n * n).map(|ii| input(s, ii, n)));
            let emf = &s.fields.mhd.as_ref().unwrap().efield[0];
            let join = |x: f64, y: f64| if args.stage == 0 { y } else { 0.25 * (x + y) };
            for (ii, e) in self.edges.iter_mut().enumerate() {
                *e = join(*e, *emf.at(cell(ii, n)));
            }
            for (ii, f) in self.faces.iter_mut().enumerate() {
                let a = flux(s, ii / (n * n), cell(ii, n));
                *f = std::array::from_fn(|jj| join(f[jj], a[jj]));
            }
            // retain the first two conservative increments before the
            // forecast replaces the face scratch in the last stage.
            if args.stage == 0 {
                return false;
            }
            let scale = args.dt / s.geom.dx[0];
            for (ii, du) in self.pending.iter_mut().enumerate() {
                *du = std::array::from_fn(|kk| {
                    let difference = |dd: usize| {
                        let base = dd * n * n;
                        self.faces[base + ii][kk] - self.faces[base + above(ii, dd, n)][kk]
                    };
                    scale * difference(0) + scale * difference(1)
                });
            }
            return false;
        }
        let [a, b] = &self.nodes;
        let Some(mean) = predict(a, b, &self.start, n, args.dt / s.geom.dx[0]) else {
            return false;
        };
        if !self.prepare(s, mean) {
            return false;
        }
        self.install(s);
        true
    }

    // with RK3 weights (1,1,4)/6 the last sample is 3/2 times the
    // forecast mean minus a quarter of each earlier transfer. prepare
    // every slot before publishing any change to the stage fields.
    fn prepare(&mut self, s: &Store, mean: Grid) -> bool {
        let n = self.n;
        let m = s.fields.mhd.as_ref().unwrap();
        let p = m.poynting.as_ref().unwrap();
        for (edge, e) in self.edges.iter_mut().zip(&mean.edges) {
            *edge = 1.5 * e[0] - *edge;
            if !edge.is_finite() {
                return false;
            }
        }
        for (ii, f) in self.faces.iter_mut().enumerate() {
            let dd = ii / (n * n);
            let jj = ii % (n * n);
            let c = cell(jj, n);
            let avg = mean.flux(ii);
            *f = std::array::from_fn(|kk| 1.5 * avg[kk] - f[kk]);
            // the intercept includes the covariance of EMF and resolved
            // field. a replacement corner changes the energy by its change
            // in mean EMF times the standing face's resolved field.
            let emf = 0.5 * (self.edges[jj] + self.edges[above(jj, 1 - dd, n)]);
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

    fn install(&self, s: &Store) {
        let n = self.n;
        let m = s.fields.mhd.as_ref().unwrap();
        let p = m.poynting.as_ref().unwrap();
        for c in s.geom.interior.extend(0, 0, 1).extend(1, 0, 1).iter() {
            let ii = c[0] as usize % n + n * (c[1] as usize % n);
            m.efield[0].set(c, self.edges[ii]);
            p.efield_own[0].set(c, self.edges[ii]);
            for dd in 0..2 {
                if c[1 - dd] == n as isize {
                    continue;
                }
                let jj = ii + dd * n * n;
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
        let n = self.n;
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
        for ii in 0..n * n {
            let c = cell(ii, n);
            for (kk, field) in fields.iter().enumerate() {
                let mut value = self.pending[ii][kk];
                for dd in 0..2 {
                    let base = dd * n * n;
                    value += scale
                        * (self.faces[base + ii][kk] - self.faces[base + above(ii, dd, n)][kk]);
                }
                let y = args.ac * value - self.carry[ii][kk];
                let start = self.start[ii][kk];
                let total = start + y;
                self.pending[ii][kk] = (total - start) - y;
                field.set(c, total);
            }
        }
    }

    pub(super) fn commit(&mut self) {
        if self.predicted && !self.corrected {
            std::mem::swap(&mut self.pending, &mut self.carry);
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
