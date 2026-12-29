// =============================================================================
// history.rs
// integrate the common electric field and the compatible energy on four faces.
// usage: assemble each corner from north, south, east and west traces.
// =============================================================================
use super::fan::{Fan, Path, Point, read, solve};
use super::geometry::{Pair, Q, U, above, adj, at_edge, neighbor, recover, tangent};
use super::panels::{Time, Trace, interpolate, sorted};
use symbi_discretize::constrained_transport::{continuous_contact_emf, lab_density};

// one circulation and four oriented contributions to face work. integrate
// the product before averaging so the field and EMF can evolve together.
type Edge = [f64; 5];
fn corner(q: [Q; 4], fans: [Fan; 4]) -> Option<Edge> {
    if !q.iter().all(super::valid) || !fans.iter().all(|v| v[8] < 0. && v[9] > 0.) {
        return None;
    }
    let cells = q.map(|p| p[3] * p[5] - p[2] * p[6]);
    let den = q.map(|p| lab_density(p[0], [p[2], p[3], p[4]]));
    let ef = std::array::from_fn(|ii| if ii < 2 { -fans[ii][6] } else { fans[ii][6] });
    let e = continuous_contact_emf(
        ef,
        cells,
        fans.map(|f| f[0]),
        den,
        fans.map(|f| [f[8], f[9]]),
    );
    Some(std::array::from_fn(|kk| {
        if kk == 0 {
            e
        } else {
            let f = fans[kk - 1];
            ((if kk <= 2 { -e } else { e }) - f[6]) * f[7]
        }
    }))
    .filter(|v| v.iter().all(|x| x.is_finite()))
}
pub(super) struct Grid {
    n: usize,
    faces: Vec<Fan>,
    pub(super) edges: Vec<Edge>,
}
fn complete(mut f: Fan, l: Edge, r: Edge, dd: usize) -> U {
    f[1] += 0.5 * (l[1 + 2 * dd] + r[2 + 2 * dd]);
    std::array::from_fn(|kk| f[kk])
}
fn curl(dd: usize, l: f64, r: f64) -> f64 {
    if dd == 0 { l - r } else { r - l }
}
impl Grid {
    pub(super) fn flux(&self, face: usize) -> U {
        let ii = face % (self.n * self.n);
        let dd = face / (self.n * self.n);
        complete(
            self.faces[face],
            self.edges[ii],
            self.edges[above(ii, 1 - dd, self.n)],
            dd,
        )
    }
    fn inc(&self, ii: usize, scale: f64) -> Q {
        let mut du = [0.; 8];
        let n = self.n;
        for dd in 0..2 {
            let lo = self.flux(dd * n * n + ii);
            let hi = self.flux(dd * n * n + above(ii, dd, n));
            for kk in 0..6 {
                du[kk] += scale * (lo[kk] - hi[kk]);
            }
            du[6 + dd] = scale * curl(dd, self.edges[ii][0], self.edges[above(ii, 1 - dd, n)][0]);
        }
        du
    }
}
struct History {
    n: usize,
    faces: Vec<Trace<10>>,
    edges: Vec<Trace<5>>,
}
impl History {
    fn get(&self, time: Time) -> Grid {
        Grid {
            n: self.n,
            faces: self.faces.iter().map(|t| t.get(time)).collect(),
            edges: self.edges.iter().map(|t| t.get(time)).collect(),
        }
    }
    fn residual(&self, ii: usize, t: f64, scale: f64, q: Q) -> Q {
        let time = Time::Error(t);
        let n = self.n;
        let edges = [
            ii,
            above(ii, 0, n),
            above(ii, 1, n),
            above(above(ii, 0, n), 1, n),
        ]
        .map(|jj| self.edges[jj].get(time));
        let mut du = [0.; 6];
        let mut db = [0.; 2];
        for dd in 0..2 {
            let f = |jj: usize| self.faces[dd * n * n + jj].get(time);
            let l = complete(f(ii), edges[0], edges[2 - dd], dd);
            let r = complete(f(above(ii, dd, n)), edges[1 + dd], edges[3], dd);
            for kk in 0..6 {
                du[kk] += scale * (l[kk] - r[kk]);
            }
            db[dd] = 0.5
                * scale
                * (curl(dd, edges[0][0], edges[2 - dd][0])
                    + curl(dd, edges[1 + dd][0], edges[3][0]));
        }
        tangent(q, du, db)
    }
}
fn points(grid: &Grid, start: &[Q], scale: f64) -> Option<Vec<Point>> {
    let n = grid.n;
    let next: Vec<Q> = start
        .iter()
        .enumerate()
        .map(|(ii, a)| {
            let inc = grid.inc(ii, scale);
            std::array::from_fn(|kk| a[kk] + inc[kk])
        })
        .collect();

    next.iter()
        .enumerate()
        .map(|(ii, r)| {
            let b = [0, 1].map(|dd| 0.5 * (r[6 + dd] + next[above(ii, dd, n)][6 + dd]));
            let q = recover(std::array::from_fn(|kk| r[kk]), b)?;
            Some(Point::new(q, [r[6], r[7]]))
        })
        .collect()
}
fn build_history(
    nodes: [&[Point]; 3],
    n: usize,
    prev: Option<&History>,
    scale: f64,
) -> Option<History> {
    let mut faces = Vec::with_capacity(2 * n * n);
    for ii in 0..2 * n * n {
        let dd = ii / (n * n);
        let path = Path(nodes.map(|row| read(row, ii, n)));
        let mut cuts = path.cuts(dd);
        if prev.is_none() {
            cuts.push(0.5);
            sorted(&mut cuts);
        }
        let mut tr = Trace::integrate(
            &cuts,
            |t| {
                let (q, w) = path.at(t).interface(dd);
                solve(dd, q, w)
            },
            false,
        )?;
        if let Some(h) = prev {
            tr.add = path.adjust(dd, &cuts, |jj, t| {
                let k = neighbor(ii, dd, jj as isize - 2, n);
                h.residual(k, t, scale, nodes[1][k].q)
            })?;
        }
        faces.push(tr);
    }
    let mut edges = Vec::with_capacity(n * n);
    for ii in 0..n * n {
        let ids = at_edge(ii, n);
        let mut cuts = Vec::new();
        for jj in ids {
            cuts.extend(faces[jj].breaks());
        }
        sorted(&mut cuts);
        let cells = adj(ii, n).map(|jj| nodes.map(|r| r[jj].q));
        let tr = Trace::integrate(
            &cuts,
            |t| {
                corner(
                    cells.map(|p| interpolate(p, t)),
                    ids.map(|jj| faces[jj].at(t)),
                )
            },
            true,
        )?;
        edges.push(tr);
    }
    Some(History { n, faces, edges })
}

// the entry and Euler states give an affine trial path in physical time.
// integrate its shared transfers, recover at half and full time, then use
// the first history to correct the switch times along the quadratic path.
pub(super) fn predict(
    nodes: &[Point],
    euler: &[Point],
    start: &[Q],
    n: usize,
    scale: f64,
) -> Option<Grid> {
    let mid: Vec<_> = nodes
        .iter()
        .zip(euler)
        .map(|(a, b)| {
            let pair = |x: Pair, y: Pair| std::array::from_fn(|kk| 0.5 * (x[kk] + y[kk]));
            Point {
                q: std::array::from_fn(|kk| 0.5 * (a.q[kk] + b.q[kk])),
                b: pair(a.b, b.b),
                w: std::array::from_fn(|dd| pair(a.w[dd], b.w[dd])),
            }
        })
        .collect();

    let first = build_history([nodes, &mid, euler], n, None, scale)?;
    let mid = points(&first.get(Time::Mid), start, scale)?;
    let end = points(&first.get(Time::Full), start, scale)?;
    Some(build_history([nodes, &mid, &end], n, Some(&first), scale)?.get(Time::Full))
}
