// =============================================================================
// history.rs
// integrate the common electric field and the compatible energy on four faces.
// usage: assemble each corner from north, south, east and west traces.
// =============================================================================
mod sampling;
mod seam;
pub(super) use seam::{Child, Rim};

use super::exchange::{Solves, Traces};
use super::fan::{Fan, Nodes, Point};
use super::geometry::{Conserved, Pair, Primitive, Staggered};
use super::mesh::Mesh;
use super::panels::{Time, Trace};
#[cfg(test)]
use symbi_discretize::constrained_transport::{continuous_contact_emf, lab_density};

// one circulation and four oriented contributions to face work. integrate
// the product before averaging so the field and EMF can evolve together.
type Edge = [f64; 5];
#[cfg(test)]
pub(super) fn corner(q: [Primitive; 4], fans: [Fan; 4], shared: Option<f64>) -> Option<Edge> {
    if !q.iter().all(super::valid) || !fans.iter().all(|v| v[8] < 0. && v[9] > 0.) {
        return None;
    }
    let cells = q.map(|p| p[3] * p[5] - p[2] * p[6]);
    let den = q.map(|p| lab_density(p[0], [p[2], p[3], p[4]]));
    let ef = std::array::from_fn(|ii| if ii < 2 { -fans[ii][6] } else { fans[ii][6] });
    let e = shared.unwrap_or_else(|| {
        continuous_contact_emf(
            ef,
            cells,
            fans.map(|f| f[0]),
            den,
            fans.map(|f| [f[8], f[9]]),
        )
    });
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
fn complete(mut f: Fan, l: Edge, r: Edge, dd: usize) -> Conserved {
    f[1] += 0.5 * (l[1 + 2 * dd] + r[2 + 2 * dd]);
    std::array::from_fn(|kk| f[kk])
}
fn curl(dd: usize, l: f64, r: f64) -> f64 {
    if dd == 0 { l - r } else { r - l }
}

pub(super) struct History {
    mesh: Mesh,
    faces: Traces<10>,
    edges: Traces<5>,
}

// the child owns the common normal flux, including its two corner
// work terms. a coincident parent edge uses the child's circulation
// and its own four fan histories for the transverse face work.
#[derive(Clone, Copy)]
pub(super) struct View<'a> {
    own: &'a History,
    child: Option<Child<'a>>,
    time: Time,
}
impl History {
    pub(super) fn view<'a>(&'a self, child: Option<&'a History>) -> View<'a> {
        self.with_child(child.map(Child::Single))
    }
    pub(super) fn with_child<'a>(&'a self, child: Option<Child<'a>>) -> View<'a> {
        View {
            own: self,
            child,
            time: Time::Full,
        }
    }
    fn edge(&self, ii: usize) -> &Trace<5> {
        self.edges.at(ii)
    }
}
impl View<'_> {
    pub(super) fn at(self, time: Time) -> Self {
        Self { time, ..self }
    }
    pub(super) fn edge(self, ii: usize) -> Edge {
        let mut result = self.own.edge(ii).get(self.time);
        if let Some(child) = self.child {
            if let Some(edge) = child.corner(self.own.mesh.cell(ii)) {
                result[0] = edge.mean(self.time);
            }
        }
        result
    }
    pub(super) fn flux(self, face: usize) -> Conserved {
        let mesh = self.own.mesh;
        let ii = face % mesh.size;
        let dd = face / mesh.size;
        if let Some(child) = self.child {
            if let Some(f) = child.normal(mesh.cell(ii), dd, self.time) {
                return f;
            }
        }
        complete(
            self.own.faces.at(face).get(self.time),
            self.edge(ii),
            self.edge(mesh.above(ii, 1 - dd)),
            dd,
        )
    }
    fn residual(self, ii: usize, t: f64, scale: f64, q: Primitive) -> Option<[f64; 16]> {
        let mesh = self.own.mesh;
        // ghost values are prescribed by the parent's three prolonged
        // samples. only evolved cells have an independent flux residual.
        if !mesh.interior(ii) {
            return None;
        }
        let error = self.at(Time::Error(t));
        let db = [0, 1].map(|dd| {
            0.5 * (error.magnetic(ii, dd, scale) + error.magnetic(mesh.above(ii, dd), dd, scale))
        });
        Some(symbi_discretize::gv::sampled::tangent_row(
            q,
            error.inc(ii, scale),
            db,
        ))
    }
}
// both the entry slope and a temporal prefix use the same finite-volume
// divergence and staggered curl.
pub(super) trait Transfers: Copy {
    fn mesh(self) -> Mesh;
    fn emf(self, ii: usize) -> f64;
    fn flux(self, face: usize) -> Conserved;
    fn magnetic(self, ii: usize, dd: usize, scale: f64) -> f64 {
        scale * curl(dd, self.emf(ii), self.emf(self.mesh().above(ii, 1 - dd)))
    }
    fn inc(self, ii: usize, scale: f64) -> Conserved {
        let mesh = self.mesh();
        let mut du = [0.; 6];
        for dd in 0..2 {
            let lo = self.flux(dd * mesh.size + ii);
            let hi = self.flux(dd * mesh.size + mesh.above(ii, dd));
            for kk in 0..6 {
                du[kk] += scale * (lo[kk] - hi[kk]);
            }
        }
        du
    }
}

impl Transfers for View<'_> {
    fn mesh(self) -> Mesh {
        self.own.mesh
    }
    fn emf(self, ii: usize) -> f64 {
        self.edge(ii)[0]
    }
    fn flux(self, face: usize) -> Conserved {
        self.flux(face)
    }
}

impl Transfers for &super::Workspace {
    fn mesh(self) -> Mesh {
        self.mesh
    }
    fn emf(self, ii: usize) -> f64 {
        self.edges[ii]
    }
    fn flux(self, face: usize) -> Conserved {
        self.faces[face]
    }
}

fn points(
    grid: View<'_>,
    start: &[Staggered],
    scale: f64,
    projection: &super::projection::Projection,
) -> Option<Nodes> {
    let mesh = grid.own.mesh;
    let next: Vec<Staggered> = start
        .iter()
        .enumerate()
        .map(|(ii, a)| {
            let du = grid.inc(ii, scale);
            std::array::from_fn(|kk| {
                a[kk]
                    + if kk < 6 {
                        du[kk]
                    } else {
                        grid.magnetic(ii, kk - 6, scale)
                    }
            })
        })
        .collect();
    let mut result = vec![Point::default(); next.len()];
    projection.recover(
        next.len(),
        |ii| {
            let r = &next[ii];
            let b = [0, 1].map(|dd| 0.5 * (r[6 + dd] + next[mesh.above(ii, dd)][6 + dd]));
            (std::array::from_fn(|kk| r[kk]), b)
        },
        |ii, q| {
            result[ii].q = q;
            result[ii].b = [next[ii][6], next[ii][7]];
        },
    )?;
    projection.speeds(&mut result);
    Some(Nodes::all(result))
}
pub(super) fn build_history(
    nodes: [&Nodes; 3],
    mesh: Mesh,
    ghosts: &super::ghost::Ghosts,
    prev: Option<View<'_>>,
    child: Option<Child<'_>>,
    scale: f64,
    mut solves: Solves,
) -> symbi_xpu::Result<Option<History>> {
    // an indexed collection preserves lattice order. each solve owns its
    // knots and quadrature. the edge pass reads completed face traces.
    let samples = sampling::Samples {
        nodes,
        mesh,
        ghosts,
    };
    let Some(faces) = solves.integrate(
        2 * mesh.size,
        |plan| &plan.faces,
        |lane, ids| samples.faces(lane, ids, prev, scale),
    )?
    else {
        return Ok(None);
    };
    let Some(edges) = solves.integrate(
        mesh.size,
        |plan| &plan.edges,
        |lane, ids| samples.edges(lane, ids, &faces, child),
    )?
    else {
        return Ok(None);
    };
    Ok(Some(History { mesh, faces, edges }))
}

// the entry and Euler states give an affine trial path in physical time.
// integrate its shared transfers, recover at half and full time, then use
// the first history to correct the switch times along the quadratic path.
pub(super) fn predict(
    nodes: &Nodes,
    euler: &Nodes,
    start: &[Staggered],
    mesh: Mesh,
    scale: f64,
    projection: &super::projection::Projection,
    packets: &super::packets::Packets,
) -> Option<History> {
    let first = trial(
        nodes,
        euler,
        mesh,
        scale,
        None,
        &Default::default(),
        Solves::Resident(packets),
    )
    .expect("resident history")?;
    let view = first.view(None);
    let mid = points(view.at(Time::Mid), start, scale, projection)?;
    let end = points(view, start, scale, projection)?;
    build_history(
        [nodes, &mid, &end],
        mesh,
        &Default::default(),
        Some(view),
        None,
        scale,
        Solves::Resident(packets),
    )
    .expect("resident history")
}
pub(super) fn trial(
    nodes: &Nodes,
    euler: &Nodes,
    mesh: Mesh,
    scale: f64,
    child: Option<&History>,
    ghosts: &super::ghost::Ghosts,
    solves: Solves,
) -> symbi_xpu::Result<Option<History>> {
    let mid = nodes.map(|ii, a| {
        let b = &euler[ii];
        let pair = |x: Pair, y: Pair| std::array::from_fn(|kk| 0.5 * (x[kk] + y[kk]));
        Point {
            q: std::array::from_fn(|kk| 0.5 * (a.q[kk] + b.q[kk])),
            b: pair(a.b, b.b),
            w: std::array::from_fn(|dd| pair(a.w[dd], b.w[dd])),
        }
    });

    build_history(
        [nodes, &mid, euler],
        mesh,
        ghosts,
        None,
        child.map(Child::Single),
        scale,
        solves,
    )
}
