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
use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
#[cfg(test)]
use symbi_discretize::constrained_transport::{continuous_contact_emf, lab_density};
use symbi_discretize::gv::sampled::SampleKernel;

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
    f[1] += super::temporal::mean(l[1 + 2 * dd], r[2 + 2 * dd]);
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
            super::temporal::mean(
                error.magnetic(ii, dd, scale),
                error.magnetic(mesh.above(ii, dd), dd, scale),
            )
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
    fn gas_row<Sc: Scalar>(self, ii: usize, entry: Staggered<Sc>, scale: f64) -> [Sc; 31] {
        let mut row = [Sc::ZERO; 31];
        super::transfer::gather_faces(
            |face| self.flux(face).map(Sc::from_f64),
            self.mesh(),
            ii,
            &mut row,
        );
        row[24..30].copy_from_slice(&entry[..6]);
        row[30] = Sc::from_f64(scale);
        row
    }
    fn face_row<Sc: Scalar>(
        self,
        ii: usize,
        dd: usize,
        entry: Staggered<Sc>,
        scale: f64,
    ) -> [Sc; 4] {
        let lo = self.emf(ii);
        let hi = self.emf(self.mesh().above(ii, 1 - dd));
        let [left, right] = if dd == 0 { [lo, hi] } else { [hi, lo] };
        [
            Sc::from_f64(left),
            Sc::from_f64(right),
            Sc::from_f64(scale),
            entry[6 + dd],
        ]
    }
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
                du[kk] += super::temporal::increment(scale, lo[kk], hi[kk]);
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

impl<Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric> Transfers
    for &super::Workspace<Mem, Sc>
{
    fn mesh(self) -> Mesh {
        self.mesh
    }
    fn emf(self, ii: usize) -> f64 {
        self.edges[ii].to_f64()
    }
    fn flux(self, face: usize) -> Conserved {
        self.faces[face].map(Scalar::to_f64)
    }
}

// on a single grid the same projected nodes and face scratch cover
// every step. a hierarchy supplies its own level and interface buffers.
pub(super) struct Forecast<Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric> {
    mid: Nodes<Mem, Sc>,
    end: Nodes<Mem, Sc>,
    next: super::storage::Rows<Staggered<Sc>, Mem>,
}

impl<Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric> Forecast<Mem, Sc> {
    pub fn new(sites: &super::storage::Sites) -> symbi_xpu::Result<Self> {
        Ok(Self {
            mid: sites.allocate(1)?,
            end: sites.allocate(1)?,
            next: sites.allocate(1)?,
        })
    }
}

fn points<Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric>(
    grid: View<'_>,
    start: &super::storage::Rows<Staggered<Sc>, Mem>,
    scale: f64,
    projection: &super::projection::Projection<Sc, Mem>,
    packets: &super::packets::Packets<Mem, Sc>,
    next: &mut super::storage::Rows<Staggered<Sc>, Mem>,
    points: &mut Nodes<Mem, Sc>,
) -> Option<()> {
    let mesh = grid.own.mesh;
    packets.apply(
        SampleKernel::ForecastGas,
        next,
        start.keys(),
        |_, ii| grid.gas_row(ii, start[ii], scale),
        |rows, ii, gas: Conserved<Sc>| {
            let mut row = start[ii];
            row[..6].copy_from_slice(&gas);
            rows.set(ii, row);
        },
    );
    packets.apply(
        SampleKernel::ForecastFace,
        next,
        start.keys().flat_map(|ii| [(ii, 0), (ii, 1)]),
        |_, (ii, dd)| grid.face_row(ii, dd, start[ii], scale),
        |rows, (ii, dd), [value]| {
            let mut row = rows[ii];
            row[6 + dd] = value;
            rows.set(ii, row);
        },
    );
    projection.recover(
        mesh.size,
        |ii| {
            let row = &next[ii];
            let field = [0, 1]
                .map(|dd| super::temporal::mean(row[6 + dd], next[mesh.above(ii, dd)][6 + dd]));
            (std::array::from_fn(|kk| row[kk]), field)
        },
        |ii, q| {
            points.set(
                ii,
                Point {
                    q,
                    b: [next[ii][6], next[ii][7]],
                    ..Default::default()
                },
            );
        },
    )?;
    projection.node_speeds(points);
    Some(())
}
pub(super) fn build_history<Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric>(
    nodes: [&Nodes<Mem, Sc>; 3],
    mesh: Mesh,
    ghosts: &super::ghost::Ghosts,
    prev: Option<View<'_>>,
    child: Option<Child<'_>>,
    scale: f64,
    mut solves: Solves<'_, Mem, Sc>,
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
pub(super) fn predict<Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric>(
    nodes: &Nodes<Mem, Sc>,
    euler: &Nodes<Mem, Sc>,
    start: &super::storage::Rows<Staggered<Sc>, Mem>,
    mesh: Mesh,
    scale: f64,
    projection: &super::projection::Projection<Sc, Mem>,
    packets: &super::packets::Packets<Mem, Sc>,
    scratch: &mut Forecast<Mem, Sc>,
) -> Option<History> {
    let first = trial(
        &mut scratch.mid,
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
    points(
        view.at(Time::Mid),
        start,
        scale,
        projection,
        packets,
        &mut scratch.next,
        &mut scratch.mid,
    )?;
    points(
        view,
        start,
        scale,
        projection,
        packets,
        &mut scratch.next,
        &mut scratch.end,
    )?;
    build_history(
        [nodes, &scratch.mid, &scratch.end],
        mesh,
        &Default::default(),
        Some(view),
        None,
        scale,
        Solves::Resident(packets),
    )
    .expect("resident history")
}
pub(super) fn trial<Mem: symbi_xpu::MemorySpace, Sc: Scalar + OrderedNumeric>(
    mid: &mut Nodes<Mem, Sc>,
    nodes: &Nodes<Mem, Sc>,
    euler: &Nodes<Mem, Sc>,
    mesh: Mesh,
    scale: f64,
    child: Option<&History>,
    ghosts: &super::ghost::Ghosts,
    solves: Solves<'_, Mem, Sc>,
) -> symbi_xpu::Result<Option<History>> {
    for ii in nodes.keys() {
        let a = &nodes[ii];
        let b = &euler[ii];
        let pair = |x: Pair<Sc>, y: Pair<Sc>| {
            std::array::from_fn(|kk| super::temporal::mean(x[kk], y[kk]))
        };
        mid.set(
            ii,
            Point {
                q: std::array::from_fn(|kk| super::temporal::mean(a.q[kk], b.q[kk])),
                b: pair(a.b, b.b),
                w: std::array::from_fn(|dd| pair(a.w[dd], b.w[dd])),
            },
        );
    }

    build_history(
        [nodes, mid, euler],
        mesh,
        ghosts,
        None,
        child.map(Child::Single),
        scale,
        solves,
    )
}
