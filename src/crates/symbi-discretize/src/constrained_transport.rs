// =============================================================================
// constrained_transport.rs
//
// oriented Cartesian boundaries for magnetic flux and face-mean updates.
// a face at the origin describes relative offsets for a kernel trace.
//
// usage:
//   let edges = Face { normal: Axis::Z, at: [0; 3] }.boundary();
// =============================================================================

use Axis::*;
pub use symbi_algebra::domain::Axis;
use symbi_carrier::Scalar;

pub type Vertex = [usize; 3];

// ordered so the cross product points along the positive normal.
fn tangents(normal: Axis) -> [Axis; 2] {
    match normal {
        X => [Y, Z],
        Y => [Z, X],
        Z => [X, Y],
    }
}

fn offset(mut at: Vertex, axis: Axis) -> Vertex {
    at[axis.index()] += 1;
    at
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Edge {
    pub along: Axis,
    pub at: Vertex,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Face {
    pub normal: Axis,
    pub at: Vertex,
}

/// each pair lists the positive contribution first and the negative second.
pub fn boundary(at: Vertex) -> [(Face, Face); 3] {
    [X, Y, Z].map(|normal| {
        let face = |at| Face { normal, at };
        (face(offset(at, normal)), face(at))
    })
}

impl Face {
    /// each pair follows the circulation around the positive normal.
    /// the first edge contributes positively and the second negatively.
    pub fn boundary(self) -> [(Edge, Edge); 2] {
        let [u, v] = tangents(self.normal);
        let at = self.at;
        let edge = |along, at| Edge { along, at };
        [
            (edge(u, at), edge(u, offset(at, v))),
            (edge(v, offset(at, u)), edge(v, at)),
        ]
    }
}

// only z-directed edges contribute to the in-plane curl. the transverse
// spacing belongs to the axis separating those edges.
pub(crate) fn advance_xy<S: Scalar>(
    normal: Axis,
    entry: S,
    ez: S,
    dt: S,
    inverse_width: impl Fn(Axis) -> S,
    sample: impl Fn(Edge) -> S,
) -> S {
    let face = Face { normal, at: [0; 3] };
    let [(u_low, u_high), (v_high, v_low)] = face.boundary();
    let change = |across, edge| {
        let inverse = inverse_width(across);
        let far = sample(edge);
        dt * inverse * (far - ez)
    };
    match (u_low.along, v_low.along) {
        (Z, across) => entry + change(across, u_high),
        (across, Z) => entry - change(across, v_high),
        _ => unreachable!("an xy sweep has an x or y normal"),
    }
}

// the two line lengths cancel against the face area. evaluate each
// forward difference in the field's own incident edge buffer.
pub(crate) fn induction_rate<S: Scalar>(
    normal: Axis,
    [inv_u, inv_v]: [S; 2],
    read_u: impl Fn(Edge) -> S,
    read_v: impl Fn(Edge) -> S,
) -> S {
    let face = Face { normal, at: [0; 3] };
    let [(u_low, u_high), (v_high, v_low)] = face.boundary();
    let eu = read_u(u_low);
    let de_u = inv_v * (read_u(u_high) - eu);
    let ev = read_v(v_low);
    let de_v = inv_u * (read_v(v_high) - ev);
    de_u - de_v
}
