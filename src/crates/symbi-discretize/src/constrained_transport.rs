// =============================================================================
// constrained_transport.rs
//
// oriented coordinate boundaries for magnetic flux and face-mean updates.
// a face at the origin describes relative offsets for a kernel trace.
//
// usage:
//   let edges = Face { normal: Axis::Z, at: [0; 3] }.boundary();
// =============================================================================

pub(crate) mod emf;

use Axis::*;
pub use symbi_algebra::domain::Axis;
use symbi_carrier::Scalar;

pub type Vertex = [usize; 3];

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
    pub(crate) fn tangents(self) -> [Axis; 2] {
        match self.normal {
            X => [Y, Z],
            Y => [Z, X],
            Z => [X, Y],
        }
    }

    /// each pair follows the circulation around the positive normal.
    /// the first edge contributes positively and the second negatively.
    pub fn boundary(self) -> [(Edge, Edge); 2] {
        let [u, v] = self.tangents();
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

/// the induction flux and resolved magnetic field of one transverse
/// component in the same Riemann fan.
#[derive(Clone, Copy)]
pub struct Induction<S> {
    pub flux: S,
    pub resolved: S,
}

impl Face {
    /// replace the fan's in-plane magnetic transport by the normal component
    /// of E cross B. use the original fan energy on each redo. in two
    /// dimensions the fan retains its out-of-plane induction contribution.
    pub fn compatible_energy_flux<S: Scalar>(
        self,
        ndim: usize,
        fan_energy: S,
        electric: impl Fn(Edge) -> S,
        induction: impl Fn(Axis) -> Induction<S>,
    ) -> S {
        assert!((1..=3).contains(&ndim) && self.normal.index() < ndim);
        let [(u_low, u_high), (v_high, v_low)] = self.boundary();
        let mut change = S::ZERO;
        // accumulate in grid order to preserve the face flux rounding.
        for axis in [X, Y, Z].into_iter().take(ndim) {
            if axis == self.normal {
                continue;
            }
            let along_u = axis == u_low.along;
            let (lo, hi) = if along_u {
                (v_low, v_high)
            } else {
                (u_low, u_high)
            };
            let mean = S::HALF * (electric(lo) + electric(hi));
            let fan = induction(axis);
            let oriented = if along_u { S::ZERO - mean } else { mean };
            change = change + (oriented - fan.flux) * fan.resolved;
        }
        fan_energy + change
    }
}
