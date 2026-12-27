// =============================================================================
// constrained_transport.rs
//
// oriented boundaries of Cartesian cells and faces. Faraday's law advances
// magnetic flux using electric line integrals accumulated over one interval.
//
// usage:
//   let next = advance(face, initial_flux, read_edge);
// =============================================================================

//! magnetic flux on oriented Cartesian faces. every incident face must
//! read the same edge integral for the same stage.
//!
//! ```
//! use symbi::constrained_transport::{Axis::{X, Y, Z}, EdgeIntegral, Face, Flux, advance};
//! let face = Face { normal: Z, at: [0; 3] };
//! let next = advance(face, Flux(10.0_f64), |edge| {
//!     EdgeIntegral(match edge.along {
//!         X => [1., 4.][edge.at[1]],
//!         Y => [2., 9.][edge.at[0]],
//!         Z => unreachable!(),
//!     })
//! });
//! assert_eq!(next, Flux(6.0));
//! ```

use Axis::*;
use symbi_algebra::Tensor;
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

fn signed_sum<T, S: Scalar, const N: usize>(pairs: [(T, T); N], read: impl Fn(T) -> S) -> S {
    pairs.into_iter().fold(S::ZERO, |sum, (plus, minus)| {
        sum + (read(plus) - read(minus))
    })
}

/// signed electric line integral over the stage interval.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgeIntegral<S>(pub S);

/// oriented magnetic flux through the face, including its area.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flux<S>(pub S);

/// ideal electric field along a positive Cartesian axis, in units with c = 1.
pub fn ideal_emf<S: Scalar>(along: Axis, velocity: [S; 3], field: [S; 3]) -> S {
    Tensor::new(field).cross(&Tensor::new(velocity))[along.index()]
}

impl<S: Scalar> EdgeIntegral<S> {
    /// integrate a line average sampled at the time midpoint.
    pub fn midpoint(line_average: S, length: S, dt: S) -> Self {
        Self(line_average * length * dt)
    }
}

/// apply Faraday's law to one fixed face. the edge values include
/// length and duration. a raw electric field has a different type.
///
/// ```compile_fail,E0308
/// use symbi::constrained_transport::{Axis, Face, Flux, advance};
/// let face = Face { normal: Axis::Z, at: [0; 3] };
/// let _ = advance(face, Flux(10.0_f64), |_| -6.0);
/// ```
pub fn advance<S: Scalar>(
    face: Face,
    entry: Flux<S>,
    read: impl Fn(Edge) -> EdgeIntegral<S>,
) -> Flux<S> {
    Flux(entry.0 - signed_sum(face.boundary(), |edge| read(edge).0))
}

/// net outward magnetic flux. division by cell volume gives the divergence.
pub fn outward<S: Scalar>(cell: Vertex, read: impl Fn(Face) -> Flux<S>) -> S {
    signed_sum(boundary(cell), |face| read(face).0)
}
