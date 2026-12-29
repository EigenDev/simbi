// =============================================================================
// constrained_transport.rs
//
// oriented coordinate boundaries for magnetic flux and face-mean updates.
// a face at the origin describes relative offsets for a kernel trace.
//
// usage:
//   let edges = Face { normal: Axis::Z, at: [0; 3] }.boundary();
// =============================================================================

mod contact;
pub use contact::{continuous_contact_emf, lab_density};
pub(crate) mod emf;
pub(crate) mod fan;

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
    /// a face at the origin turns edge vertices into relative stencil offsets.
    pub(crate) fn at_origin(normal: usize) -> Self {
        Self {
            normal: [X, Y, Z][normal],
            at: [0; 3],
        }
    }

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

    /// evaluate both forward differences in cyclic order. the caller supplies
    /// the metric factors for each oriented edge and transverse interval.
    pub(crate) fn induction_rate<S: Scalar>(self, difference: impl Fn(Axis, Edge, Edge) -> S) -> S {
        let [(u_low, u_high), (v_high, v_low)] = self.boundary();
        difference(v_low.along, u_low, u_high) - difference(u_low.along, v_low, v_high)
    }
}

/// project a 3D face onto a coordinate plane. axes maps grid slots to
/// physical components. the surviving pair runs along the omitted axis.
/// the change uses grid indices while its sign follows physical orientation.
pub(crate) fn advance_plane<S: Scalar>(
    axes: [usize; 2],
    dir: usize,
    entry: S,
    change: impl FnOnce(usize, [i32; 2]) -> S,
) -> S {
    assert_ne!(axes[0], axes[1], "a CT plane requires two distinct axes");
    let face = Face::at_origin(axes[dir]);
    let [(_, u_high), (v_high, v_low)] = face.boundary();
    let across = 1 - dir;
    let positive = axes[across] == v_low.along.index();
    let far = if positive { u_high } else { v_high };
    let delta = change(across, axes.map(|aa| far.at[aa] as i32));
    if positive {
        entry + delta
    } else {
        entry - delta
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[should_panic(expected = "a CT plane requires two distinct axes")]
    fn a_repeated_axis_has_no_plane_orientation() {
        let _ = advance_plane([0, 0], 0, 1., |_, _| 0.);
    }

    #[test]
    fn plane_orientation_uses_physical_axes_and_offsets_use_grid_slots() {
        // the first three ordered planes have positive handedness and
        // the reversed planes have negative handedness.
        for (axes, sign) in [
            ([0, 1], 1.),
            ([1, 2], 1.),
            ([2, 0], 1.),
            ([1, 0], -1.),
            ([2, 1], -1.),
            ([0, 2], -1.),
        ] {
            let change = |aa: usize, offset: [i32; 2]| {
                assert_eq!(offset, [[1, 0], [0, 1]][aa]);
                [2., 3.][aa]
            };
            assert_eq!(advance_plane(axes, 0, 8., change), 8. - sign * 3.);
            assert_eq!(advance_plane(axes, 1, 8., change), 8. + sign * 2.);
        }
    }

    #[test]
    fn the_plane_keeps_the_out_of_plane_induction_term_in_the_fan() {
        let face = Face {
            normal: Y,
            at: [7, 3, 0],
        };
        let electric = |edge: Edge| {
            assert_eq!(edge.along, Z);
            match edge.at {
                [7, 3, 0] => 2.,
                [8, 3, 0] => 6.,
                _ => panic!("edge outside the face"),
            }
        };
        let energy = face.compatible_energy_flux(2, 32., electric, |axis| {
            assert_eq!(axis, X);
            Induction {
                flux: 1.,
                resolved: 3.,
            }
        });
        assert_eq!(energy, 41.);
    }
}
