// =============================================================================
// rmhd_ct_gr_plane_orientation.rs
//
// the curved two-axis constrained-transport curl on a plane whose grid axes
// are a cyclic pair of components and on one whose grid axes are an anticyclic
// pair, against faraday's law.
//
// with the densitized field Bt^i = sqrt(gamma) B^i and the out-of-plane edge
// field E_k, induction reads d_t Bt^i = -eps^{ijk} d_j E_k. on grid axes
// (a0, a1) carrying components (c0, c1) with k the third component and
// s = eps(c0, c1, k):
//   d_t Bt^{c0} = -s d_{a1} E_k,    d_t Bt^{c1} = +s d_{a0} E_k
// - spherical (r, theta), k = phi: s = +1
// - cylindrical (R, z) with components ordered (R, phi, z), k = phi: s = -1,
//   so d_t Bt^R = +d_z E_phi and d_t Bt^z = -d_R E_phi
// the curl divides by the weight of its own face, sqrt(gamma) at the face
// center times the coordinate width across the face.
//
// run: cargo test -p symbi-discretize --test rmhd_ct_gr_plane_orientation
// =============================================================================

mod harness;
use harness::KernelRun;

use symbi_discretize::{Coords, Spacetime, Spacing, rmhd_ct_curl_2d_sph_gr_gv};

const M: usize = 8;
const MASS: f64 = 1.0;
const DT: f64 = 0.013;

/// a plane of a curved chart: its coordinates, the components its two grid axes carry, the
/// low corner and the widths
#[derive(Clone, Copy, Debug)]
struct Plane {
    coords: Coords,
    axes: [usize; 2],
    lo: [f64; 2],
    d: [f64; 2],
}

const SPHERICAL: Plane = Plane { coords: Coords::Spherical, axes: [0, 1], lo: [3.0, 0.5], d: [0.4, 0.04] };
const MERIDIONAL: Plane = Plane { coords: Coords::Cylindrical, axes: [0, 2], lo: [4.0, 3.0], d: [0.4, 0.3] };

impl Plane {
    fn face(self, axis: usize, index: f64) -> f64 {
        self.lo[axis] + index * self.d[axis]
    }

    /// eps(c0, c1, k) of the components on the two grid axes and the out-of-plane one
    fn handedness(self) -> f64 {
        let k = 3 - self.axes[0] - self.axes[1];
        if (self.axes[0] + 1) % 3 == self.axes[1] && (self.axes[1] + 1) % 3 == k { 1.0 } else { -1.0 }
    }

    /// (alpha, sqrt(gamma)) of the ingoing kerr-schild chart at spin zero
    fn measure(self, x0: f64, x1: f64) -> [f64; 2] {
        match self.coords {
            Coords::Spherical => {
                let w = (1.0 + 2.0 * MASS / x0).sqrt();
                [1.0 / w, x0 * x0 * x1.sin() * w]
            }
            Coords::Cylindrical => {
                let w = (1.0 + 2.0 * MASS / x0.hypot(x1)).sqrt();
                [1.0 / w, x0 * w]
            }
            Coords::Cartesian => unreachable!("the planes tested are curvilinear"),
        }
    }

    fn scalars(self) -> Vec<(&'static str, f64)> {
        vec![("x_lo_0", self.lo[0]), ("dx_0", self.d[0]), ("x_lo_1", self.lo[1]), ("dx_1", self.d[1]), ("schwarzschild_mass", MASS), ("kerr_spin", 0.0)]
    }
}

fn at(values: &[f64], ii: usize, jj: usize) -> f64 {
    values[ii + jj * M]
}

/// the change of the face field along grid axis `dir` after one curl of the edge field `e`
fn curl(plane: Plane, dir: usize, e: impl Fn(usize, usize) -> f64 + 'static) -> Vec<f64> {
    let mut scalars = plane.scalars();
    scalars.push(("dt", DT));
    KernelRun::new(rmhd_ct_curl_2d_sph_gr_gv(dir, Spacetime::SchwarzschildKS, plane.coords, &[Spacing::Uniform; 2], &plane.axes))
        .grid([M, M])
        .compute_window([0, 0], [M - 1, M - 1])
        .field_with("b", |_| 0.0)
        .field_with("ez", move |c| e(c[0], c[1]))
        .scalars(&scalars)
        .run()
        .values("b_new")
        .to_vec()
}

/// an edge field with a different gradient along each grid axis and curvature in both
fn edge(ii: usize, jj: usize) -> f64 {
    let (x, y) = (ii as f64, jj as f64);
    0.7 * x - 0.9 * y + 0.05 * x * x + 0.03 * x * y + 0.02 * y * y
}

fn curl_obeys_faraday(plane: Plane) {
    let s = plane.handedness();
    let (along_0, along_1) = (curl(plane, 0, edge), curl(plane, 1, edge));
    let mut worst = 0.0f64;
    for ii in 0..M - 1 {
        for jj in 0..M - 1 {
            let (x0, x1) = (ii as f64, jj as f64);
            // the a0 face at (face, center) and the a1 face at (center, face)
            let w0 = plane.measure(plane.face(0, x0), plane.face(1, x1 + 0.5))[1] * plane.d[1];
            let w1 = plane.measure(plane.face(0, x0 + 0.5), plane.face(1, x1))[1] * plane.d[0];
            let want_0 = -s * DT * (edge(ii, jj + 1) - edge(ii, jj)) / w0;
            let want_1 = s * DT * (edge(ii + 1, jj) - edge(ii, jj)) / w1;
            assert!(want_0.abs() > 1.0e-6 && want_1.abs() > 1.0e-6, "the edge field has a gradient along both axes at ({ii}, {jj})");
            for (got, want, name) in [(at(&along_0, ii, jj), want_0, "a0"), (at(&along_1, ii, jj), want_1, "a1")] {
                assert!(got * want > 0.0, "{plane:?}: the {name} face at ({ii}, {jj}) changed by {got:e} where faraday's law gives {want:e}");
                worst = worst.max((got / want - 1.0).abs());
            }
        }
    }
    println!("CURL {:?} axes {:?} handedness {s:+}: largest relative distance from faraday's law {worst:.3e}", plane.coords, plane.axes);
    assert!(worst < 1.0e-12, "{plane:?}: the curl departs from faraday's law by {worst:e}");
}

#[test]
fn the_curl_on_a_cyclic_grid_pair_obeys_faraday() {
    assert_eq!(SPHERICAL.handedness(), 1.0);
    curl_obeys_faraday(SPHERICAL);
}

#[test]
fn the_curl_on_the_meridional_cylindrical_plane_obeys_faraday() {
    assert_eq!(MERIDIONAL.handedness(), -1.0);
    curl_obeys_faraday(MERIDIONAL);
}
