// =============================================================================
// contact_emf_mirror_parity.rs
//
// the contact edge EMF of mirror-symmetric inputs is mirror-symmetric to the
// last bit. at a corner the edge field sums four face fields and four upwinded
// one-sided derivatives, the n and s faces lying either side of the corner
// along grid axis g2 and the e and w faces either side along g1:
//   E = [(E_s + E_n) + (E_w + E_e)] / 4 + [(d_w - d_e) + (d_s - d_n)] / 8.
// a mirror across g1 exchanges e with w and a mirror across g2 exchanges n
// with s; either sends each of the four pairs to plus or minus itself, so the
// rounded sum at a mirror corner is the image of the rounded sum.
// - inputs: a pseudo-random pattern h per array, symmetrized as
//   h(c) + sign h(image of c), exact under the mirror. along the mirror axis
//   an array of cell values maps index c to N - 1 - c and an array of face or
//   corner values maps c to N - c.
// - signs under the mirror across an in-plane axis m: the velocity and the
//   mass flux along m reverse. a field that mirrors as a vector reverses its
//   component along m and the edge field reverses; a field that mirrors as a
//   pseudovector reverses its other in-plane component and the edge field
//   holds. ideal MHD admits both, the induction equation being linear in B.
// - mass flux: both face families of order one and of either sign; one family
//   at a few hundred unit roundoffs of the other, where the upwind weight is
//   fractional; every flux zero.
// - the flat relativistic kernel equals a host evaluation of the formula bit
//   for bit. the same evaluation with the face average summed in sequence,
//   ((E_s + E_n) + E_w) + E_e, loses the mirror across g1 and keeps the one
//   across g2; with the derivative terms summed in sequence,
//   ((d_w - d_e) + d_s) - d_n, it loses the mirror across g2 and keeps the one
//   across g1.
// - the newtonian adiabatic and isothermal kernels center a face whose mass
//   flux lies within its roundoff band: the faint family lands faces inside
//   the band and the resolved families keep every face outside it.
// - the curved kernels weigh each input by the metric at its own point. with
//   the grid centered on the mirror plane the kerr-schild metric of a
//   nonrotating hole is even to the last bit under z -> -z on the cylindrical
//   (R, z) plane, under phi -> -phi on the (R, phi) plane and under each
//   x_m -> -x_m of the cartesian chart, and that of a rotating hole under
//   z -> -z of the cartesian chart.
//
// run: cargo test -p symbi-discretize --test contact_emf_mirror_parity
// =============================================================================

mod harness;
use harness::KernelRun;

use symbi_discretize::gv::{rmhd_edge_emf_gr_3d_gv, rmhd_edge_emf_gr_gv};
use symbi_discretize::{Coords, Spacetime, Spacing, imhd_edge_emf_gv, nmhd_edge_emf_gv, rmhd_edge_emf_gv};
use symbi_ir::KernelProgram;

/// cells along each in-plane axis; the corners 1..N carry a whole stencil
const N: usize = 10;
/// cells along the edge's own axis of a three-dimensional grid
const DEPTH: usize = 3;
/// the mass flux of the faint face family in units of the other family's
const FAINT: f64 = 256.0 * f64::EPSILON;
const GAMMA: f64 = 5.0 / 3.0;

/// the grid plane an edge field is cornered on: the two grid axes (g1, g2) its stencil walks on
/// a grid of `ndim` dimensions
#[derive(Clone, Copy, Debug)]
struct Plane {
    ndim: usize,
    g1: usize,
    g2: usize,
}

/// both orientations of a two-dimensional grid and the three edge directions of a
/// three-dimensional one
const PLANES: [Plane; 5] = [
    Plane { ndim: 2, g1: 0, g2: 1 },
    Plane { ndim: 2, g1: 1, g2: 0 },
    Plane { ndim: 3, g1: 1, g2: 2 },
    Plane { ndim: 3, g1: 2, g2: 0 },
    Plane { ndim: 3, g1: 0, g2: 1 },
];

impl Plane {
    fn axes(self) -> [usize; 2] {
        [self.g1, self.g2]
    }

    /// points per axis of every buffer; the third entry is one on a two-dimensional grid
    fn extent(self) -> [usize; 3] {
        std::array::from_fn(|ax| {
            if ax == self.g1 || ax == self.g2 {
                N + 1
            } else if ax < self.ndim {
                DEPTH
            } else {
                1
            }
        })
    }

    fn flat(self, c: [usize; 3]) -> usize {
        let extent = self.extent();
        c[0] + extent[0] * (c[1] + extent[1] * c[2])
    }

    fn points(self) -> Vec<[usize; 3]> {
        let extent = self.extent();
        let mut out = Vec::new();
        for kk in 0..extent[2] {
            for jj in 0..extent[1] {
                for ii in 0..extent[0] {
                    out.push([ii, jj, kk]);
                }
            }
        }
        out
    }

    /// the corners with a whole stencil
    fn corners(self) -> Vec<[usize; 3]> {
        self.points().into_iter().filter(|c| self.axes().iter().all(|&ax| (1..N).contains(&c[ax]))).collect()
    }
}

/// a deterministic value in [-0.5, 0.5] per (point, salt)
fn pattern(c: [usize; 3], salt: u64) -> f64 {
    let mut x = (c[0] as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ (c[1] as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)
        ^ (c[2] as u64).wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ salt.wrapping_mul(0x2545_F491_4F6C_DD1D);
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^= x >> 33;
    x = x.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    x ^= x >> 33;
    (x as f64 / u64::MAX as f64) - 0.5
}

/// where an array sits along one in-plane axis
#[derive(Clone, Copy, PartialEq)]
enum Site {
    Center,
    Face,
}

impl Site {
    fn count(self) -> usize {
        match self {
            Site::Center => N,
            Site::Face => N + 1,
        }
    }
}

/// one input array: its key, its site along (g1, g2), its sign under the mirror across g1 and
/// across g2, and the value `mean + scale * s` it takes from its symmetrized pattern s in [-1, 1]
struct Input {
    key: &'static str,
    sites: [Site; 2],
    sign: [f64; 2],
    scale: f64,
    mean: f64,
}

type Arrays = Vec<(&'static str, Vec<f64>)>;

/// every input symmetrized under the mirror across in-plane axis `mirror` (0: g1, 1: g2). a
/// point past an array's own count along an in-plane axis lies outside every stencil and holds
/// zero.
fn arrays(plane: Plane, inputs: &[Input], mirror: usize) -> Arrays {
    let axes = plane.axes();
    let mut out = Vec::new();
    for (index, input) in inputs.iter().enumerate() {
        let salt = index as u64 + 1;
        let mut values = vec![0.0; plane.points().len()];
        for c in plane.points() {
            if (0..2).any(|pp| c[axes[pp]] >= input.sites[pp].count()) {
                continue;
            }
            let mut image = c;
            image[axes[mirror]] = input.sites[mirror].count() - 1 - c[axes[mirror]];
            values[plane.flat(c)] = input.mean + input.scale * (pattern(c, salt) + input.sign[mirror] * pattern(image, salt));
        }
        out.push((input.key, values));
    }
    out
}

/// how the magnetic field transforms under a mirror
#[derive(Clone, Copy, Debug, PartialEq)]
enum Magnetic {
    Vector,
    Pseudovector,
}

impl Magnetic {
    /// the sign the edge field takes under a mirror across either in-plane axis
    fn edge_sign(self) -> f64 {
        match self {
            Magnetic::Vector => -1.0,
            Magnetic::Pseudovector => 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum MassFlux {
    /// both face families of order one, of either sign
    Resolved,
    /// the family through the faces normal to g1 (0) or to g2 (1) at `FAINT` of the other
    Faint(usize),
    /// every mass flux zero
    Still,
}

const MASS_FLUXES: [MassFlux; 4] = [MassFlux::Resolved, MassFlux::Faint(0), MassFlux::Faint(1), MassFlux::Still];

impl MassFlux {
    fn amplitude(self, family: usize) -> f64 {
        match self {
            MassFlux::Resolved => 1.0,
            MassFlux::Faint(faint) if faint == family => FAINT,
            MassFlux::Faint(_) => 1.0,
            MassFlux::Still => 0.0,
        }
    }
}

/// the eight inputs every contact kernel gathers
fn edge_inputs(magnetic: Magnetic, flux: MassFlux) -> Vec<Input> {
    use Site::{Center, Face};
    // the sign of a vector's component along g1, then along g2, under the mirror across g1 and
    // across g2
    let along = [[-1.0, 1.0], [1.0, -1.0]];
    let field = match magnetic {
        Magnetic::Vector => along,
        Magnetic::Pseudovector => [along[1], along[0]],
    };
    let edge = [magnetic.edge_sign(); 2];
    let input = |key, sites, sign, scale| Input { key, sites, sign, scale, mean: 0.0 };
    vec![
        input("edge_vp1", [Center, Center], along[0], 0.4),
        input("edge_vp2", [Center, Center], along[1], 0.4),
        input("edge_bp1", [Center, Center], field[0], 1.0),
        input("edge_bp2", [Center, Center], field[1], 1.0),
        // the flux of the field through the faces normal to g1 and to g2: minus and plus the
        // edge field there
        input("edge_bflux_a", [Face, Center], edge, 1.0),
        input("edge_bflux_b", [Center, Face], edge, 1.0),
        input("edge_fden_p1", [Face, Center], along[0], flux.amplitude(0)),
        input("edge_fden_p2", [Center, Face], along[1], flux.amplitude(1)),
    ]
}

/// the contact inputs with the cell values the newtonian roundoff band reads: density, pressure,
/// isothermal sound speed squared, each in [1, 2], and the out-of-plane field
fn newtonian_inputs(magnetic: Magnetic, flux: MassFlux) -> Vec<Input> {
    let cell = |key, scale, mean| Input { key, sites: [Site::Center; 2], sign: [1.0; 2], scale, mean };
    let mut inputs = edge_inputs(magnetic, flux);
    inputs.extend([cell("edge_rho", 0.5, 1.5), cell("edge_pre", 0.5, 1.5), cell("cs2", 0.5, 1.5), cell("edge_bout", 1.0, 0.0)]);
    inputs
}

/// the kernel's edge field over the corners with a whole stencil
fn edge_field(program: KernelProgram, plane: Plane, arrays: &Arrays, scalars: &[(&str, f64)]) -> Vec<f64> {
    let extent = plane.extent();
    let in_plane = |ax: usize| ax == plane.g1 || ax == plane.g2;
    let lo: Vec<i32> = (0..plane.ndim).map(|ax| i32::from(in_plane(ax))).collect();
    let size: Vec<usize> = (0..plane.ndim).map(|ax| if in_plane(ax) { N - 1 } else { DEPTH }).collect();
    let mut run = KernelRun::new(program).grid(&extent[..plane.ndim]).compute_window(lo, size).scalars(scalars);
    for (key, values) in arrays {
        let values = values.clone();
        run = run.field_with(key, move |c| values[c[0] + extent[0] * (c[1] + extent[1] * c.get(2).copied().unwrap_or(0))]);
    }
    run.run().values("emf").to_vec()
}

/// the corners whose edge field differs from `sign` times that of their image across in-plane
/// axis `mirror`, with the largest difference. the two signs of zero compare equal.
fn unreflected(plane: Plane, emf: &[f64], mirror: usize, sign: f64) -> (usize, f64) {
    let axis = plane.axes()[mirror];
    let (mut count, mut worst) = (0usize, 0f64);
    for c in plane.corners() {
        let mut image = c;
        image[axis] = N - c[axis];
        let (here, there) = (emf[plane.flat(c)], sign * emf[plane.flat(image)]);
        if here != there {
            count += 1;
            worst = worst.max((here - there).abs());
        }
    }
    (count, worst)
}

/// the first way `emf` departs from a mirrored edge field: a corner that is not finite, a zero
/// at a corner off the mirror plane, or corners unequal to `sign` times their image
fn reflection_defect(plane: Plane, emf: &[f64], mirror: usize, sign: f64) -> Option<String> {
    let axis = plane.axes()[mirror];
    for c in plane.corners() {
        let here = emf[plane.flat(c)];
        if !here.is_finite() {
            return Some(format!("corner {c:?} reads {here}"));
        }
        if 2 * c[axis] != N && here == 0.0 {
            return Some(format!("corner {c:?} off the mirror plane reads zero"));
        }
    }
    let (count, worst) = unreflected(plane, emf, mirror, sign);
    (count > 0).then(|| format!("{count} of {} corners differ from their image, by {worst:e} at the most", plane.corners().len()))
}

/// the order of the edge field's two sums
#[derive(Clone, Copy, Debug, PartialEq)]
enum Grouping {
    /// (E_s + E_n) + (E_w + E_e) and (d_w - d_e) + (d_s - d_n)
    Paired,
    /// ((E_s + E_n) + E_w) + E_e, the derivative terms by pairs
    AverageInSequence,
    /// ((d_w - d_e) + d_s) - d_n, the face average by pairs
    TermsInSequence,
}

/// the contact formula (Gardiner & Stone 2005) from the face fields [n, s, e, w], the corner-cell
/// fields [ne, nw, se, sw] and the mass fluxes [n, s, e, w]: the edge field and the upwind
/// weights s = f / (|f| + eps) of the faces [w, e, s, n], eps = 32 unit roundoffs of the largest
/// |f| of the four
fn contact(face: [f64; 4], cell: [f64; 4], dflux: [f64; 4], grouping: Grouping) -> (f64, [f64; 4]) {
    let [en, es, ee, ew] = face;
    let [ene, enw, ese, esw] = cell;
    let [f_n, f_s, f_e, f_w] = dflux;
    let eps = 32.0 * f64::EPSILON * f_n.abs().max(f_s.abs()).max(f_e.abs()).max(f_w.abs());
    let weight = |f: f64| {
        let denominator = f.abs() + eps;
        if denominator > 0.0 { f / denominator } else { 0.0 }
    };
    let soft = |s: f64, a: f64, b: f64| 0.5 * ((a + b) + s * (a - b));
    let weights = [weight(f_w), weight(f_e), weight(f_s), weight(f_n)];
    let d_w = soft(weights[0], 2.0 * (es - esw), 2.0 * (en - enw));
    let d_e = soft(weights[1], 2.0 * (ese - es), 2.0 * (ene - en));
    let d_s = soft(weights[2], 2.0 * (ew - esw), 2.0 * (ee - ese));
    let d_n = soft(weights[3], 2.0 * (enw - ew), 2.0 * (ene - ee));
    let average = match grouping {
        Grouping::AverageInSequence => 0.25 * (es + en + ew + ee),
        _ => 0.25 * ((es + en) + (ew + ee)),
    };
    let terms = match grouping {
        Grouping::TermsInSequence => d_w - d_e + d_s - d_n,
        _ => (d_w - d_e) + (d_s - d_n),
    };
    (average + 0.125 * terms, weights)
}

/// the flat relativistic edge field on the host: the cell field v_p2 B_p1 - v_p1 B_p2, the face
/// fields minus flux A and plus flux B, and the contact formula under `grouping`. returns the
/// edge field and each corner's four upwind weights.
fn host_edge_field(plane: Plane, arrays: &Arrays, grouping: Grouping) -> (Vec<f64>, Vec<[f64; 4]>) {
    let get = |key: &str| &arrays.iter().find(|(name, _)| *name == key).unwrap_or_else(|| panic!("no array {key}")).1;
    let (vp1, vp2, bp1, bp2) = (get("edge_vp1"), get("edge_vp2"), get("edge_bp1"), get("edge_bp2"));
    let (flux_a, flux_b, mass_1, mass_2) = (get("edge_bflux_a"), get("edge_bflux_b"), get("edge_fden_p1"), get("edge_fden_p2"));
    let mut emf = vec![0.0; plane.points().len()];
    let mut weights = Vec::new();
    for c in plane.corners() {
        let back = |axes: &[usize]| {
            let mut x = c;
            for &ax in axes {
                x[ax] -= 1;
            }
            plane.flat(x)
        };
        // the corner's own index and the indices one back along g1, along g2 and along both
        let (ne, nw, se, sw) = (back(&[]), back(&[plane.g1]), back(&[plane.g2]), back(&[plane.g1, plane.g2]));
        let cell = |x: usize| vp2[x] * bp1[x] - vp1[x] * bp2[x];
        let (value, weight) = contact(
            [0.0 - flux_a[ne], 0.0 - flux_a[se], flux_b[ne], flux_b[nw]],
            [cell(ne), cell(nw), cell(se), cell(sw)],
            [mass_1[ne], mass_1[se], mass_2[ne], mass_2[nw]],
            grouping,
        );
        emf[ne] = value;
        weights.push(weight);
    }
    (emf, weights)
}

fn label(plane: Plane, mirror: usize, magnetic: Magnetic, flux: MassFlux) -> String {
    format!("{}d plane ({}, {}) mirrored across g{}, {magnetic:?} field, mass flux {flux:?}", plane.ndim, plane.g1, plane.g2, mirror + 1)
}

/// every (plane, mirror, field, mass flux) case of the flat kernels
fn flat_cases() -> Vec<(Plane, usize, Magnetic, MassFlux)> {
    let mut out = Vec::new();
    for plane in PLANES {
        for mirror in 0..2 {
            for magnetic in [Magnetic::Vector, Magnetic::Pseudovector] {
                for flux in MASS_FLUXES {
                    out.push((plane, mirror, magnetic, flux));
                }
            }
        }
    }
    out
}

#[test]
fn the_flat_relativistic_edge_field_reflects_exactly_across_each_in_plane_axis() {
    let mut defects = Vec::new();
    let cases = flat_cases();
    for &(plane, mirror, magnetic, flux) in &cases {
        let name = label(plane, mirror, magnetic, flux);
        let arrays = arrays(plane, &edge_inputs(magnetic, flux), mirror);
        let (host, weights) = host_edge_field(plane, &arrays, Grouping::Paired);
        let weights: Vec<f64> = weights.into_iter().flatten().collect();
        match flux {
            MassFlux::Resolved => assert!(
                weights.iter().any(|&s| s > 0.99) && weights.iter().any(|&s| s < -0.99),
                "{name}: the resolved mass flux upwinds one way alone"
            ),
            MassFlux::Faint(_) => assert!(weights.iter().any(|&s| s.abs() > 0.05 && s.abs() < 0.95), "{name}: the faint mass flux leaves every upwind weight at 0 or 1"),
            MassFlux::Still => assert!(weights.iter().all(|&s| s == 0.0), "{name}: a zero mass flux carries an upwind weight"),
        }
        let emf = edge_field(rmhd_edge_emf_gv(plane.ndim, plane.g1, plane.g2), plane, &arrays, &[]);
        let apart = plane.corners().into_iter().filter(|&c| emf[plane.flat(c)].to_bits() != host[plane.flat(c)].to_bits()).count();
        if apart > 0 {
            defects.push(format!("{name}: the kernel differs from the paired host formula at {apart} corners"));
        }
        if let Some(defect) = reflection_defect(plane, &emf, mirror, magnetic.edge_sign()) {
            defects.push(format!("{name}: {defect}"));
        }
    }
    assert!(defects.is_empty(), "{} defects over {} cases:\n{}", defects.len(), cases.len(), defects.join("\n"));
}

#[test]
fn a_sum_taken_in_sequence_loses_the_mirror_that_exchanges_its_last_two_terms() {
    for (plane, mirror, magnetic, flux) in flat_cases() {
        let name = label(plane, mirror, magnetic, flux);
        let arrays = arrays(plane, &edge_inputs(magnetic, flux), mirror);
        let broken = |grouping: Grouping| unreflected(plane, &host_edge_field(plane, &arrays, grouping).0, mirror, magnetic.edge_sign()).0;
        assert_eq!(broken(Grouping::Paired), 0, "{name}: the paired sums leave corners unequal to their image");
        // the face average in sequence ends on E_w then E_e, which the mirror across g1
        // exchanges; the derivative terms in sequence end on d_s then d_n, which the mirror
        // across g2 exchanges
        let (average, terms) = (broken(Grouping::AverageInSequence), broken(Grouping::TermsInSequence));
        if mirror == 0 {
            assert!(average > 0, "{name}: the face average in sequence keeps the mirror; the inputs exert no pressure on it");
            assert_eq!(terms, 0, "{name}: the derivative terms in sequence lose the mirror that exchanges their first two terms");
        } else {
            assert!(terms > 0, "{name}: the derivative terms in sequence keep the mirror; the inputs exert no pressure on them");
            assert_eq!(average, 0, "{name}: the face average in sequence loses the mirror that exchanges its first two terms");
        }
    }
}

#[test]
fn the_newtonian_edge_fields_reflect_exactly_across_each_in_plane_axis() {
    type Builder = fn(usize, usize, usize) -> KernelProgram;
    let kernels: [(&str, Builder); 2] = [("adiabatic", nmhd_edge_emf_gv), ("isothermal", imhd_edge_emf_gv)];
    let mut defects = Vec::new();
    let cases = flat_cases();
    for (gas, build) in kernels {
        for &(plane, mirror, magnetic, flux) in &cases {
            let name = format!("{gas} {}", label(plane, mirror, magnetic, flux));
            let arrays = arrays(plane, &newtonian_inputs(magnetic, flux), mirror);
            let run = |unit: f64| edge_field(build(plane.ndim, plane.g1, plane.g2), plane, &arrays, &[("gamma", GAMMA), ("roundoff_unit", unit)]);
            // a zero roundoff unit closes the band, so a corner that differs between the two
            // runs touches a face the band centered
            let (emf, unbanded) = (run(f64::EPSILON), run(0.0));
            let centered = plane.corners().into_iter().filter(|&c| emf[plane.flat(c)].to_bits() != unbanded[plane.flat(c)].to_bits()).count();
            match flux {
                MassFlux::Faint(_) => assert!(centered > 0, "{name}: the faint family lands no face inside its roundoff band"),
                _ => assert_eq!(centered, 0, "{name}: the band centered a face of a resolved or zero mass flux"),
            }
            if let Some(defect) = reflection_defect(plane, &emf, mirror, magnetic.edge_sign()) {
                defects.push(format!("{name}: {defect}"));
            }
        }
    }
    assert!(defects.is_empty(), "{} defects over {} cases:\n{}", defects.len(), 2 * cases.len(), defects.join("\n"));
}

#[test]
fn the_curved_edge_field_reflects_exactly_across_a_mirror_plane_of_the_metric() {
    const WIDTH: f64 = 0.25;
    const MASS: f64 = 1.0;
    // the low corner of an axis centered on the mirror plane, where the faces sit at exact
    // opposites, and of an axis that stays clear of the hole
    let (centered, clear) = (-0.5 * N as f64 * WIDTH, 3.0);
    let schwarzschild = Spacetime::SchwarzschildKS;
    // each case: the kernel, its plane, the mirror its metric admits, the low corner of each axis
    // and the hole's spin
    let mut cases: Vec<(String, KernelProgram, Plane, usize, [f64; 3], f64)> = Vec::new();
    // grid axes (R, z) with g1 the z axis: the metric is even in z
    cases.push((
        "cylindrical (R, z) across z".into(),
        rmhd_edge_emf_gr_gv(schwarzschild, Coords::Cylindrical, &[Spacing::Uniform; 2], &[0, 2]),
        Plane { ndim: 2, g1: 1, g2: 0 },
        0,
        [clear, centered, 0.0],
        0.0,
    ));
    // grid axes (R, phi) with g2 the phi axis: the metric is independent of phi
    cases.push((
        "cylindrical (R, phi) across phi".into(),
        rmhd_edge_emf_gr_gv(schwarzschild, Coords::Cylindrical, &[Spacing::Uniform; 2], &[0, 1]),
        Plane { ndim: 2, g1: 0, g2: 1 },
        1,
        [clear, centered, 0.0],
        0.0,
    ));
    for dir in 0..3 {
        let plane = Plane { ndim: 3, g1: (dir + 1) % 3, g2: (dir + 2) % 3 };
        for mirror in 0..2 {
            let axis = plane.axes()[mirror];
            let mut lo = [clear; 3];
            lo[axis] = centered;
            // a nonrotating hole on the cartesian chart: the metric is even in each coordinate
            cases.push((
                format!("cartesian edge {dir} across axis {axis}"),
                rmhd_edge_emf_gr_3d_gv(dir, schwarzschild, Coords::Cartesian, &[Spacing::Uniform; 3]),
                plane,
                mirror,
                lo,
                0.0,
            ));
            // a hole rotating about z: the metric is even in z
            if axis == 2 {
                cases.push((
                    format!("cartesian edge {dir} across z, rotating hole"),
                    rmhd_edge_emf_gr_3d_gv(dir, Spacetime::KerrKS, Coords::Cartesian, &[Spacing::Uniform; 3]),
                    plane,
                    mirror,
                    lo,
                    0.5,
                ));
            }
        }
    }
    let mut defects = Vec::new();
    let mut count = 0;
    for (chart, program, plane, mirror, lo, spin) in cases {
        let scalars = [
            ("x_lo_0", lo[0]),
            ("x_lo_1", lo[1]),
            ("x_lo_2", lo[2]),
            ("dx_0", WIDTH),
            ("dx_1", WIDTH),
            ("dx_2", WIDTH),
            ("schwarzschild_mass", MASS),
            ("kerr_spin", spin),
        ];
        for magnetic in [Magnetic::Vector, Magnetic::Pseudovector] {
            for flux in MASS_FLUXES {
                let arrays = arrays(plane, &edge_inputs(magnetic, flux), mirror);
                let emf = edge_field(program.clone(), plane, &arrays, &scalars);
                if let Some(defect) = reflection_defect(plane, &emf, mirror, magnetic.edge_sign()) {
                    defects.push(format!("{chart}, {magnetic:?} field, mass flux {flux:?}: {defect}"));
                }
                count += 1;
            }
        }
    }
    assert!(defects.is_empty(), "{} defects over {count} cases:\n{}", defects.len(), defects.join("\n"));
}
