// =============================================================================
// rmhd_face_replay.rs
//
// host replay of the face states of a run of the special-relativistic
// magnetized gas on two or three grid axes, to count which flux an HLLC request
// takes at each face. each call:
// - reads the cell primitives and the staggered normal field of the interior
// - rebuilds the limited linear face pair of every face whose four-cell
//   stencil lies in the interior or wraps a periodic axis, the normal field
//   of both sides replaced by the staggered face value, as the flux kernel does
// - asks `hllc_rmhd_branch` for the flux taken and adds it to the tally
// the primitives must be current: recover them before the call.
//
// usage:
//  #[path = "support/rmhd_face_replay.rs"]
//  mod rmhd_face_replay;
//  let mut tally = [Tally::default(); 2];   // one entry per grid axis
//  sub.c2p(&sim);
//  rmhd_face_replay::count(&sim, GAMMA, THETA, [true, false], &mut tally);
// =============================================================================

// each including test reads its own subset of the tally
#![allow(dead_code)]

use symbi::sim::state::SimStateGeneric;
use symbi_algebra::{FaceNormal, Normalized, Physical, Tensor};
use symbi_geometry::Metric;
use symbi_hydro::eos::IdealGas;
use symbi_hydro::mhd_state::MhdPrim;
use symbi_hydro::quantity::{Density, Pressure};
use symbi_hydro::riemann::{RmhdHllcBranch, hllc_rmhd_branch};
use symbi_hydro::rmhd::Rmhd;
use symbi_hydro::state::Prim;
use symbi_xpu::{CpuSpace, HostMemory};

/// the faces of one axis by the flux an HLLC request takes there
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Tally {
    pub upwind: usize,
    pub null_field: usize,
    pub normal_field: usize,
    pub hll: usize,
}

impl Tally {
    pub fn faces(&self) -> usize {
        self.upwind + self.null_field + self.normal_field + self.hll
    }

    /// the share of the faces that took the two-wave hll flux
    pub fn hll_share(&self) -> f64 {
        self.hll as f64 / self.faces().max(1) as f64
    }
}

fn minmod3(x: f64, y: f64, z: f64) -> f64 {
    let (mn, mx) = (x.min(y).min(z), x.max(y).max(z));
    if mn > 0.0 {
        mn
    } else if mx < 0.0 {
        mx
    } else {
        0.0
    }
}

/// the limited linear face pair between the two middle cells of a four-cell stencil
fn plm(q: [f64; 4], theta: f64) -> (f64, f64) {
    let slope = |vl: f64, vc: f64, vr: f64| {
        let (a, b) = (vc - vl, vr - vc);
        minmod3(a * theta, 0.5 * (a + b), b * theta)
    };
    (q[1] + 0.5 * slope(q[0], q[1], q[2]), q[2] - 0.5 * slope(q[1], q[2], q[3]))
}

/// adds the faces of every grid axis of `sim` to `tally`. `periodic` marks the axes whose
/// stencils wrap; on the others the faces within two cells of a boundary are left out, their
/// stencils reaching into the ghost cells.
pub fn count<const D: usize, M: Metric<f64, D>>(sim: &SimStateGeneric<Rmhd, D, 3, M, IdealGas<f64>, CpuSpace, HostMemory, f64>, gamma: f64, theta: f64, periodic: [bool; D], tally: &mut [Tally; D]) {
    let mhd = sim.fields.mhd.as_ref().expect("magnetized fields");
    let pre = sim.fields.prim.pre_field().expect("prim.pre");
    let cells: Vec<[isize; D]> = sim.geom.interior.iter().collect();
    let lo: [isize; D] = std::array::from_fn(|ax| cells.iter().map(|c| c[ax]).min().expect("cells"));
    let n: [isize; D] = std::array::from_fn(|ax| cells.iter().map(|c| c[ax]).max().expect("cells") - lo[ax] + 1);
    // the place of a cell counted from the first interior cell, the last axis fastest
    let flat = |at: [isize; D]| at.iter().zip(&n).fold(0, |sum, (ii, count)| sum * count + ii) as usize;
    // rho, v, p, B of every interior cell
    let mut prim = vec![[0.0_f64; 8]; n.iter().product::<isize>() as usize];
    for c in &cells {
        let v: [f64; 3] = std::array::from_fn(|kk| *sim.fields.prim.vel[kk].view().at(*c));
        let b: [f64; 3] = std::array::from_fn(|kk| *mhd.bcell[kk].view().at(*c));
        prim[flat(std::array::from_fn(|ax| c[ax] - lo[ax]))] = [*sim.fields.prim.rho.view().at(*c), v[0], v[1], v[2], *pre.view().at(*c), b[0], b[1], b[2]];
    }
    let eos = IdealGas { gamma };
    for axis in 0..D {
        // the vector component normal to the faces of this grid axis
        let component = sim.geom.axes[axis];
        let nhat: Normalized<Physical<f64, 3>> = Normalized::axis(component);
        for c in &cells {
            // the low face of the cell across this axis
            let at: [isize; D] = std::array::from_fn(|ax| c[ax] - lo[ax]);
            if !periodic[axis] && !(2..n[axis] - 1).contains(&at[axis]) {
                continue;
            }
            let stencil: [[f64; 8]; 4] = std::array::from_fn(|kk| {
                let mut of = at;
                of[axis] = (of[axis] + kk as isize - 2).rem_euclid(n[axis]);
                prim[flat(of)]
            });
            let (mut l, mut r) = ([0.0; 8], [0.0; 8]);
            for qq in 0..8 {
                (l[qq], r[qq]) = plm(std::array::from_fn(|kk| stencil[kk][qq]), theta);
            }
            let normal = *mhd.bface[axis].view().at(*c);
            l[5 + component] = normal;
            r[5 + component] = normal;
            let state = |c: &[f64; 8]| MhdPrim::new(Prim::adiabatic(Density(c[0]), Tensor::new([c[1], c[2], c[3]]), Pressure(c[4])), Tensor::new([c[5], c[6], c[7]]));
            match hllc_rmhd_branch(&Rmhd, &eos, &state(&l), &state(&r), &nhat, 0.0) {
                RmhdHllcBranch::Upwind => tally[axis].upwind += 1,
                RmhdHllcBranch::NullField => tally[axis].null_field += 1,
                RmhdHllcBranch::NormalField => tally[axis].normal_field += 1,
                RmhdHllcBranch::Hll => tally[axis].hll += 1,
            }
        }
    }
}
