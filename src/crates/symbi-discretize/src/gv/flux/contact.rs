// =============================================================================
// contact.rs
//
// assemble contact-resolving flux kernels.
//
// usage:
//   cargo check -p symbi-discretize
// =============================================================================

use symbi_algebra::Numeric;
use symbi_carrier::Scalar;
use super::magnetic::{adiabatic_face, magnetic_flux_writes};
use super::{
    Balance, Balanced, Coords, EosArm, FaceMotion, FieldRef, Gv, IdealGas, KernelProgram,
    KernelWrite, KernelWrites, Newtonian, Recon, Rmhd, ShockwaveLimiter, SpatialMetric, Tensor,
    TraceCx, euler_flux_writes, euler_hlle_flux_gv, euler_reconstruct, hllc, hllc_rhd,
    hllc_rmhd, hlld_rmhd, trace_kernel,
};

// =============================================================================
// HLLC face flux — contact-resolving 3-wave solver, regime-specific bodies. one
// builder per regime (newtonian, RHD, RMHD) mirroring the HLLE builder shape:
// same PLM reconstruction, same scalar tail (gamma, theta), same write manifest.
// the riemann solver is the only structural difference. defaulted to the
// Standard shock-smoother arm at trace time — fleischmann lives behind
// host-time dispatch knobs the substrate has yet to expose.
// =============================================================================

/// the single adiabatic HLLC-family face flux, over the arms that actually differ.
///
/// four emitters used to spell this body verbatim, differing in a single `ShockwaveLimiter`
/// variant -- while `rhd_hllc_at_arm`, ninety lines below, already factored exactly this shape
/// for the relativistic side. the reference mach number was repeated three times with it, and
/// one copy had already deviated.
///
/// `balance` is independent of `smoother`: well-balancing is a property of the reconstruction
/// and the low-mach ramp a property of the solver, so every pairing of the two is expressible.
/// the balanced HLLE flux the first-order FOFC redo runs is `adiabatic_hlle_wb_flux_gv`.
#[allow(clippy::too_many_arguments)]
fn adiabatic_hllc_at_arm<const D: usize>(
    dir: u8,
    recon: Recon,
    smoother: ShockwaveLimiter,
    balance: Balance,
    coords: Coords,
    axes: &[usize],
    motion: FaceMotion,
) -> KernelProgram {
    trace_kernel(|cx| {
        let eos = IdealGas {
            gamma: cx.scalar("gamma"),
        };
        let balanced = match balance {
            Balance::Plain => None,
            Balance::Hydrostatic => Some(Balanced {
                n_bodies: symbi_ib::MAX_SOURCE_BODIES,
                coords,
                axes,
            }),
        };
        let (left, right, nhat, vface) =
            euler_reconstruct::<D>(cx, D as u8, dir, axes[dir as usize], recon, balanced, motion);
        // the neighborhood pressure ratio the transverse shear viscosity is weighted by. only the
        // HLLC+ arm carries that viscosity, so only it pays the off-axis reads the sensor needs.
        let shear = matches!(smoother, ShockwaveLimiter::HllcPlus).then(|| {
            let gamma = eos.gamma;
            hllc_plus_sensors(cx, D as u8, dir, &move |rho, pre| {
                (gamma * pre / rho).sqrt()
            })
        });
        let flux = hllc(&eos, &left, &right, &nhat, vface, smoother, shear);
        let writes = euler_flux_writes(&flux);
        writes
    })
}

/// the smallest pressure ratio `min(p_a/p_b, p_b/p_a)` across any interface of either cell
/// adjoining the face at `dir`, the shock indicator the transverse shear viscosity is weighted
/// by (Chen, Lin, Li & Yan, SIAM J. Sci. Comput. 42:B921, 2020, eq. 24).
///
/// the neighborhood is what makes the indicator work. the faces the grid-aligned shock
/// instability grows through are the ones transverse to the front, and along a planar front the
/// flow is smooth — so such a face's own two states carry a pressure ratio near one and report
/// no shock at all. the structure that identifies it sits on the shock-normal interfaces of the
/// same two cells, one cell away in a transverse direction, which is why the sensor reads the
/// cross and not the face.
///
/// the face at index `c` along `dir` lies between the cells at offsets -1 and 0, matching the
/// reconstruction stencil, so the interfaces of those two cells are the three consecutive pairs
/// along the sweep together with, for every transverse axis, the pair each cell forms with its
/// two neighbors along that axis. the sweep pairs sit inside the reconstruction's own footprint;
/// the transverse pairs carry the read one cell off-axis, which is the whole of this kernel's
/// halo growth over a plain flux.
/// the stencil quantities both HLLC+ corrections read: how much pressure structure the
/// neighborhood carries, and whether a shock is present in it.
///
/// the pressure ratio alone measures how steep the pressure is across a cell, and a gas bound
/// to a point mass is steep for a reason that has nothing to do with a shock: hydrostatic
/// balance against a `1/r^2` field puts a large ratio across every cell of the atmosphere. read
/// on its own the ratio therefore turns the viscosity on throughout a stratified envelope, and
/// on a smoothly draining accretor — supersonic, unshocked, and strongly sheared near the sink
/// — a full-strength transverse viscosity drives cells out of the admissible set.
///
/// a shock is what the weight is for, and what distinguishes one is that a characteristic speed
/// reverses sign across it: gas ahead of the front outruns a wave that gas behind it cannot,
/// so `u - a` or `u + a` changes sign between neighbors. a hydrostatic gradient reverses
/// nothing, however steep. gating the ratio on that reversal leaves the viscosity at full
/// strength across a front and absent from an atmosphere.
fn hllc_plus_sensors<'t>(
    cx: TraceCx<'t>,
    ndim: u8,
    dir: u8,
    sound_speed: &dyn Fn(Gv<'t>, Gv<'t>) -> Gv<'t>,
) -> symbi_hydro::riemann::HllcPlusSensors<Gv<'t>> {
    let shocked = neighborhood_shock_indicator(cx, ndim, dir, sound_speed);
    symbi_hydro::riemann::HllcPlusSensors {
        pressure_ratio: neighborhood_pressure_ratio(cx, ndim, dir),
        shocked: Gv::select(shocked, Gv::from_f64(1.0), Gv::from_f64(0.0)),
    }
}

/// whether either cell adjoining the face at `dir` sits at a characteristic-speed reversal
/// against one of its neighbors — the shock indicator of Chen, Lin, Li & Yan (SIAM J. Sci.
/// Comput. 42:B921, 2020, eq. 16), evaluated on the acoustic characteristics `u -+ a` along
/// each axis in turn. returns the boolean mask, true where a shock is present.
///
/// `sound_speed` maps `(rho, pre)` to the regime's own sound speed, because the two regimes
/// disagree on it by the specific enthalpy and the newtonian expression evaluated on a
/// relativistic gas exceeds the speed of light. the relativistic characteristics compose the
/// two speeds as `(v -+ a)/(1 -+ v a)`, whose denominator is positive for any subluminal state,
/// so the sign the indicator reads is the sign of `v -+ a` in both regimes and one expression
/// serves each.
fn neighborhood_shock_indicator<'t>(
    cx: TraceCx<'t>,
    ndim: u8,
    dir: u8,
    sound_speed: &dyn Fn(Gv<'t>, Gv<'t>) -> Gv<'t>,
) -> symbi_ir::gv::GvMask<'t> {
    let at = |ax: usize, sweep: i32, off: i32| {
        let mut offsets = vec![0i32; ndim as usize];
        offsets[dir as usize] = sweep;
        offsets[ax] += off;
        let rho = cx.field_offset("prim_rho", FieldRef::PrimRho, ndim, &offsets);
        let pre = cx.field_offset("prim_pre", FieldRef::PrimPre, ndim, &offsets);
        let vel = cx.field_offset("prim_v0", FieldRef::PrimVel(ax as u8), ndim, &offsets);
        let cs = sound_speed(rho, pre);
        (vel - cs, vel + cs)
    };
    // seeded false: a face touches a front only if some pair below reverses.
    let mut shocked = Gv::from_f64(0.0).cmp_gt(Gv::from_f64(1.0));
    // the two cells adjoining this face, each against its neighbors along every axis. a
    // reversal on any of those pairs marks the face as touching a front.
    for ax in 0..ndim as usize {
        for sweep in [-1i32, 0] {
            let (minus_c, plus_c) = at(ax, sweep, 0);
            for off in [-1i32, 1] {
                let (minus_n, plus_n) = at(ax, sweep, off);
                let zero = Gv::from_f64(0.0);
                let slow = minus_c.cmp_gt(zero) & minus_n.cmp_lt(zero);
                let fast = plus_c.cmp_gt(zero) & plus_n.cmp_lt(zero);
                shocked = shocked | slow | fast;
            }
        }
    }
    shocked
}

fn neighborhood_pressure_ratio<'t>(cx: TraceCx<'t>, ndim: u8, dir: u8) -> Gv<'t> {
    let at = |sweep: i32, transverse: Option<(u8, i32)>| {
        let mut offsets = vec![0i32; ndim as usize];
        offsets[dir as usize] = sweep;
        if let Some((ax, off)) = transverse {
            offsets[ax as usize] = off;
        }
        cx.field_offset("prim_pre", FieldRef::PrimPre, ndim, &offsets)
    };
    // the symmetric ratio of an interface, in (0, 1] for positive pressures: one at a smooth
    // interface, falling toward zero as the jump across it strengthens, and blind to which side
    // carries the compressed gas.
    // one reciprocal, not two: for positive pressures the smaller quotient is the smaller
    // pressure over the larger, so `min(a/b, b/a)` and `min(a,b)/max(a,b)` are the same
    // division and agree bit for bit. the sensor reads eleven interfaces per face in 3d,
    // so the halving is eleven reciprocals off the baseline kernel.
    let ratio = |a: Gv<'t>, b: Gv<'t>| a.min(b) / a.max(b);

    // the three interfaces along the sweep, spanning cells -2 through +1.
    let mut weakest = ratio(at(-2, None), at(-1, None))
        .min(ratio(at(-1, None), at(0, None)))
        .min(ratio(at(0, None), at(1, None)));
    // and, for each transverse axis, the two interfaces each adjoining cell forms across it.
    for ax in 0..ndim {
        if ax == dir {
            continue;
        }
        for sweep in [-1i32, 0] {
            let center = at(sweep, None);
            weakest = weakest
                .min(ratio(center, at(sweep, Some((ax, -1)))))
                .min(ratio(center, at(sweep, Some((ax, 1)))));
        }
    }
    weakest
}

/// adiabatic HLLC+ face flux (Chen, Lin, Li & Yan, SIAM J. Sci. Comput. 42:B921, 2020):
/// classical HLLC plus two additive corrections. the first rescales the dissipation on the
/// face's normal velocity jump down to the convective magnitude, restoring the `Ma^2` scaling
/// of pressure fluctuations at low mach number; the second adds a dissipation on the transverse
/// velocity jump across a shock, which is the jump the grid-aligned shock instability grows
/// through. both saturate at the sonic point, so the arm carries no reference mach number and
/// traces no runtime scalar for one.
///
/// composable with the well-balanced reconstruction through the `balance` axis. each correction
/// carries a velocity jump as a factor, so a face in hydrostatic balance — where the two sides
/// share a velocity — sees the classical flux with its full pressure-jump dissipation, and the
/// balance and the corrections act on disjoint structure.
pub fn adiabatic_hllc_plus_flux_gv<const D: usize>(
    dir: u8,
    recon: Recon,
    balance: Balance,
    coords: Coords,
    axes: &[usize],
) -> KernelProgram {
    adiabatic_hllc_at_arm::<D>(
        dir,
        recon,
        ShockwaveLimiter::HllcPlus,
        balance,
        coords,
        axes,
        FaceMotion::Moving,
    )
}

pub fn adiabatic_hllc_flux_gv<const D: usize>(dir: u8, recon: Recon, motion: FaceMotion) -> KernelProgram {
    adiabatic_hllc_at_arm::<D>(
        dir,
        recon,
        ShockwaveLimiter::Standard,
        Balance::Plain,
        Coords::Cartesian,
        &[0, 1, 2][..D],
        motion,
    )
}

/// classical HLLC with a well-balanced reconstruction: the solver-a/b partner of the
/// low-mach arm, so a sweep can flip the solver with the balance held fixed and the
/// comparison stays one-variable.
pub fn adiabatic_hllc_wb_flux_gv<const D: usize>(
    dir: u8,
    recon: Recon,
    coords: Coords,
    axes: &[usize],
) -> KernelProgram {
    adiabatic_hllc_at_arm::<D>(
        dir,
        recon,
        ShockwaveLimiter::Standard,
        Balance::Hydrostatic,
        coords,
        axes,
        FaceMotion::Moving,
    )
}

/// the adiabatic HLLE face flux with a well-balanced reconstruction: the canonical two-wave
/// `riemann::hlle` on the hydrostatically reconstructed face states. it is the scheme a balanced
/// HLLE request evolves with and, at theta = 0, the first-order arm the FOFC redo runs.
///
/// at theta = 0 every pressure departure is zero, so on a discretely balanced column both sides
/// of a face carry the profile pressure there: the momentum flux is that pressure and the energy
/// flux vanishes, and the redo keeps the pressure balance of a stagnant stratified column. the
/// density takes the plain reconstruction, so a density jump across the face diffuses at the
/// two-wave rate `s_l s_r (rho_r - rho_l) / (s_r - s_l)`.
pub fn adiabatic_hlle_wb_flux_gv<const D: usize>(
    dir: u8,
    recon: Recon,
    coords: Coords,
    axes: &[usize],
) -> KernelProgram {
    let balanced = Balanced {
        n_bodies: symbi_ib::MAX_SOURCE_BODIES,
        coords,
        axes,
    };
    euler_hlle_flux_gv::<D, _>(
        &Newtonian,
        D as u8,
        dir,
        axes[dir as usize],
        recon,
        Some(balanced),
        EosArm::IdealGamma,
        FaceMotion::Moving,
    )
}

fn rhd_hllc_at_arm<const D: usize>(
    dir: u8,
    smoother: ShockwaveLimiter,
    eos_arm: EosArm,
) -> KernelProgram {
    trace_kernel(|cx| {
        // gamma keeps its first-in-manifest slot on every arm; under the taub-mathews closure
        // it is bound-but-inert, exactly as theta under ppm.
        let gamma = cx.scalar("gamma");
        let eos = super::super::gv_eos(eos_arm, gamma);
        let (left, right, nhat, vface) =
            euler_reconstruct::<D>(cx, D as u8, dir, dir as usize, Recon::Plm, None, FaceMotion::Moving);
        let shear = matches!(smoother, ShockwaveLimiter::HllcPlus).then(|| {
            let eos = eos.clone();
            hllc_plus_sensors(cx, D as u8, dir, &move |rho, pre| {
                symbi_hydro::rhd::sound_speed_sq(&eos, rho, pre).sqrt()
            })
        });
        let flux = hllc_rhd(&eos, &left, &right, &nhat, vface, shear);
        let writes = euler_flux_writes(&flux);
        writes
    })
}

/// RHD HLLC face flux — mignone-bodo (2005) quadratic for the contact speed.
/// mirrors `euler_hlle_flux_gv(&Rhd, ...)` but calls `riemann::hllc_rhd`.
pub fn rhd_hllc_flux_gv<const D: usize>(dir: u8, eos_arm: EosArm) -> KernelProgram {
    rhd_hllc_at_arm::<D>(dir, ShockwaveLimiter::Standard, eos_arm)
}

/// relativistic HLLC+ face flux: the Mignone-Bodo star states plus the transverse shear
/// viscosity that carries shock stability. the grid-aligned shock instability grows through
/// the transverse velocity jump in the multidimensional momentum balance, which relativistic
/// jets and blast waves carry as readily as newtonian ones; the coefficient is the enthalpy
/// density `rho h W^2 = e + p` in place of the newtonian mass density.
///
/// the low-mach accuracy term of the newtonian arm stays behind: separating the velocity-jump
/// dissipation from the pressure-jump dissipation in the relativistic flux is its own
/// derivation, and the defect it corrects is a subsonic one.
pub fn rhd_hllc_plus_flux_gv<const D: usize>(dir: u8, eos_arm: EosArm) -> KernelProgram {
    rhd_hllc_at_arm::<D>(dir, ShockwaveLimiter::HllcPlus, eos_arm)
}

/// RMHD HLLC face flux — mignone-bodo (2006), null vs non-null normal B-field
/// branch. mirrors `rmhd_flux_gv` (8-component MHD primitive) but routes the
/// reconstructed L/R state through `riemann::hllc_rmhd`; `rmhd_flux_gv` routes through `hlle`.
pub fn rmhd_hllc_flux_gv(ndim: u8, dir: u8, coord_n: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let (eos, left, right, nhat) = adiabatic_face(cx, ndim, dir, coord_n);
        let flux = hllc_rmhd(
            &Rmhd,
            &eos,
            &left,
            &right,
            &nhat,
            Gv::ZERO,
            ShockwaveLimiter::Standard,
        );
        magnetic_flux_writes(&flux)
    })
}

/// RMHD HLLD face flux — mignone, ugliano & bodo (2009) 5-wave solver, the
/// full magnetosonic/alfven/contact wave resolution. uses `Scalar::iterate_vec`
/// for the 15-step secant on pressure (freeze-on-converged), eagerly computes
/// HLLE as the divergence fallback, and selects via a success mask at the end.
/// shares the MHD primitive shape with HLLE/HLLC.
pub fn rmhd_hlld_flux_gv(ndim: u8, dir: u8, coord_n: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let (eos, left, right, nhat) = adiabatic_face(cx, ndim, dir, coord_n);
        let flux = hlld_rmhd(
            &Rmhd,
            &eos,
            &left,
            &right,
            &nhat,
            Gv::ZERO,
            &SpatialMetric::flat(),
        );
        magnetic_flux_writes(&flux)
    })
}

pub(super) fn write_face_field(writes: &mut KernelWrites, field: &Tensor<Gv<'_>, 3>) {
    for kk in 0..3 {
        writes.push(KernelWrite::new(
            format!("face_mag_{kk}"),
            FieldRef::FaceMag(kk as u8),
            field[kk].node(),
        ));
    }
}

/// retain the magnetic field resolved by the same fan that transports the energy.
pub fn rmhd_hlld_flux_poynting_gv(ndim: u8, dir: u8, coord_n: usize) -> KernelProgram {
    trace_kernel(|cx| {
        let (eos, left, right, nhat) = adiabatic_face(cx, ndim, dir, coord_n);
        let face = symbi_hydro::riemann::hlld_rmhd_face(
            &Rmhd, &eos, &left, &right, &nhat, Gv::ZERO, &SpatialMetric::flat(),
        );
        let mut writes = magnetic_flux_writes(&face.flux);
        write_face_field(&mut writes, &face.field);
        writes
    })
}
