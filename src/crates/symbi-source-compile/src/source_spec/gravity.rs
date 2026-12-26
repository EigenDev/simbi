// =============================================================================
// gravity.rs
//
// build point mass gravity sources.
//
// usage:
//   cargo check -p symbi-source-compile
// =============================================================================

use super::{
    Gv, PointMassGravity, SourceKind, SourceProgram, SourceSpec, TraceCx, UniformAccel,
    law_params, source_params, user_defined_source, user_params,
};

// =============================================================================
// section 3 — gravity overlay.
//
// the first `SourceKind` whose physics originates outside the metric —
// proves the abstraction extends elegantly to external forcing. point-mass
// gravity is the canonical case: the source is fixed entirely by the
// gravitating mass and its position.
//
// the physics:
//   gravitational potential:  Phi(x) = -G*M / |x - xm|
//   acceleration:             g = -grad Phi = -G*M * (x - xm) / |x - xm|^3
//   momentum source:          S_mom = rho * g = -rho * G*M * (x-xm) / |x-xm|^3
//   energy source:            S_nrg = rho * v . g
//                                   = -rho * G*M * (v . (x-xm)) / |x-xm|^3
//
// (the minus signs match the convention `Phi = -GM/r` — gravity pulls toward
// the mass. for repulsive central forces flip the sign of `gm` at the
// runtime parameter slot.)
//
// each `SourceSpec` instance is a template; the runtime supplies (gm,
// xm) per-mass. a binary BH adds two instances of the momentum
// source (one per body), and the runtime fills different (gm, xm)
// for each. multi-instance dispatch is a separate runtime-composition
// layer.
// =============================================================================

/// gravity-specific parameter names. extends `law_params` + `source_params`
/// with the gravitating-mass slots (one per point mass).
pub mod gravity_params {
    use super::super::source_params::Axis;

    /// the product `G * M` — the only mass-dependent scalar gravity needs.
    /// (separating `G` and `M` would make the spec carry a global constant;
    /// passing the product keeps the param manifest minimal.)
    pub const GM: &str = "gm";
    /// the gravitating mass's position component `xm_<k>`. callers update
    /// these per timestep when the mass moves (Kepler / binary).
    pub fn xm(k: usize) -> String {
        format!("xm_{k}")
    }
    /// the Plummer softening length `eps`. the acceleration is
    /// `-GM (x-xm)/(|x-xm|^2 + eps^2)^{3/2}`; `eps > 0` keeps it finite at the mass
    /// position. `eps = 0` recovers the bare `1/r^3` point particle.
    pub const EPS: &str = "eps";

    /// the typed gravity vocabulary: every scalar point-mass gravity owns.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum Param {
        Gm,
        Eps,
        Xm(Axis),
    }

    impl Param {
        /// the scalar leaf name the gravity builders declare for this parameter.
        pub fn name(self) -> String {
            match self {
                Param::Gm => GM.to_string(),
                Param::Eps => EPS.to_string(),
                Param::Xm(Axis(k)) => xm(k),
            }
        }

        /// the gravity parameter a leaf name denotes; `None` outside the
        /// gravity vocabulary.
        pub fn parse(name: &str) -> Option<Self> {
            if name == GM {
                return Some(Param::Gm);
            }
            if name == EPS {
                return Some(Param::Eps);
            }
            super::super::axis_suffix(name, "xm_").map(Param::Xm)
        }

        /// every gravity parameter at dimension `d`: `xm_<k>` for `k < d`,
        /// then `gm` and `eps`.
        pub fn declared(d: usize) -> impl Iterator<Item = Self> {
            (0..d)
                .map(|k| Param::Xm(Axis(k)))
                .chain([Param::Gm, Param::Eps])
        }
    }
}

/// declare the point-mass gravity leaves at compile-time dimension `D` and build the
/// Plummer-softened carrier source [`PointMassGravity`]. `x` is the cell position (bound to
/// the in-kernel centroid at splice, a compile-time position); `xm`/`gm`/`eps` are runtime
/// scalars. shared by the momentum + energy builders so the softened `accel` field is defined
/// in one place — the `1/(|x-xm|^2 + eps^2)^{3/2}` scaffolding hash-conses across both when the
/// fused family bakes them into one kernel. must be called inside an open trace ([`SourceProgram::trace`]).
fn point_mass_gv<'t, const D: usize>(
    cx: TraceCx<'t>,
) -> (
    Gv<'t>,
    [Gv<'t>; D],
    [Gv<'t>; D],
    PointMassGravity<Gv<'t>, D>,
) {
    let rho = cx.scalar(law_params::RHO);
    let vel: [Gv; D] = std::array::from_fn(|k| cx.scalar(&law_params::vel(k)));
    let x: [Gv; D] = std::array::from_fn(|k| cx.scalar(&source_params::x(k)));
    let xm: [Gv; D] = std::array::from_fn(|k| cx.scalar(&gravity_params::xm(k)));
    let gm = cx.scalar(gravity_params::GM);
    let eps = cx.scalar(gravity_params::EPS);
    (rho, vel, x, PointMassGravity { gm, xm, eps })
}

/// point-mass gravity momentum source `S_mom_k = -rho * GM (x-xm)_k / (|x-xm|^2 + eps^2)^{3/2}`,
/// the softened carrier field wrapped by the shared force lift. D outputs, one per axis. the
/// dimension is resolved by compile-time dispatch (`D` unrolls the carrier physics); `eps = 0`
/// recovers the bare `1/r^3` form.
fn point_mass_momentum_source(d: usize) -> SourceProgram {
    SourceProgram::trace(|cx| match d {
        1 => {
            let (rho, _v, x, src) = point_mass_gv::<1>(cx);
            src.momentum(rho, &x)
        }
        2 => {
            let (rho, _v, x, src) = point_mass_gv::<2>(cx);
            src.momentum(rho, &x)
        }
        3 => {
            let (rho, _v, x, src) = point_mass_gv::<3>(cx);
            src.momentum(rho, &x)
        }
        _ => panic!("point-mass gravity supports D in 1..=3, got {d}"),
    })
}

/// point-mass gravity energy source `S_nrg = rho * (vel . a)` — the work the same softened
/// field does, via the shared force-energy lift. 1 output. emitted by
/// `point_mass_gravity_sources` when the parent regime has energy; isothermal regimes drop it.
fn point_mass_energy_source(d: usize) -> SourceProgram {
    SourceProgram::trace(|cx| match d {
        1 => {
            let (rho, vel, x, src) = point_mass_gv::<1>(cx);
            vec![src.energy(rho, &vel, &x)]
        }
        2 => {
            let (rho, vel, x, src) = point_mass_gv::<2>(cx);
            vec![src.energy(rho, &vel, &x)]
        }
        3 => {
            let (rho, vel, x, src) = point_mass_gv::<3>(cx);
            vec![src.energy(rho, &vel, &x)]
        }
        _ => panic!("point-mass gravity supports D in 1..=3, got {d}"),
    })
}

// ---- example user source: uniform external acceleration ---------------------
//
//   S_mom_k = rho * g_ext_k                  (D outputs)
//   S_nrg   = rho * (vel . g_ext)             (1 output, has_energy only)
//
// the simplest user source that exercises both vector and scalar
// targets. used in tests as the "known analytical form" cross-check.

/// declare the uniform-acceleration leaves (`g_ext_k`) at compile-time dimension `D` and build
/// the carrier source [`UniformAccel`]. must be called inside an open trace ([`SourceProgram::trace`]).
fn uniform_accel_gv<'t, const D: usize>(cx: TraceCx<'t>) -> (Gv<'t>, UniformAccel<Gv<'t>, D>) {
    let rho = cx.scalar(law_params::RHO);
    let g_ext: [Gv; D] = std::array::from_fn(|k| cx.scalar(&user_params::g_ext(k)));
    (rho, UniformAccel { g_ext })
}

pub(super) fn uniform_acceleration_momentum_source(d: usize) -> SourceProgram {
    SourceProgram::trace(|cx| match d {
        1 => {
            let (rho, src) = uniform_accel_gv::<1>(cx);
            src.momentum(rho)
        }
        2 => {
            let (rho, src) = uniform_accel_gv::<2>(cx);
            src.momentum(rho)
        }
        3 => {
            let (rho, src) = uniform_accel_gv::<3>(cx);
            src.momentum(rho)
        }
        _ => panic!("uniform acceleration supports D in 1..=3, got {d}"),
    })
}

fn uniform_acceleration_energy_source(d: usize) -> SourceProgram {
    SourceProgram::trace(|cx| match d {
        1 => {
            let (rho, src) = uniform_accel_gv::<1>(cx);
            let v = uniform_vel::<1>(cx);
            vec![src.energy(rho, &v)]
        }
        2 => {
            let (rho, src) = uniform_accel_gv::<2>(cx);
            let v = uniform_vel::<2>(cx);
            vec![src.energy(rho, &v)]
        }
        3 => {
            let (rho, src) = uniform_accel_gv::<3>(cx);
            let v = uniform_vel::<3>(cx);
            vec![src.energy(rho, &v)]
        }
        _ => panic!("uniform acceleration supports D in 1..=3, got {d}"),
    })
}

/// the velocity leaves `vel_k` the energy source dots against `g_ext`. declared separately from
/// [`uniform_accel_gv`] so each source's param manifest lists exactly what it reads.
fn uniform_vel<'t, const D: usize>(cx: TraceCx<'t>) -> [Gv<'t>; D] {
    std::array::from_fn(|k| cx.scalar(&law_params::vel(k)))
}

/// the canonical "uniform external acceleration" user source pair — a
/// constant gravity vector applied uniformly across the domain. the
/// example case for the user-defined kind; demonstrates how to write
/// one + serves as a test vehicle with known analytical form.
pub fn uniform_acceleration_sources(_d: usize, has_energy: bool) -> Vec<SourceSpec> {
    use source_params::ReadFamily;
    use user_params::UserVocabulary;
    /// `S_mom_k = rho * g_ext_k` observes density alone.
    const MOMENTUM: UserVocabulary = UserVocabulary::Families {
        reads: &[ReadFamily::Rho],
        parameters: &[user_params::G_EXT],
    };
    /// `S_nrg = rho * (vel . g_ext)` observes density and velocity.
    const ENERGY: UserVocabulary = UserVocabulary::Families {
        reads: &[ReadFamily::Rho, ReadFamily::Vel],
        parameters: &[user_params::G_EXT],
    };
    let mut sources = vec![user_defined_source(
        "mom",
        MOMENTUM,
        uniform_acceleration_momentum_source,
    )];
    if has_energy {
        sources.push(user_defined_source(
            "nrg",
            ENERGY,
            uniform_acceleration_energy_source,
        ));
    }
    sources
}

/// the gravity sources a point-mass overlay contributes to a regime.
/// always emits the momentum source; emits the energy source only when
/// `has_energy` (isothermal regimes drop it). pass `has_energy` from the
/// parent `RegimeSpec.has_energy` — the runtime cross-checks that this
/// matches the regime's field set before composition (clause 2).
pub fn point_mass_gravity_sources(_d: usize, has_energy: bool) -> Vec<SourceSpec> {
    // `_d` is unused here — the builder fn pointers are dimension-generic
    // (they read `D` from their own `fn(d)` parameter at build time). the
    // `d` slot is kept for API symmetry with `spherical_geometric_sources` /
    // `cylindrical_geometric_sources`, which do dispatch on dimension.
    let mut sources = vec![SourceSpec {
        kind: SourceKind::Gravity,
        target_field: "mom",
        build_source: point_mass_momentum_source,
    }];
    if has_energy {
        sources.push(SourceSpec {
            kind: SourceKind::Gravity,
            target_field: "nrg",
            build_source: point_mass_energy_source,
        });
    }
    sources
}
