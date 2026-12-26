// =============================================================================
// geometry.rs
//
// construct geometric source specifications from chart coordinates.
//
// usage:
//   cargo check -p symbi-source-compile
// =============================================================================

use super::{Gv, SourceKind, SourceProgram, SourceSpec, TraceCx, law_params};

/// canonical parameter naming for position components — extends
/// `law_params` with the spatial coords the source builders need — and the
/// typed read vocabulary a source signature is written in.
pub mod source_params {
    use symbi_hydro::regime_spec::law_params;

    /// per-axis coordinate value `x_<k>` (e.g., `x_0 = r` in spherical).
    pub fn x(k: usize) -> String {
        format!("x_{k}")
    }

    /// a grid axis index. per-axis reads and parameters (`vel_<k>`, `x_<k>`,
    /// `xm_<k>`, ...) carry it typed; a signature taken at dimension `d`
    /// holds the axes `k < d`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub struct Axis(pub usize);

    /// the simulation-time leaf `t`.
    pub const T: &str = "t";

    /// a state or coordinate leaf a source observes: the `law_params`
    /// primitives `rho`, `pre`, `vel_<k>`, the position `x_<k>` and the
    /// time `t`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum Read {
        Rho,
        Pre,
        Vel(Axis),
        X(Axis),
        T,
    }

    impl Read {
        /// the scalar leaf name the builders declare for this read.
        pub fn name(self) -> String {
            match self {
                Read::Rho => law_params::RHO.to_string(),
                Read::Pre => law_params::PRE.to_string(),
                Read::Vel(Axis(k)) => law_params::vel(k),
                Read::X(Axis(k)) => x(k),
                Read::T => T.to_string(),
            }
        }

        /// the read a leaf name denotes; `None` for a name outside the read
        /// vocabulary.
        pub fn parse(name: &str) -> Option<Self> {
            if name == law_params::RHO {
                return Some(Read::Rho);
            }
            if name == law_params::PRE {
                return Some(Read::Pre);
            }
            if name == T {
                return Some(Read::T);
            }
            super::super::axis_suffix(name, "vel_")
                .map(Read::Vel)
                .or_else(|| super::super::axis_suffix(name, "x_").map(Read::X))
        }
    }

    /// a read family independent of dimension: the scalar primitives, the
    /// time, and the per-axis families that hold one read per grid axis.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
    pub enum ReadFamily {
        Rho,
        Pre,
        Vel,
        X,
        T,
    }

    impl ReadFamily {
        /// the reads this family holds at dimension `d`.
        pub fn reads(self, d: usize) -> Vec<Read> {
            match self {
                ReadFamily::Rho => vec![Read::Rho],
                ReadFamily::Pre => vec![Read::Pre],
                ReadFamily::Vel => (0..d).map(|k| Read::Vel(Axis(k))).collect(),
                ReadFamily::X => (0..d).map(|k| Read::X(Axis(k))).collect(),
                ReadFamily::T => vec![Read::T],
            }
        }
    }
}

// composition with a kernel trace goes through `TraceCx::splice_source` /
// `SourceProgram::splice_into` (symbi-ir): the program's operations are copied
// into the destination graph with its param leaves substituted, and the
// outputs come back as branded carrier values. downstream codegen (the
// substrate's godunov builders in symbi-discretize) fuses a source's
// expression into the active kernel's graph through that door, so one pass
// carries both.

// =============================================================================
// section 2 — spherical geometric sources.
//
// the metric's analytical source forms (from
// `symbi-geometry/src/metric.rs:297-389`):
//
//   1D:  S_r = 2*p/r                                      (pressure-only;
//                                                          suppressed theta + phi)
//   2D:  S_r = (rho * vt^2 + 2*p) / r                    (centrifugal + 2 suppressed
//                                                          pressure terms via phi)
//        S_t = (p * cot(theta) - rho * vr * vt) / r       (coriolis + suppressed phi)
//
// these are the continuous analytical formulas. the existing trait method's
// docstring notes the discrete scheme should split the pressure part into
// face-area differences for exact discrete equilibrium — that variant
// combines `momentum_source_inertial` with discrete pressure.
// =============================================================================

/// helper: declare a source builder's standard parameter set at dimension D.
/// extends `law_params`'s primitive vocabulary with the position components.
/// declaration order (rho, vel_k.., pre, x_k..) is the param-manifest order;
/// leaves stay declared even where a formula reads a subset, keeping the
/// manifest uniform across the geometric family.
struct SourceLeaves<'t> {
    rho: Gv<'t>,
    vel: Vec<Gv<'t>>, // D
    pre: Gv<'t>,
    x: Vec<Gv<'t>>, // D — position
}

fn declare_source_leaves<'t>(cx: TraceCx<'t>, d: usize) -> SourceLeaves<'t> {
    let rho = cx.scalar(law_params::RHO);
    let vel: Vec<Gv<'t>> = (0..d).map(|k| cx.scalar(&law_params::vel(k))).collect();
    let pre = cx.scalar(law_params::PRE);
    let x: Vec<Gv<'t>> = (0..d).map(|k| cx.scalar(&source_params::x(k))).collect();
    SourceLeaves { rho, vel, pre, x }
}

/// spherical 1D momentum source: S_r = 2 * p / r.
pub(super) fn spherical_1d_momentum_source(d: usize) -> SourceProgram {
    debug_assert_eq!(d, 1, "spherical_1d_momentum_source requires D = 1");
    SourceProgram::trace(|cx| {
        let leaves = declare_source_leaves(cx, d);
        vec![cx.lit(2.0) * leaves.pre / leaves.x[0]]
    })
}

/// spherical 2D momentum source:
///   S_r = (rho * vt^2 + 2*p) / r,
///   S_t = (p * cot(theta) - rho * vr * vt) / r.
///
/// uses `Op::Cos` / `Op::Sin` for cot(theta) = cos(theta) / sin(theta) —
/// exercises the transcendental half of the algebra::Op enumeration.
pub(super) fn spherical_2d_momentum_source(d: usize) -> SourceProgram {
    debug_assert_eq!(d, 2, "spherical_2d_momentum_source requires D = 2");
    SourceProgram::trace(|cx| {
        use symbi_carrier::Scalar;
        let leaves = declare_source_leaves(cx, d);
        let (r, theta) = (leaves.x[0], leaves.x[1]);
        let (vr, vt) = (leaves.vel[0], leaves.vel[1]);

        let s_r = (leaves.rho * vt * vt + cx.lit(2.0) * leaves.pre) / r;

        // cot(theta) = cos(theta) / sin(theta)
        let cot = theta.cos() / theta.sin();
        let s_t = (leaves.pre * cot - leaves.rho * vr * vt) / r;
        vec![s_r, s_t]
    })
}

/// spherical 3D momentum source (r, theta, phi):
///   S_r = (rho * (vt^2 + vp^2) + 2p) / r,
///   S_t = ((rho * vp^2 + p) * cot(theta) - rho * vr * vt) / r,
///   S_p = -rho * vp * (vr + vt * cot(theta)) / r.
///
/// the most expression-dense of the three spherical cases — uses
/// `Op::Cos`/`Op::Sin`/`Op::Div`/`Op::Sub`/`Op::Mul`/`Op::Neg` to encode
/// the centrifugal + coriolis tensor in primitive variables.
fn spherical_3d_momentum_source(d: usize) -> SourceProgram {
    debug_assert_eq!(d, 3, "spherical_3d_momentum_source requires D = 3");
    SourceProgram::trace(|cx| {
        use symbi_carrier::Scalar;
        let leaves = declare_source_leaves(cx, d);
        let (r, theta) = (leaves.x[0], leaves.x[1]);
        let (vr, vt, vp) = (leaves.vel[0], leaves.vel[1], leaves.vel[2]);

        // cot(theta) — shared across S_t and S_p.
        let cot = theta.cos() / theta.sin();

        let s_r = (leaves.rho * (vt * vt + vp * vp) + cx.lit(2.0) * leaves.pre) / r;
        let s_t = ((leaves.rho * vp * vp + leaves.pre) * cot - leaves.rho * vr * vt) / r;
        let s_p = -(leaves.rho * vp * (vr + vt * cot)) / r;
        vec![s_r, s_t, s_p]
    })
}

/// the geometric sources `Spherical` contributes to a regime's momentum
/// law at dimension `D`. covers 1D / 2D / 3D — the full table.
pub fn spherical_geometric_sources(d: usize) -> Vec<SourceSpec> {
    match d {
        1 => vec![SourceSpec {
            kind: SourceKind::Geometric,
            target_field: "mom",
            build_source: spherical_1d_momentum_source,
        }],
        2 => vec![SourceSpec {
            kind: SourceKind::Geometric,
            target_field: "mom",
            build_source: spherical_2d_momentum_source,
        }],
        3 => vec![SourceSpec {
            kind: SourceKind::Geometric,
            target_field: "mom",
            build_source: spherical_3d_momentum_source,
        }],
        _ => Vec::new(),
    }
}

// ---- cylindrical metric -----------------------------------------------------
//
// the cylindrical geometric source is purely algebraic — rational in
// (r, rho, v, p), where the spherical source carries cot(theta) through its
// cosine / sine terms. this falls out of the coord choice: in cylindrical
// (r, phi, z) the angular coord phi enters the source only through the
// velocity component v_phi.
//
//   1D (r):           S_r = p / r                       (suppressed phi + z pressure)
//   2D (r, z):        S_r = p / r,        S_z = 0       (axisymmetric, phi suppressed)
//   3D (r, phi, z):   S_r = (rho * vp^2 + p) / r,
//                     S_p = -rho * vr * vp / r,
//                     S_z = 0

/// cylindrical 1D momentum source: S_r = p / r.
fn cylindrical_1d_momentum_source(d: usize) -> SourceProgram {
    debug_assert_eq!(d, 1, "cylindrical_1d_momentum_source requires D = 1");
    SourceProgram::trace(|cx| {
        let leaves = declare_source_leaves(cx, d);
        vec![leaves.pre / leaves.x[0]]
    })
}

/// cylindrical 2D (r, z) momentum source: S_r = p / r, S_z = 0.
fn cylindrical_2d_momentum_source(d: usize) -> SourceProgram {
    debug_assert_eq!(d, 2, "cylindrical_2d_momentum_source requires D = 2");
    SourceProgram::trace(|cx| {
        let leaves = declare_source_leaves(cx, d);
        vec![leaves.pre / leaves.x[0], cx.lit(0.0)]
    })
}

/// cylindrical 3D (r, phi, z) momentum source.
fn cylindrical_3d_momentum_source(d: usize) -> SourceProgram {
    debug_assert_eq!(d, 3, "cylindrical_3d_momentum_source requires D = 3");
    SourceProgram::trace(|cx| {
        let leaves = declare_source_leaves(cx, d);
        let r = leaves.x[0];
        let (vr, vp) = (leaves.vel[0], leaves.vel[1]);

        let s_r = (leaves.rho * vp * vp + leaves.pre) / r;
        let s_p = -(leaves.rho * vr * vp) / r;
        vec![s_r, s_p, cx.lit(0.0)]
    })
}

/// the geometric sources `Cylindrical` contributes to a regime's momentum
/// law at dimension `D`. covers 1D / 2D / 3D — the full table.
pub fn cylindrical_geometric_sources(d: usize) -> Vec<SourceSpec> {
    match d {
        1 => vec![SourceSpec {
            kind: SourceKind::Geometric,
            target_field: "mom",
            build_source: cylindrical_1d_momentum_source,
        }],
        2 => vec![SourceSpec {
            kind: SourceKind::Geometric,
            target_field: "mom",
            build_source: cylindrical_2d_momentum_source,
        }],
        3 => vec![SourceSpec {
            kind: SourceKind::Geometric,
            target_field: "mom",
            build_source: cylindrical_3d_momentum_source,
        }],
        _ => Vec::new(),
    }
}

/// cartesian's geometric sources — **deliberately empty**. this is the
/// canary that proves clause 5 of the discipline: a flat-space metric has
/// zero curvature to source from, and the emitted overlay list matches that
/// exactly.
pub fn cartesian_geometric_sources(_d: usize) -> Vec<SourceSpec> {
    Vec::new()
}
