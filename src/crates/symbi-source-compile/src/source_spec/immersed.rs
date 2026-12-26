// =============================================================================
// immersed.rs
//
// generate momentum and energy terms for rigid bodies.
//
// usage:
//   cargo check -p symbi-source-compile
// =============================================================================

use super::{Gv, SourceKind, SourceProgram, SourceSpec, TraceCx, law_params, source_params};

// =============================================================================
// section 4 — immersed body overlay.
//
// the first region-localized source kind — proves clause 3 of the discipline
// (branchless conditionals) at runtime. an immersed-body source is supported
// on the cells inside or near a body; encoding that conditional in
// `algebra::Op` uses `S::select` on a carrier-generic mask, the one
// conditional form the carrier admits.
//
// the mask discipline:
//   dx_k = x_k - body_xm_k
//   d^2  = sum dx_k^2
//   R^2  = body_radius^2
//   inside = (d^2 < R^2)                — carrier-generic `Op::CmpLt` -> Mask
//   S = select(inside, full_source, 0)  — `Op::Select` (the algebra primitive)
//
// at the carrier-generic Rust level this lowers to `S::cmp_lt(.)` returning
// `Self::Mask`, then `S::select(mask, t, f)` — the `S: Scalar` bound makes
// the native-`<` alternative a compile error in `S: Scalar`-bound code, so
// the discipline is structurally enforced before this layer ever runs.
//
// one source builder:
//   - `rigid_body_penalty_source` (target = "mom"): localized velocity-
//     relaxation forcing inside the body. S_mom_k = mask * (-k * rho * (v - v_body)_k).
//   (the KMK04 mass-sink SourceSpec was reaped when the well-posed uniform-scaling drain
//   kernel — `symbi_discretize::gv_immersed` — replaced it as the sole accretion mechanism.)
//
// (energy entrainment, torque-controlled sink velocity, mach-aware boundary
// layers are surface physics: they belong to the property algebra
// (`symbi_ib::penalize`). the spec
// layer encodes the canonical analytical source forms only.)
// =============================================================================

/// immersed-body parameter naming.
pub mod ib_params {
    use super::super::source_params::Axis;

    /// the body's center position component `body_xm_<k>`.
    pub fn body_xm(k: usize) -> String {
        format!("body_xm_{k}")
    }
    /// the body's radius. mask fires when `|x - body_xm| < body_radius`.
    pub const BODY_RADIUS: &str = "body_radius";
    /// rigid penalty relaxation strength (1/time). larger = stiffer body.
    pub const PENALTY_STRENGTH: &str = "penalty_strength";
    /// the body's velocity component `vbody_<k>` (penalty target velocity).
    pub fn vbody(k: usize) -> String {
        format!("vbody_{k}")
    }
    /// accretion sink rate (1/time). mass removal per unit density per unit time.
    pub const SINK_RATE: &str = "sink_rate";

    /// the typed immersed-body vocabulary: every scalar an immersed-body
    /// source owns.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    pub enum Param {
        BodyXm(Axis),
        BodyRadius,
        PenaltyStrength,
        Vbody(Axis),
        SinkRate,
    }

    impl Param {
        /// the scalar leaf name the immersed-body builders declare for this
        /// parameter.
        pub fn name(self) -> String {
            match self {
                Param::BodyXm(Axis(k)) => body_xm(k),
                Param::BodyRadius => BODY_RADIUS.to_string(),
                Param::PenaltyStrength => PENALTY_STRENGTH.to_string(),
                Param::Vbody(Axis(k)) => vbody(k),
                Param::SinkRate => SINK_RATE.to_string(),
            }
        }

        /// the immersed-body parameter a leaf name denotes; `None` outside
        /// the immersed-body vocabulary.
        pub fn parse(name: &str) -> Option<Self> {
            match name {
                BODY_RADIUS => return Some(Param::BodyRadius),
                PENALTY_STRENGTH => return Some(Param::PenaltyStrength),
                SINK_RATE => return Some(Param::SinkRate),
                _ => {}
            }
            super::super::axis_suffix(name, "body_xm_")
                .map(Param::BodyXm)
                .or_else(|| super::super::axis_suffix(name, "vbody_").map(Param::Vbody))
        }

        /// every immersed-body parameter at dimension `d`: the per-axis
        /// center and velocity for `k < d`, the radius, the penalty strength
        /// and the sink rate.
        pub fn declared(d: usize) -> impl Iterator<Item = Self> {
            (0..d)
                .map(|k| Param::BodyXm(Axis(k)))
                .chain((0..d).map(|k| Param::Vbody(Axis(k))))
                .chain([Param::BodyRadius, Param::PenaltyStrength, Param::SinkRate])
        }
    }
}

/// IB common leaves — the params shared between rigid-penalty and accretion
/// builders. distinct from the gravity leaves because IB sources need a body
/// radius (the mask threshold) and may need a body velocity (rigid penalty).
struct IbLeaves<'t> {
    rho: Gv<'t>,
    vel: Vec<Gv<'t>>,     // D — primitive velocity
    x: Vec<Gv<'t>>,       // D — field point
    body_xm: Vec<Gv<'t>>, // D — body center
    body_radius: Gv<'t>,  // mask radius
}

fn declare_ib_leaves<'t>(cx: TraceCx<'t>, d: usize) -> IbLeaves<'t> {
    let rho = cx.scalar(law_params::RHO);
    let vel: Vec<Gv<'t>> = (0..d).map(|k| cx.scalar(&law_params::vel(k))).collect();
    let x: Vec<Gv<'t>> = (0..d).map(|k| cx.scalar(&source_params::x(k))).collect();
    let body_xm: Vec<Gv<'t>> = (0..d).map(|k| cx.scalar(&ib_params::body_xm(k))).collect();
    let body_radius = cx.scalar(ib_params::BODY_RADIUS);
    IbLeaves {
        rho,
        vel,
        x,
        body_xm,
        body_radius,
    }
}

/// the "inside body" mask: inside = (|x - body_xm|^2 < body_radius^2).
/// callers compose it with `Gv::select(mask, full_source, zero)` to localize
/// a source value; hash-consing shares one comparison across every output.
fn inside_body_mask<'t>(leaves: &IbLeaves<'t>) -> symbi_ir::GvMask<'t> {
    use symbi_carrier::Scalar;
    let d_sq = leaves
        .x
        .iter()
        .zip(&leaves.body_xm)
        .map(|(&x, &xm)| (x - xm) * (x - xm))
        .sum::<Gv>();
    d_sq.cmp_lt(leaves.body_radius * leaves.body_radius)
}

/// rigid-body penalty momentum source — velocity relaxation inside the body.
///   S_mom_k = mask * (-penalty_strength * rho * (vel_k - vbody_k)).
///
/// returns D outputs (one per momentum component). the mask is reused across
/// all D outputs via the trace's hash-consing — emitted once per kernel.
fn rigid_body_penalty_source(d: usize) -> SourceProgram {
    SourceProgram::trace(|cx| {
        use symbi_carrier::Scalar;
        let leaves = declare_ib_leaves(cx, d);

        // rigid penalty needs a body velocity — declare it alongside the base leaves.
        let vbody: Vec<Gv> = (0..d).map(|k| cx.scalar(&ib_params::vbody(k))).collect();
        let k_strength = cx.scalar(ib_params::PENALTY_STRENGTH);

        let inside = inside_body_mask(&leaves);
        let k_rho = k_strength * leaves.rho;

        (0..d)
            .map(|i| {
                let dv = leaves.vel[i] - vbody[i];
                Gv::select(inside, -(k_rho * dv), cx.lit(0.0))
            })
            .collect()
    })
}

/// the rigid-body penalty source spec — a single localized momentum source.
/// suitable for one rigid immersed body; multi-body sims compose multiple
/// instances (one per body) at simulation construction.
pub fn rigid_body_penalty_sources(_d: usize) -> Vec<SourceSpec> {
    vec![SourceSpec {
        kind: SourceKind::ImmersedBody,
        target_field: "mom",
        build_source: rigid_body_penalty_source,
    }]
}
