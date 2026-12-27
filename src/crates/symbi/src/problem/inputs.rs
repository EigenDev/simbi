// =============================================================================
// inputs.rs
//
// read typed primitives at the input of a stage on a cartesian line. each
// source's coefficient occupies local slot zero. the collection assigns the
// coefficient its runtime slot when the sources are composed.
//
// usage:
//   let pressure = pressure(cx);
// =============================================================================

use symbi_hydro::quantity::{Density, Pressure};
use symbi_ir::{Gv, TraceCx};
use symbi_source_compile::source_spec::source_params::{Axis, Read, ReadFamily};
use symbi_source_compile::source_spec::user_params::{UserParam, UserVocabulary};

const COEFFICIENT: &str = "p0";

pub(super) const fn vocabulary(reads: &'static [ReadFamily]) -> UserVocabulary {
    UserVocabulary::Families {
        reads,
        parameters: &[UserParam::Scalar(COEFFICIENT)],
    }
}

pub(super) fn coefficient(cx: TraceCx<'_>) -> Gv<'_> {
    cx.scalar(COEFFICIENT)
}

pub(super) fn density(cx: TraceCx<'_>) -> Density<Gv<'_>> {
    Density(cx.scalar(&Read::Rho.name()))
}

pub(super) fn pressure(cx: TraceCx<'_>) -> Pressure<Gv<'_>> {
    Pressure(cx.scalar(&Read::Pre.name()))
}

pub(super) struct Velocity<S>(pub(super) S);

pub(super) fn velocity(cx: TraceCx<'_>) -> Velocity<Gv<'_>> {
    Velocity(cx.scalar(&Read::Vel(Axis(0)).name()))
}

pub(super) fn position(cx: TraceCx<'_>) -> Gv<'_> {
    cx.scalar(&Read::X(Axis(0)).name())
}
