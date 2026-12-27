// =============================================================================
// operators.rs
//
// trace each periodic sweep with symbolic coefficients. the host gather and
// the trace share the same offsets. a schedule retains only the resulting
// field dependencies across invocations.
//
// usage:
//   let operators = Operators::line(Schedule::Staged)?;
// =============================================================================

use super::Error;
use super::dependencies::{Pass, resident};
use crate::integration::{correct, predict};
use crate::poisson::residual;
use crate::self_gravity::{CrossedMass, acceleration, transport};
use crate::stencil::{Schedule, diffusion, fisher, heat_flux, rk2_stencil, transport_2d};
use std::sync::OnceLock;
use symbi_ir::{AnalyzedKernelProgram, FieldBind, Gv, KernelWrite, TraceCx, trace_kernel};

pub(super) const TRIPLE: [i32; 3] = [-1, 0, 1];
pub(super) const FIVE: [i32; 5] = [-2, -1, 0, 1, 2];
pub(super) const LEFT: [i32; 2] = [-1, 0];
pub(super) const RIGHT: [i32; 2] = [0, 1];

#[derive(Clone, Copy)]
pub(super) struct Staged {
    pub predict: Pass,
    pub correct: Pass,
}

#[derive(Clone, Copy)]
pub(super) enum Advance {
    Staged(Staged),
    Fused(Pass),
}

impl Advance {
    fn width(self) -> usize {
        match self {
            Self::Staged(s) => s.predict.radius.max(s.correct.radius),
            Self::Fused(pass) => pass.radius,
        }
    }
}

pub(super) struct Line {
    pub diffusion: Advance,
    pub growth: Advance,
    pub residual: Pass,
    pub mass: Pass,
    pub gradient: Pass,
}

pub(super) enum Operators {
    Line(Line),
    Plane(Staged),
}

type Cache = OnceLock<Result<Operators, String>>;

impl Operators {
    pub fn line(schedule: Schedule) -> Result<&'static Self, Error> {
        static STAGED: Cache = Cache::new();
        static FUSED: Cache = Cache::new();
        let cache = match schedule {
            Schedule::Staged => &STAGED,
            Schedule::Fused => &FUSED,
        };
        cache
            .get_or_init(|| {
                let diffusion = advance(schedule, |cx, u| {
                    diffusion(cx.scalar("k"), cx.scalar("dx"))(u)
                })?;
                let growth = advance(schedule, |cx, u| {
                    fisher(
                        cx.scalar("r"),
                        cx.scalar("capacity"),
                        cx.scalar("k"),
                        cx.scalar("dx"),
                    )(u)
                })?;
                let residual = trace::<1>(FieldBind::user("residual"), |cx| {
                    residual(cx.scalar("dx"))(
                        TRIPLE.map(|ii| read(cx, [ii])),
                        cx.field("rhs", FieldBind::user("rhs")),
                    )
                })?;
                let mass = trace::<1>(FieldBind::user("density"), |cx| {
                    transport(
                        cx.field("rho", FieldBind::user("rho")),
                        LEFT.map(|ii| CrossedMass(read(cx, [ii]))),
                        cx.scalar("dx"),
                    )
                })?;
                let gradients = AnalyzedKernelProgram::analyze(trace_kernel(|cx| {
                    [("left", LEFT), ("right", RIGHT)]
                        .map(|(name, offsets)| {
                            let a = acceleration(offsets.map(|ii| read(cx, [ii])), cx.scalar("dx"));
                            KernelWrite::new(name, FieldBind::user(name), a.node())
                        })
                        .to_vec()
                }));
                let gradient = Pass::lower::<1>(gradients.effects())?;
                Ok(Self::Line(Line {
                    diffusion,
                    growth,
                    residual,
                    mass,
                    gradient,
                }))
            })
            .as_ref()
            .map_err(|why| Error::Layout(why.clone()))
    }

    pub fn plane() -> Result<&'static Self, Error> {
        static PLANE: Cache = Cache::new();
        PLANE
            .get_or_init(|| {
                staged::<2>(|cx| {
                    let rate = transport_2d([cx.scalar("dx"), cx.scalar("dy")], |g| {
                        heat_flux(
                            [cx.scalar("bx"), cx.scalar("by")],
                            cx.scalar("across"),
                            cx.scalar("contrast"),
                            g,
                        )
                    });
                    rate(TRIPLE.map(|jj| TRIPLE.map(|ii| read(cx, [ii, jj]))))
                })
                .map(Self::Plane)
            })
            .as_ref()
            .map_err(|why| Error::Layout(why.clone()))
    }

    pub fn width(&self) -> usize {
        match self {
            Self::Line(line) => line
                .diffusion
                .width()
                .max(line.growth.width())
                .max(line.residual.radius)
                .max(line.mass.radius)
                .max(line.gradient.radius),
            Self::Plane(s) => Advance::Staged(*s).width(),
        }
    }
}

fn read<'t, const D: usize>(cx: TraceCx<'t>, offset: [i32; D]) -> Gv<'t> {
    cx.field_offset("u", resident(), D as u8, &offset)
}

fn trace<const D: usize>(
    output: FieldBind,
    law: impl for<'t> FnOnce(TraceCx<'t>) -> Gv<'t>,
) -> Result<Pass, String> {
    let program = AnalyzedKernelProgram::analyze(trace_kernel(|cx| {
        vec![KernelWrite::new("out", output, law(cx).node())]
    }));
    Pass::lower::<D>(program.effects())
}

fn staged<const D: usize>(rate: impl for<'t> Fn(TraceCx<'t>) -> Gv<'t>) -> Result<Staged, String> {
    let predict = trace::<D>(resident(), |cx| {
        predict(read(cx, [0; D]), cx.scalar("dt"), rate(cx))
    })?;
    let correct = trace::<D>(resident(), |cx| {
        correct(
            cx.field("entry", FieldBind::user("entry")),
            read(cx, [0; D]),
            cx.scalar("dt"),
            rate(cx),
        )
    })?;
    Ok(Staged { predict, correct })
}

fn advance(
    schedule: Schedule,
    rate: impl for<'t> Fn(TraceCx<'t>, [Gv<'t>; 3]) -> Gv<'t>,
) -> Result<Advance, String> {
    match schedule {
        Schedule::Staged => {
            staged::<1>(|cx| rate(cx, TRIPLE.map(|ii| read(cx, [ii])))).map(Advance::Staged)
        }
        Schedule::Fused => trace::<1>(resident(), |cx| {
            rk2_stencil(|u| rate(cx, u), cx.scalar("dt"))(FIVE.map(|ii| read(cx, [ii])))
        })
        .map(Advance::Fused),
    }
}
