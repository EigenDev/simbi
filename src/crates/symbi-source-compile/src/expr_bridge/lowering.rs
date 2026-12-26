// =============================================================================
// lowering.rs
//
// lower expression graphs into executable programs.
//
// usage:
//   cargo check -p symbi-source-compile
// =============================================================================

use symbi_algebra::Numeric;
use symbi_carrier::Scalar;
use super::{BridgeError, Gv, GvMask, Node, Op, Payload, SourceProgram, TraceCx};

/// the leaf-param name for a `symbi-expr` variable op, matching the source vocabulary
/// (`source_params::x` + `t`). every other op returns `None`.
fn variable_name(op: Op) -> Option<&'static str> {
    match op {
        Op::VariableX1 => Some("x_0"),
        Op::VariableX2 => Some("x_1"),
        Op::VariableX3 => Some("x_2"),
        Op::VariableT => Some("t"),
        // per-cell fluid state: the carrier binds these to field reads (rho/vel from the SSP
        // stage snapshot `u_stage`, pre from `prim.pre`); the CPU `resolve_runtime_param` mirrors them.
        Op::VariableRho => Some("rho"),
        Op::VariableVel1 => Some("vel_0"),
        Op::VariableVel2 => Some("vel_1"),
        Op::VariableVel3 => Some("vel_2"),
        Op::VariablePressure => Some("pre"),
        // the cell's lab-frame volume measure. bound to the finite-volume cell volume the
        // update itself uses (the reciprocal of the in-kernel `inv_volume`), so an extensive
        // sum weighted by it is correct on curvilinear grids.
        Op::VariableCellVolume => Some("dv"),
        _ => None,
    }
}

/// a walked expression value: a scalar carrier value, or the mask a
/// comparison / logical produces. the split is what makes ill-typed user
/// expressions (arithmetic on a comparison, a logical on a scalar) loud
/// bridge-time errors instead of malformed kernels.
enum ExprValue<'t> {
    Scalar(Gv<'t>),
    Mask(GvMask<'t>),
}

impl<'t> ExprValue<'t> {
    fn scalar(&self, node: usize, op: Op) -> Result<Gv<'t>, BridgeError> {
        match self {
            ExprValue::Scalar(v) => Ok(*v),
            ExprValue::Mask(_) => Err(BridgeError::TypeMismatch { node, op }),
        }
    }
    fn mask(&self, node: usize, op: Op) -> Result<GvMask<'t>, BridgeError> {
        match self {
            ExprValue::Mask(m) => Ok(*m),
            ExprValue::Scalar(_) => Err(BridgeError::TypeMismatch { node, op }),
        }
    }
    /// the numeric reading of a value at an output slot: a scalar passes
    /// through; a mask materializes as its 0/1 indicator (the region-mask
    /// convention — chi multiplies the masked outputs).
    fn materialize(&self) -> Gv<'t> {
        match self {
            ExprValue::Scalar(v) => *v,
            ExprValue::Mask(m) => Gv::select(*m, Gv::from_f64(1.0), Gv::from_f64(0.0)),
        }
    }
}

/// fetch a child value by DAG index, rejecting forward refs.
fn child<'a, 't>(
    map: &'a [ExprValue<'t>],
    node: usize,
    c: usize,
) -> Result<&'a ExprValue<'t>, BridgeError> {
    map.get(c).ok_or(BridgeError::BadChild { node, child: c })
}

/// interpret the DAG in the carrier algebra, one value per node in order.
/// leaves become scalar-param leaves of the active trace (deduped by name,
/// first-seen order — the params contract).
fn eval_dag<'t>(cx: TraceCx<'t>, nodes: &[Node]) -> Result<Vec<ExprValue<'t>>, BridgeError> {
    use Op::*;
    let mut map: Vec<ExprValue<'t>> = Vec::with_capacity(nodes.len());
    for (i, node) in nodes.iter().enumerate() {
        let op = node.op;
        let bad = || BridgeError::BadPayload { node: i, op };
        let unary = |map: &[ExprValue<'t>]| -> Result<Gv<'t>, BridgeError> {
            match node.payload {
                Payload::Unary(c) => child(map, i, c)?.scalar(i, op),
                _ => Err(bad()),
            }
        };
        let binary = |map: &[ExprValue<'t>]| -> Result<(Gv<'t>, Gv<'t>), BridgeError> {
            match node.payload {
                Payload::Binary(l, r) => Ok((
                    child(map, i, l)?.scalar(i, op)?,
                    child(map, i, r)?.scalar(i, op)?,
                )),
                _ => Err(bad()),
            }
        };
        let value = match op {
            Constant => match node.payload {
                Payload::Value(v) => ExprValue::Scalar(cx.lit(v)),
                _ => return Err(bad()),
            },
            VariableX1 | VariableX2 | VariableX3 | VariableT | VariableRho | VariableVel1
            | VariableVel2 | VariableVel3 | VariablePressure | VariableCellVolume => {
                let name = variable_name(op).expect("variable op has a name");
                ExprValue::Scalar(cx.scalar(name))
            }
            Parameter => match node.payload {
                Payload::ParamIdx(idx) => ExprValue::Scalar(cx.scalar(&format!("p{idx}"))),
                _ => return Err(bad()),
            },
            IfThenElse => match node.payload {
                Payload::Ternary(c, t, e) => {
                    let m = child(&map, i, c)?.mask(i, op)?;
                    let t = child(&map, i, t)?.scalar(i, op)?;
                    let e = child(&map, i, e)?.scalar(i, op)?;
                    ExprValue::Scalar(Gv::select(m, t, e))
                }
                _ => return Err(bad()),
            },
            Add => {
                let (a, b) = binary(&map)?;
                ExprValue::Scalar(a + b)
            }
            Sub => {
                let (a, b) = binary(&map)?;
                ExprValue::Scalar(a - b)
            }
            Mul => {
                let (a, b) = binary(&map)?;
                ExprValue::Scalar(a * b)
            }
            Div => {
                let (a, b) = binary(&map)?;
                ExprValue::Scalar(a / b)
            }
            Pow => {
                let (a, b) = binary(&map)?;
                ExprValue::Scalar(a.powf(b))
            }
            Min => {
                let (a, b) = binary(&map)?;
                ExprValue::Scalar(a.min(b))
            }
            Max => {
                let (a, b) = binary(&map)?;
                ExprValue::Scalar(a.max(b))
            }
            Atan2 => {
                let (a, b) = binary(&map)?;
                ExprValue::Scalar(a.atan2(b))
            }
            Mod => {
                let (a, b) = binary(&map)?;
                ExprValue::Scalar(a.fmod(b))
            }
            // +1 above zero, -1 below, 0 at either zero and at NaN, as the interpreter evaluates it
            Sgn => {
                let a = unary(&map)?;
                let (zero, one) = (cx.lit(0.0), cx.lit(1.0));
                let below = Gv::select(a.cmp_lt(zero), -one, zero);
                ExprValue::Scalar(Gv::select(a.cmp_gt(zero), one, below))
            }
            Neg => ExprValue::Scalar(-unary(&map)?),
            Abs => ExprValue::Scalar(unary(&map)?.abs()),
            Sqrt => ExprValue::Scalar(unary(&map)?.sqrt()),
            Ceil => ExprValue::Scalar(unary(&map)?.ceil()),
            Floor => ExprValue::Scalar(unary(&map)?.floor()),
            Log => ExprValue::Scalar(unary(&map)?.ln()),
            Log10 => ExprValue::Scalar(unary(&map)?.log10()),
            Exp => ExprValue::Scalar(unary(&map)?.exp()),
            Sin => ExprValue::Scalar(unary(&map)?.sin()),
            Cos => ExprValue::Scalar(unary(&map)?.cos()),
            Tan => ExprValue::Scalar(unary(&map)?.tan()),
            Asin => ExprValue::Scalar(unary(&map)?.asin()),
            Acos => ExprValue::Scalar(unary(&map)?.acos()),
            Atan => ExprValue::Scalar(unary(&map)?.atan()),
            Sinh => ExprValue::Scalar(unary(&map)?.sinh()),
            Cosh => ExprValue::Scalar(unary(&map)?.cosh()),
            Tanh => ExprValue::Scalar(unary(&map)?.tanh()),
            Asinh => ExprValue::Scalar(unary(&map)?.asinh()),
            Acosh => ExprValue::Scalar(unary(&map)?.acosh()),
            Atanh => ExprValue::Scalar(unary(&map)?.atanh()),
            Lt => {
                let (a, b) = binary(&map)?;
                ExprValue::Mask(a.cmp_lt(b))
            }
            Gt => {
                let (a, b) = binary(&map)?;
                ExprValue::Mask(a.cmp_gt(b))
            }
            Le => {
                let (a, b) = binary(&map)?;
                ExprValue::Mask(a.cmp_le(b))
            }
            Ge => {
                let (a, b) = binary(&map)?;
                ExprValue::Mask(a.cmp_ge(b))
            }
            Eq => {
                let (a, b) = binary(&map)?;
                ExprValue::Mask(a.cmp_eq(b))
            }
            And | Or => match node.payload {
                Payload::Binary(l, r) => {
                    let a = child(&map, i, l)?.mask(i, op)?;
                    let b = child(&map, i, r)?.mask(i, op)?;
                    ExprValue::Mask(if matches!(op, And) { a & b } else { a | b })
                }
                _ => return Err(bad()),
            },
            Not => match node.payload {
                Payload::Unary(c) => ExprValue::Mask(!child(&map, i, c)?.mask(i, op)?),
                _ => return Err(bad()),
            },
        };
        map.push(value);
    }
    Ok(map)
}

/// trace a `symbi-expr` DAG (`nodes`, in topological order) with the given
/// `outputs` into a `SourceProgram`. params land in first-seen declaration
/// order (the splice/runtime binding order).
pub fn lower_dag_to_program(
    nodes: &[Node],
    outputs: &[usize],
) -> Result<SourceProgram, BridgeError> {
    lower_masked_dag_to_program(nodes, outputs, None, 0..0)
}

/// trace a DAG whose output list may end in a region mask `chi(x)`: `region`
/// names the chi node, and the outputs indexed by `mask` are multiplied by
/// chi inside the same trace (so chi shares the field's leaves). the
/// conservation lifts are linear in these outputs, so masking the output
/// masks the final conserved contribution.
fn lower_masked_dag_to_program(
    nodes: &[Node],
    outputs: &[usize],
    region: Option<usize>,
    mask: std::ops::Range<usize>,
) -> Result<SourceProgram, BridgeError> {
    // the trace closure cannot carry a Result out (its outputs are branded),
    // so a walk failure parks the error beside the trace and discards the
    // empty program.
    let mut error: Option<BridgeError> = None;
    let program = SourceProgram::trace(|cx| {
        let map = match eval_dag(cx, nodes) {
            Ok(map) => map,
            Err(e) => {
                error = Some(e);
                return Vec::new();
            }
        };
        let fetch = |o: usize| -> Result<&ExprValue, BridgeError> {
            map.get(o).ok_or(BridgeError::BadChild {
                node: usize::MAX,
                child: o,
            })
        };
        let chi = match region.map(fetch).transpose() {
            Ok(chi) => chi.map(|v| v.materialize()),
            Err(e) => {
                error = Some(e);
                return Vec::new();
            }
        };
        let mut outs = Vec::with_capacity(outputs.len());
        for &o in outputs {
            match fetch(o) {
                Ok(v) => outs.push(v.materialize()),
                Err(e) => {
                    error = Some(e);
                    return Vec::new();
                }
            }
        }
        if let Some(chi) = chi {
            for slot in outs[mask.clone()].iter_mut() {
                *slot = *slot * chi;
            }
        }
        outs
    });
    match error {
        Some(e) => Err(e),
        None => Ok(program),
    }
}
