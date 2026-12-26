// =============================================================================
// functions.rs
//
// register and apply graph functions and fold over their inputs.
//
// usage:
//   use crate::graph::Graph;
// =============================================================================

use super::{FnDef, FnId, Graph, NodeId, Op};
use crate::error::ShapeError;
use crate::{ElementTy, Symbol, TensorTy};
use proc_macro2::Span;

impl Graph {
    // ----- first-class functions -----

    /// register a function in the graph's `lambdas` table and return
    /// a NodeId for the corresponding `Op::Lambda(FnId)`. the FnDef
    /// is moved into the graph; its `body` becomes graph-owned.
    pub fn add_lambda(&mut self, fn_def: FnDef, span: Option<Span>) -> NodeId {
        let fn_id = FnId(self.lambdas.len() as u32);
        // bounds-check that `output` is a valid NodeId in the body.
        if (fn_def.output.0 as usize) >= fn_def.body.len() {
            self.record_error(ShapeError::Other {
                message: format!(
                    "add_lambda: FnDef.output NodeId {:?} is out of bounds \
                     for body of length {}",
                    fn_def.output,
                    fn_def.body.len()
                ),
                span,
            });
        }
        let name = fn_def.name.clone();
        self.lambdas.push(fn_def);
        // Lambda carries a placeholder rank-0 F64 type. it is a callable
        // value; only Op::Apply consumes it directly.
        let nid = self.push(Op::Lambda(fn_id), TensorTy::scalar(ElementTy::F64), span);
        // register the by-name index so subsequent
        // `get_or_register_lambda` calls return this NodeId, reusing the
        // single Lambda for the same function.
        self.lambda_index.entry(name).or_insert(nid);
        nid
    }

    /// return the Lambda NodeId for `fn_def.name`, registering
    /// `fn_def` only if no Lambda for that name already exists in this
    /// graph. ensures every call site referring to function `f` uses
    /// the same Lambda NodeId, so `Op::Apply` hash-cons can merge
    /// (lambda, args) tuples across uses.
    pub fn get_or_register_lambda(&mut self, fn_def: FnDef, span: Option<Span>) -> NodeId {
        if let Some(&existing) = self.lambda_index.get(&fn_def.name) {
            return existing;
        }
        self.add_lambda(fn_def, span)
    }

    /// lookup-only variant — does this graph already have a
    /// Lambda for the given function name?
    pub fn find_lambda(&self, name: &Symbol) -> Option<NodeId> {
        self.lambda_index.get(name).copied()
    }

    /// look up the FnDef for a Lambda NodeId. panics if `lambda` is
    /// not an `Op::Lambda`.
    pub fn fn_def(&self, lambda: NodeId) -> &FnDef {
        match &self.nodes[lambda.0 as usize].op {
            Op::Lambda(fn_id) => &self.lambdas[fn_id.0 as usize],
            other => panic!(
                "fn_def: NodeId {:?} is not a Lambda (got {:?})",
                lambda, other
            ),
        }
    }

    /// access all registered FnDefs in declaration order. emitters
    /// walk this to assemble device-function preambles.
    pub fn fn_defs(&self) -> &[FnDef] {
        &self.lambdas
    }

    /// apply a lambda to arguments. arg count must match the lambda's
    /// FnDef.params; arg types must match in element + shape. result
    /// type is the type of the lambda's body output.
    pub fn apply(&mut self, lambda: NodeId, args: Vec<NodeId>, span: Option<Span>) -> NodeId {
        let fn_id = match &self.nodes[lambda.0 as usize].op {
            Op::Lambda(fn_id) => *fn_id,
            other => {
                self.record_error(ShapeError::Other {
                    message: format!(
                        "apply: NodeId {:?} is not a Lambda (got {:?})",
                        lambda, other
                    ),
                    span,
                });
                // poison: rank-0 F64 placeholder.
                return self.push(
                    Op::Apply { lambda, args },
                    TensorTy::scalar(ElementTy::F64),
                    span,
                );
            }
        };
        // clone the FnDef summary out before borrowing `self` mutably.
        let (param_count, expected_tys, result_ty) = {
            let fn_def = &self.lambdas[fn_id.0 as usize];
            let result_ty = fn_def.body.ty(fn_def.output).clone();
            let expected_tys: Vec<TensorTy> =
                fn_def.params.iter().map(|(_, t)| t.clone()).collect();
            (fn_def.params.len(), expected_tys, result_ty)
        };
        if args.len() != param_count {
            self.record_error(ShapeError::Other {
                message: format!(
                    "apply: arity mismatch — lambda expects {} args, got {}",
                    param_count,
                    args.len()
                ),
                span,
            });
        }
        for (i, (arg, expected)) in args.iter().zip(expected_tys.iter()).enumerate() {
            let arg_ty = &self.types[arg.0 as usize];
            if arg_ty.element != expected.element || arg_ty.shape != expected.shape {
                self.record_error(ShapeError::Other {
                    message: format!(
                        "apply: arg {} type mismatch — lambda expects {:?}{:?}, got {:?}{:?}",
                        i, expected.element, expected.shape, arg_ty.element, arg_ty.shape
                    ),
                    span,
                });
            }
        }
        self.push(Op::Apply { lambda, args }, result_ty, span)
    }

    /// bounded fold. constructs `Op::Fold { lambda, init, count }`
    /// after validating:
    ///   - `lambda` is `Op::Lambda` whose FnDef has exactly 2 params
    ///     of shape `(Acc, Idx) -> Acc`,
    ///   - `params[1].ty` is rank-0 integer (I32 or U32),
    ///   - `output.ty == params[0].ty`,
    ///   - `init.ty == params[0].ty`,
    ///   - `count.ty` is rank-0 integer.
    ///
    /// the result type matches the accumulator type. errors record on
    /// the graph and the call still returns a placeholder NodeId so
    /// downstream queries don't panic.
    pub fn fold(
        &mut self,
        lambda: NodeId,
        init: NodeId,
        count: NodeId,
        span: Option<Span>,
    ) -> NodeId {
        let fn_id = match &self.nodes[lambda.0 as usize].op {
            Op::Lambda(fid) => *fid,
            other => {
                self.record_error(ShapeError::Other {
                    message: format!(
                        "fold: lambda NodeId {:?} is not a Lambda (got {:?})",
                        lambda, other
                    ),
                    span,
                });
                // poison: rank-0 F64.
                return self.push(
                    Op::Fold {
                        lambda,
                        init,
                        count,
                    },
                    TensorTy::scalar(ElementTy::F64),
                    span,
                );
            }
        };
        // copy out the FnDef summary before borrowing self mutably.
        let (n_params, acc_ty_expected, idx_ty_expected, body_output_ty) = {
            let fn_def = &self.lambdas[fn_id.0 as usize];
            let body_output_ty = fn_def.body.ty(fn_def.output).clone();
            let acc = fn_def
                .params
                .first()
                .map(|(_, t)| t.clone())
                .unwrap_or_else(|| TensorTy::scalar(ElementTy::F64));
            let idx = fn_def
                .params
                .get(1)
                .map(|(_, t)| t.clone())
                .unwrap_or_else(|| TensorTy::scalar(ElementTy::I32));
            (fn_def.params.len(), acc, idx, body_output_ty)
        };
        if n_params != 2 {
            self.record_error(ShapeError::Other {
                message: format!(
                    "fold: body lambda must have exactly 2 params (Acc, Idx); got {}",
                    n_params
                ),
                span,
            });
        }
        // index param must be rank-0 integer.
        let idx_is_integer = idx_ty_expected.rank == 0
            && matches!(idx_ty_expected.element, ElementTy::I32 | ElementTy::U32);
        if !idx_is_integer {
            self.record_error(ShapeError::Other {
                message: format!(
                    "fold: body's index param must be rank-0 integer; got {:?}{:?}",
                    idx_ty_expected.element, idx_ty_expected.shape
                ),
                span,
            });
        }
        // body output type must match accumulator type.
        if body_output_ty.element != acc_ty_expected.element
            || body_output_ty.shape != acc_ty_expected.shape
        {
            self.record_error(ShapeError::Other {
                message: format!(
                    "fold: body output type {:?}{:?} does not match \
                     accumulator type {:?}{:?}",
                    body_output_ty.element,
                    body_output_ty.shape,
                    acc_ty_expected.element,
                    acc_ty_expected.shape
                ),
                span,
            });
        }
        // init type must match accumulator type.
        let init_ty = self.types[init.0 as usize].clone();
        if init_ty.element != acc_ty_expected.element || init_ty.shape != acc_ty_expected.shape {
            self.record_error(ShapeError::Other {
                message: format!(
                    "fold: init type {:?}{:?} does not match accumulator \
                     type {:?}{:?}",
                    init_ty.element, init_ty.shape, acc_ty_expected.element, acc_ty_expected.shape
                ),
                span,
            });
        }
        // count must be rank-0 integer.
        let count_ty = &self.types[count.0 as usize];
        let count_is_integer =
            count_ty.rank == 0 && matches!(count_ty.element, ElementTy::I32 | ElementTy::U32);
        if !count_is_integer {
            self.record_error(ShapeError::Other {
                message: format!(
                    "fold: count must be rank-0 integer; got {:?}{:?}",
                    count_ty.element, count_ty.shape
                ),
                span,
            });
        }
        self.push(
            Op::Fold {
                lambda,
                init,
                count,
            },
            acc_ty_expected,
            span,
        )
    }
}
