// =============================================================================
// interp.rs
//
// the CPU backend: an in-process interpreter for the scalarized IR
// (the device-agnostic execution boundary).
//
// emit_cpu / emit_cuda / emit_kernel render a `LoweredFn` to source that is
// compiled later; this runs it directly on the host. `Cpu` is the first
// `Backend` instance; the source-emitting GPU path (emit_cuda / emit_kernel +
// the `symbi` runtime's JIT + dispatch) is the other. the cross-device
// kernel-over-field-buffers method extends this boundary — it needs the buffer
// / domain model that lives in `symbi-grid` / `symbi`.
//
// scope: elemental `LoweredFn` over scalar params — the `scalarize`
// output for pointwise / elemental graphs (arithmetic, transcendentals,
// select). kernel-stencil evaluation (`FieldLoadAt` over field buffers + a
// coordinate loop), rank-1 array params, and generic-dim `for` loops
// panic with a clear message here.
// =============================================================================

use std::collections::HashMap;

use crate::backends::kernel::KernelEmitInputs;
use crate::graph::{ConstValue, Graph, NodeId};
use crate::passes::scalarize::{
    BinaryKind, LoweredFn, ScalarExpr, ScalarStmt, UnaryKind, scalarize_kernel,
};

use crate::emit::FieldFloat;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Value<Sc> {
    // address arithmetic keeps its integer width until a field conversion.
    Index(i64),
    F(Sc),
    B(bool),
}

impl<Sc: FieldFloat> Value<Sc> {
    fn as_f(self) -> Sc {
        match self {
            Value::Index(ii) => Sc::from_f64(ii as f64),
            Value::F(x) => x,
            Value::B(b) => {
                if b {
                    Sc::ONE
                } else {
                    Sc::ZERO
                }
            }
        }
    }
    fn as_b(self) -> bool {
        match self {
            Value::B(b) => b,
            Value::Index(ii) => ii != 0,
            Value::F(x) => x != Sc::ZERO,
        }
    }
}

type Env<Sc> = HashMap<String, Value<Sc>>;

/// resolves a stencil field read `field_key[coord]` to its value, for the
/// kernel interpreter. `None` in the elemental path, whose graphs are
/// FieldLoadAt-free. the coord is one integer index per spatial axis.
type FieldRead<'a, Sc> = Option<&'a dyn Fn(&str, &[i64]) -> Sc>;

/// a compute backend for the scalarized IR. `Cpu` interprets in-process; the
/// GPU instances emit + JIT + dispatch (see the module header).
pub trait Backend {
    /// evaluate an elemental `LoweredFn` given its scalar input values in
    /// parameter order; returns one f64 per result component.
    fn eval_elemental(&self, f: &LoweredFn, inputs: &[f64]) -> Vec<f64>;
}

/// the CPU backend: a direct interpreter over the scalarized IR.
pub struct Cpu;

impl Backend for Cpu {
    fn eval_elemental(&self, f: &LoweredFn, inputs: &[f64]) -> Vec<f64> {
        self.eval_at(f, inputs)
    }
}

impl Cpu {
    /// evaluate in the field precision, including intermediates and math calls.
    pub fn eval_at<Sc: FieldFloat>(&self, f: &LoweredFn, inputs: &[Sc]) -> Vec<Sc> {
        assert_eq!(
            f.params.len(),
            inputs.len(),
            "Cpu::eval_elemental: '{}' expects {} inputs, got {}",
            f.name,
            f.params.len(),
            inputs.len(),
        );
        let mut env = Env::new();
        for (p, &v) in f.params.iter().zip(inputs) {
            assert!(
                p.array_len.is_none(),
                "interp: rank-1 array param '{}' not supported in slice-1 elemental eval",
                p.name,
            );
            env.insert(p.name.clone(), Value::F(v));
        }
        for stmt in &f.body {
            // lowering confines `break` to a loop body, so the top level flows through.
            let _ = exec_stmt(stmt, &mut env, None);
        }
        f.results
            .iter()
            .map(|r| eval_expr(r, &env, None).as_f())
            .collect()
    }
}

/// `ScalarStmt::Break` propagates upward; the enclosing `For` catches it and
/// stops iterating. `If`/leaf statements emit `Continue`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Flow {
    Continue,
    Break,
}

fn exec_stmt<Sc: FieldFloat>(stmt: &ScalarStmt, env: &mut Env<Sc>, fr: FieldRead<'_, Sc>) -> Flow {
    match stmt {
        ScalarStmt::Let { name, value, .. }
        | ScalarStmt::LetMut {
            name, init: value, ..
        } => {
            let v = eval_expr(value, env, fr);
            env.insert(name.clone(), v);
            Flow::Continue
        }
        ScalarStmt::Assign { name, value } => {
            let v = eval_expr(value, env, fr);
            env.insert(name.clone(), v);
            Flow::Continue
        }
        ScalarStmt::CompoundAssign { name, op, value } => {
            let rhs = eval_expr(value, env, fr);
            let cur = *env
                .get(name)
                .unwrap_or_else(|| panic!("interp: compound-assign to unbound '{name}'"));
            env.insert(name.clone(), eval_binop(*op, cur, rhs));
            Flow::Continue
        }
        ScalarStmt::For { iter, bound, body } => {
            use crate::dim::DimExpr;
            let DimExpr::Literal(n) = bound;
            'outer: for i in 0..*n {
                env.insert(iter.clone(), Value::Index(i as i64));
                for s in body {
                    if exec_stmt(s, env, fr) == Flow::Break {
                        break 'outer;
                    }
                }
            }
            Flow::Continue
        }
        ScalarStmt::If { cond, then_body } => {
            if eval_expr(cond, env, fr).as_b() {
                for s in then_body {
                    if exec_stmt(s, env, fr) == Flow::Break {
                        return Flow::Break;
                    }
                }
            }
            Flow::Continue
        }
        ScalarStmt::Break => Flow::Break,
        ScalarStmt::Scope {
            name, body, result, ..
        } => {
            // Scope semantics for the interpreter: execute body (its lets
            // mutate env), evaluate `result`, then bind `name` to it in env.
            // scoping is a codegen concern (lifetime hints to nvcc / rustc);
            // the interpreter leaves env intact afterward, which is what keeps
            // it aligned with the codegen path under SSA-fresh names — the
            // body's bindings are all fresh `__cse_N` names that downstream
            // stmts leave alone. a Scope is a block, so `break` belongs to the
            // enclosing loop.
            for s in body {
                if exec_stmt(s, env, fr) == Flow::Break {
                    return Flow::Break;
                }
            }
            let v = eval_expr(result, env, fr);
            env.insert(name.clone(), v);
            Flow::Continue
        }
        ScalarStmt::IfElse {
            cond,
            then_body,
            else_body,
            ..
        } => {
            // a real branch: execute the taken arm alone (each arm ends with a
            // `name = <arm result>` Assign that binds `name` in env). this
            // matches both the f64 host oracle and the rendered `if/else`: the
            // untaken arm's ops stay unevaluated, so an out-of-domain
            // transcendental there leaves the result clean. an if/else is a
            // branch, so `break` belongs to the enclosing loop.
            let arm = if eval_expr(cond, env, fr).as_b() {
                then_body
            } else {
                else_body
            };
            for s in arm {
                if exec_stmt(s, env, fr) == Flow::Break {
                    return Flow::Break;
                }
            }
            Flow::Continue
        }
    }
}

fn eval_expr<Sc: FieldFloat>(e: &ScalarExpr, env: &Env<Sc>, fr: FieldRead<'_, Sc>) -> Value<Sc> {
    match e {
        ScalarExpr::Const(c) => eval_const(c),
        ScalarExpr::Var(name) => *env
            .get(name)
            .unwrap_or_else(|| panic!("interp: unbound variable '{name}'")),
        ScalarExpr::BinOp(op, a, b) => {
            eval_binop(*op, eval_expr(a, env, fr), eval_expr(b, env, fr))
        }
        ScalarExpr::UnaryOp(UnaryKind::Neg, a) => match eval_expr(a, env, fr) {
            Value::Index(ii) => Value::Index(-ii),
            value => Value::F(-value.as_f()),
        },
        ScalarExpr::UnaryOp(UnaryKind::Not, a) => Value::B(!eval_expr(a, env, fr).as_b()),
        // promote integer coordinates at the field precision.
        ScalarExpr::Cast { value, .. } => Value::F(eval_expr(value, env, fr).as_f()),
        ScalarExpr::Select { cond, then, else_ } => {
            if eval_expr(cond, env, fr).as_b() {
                eval_expr(then, env, fr)
            } else {
                eval_expr(else_, env, fr)
            }
        }
        ScalarExpr::MethodCall {
            receiver,
            method,
            args,
        } => {
            let receiver = eval_expr(receiver, env, fr);
            if let (Value::Index(numerator), "div_euclid", [denominator]) =
                (receiver, method.as_str(), args.as_slice())
            {
                if let Value::Index(divisor) = eval_expr(denominator, env, fr) {
                    return Value::Index(numerator.div_euclid(divisor));
                }
            }
            let recv = receiver.as_f();
            let argv: Vec<Sc> = args.iter().map(|a| eval_expr(a, env, fr).as_f()).collect();
            eval_method(recv, method, &argv)
        }
        ScalarExpr::FieldLoadAt {
            field_key,
            components,
        } => {
            let read = fr.unwrap_or_else(|| {
                panic!("interp: field stencil read '{field_key}[coord]' outside a kernel context")
            });
            let coord: Vec<i64> = components
                .iter()
                .map(|component| match eval_expr(component, env, fr) {
                    Value::Index(ii) => ii,
                    value => value.as_f().to_f64().round() as i64,
                })
                .collect();
            Value::F(read(field_key, &coord))
        }
        ScalarExpr::FreeCall { name, .. } => panic!(
            "interp: opaque free call '{name}(...)' is not interpretable (its body lives \
             outside the IR); supply a host implementation or inline it"
        ),
        ScalarExpr::IndexInto { container, .. } => {
            panic!("interp: array indexing into '{container}' not supported (rank-1 array params)")
        }
    }
}

fn eval_const<Sc: FieldFloat>(c: &ConstValue) -> Value<Sc> {
    match c {
        ConstValue::F64(v) => Value::F(Sc::from_f64(*v)),
        ConstValue::F32(v) => Value::F(Sc::from_f64(*v as f64)),
        ConstValue::I32(v) => Value::Index(i64::from(*v)),
        ConstValue::U32(v) => Value::Index(i64::from(*v)),
        ConstValue::Bool(b) => Value::B(*b),
    }
}

fn eval_binop<Sc: FieldFloat>(op: BinaryKind, a: Value<Sc>, b: Value<Sc>) -> Value<Sc> {
    use BinaryKind::*;
    if let (Value::Index(lhs), Value::Index(rhs)) = (a, b) {
        match op {
            Add => return Value::Index(lhs + rhs),
            Sub => return Value::Index(lhs - rhs),
            Mul => return Value::Index(lhs * rhs),
            Eq => return Value::B(lhs == rhs),
            Ne => return Value::B(lhs != rhs),
            Lt => return Value::B(lhs < rhs),
            Le => return Value::B(lhs <= rhs),
            Gt => return Value::B(lhs > rhs),
            Ge => return Value::B(lhs >= rhs),
            _ => {}
        }
    }
    match op {
        Add => Value::F(a.as_f() + b.as_f()),
        Sub => Value::F(a.as_f() - b.as_f()),
        Mul => Value::F(a.as_f() * b.as_f()),
        Div => Value::F(a.as_f() / b.as_f()),
        Eq => Value::B(a.as_f() == b.as_f()),
        Ne => Value::B(a.as_f() != b.as_f()),
        Lt => Value::B(a.as_f() < b.as_f()),
        Le => Value::B(a.as_f() <= b.as_f()),
        Gt => Value::B(a.as_f() > b.as_f()),
        Ge => Value::B(a.as_f() >= b.as_f()),
        BitOr => Value::B(a.as_b() | b.as_b()),
        BitAnd => Value::B(a.as_b() & b.as_b()),
        BitXor => Value::B(a.as_b() ^ b.as_b()),
    }
}

fn eval_method<Sc: FieldFloat>(recv: Sc, method: &str, args: &[Sc]) -> Value<Sc> {
    match method {
        "sqrt" => Value::F(recv.sqrt()),
        // abs/min/max use the plain `a<b?a:b` ternary (the NaN-symmetric
        // f64::abs/min/max would diverge) — so the interpreter
        // matches the cuda emit, the cranelift jit, and the f64/f32 `Numeric`
        // carrier bit-for-bit at NaN / signed-zero.
        "abs" => Value::F(if recv < Sc::ZERO { -recv } else { recv }),
        "min" => Value::F(if recv < args[0] { recv } else { args[0] }),
        "max" => Value::F(if recv > args[0] { recv } else { args[0] }),
        "floor" => Value::F(recv.floor()),
        "ceil" => Value::F(recv.ceil()),
        "round" => Value::F(recv.round()),
        "trunc" => Value::F(recv.trunc()),
        // field-valued integral operands share the floor-division rule.
        "div_euclid" => Value::F((recv / args[0]).floor()),
        "fmod" => Value::F(recv.fmod(args[0])),
        "sin" => Value::F(recv.sin()),
        "cos" => Value::F(recv.cos()),
        "tan" => Value::F(recv.tan()),
        "asin" => Value::F(recv.asin()),
        "acos" => Value::F(recv.acos()),
        "atan" => Value::F(recv.atan()),
        "atan2" => Value::F(recv.atan2(args[0])),
        "exp" => Value::F(recv.exp()),
        "exp2" => Value::F(recv.exp2()),
        "ln" => Value::F(recv.ln()),
        "log2" => Value::F(recv.log2()),
        "log10" => Value::F(recv.log10()),
        "sinh" => Value::F(recv.sinh()),
        "cosh" => Value::F(recv.cosh()),
        "tanh" => Value::F(recv.tanh()),
        "asinh" => Value::F(recv.asinh()),
        "acosh" => Value::F(recv.acosh()),
        "atanh" => Value::F(recv.atanh()),
        "powf" => Value::F(recv.powf(args[0])),
        "powi" => Value::F(recv.powi(args[0].to_f64() as i32)),
        "hypot" => Value::F(recv.hypot(args[0])),
        "is_finite" => Value::B(recv.is_finite_mask()),
        "is_nan" => Value::B(recv.is_nan()),
        other => panic!("interp: unsupported method '.{other}()'"),
    }
}

// ---- kernel interpreter (the stencil case, over host buffers) -----------
//
// runs a scalarized kernel over a domain on host field buffers: iterates the
// cells, resolves field reads (cell loads + stencil-shifted `FieldLoadAt`),
// evaluates the shared body, and writes the per-cell outputs. the same
// `KernelEmitInputs` spec either emits CUDA (`emit_kernel_from_lowering`) or
// runs here on CPU. buffers are separate in/out (a stencil sweep that wrote
// in-place would corrupt neighbor reads; in-place godunov is the caller's
// double-buffering concern). this is the device-agnostic execution closing
// the loop with the kernels the substrate generates.

/// a read-only host field buffer with its view-ABI layout: `lo[axis]` is the
/// buffer's per-axis origin, `extent[axis]` its per-axis size (the stride
/// source). indexing matches `emit::emit_flat_index`.
pub struct CpuField<'a, Sc = f64> {
    pub data: &'a [Sc],
    pub lo: &'a [i32],
    pub extent: &'a [u32],
}

/// a writable host field buffer (the kernel's output target).
pub struct CpuFieldMut<'a, Sc = f64> {
    pub data: &'a mut [Sc],
    pub lo: &'a [i32],
    pub extent: &'a [u32],
}

/// affine view offset `sum_a (coord[a] - lo[a]) * strides[a]`. the stride prefix
/// product comes from the one canonical definition
/// `symbi_algebra::strides_from_extent` (the same formula `Layout` /
/// `Domain` / the runtime `View` and the AOT kernels all use). routing through it
/// makes the interpreter a faithful oracle for stencil (neighbor) reads, locked to
/// the real `Field` layout (axis-0-fastest / physical-x-fastest).
fn flat_index(coord: &[i64], lo: &[i32], extent: &[u32], ndim: usize) -> usize {
    let ext_i64: [i64; 4] = std::array::from_fn(|a| if a < ndim { extent[a] as i64 } else { 1 });
    let mut strides = [0i64; 4];
    symbi_algebra::strides_from_extent(&ext_i64[..ndim], &mut strides[..ndim]);
    let mut idx: i64 = 0;
    for ax in 0..ndim {
        let offset = coord[ax] - i64::from(lo[ax]);
        assert!(
            (0..ext_i64[ax]).contains(&offset),
            "stencil read outside field along axis {ax}"
        );
        idx += offset * strides[ax];
    }
    assert!(
        idx >= 0,
        "interp: negative flat index (coord out of buffer bounds)"
    );
    idx as usize
}

impl Cpu {
    /// run a scalarized kernel over the domain `[dom_lo, dom_lo + grid_size)`
    /// per axis. `inputs` / `outputs` / `scalars` line up with `spec`'s
    /// `field_inputs` / `field_writes` / `scalar_params`.
    pub fn run_kernel<Sc: FieldFloat>(
        &self,
        graph: &Graph,
        spec: &KernelEmitInputs,
        inputs: &[CpuField<'_, Sc>],
        outputs: &mut [CpuFieldMut<'_, Sc>],
        scalars: &[Sc],
        grid_sizes: &[u32],
        dom_los: &[i32],
    ) {
        let ndim = spec.ndim as usize;
        assert_eq!(inputs.len(), spec.field_inputs.len(), "input buffer count");
        assert_eq!(
            outputs.len(),
            spec.field_writes.len(),
            "output buffer count"
        );
        assert_eq!(scalars.len(), spec.scalar_params.len(), "scalar count");
        assert_eq!(grid_sizes.len(), ndim);
        assert_eq!(dom_los.len(), ndim);

        // scalarize once: a shared body + one output expr per write.
        let output_nodes: Vec<NodeId> = spec.field_writes.iter().map(|write| write.value).collect();
        let sc = scalarize_kernel(graph, &output_nodes);

        // field_key -> input buffer, for cell loads and stencil reads.
        let mut in_map: HashMap<&str, &CpuField<'_, Sc>> = HashMap::new();
        for ((key, _), buf) in spec.field_inputs.iter().zip(inputs.iter()) {
            in_map.insert(key.as_str(), buf);
        }
        let field_read = |key: &str, coord: &[i64]| -> Sc {
            let f = in_map
                .get(key)
                .unwrap_or_else(|| panic!("interp: no buffer for field '{key}'"));
            f.data[flat_index(coord, f.lo, f.extent, ndim)]
        };

        let ext: Vec<usize> = grid_sizes.iter().map(|&g| g as usize).collect();
        let total: usize = ext.iter().product();
        let mut idx = vec![0usize; ndim];
        for flat in 0..total {
            // the canonical flat -> coord map, owned by the layout (`CONTIGUOUS_AXIS` fastest), so
            // this reference sweep visits cells in the same order the emitted kernels and the JIT
            // drivers do. the inverse map comes from the layout, defined in one place.
            symbi_algebra::unflatten(flat, &ext, &mut idx);
            let coord: Vec<i64> = (0..ndim)
                .map(|ax| dom_los[ax] as i64 + idx[ax] as i64)
                .collect();
            // per-cell environment: coord components, field cell loads, scalars.
            let mut env = Env::new();
            for ax in 0..ndim {
                env.insert(format!("_coord_{ax}"), Value::Index(coord[ax]));
            }
            for (key, _) in spec.field_inputs {
                env.insert(
                    key.as_str().to_string(),
                    Value::F(field_read(key.as_str(), &coord)),
                );
            }
            for (name, &v) in spec.scalar_params.iter().zip(scalars) {
                env.insert(name.as_str().to_string(), Value::F(v));
            }
            for stmt in &sc.body {
                let _ = exec_stmt(stmt, &mut env, Some(&field_read));
            }
            for (out, expr) in outputs.iter_mut().zip(sc.outputs.iter()) {
                let v = eval_expr(expr, &env, Some(&field_read)).as_f();
                out.data[flat_index(&coord, out.lo, out.extent, ndim)] = v;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ElementTy, ElementWiseOp, Graph, Symbol, TensorTy, scalarize};

    fn scalar_param(g: &mut Graph, name: &str) -> crate::graph::NodeId {
        g.add_param(Symbol::intern(name), TensorTy::scalar(ElementTy::F64), None)
    }

    // the layout chokepoint: the interpreter's view offset must agree
    // bit-for-bit with the canonical `symbi_algebra::Layout` over a sweep of
    // non-square / >=2D extents and asymmetric coords. if the
    // stride formula in `flat_index` is re-spelled and drifts from the canonical definition
    // (the latent axis-order class of bug — last-axis-fastest vs axis-0-fastest),
    // this fails. `Layout` itself is pinned == `Domain::flat_index` in
    // symbi-algebra, so transitively interp == Domain == kernels.
    #[test]
    fn flat_index_equals_canonical_layout() {
        use symbi_algebra::Layout;

        // deterministic splitmix prng, dependency-free (the workspace forbids rand
        // in build-affecting code); mirrors the symbi-algebra law-test rng.
        struct Rng(u64);
        impl Rng {
            fn bits(&mut self) -> u64 {
                self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
                let mut z = self.0;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
                z ^ (z >> 31)
            }
            fn in_range(&mut self, lo: i32, hi: i32) -> i32 {
                lo + (self.bits() % ((hi - lo) as u64)) as i32
            }
        }
        let mut rng = Rng(0xFA57_0FF5);

        for _ in 0..3000 {
            // random origin + non-square extents per axis, 2D and 3D.
            let lo3: [i32; 3] = std::array::from_fn(|_| rng.in_range(-4, 4));
            let ext3: [u32; 3] = std::array::from_fn(|_| rng.in_range(1, 9) as u32);

            for ndim in 2..=3usize {
                let lo = &lo3[..ndim];
                let ext = &ext3[..ndim];
                // sweep every cell in the allocated buffer (asymmetric coords).
                let total: usize = ext.iter().map(|&e| e as usize).product();
                for flat in 0..total {
                    let mut coord = [0i64; 3];
                    let mut rem = flat;
                    for ax in 0..ndim {
                        coord[ax] = lo[ax] as i64 + (rem % ext[ax] as usize) as i64;
                        rem /= ext[ax] as usize;
                    }
                    let got = flat_index(&coord[..ndim], lo, ext, ndim);
                    let want = if ndim == 2 {
                        Layout::<2>::new([lo[0], lo[1]], [ext[0], ext[1]])
                            .at([coord[0] as i32, coord[1] as i32])
                    } else {
                        Layout::<3>::new([lo[0], lo[1], lo[2]], [ext[0], ext[1], ext[2]]).at([
                            coord[0] as i32,
                            coord[1] as i32,
                            coord[2] as i32,
                        ])
                    };
                    assert_eq!(
                        got, want,
                        "interp::flat_index != Layout::at at coord {coord:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn evaluates_arithmetic_against_hand_computed_value() {
        // out = a * 2.0 + b   (the emit_kernel arithmetic graph, run on CPU).
        let mut g = Graph::new();
        let a = scalar_param(&mut g, "a");
        let b = scalar_param(&mut g, "b");
        let two = g.add_const(ConstValue::F64(2.0), None);
        let scaled = g.element_wise(ElementWiseOp::Mul, vec![a, two], None);
        let summed = g.element_wise(ElementWiseOp::Add, vec![scaled, b], None);
        let f = scalarize(&g, summed, "compute");

        // params come out in insertion order: [a, b].
        let out = Cpu.eval_elemental(&f, &[3.0, 4.0]);
        assert_eq!(out, vec![3.0 * 2.0 + 4.0]); // 10.0
        let out2 = Cpu.eval_elemental(&f, &[-1.0, 0.5]);
        assert_eq!(out2, vec![-1.0 * 2.0 + 0.5]); // -1.5
    }

    #[test]
    fn floor_div_floors_toward_negative_infinity() {
        // out = a floor-div b, the index-space primitive: must match
        // i64::div_euclid for positive divisors, including negative numerators
        // (a fine ghost index below zero mapping to its coarse parent).
        let mut g = Graph::new();
        let a = g.add_param(Symbol::intern("a"), TensorTy::scalar(ElementTy::I32), None);
        let b = g.add_param(Symbol::intern("b"), TensorTy::scalar(ElementTy::I32), None);
        let q = g.element_wise(ElementWiseOp::FloorDiv, vec![a, b], None);
        let f = scalarize(&g, q, "fdiv");

        for (aa, bb) in [
            (5i64, 2i64),
            (4, 2),
            (0, 2),
            (-1, 2),
            (-2, 2),
            (-3, 2),
            (-4, 2),
            (7, 3),
            (-7, 3),
        ] {
            let out = Cpu.eval_elemental(&f, &[aa as f64, bb as f64]);
            assert_eq!(
                out,
                vec![aa.div_euclid(bb) as f64],
                "floor_div({aa}, {bb}) disagrees with div_euclid"
            );
        }
    }

    #[test]
    fn evaluates_a_transcendental() {
        // out = sqrt(x).
        let mut g = Graph::new();
        let x = scalar_param(&mut g, "x");
        let r = g.element_wise(ElementWiseOp::Sqrt, vec![x], None);
        let f = scalarize(&g, r, "root");
        let out = Cpu.eval_elemental(&f, &[9.0]);
        assert_eq!(out, vec![3.0]);
    }

    #[test]
    fn evaluates_a_select() {
        // out = if x < 0 { -x } else { x }  (abs via select).
        let mut g = Graph::new();
        let x = scalar_param(&mut g, "x");
        let zero = g.add_const(ConstValue::F64(0.0), None);
        let neg = g.element_wise(ElementWiseOp::Neg, vec![x], None);
        let cond = g.element_wise(ElementWiseOp::Lt, vec![x, zero], None);
        let sel = g.select(cond, neg, x, None);
        let f = scalarize(&g, sel, "absish");
        assert_eq!(Cpu.eval_elemental(&f, &[-5.0]), vec![5.0]);
        assert_eq!(Cpu.eval_elemental(&f, &[2.0]), vec![2.0]);
    }

    // ----- Scope interpreter semantics test -----

    /// the interpreter executes a `ScalarStmt::Scope` by running the
    /// inner body, evaluating `result`, and binding `result`'s value to the outer
    /// name. since scoping is a codegen concern (it tells nvcc/rustc about
    /// lifetimes), the interpreter's numerical answer is identical whether the body
    /// uses Scope or flat lets. that property is what makes scope-aware lowering
    /// safe: it moves codegen alone and holds semantics fixed.
    #[test]
    fn scope_is_semantically_transparent_in_interpreter() {
        use crate::passes::scalarize::{
            BinaryKind, LoweredFn, LoweredParam, ScalarExpr, ScalarStmt,
        };

        // build a tiny LoweredFn by hand using a Scope for a controlled
        // test of the Scope arm in exec_stmt, independent of what the
        // scalarize pass emits.
        //
        // semantics: out = (a + b) * a  computed via a Scope binding `__t1 = a + b`
        // then returning `__t1 * a`.
        let scope_form = LoweredFn {
            name: "scope_form".to_string(),
            params: vec![
                LoweredParam::scalar("a".to_string(), ElementTy::F64),
                LoweredParam::scalar("b".to_string(), ElementTy::F64),
            ],
            body: vec![ScalarStmt::Scope {
                name: "out".to_string(),
                element: ElementTy::F64,
                body: vec![ScalarStmt::Let {
                    name: "__t1".to_string(),
                    element: ElementTy::F64,
                    value: ScalarExpr::BinOp(
                        BinaryKind::Add,
                        Box::new(ScalarExpr::Var("a".to_string())),
                        Box::new(ScalarExpr::Var("b".to_string())),
                    ),
                }],
                result: ScalarExpr::BinOp(
                    BinaryKind::Mul,
                    Box::new(ScalarExpr::Var("__t1".to_string())),
                    Box::new(ScalarExpr::Var("a".to_string())),
                ),
            }],
            results: vec![ScalarExpr::Var("out".to_string())],
            result_element: ElementTy::F64,
            result_shape: vec![],
        };

        // equivalent flat form: the same math spelled with plain lets.
        let flat_form = LoweredFn {
            name: "flat_form".to_string(),
            params: vec![
                LoweredParam::scalar("a".to_string(), ElementTy::F64),
                LoweredParam::scalar("b".to_string(), ElementTy::F64),
            ],
            body: vec![
                ScalarStmt::Let {
                    name: "__t1".to_string(),
                    element: ElementTy::F64,
                    value: ScalarExpr::BinOp(
                        BinaryKind::Add,
                        Box::new(ScalarExpr::Var("a".to_string())),
                        Box::new(ScalarExpr::Var("b".to_string())),
                    ),
                },
                ScalarStmt::Let {
                    name: "out".to_string(),
                    element: ElementTy::F64,
                    value: ScalarExpr::BinOp(
                        BinaryKind::Mul,
                        Box::new(ScalarExpr::Var("__t1".to_string())),
                        Box::new(ScalarExpr::Var("a".to_string())),
                    ),
                },
            ],
            results: vec![ScalarExpr::Var("out".to_string())],
            result_element: ElementTy::F64,
            result_shape: vec![],
        };

        // run both, on the same inputs.
        for &(a, b) in &[(3.0_f64, 4.0), (-1.0, 0.5), (1.5, -2.0)] {
            let scope_out = Cpu.eval_elemental(&scope_form, &[a, b]);
            let flat_out = Cpu.eval_elemental(&flat_form, &[a, b]);
            assert_eq!(
                scope_out, flat_out,
                "scope_form and flat_form must produce IDENTICAL results for a={a}, b={b}"
            );
            // sanity-check the actual value too.
            assert_eq!(scope_out, vec![(a + b) * a]);
        }
    }
}
