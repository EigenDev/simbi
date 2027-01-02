// =============================================================================
// symbi-jit/src/lib.rs
//
// the CPU's NVRTC. `compile(&LoweredFn)` translates a scalarized IR function (the
// same `LoweredFn` the interpreter `Cpu::eval_elemental` runs) into native machine
// code via Cranelift, returning a `CompiledFn` callable as
// `fn(inputs: &[Sc], out: &mut [Sc])` for f32 or f64.
// pointwise and stencil kernels share the scalar translator. unsupported
// expressions return JitError::Unsupported for interpreter fallback.
// arithmetic preserves separate multiply and add operations. the math
// shims call the same native-width functions as the interpreter.
// =============================================================================

use symbi_ir::emit::{FieldFloat, Precision};

mod compiled;
pub use compiled::CompiledKernel;

mod expression;
use expression::{
    StencilCtx, collect_let_defs, emit_flat_index, translate_expr, clif_ty, expect_var,
};

mod kernel;
pub use kernel::{compile_kernel, compile_kernel_prec, compile_gv_kernel, compile_gv_kernel_prec};

mod math;
use math::{shim_table_f32, shim_table};

mod statements;
use statements::translate_stmts;

use std::collections::HashMap;

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};

use cranelift_codegen::ir::{AbiParam, Block, InstBuilder, MemFlags, Signature, Value, types};

use cranelift_codegen::settings::{self, Configurable};

use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};

use cranelift_jit::{JITBuilder, JITModule};

use cranelift_module::{FuncId, Linkage, Module};

use symbi_ir::ElementTy;

use symbi_ir::dim::DimExpr;

use symbi_ir::graph::ConstValue;

use symbi_ir::passes::scalarize::{BinaryKind, LoweredFn, ScalarExpr, ScalarStmt, UnaryKind};

/// a named local: an immutable SSA `Value` (a `Let` binding) or a Cranelift `Variable` (a
/// mutable accumulator — `LetMut` — that crosses loop iterations / blocks; Cranelift inserts
/// the phi). the pointwise path uses only `Val`.
#[derive(Clone, Copy)]
enum LocalSlot {
    Val(Value),
    Var(Variable),
}

/// did a statement sequence fall through, or terminate the block (a `Break` jump)?
#[derive(Clone, Copy, PartialEq)]
enum Flow {
    Fallthrough,
    Terminated,
}

/// the JIT cannot compile this `LoweredFn` (an out-of-subset node). the caller falls
/// back to the interpreter — this is a clean refusal, never a wrong kernel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JitError {
    /// a node outside the v1 source subset (stencil/loop/reduction/exotic cast).
    Unsupported(String),
    /// a `Var` with no binding (malformed `LoweredFn`).
    UnboundVar(String),
    /// Cranelift codegen failed (should not happen for the validated subset).
    Codegen(String),
}

impl std::fmt::Display for JitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            JitError::Unsupported(s) => write!(f, "jit: unsupported node: {s}"),
            JitError::UnboundVar(s) => write!(f, "jit: unbound var '{s}'"),
            JitError::Codegen(s) => write!(f, "jit: codegen error: {s}"),
        }
    }
}

impl std::error::Error for JitError {}

// cranelift transfers the lifetime of finalized code to the caller.
// each compilation owns one module, including during fallible lowering.
struct CodeMemory(Option<JITModule>);

impl Drop for CodeMemory {
    fn drop(&mut self) {
        if let Some(module) = self.0.take() {
            // safety: entry pointers are private to the owning function
            // or kernel. calls borrow that owner until every worker joins.
            unsafe { module.free_memory() }
        }
    }
}

fn float_type(precision: Precision) -> cranelift_codegen::ir::Type {
    match precision {
        Precision::F32 => types::F32,
        Precision::F64 => types::F64,
    }
}

type Imports = HashMap<&'static str, (FuncId, usize)>;

struct MathCalls {
    fty: cranelift_codegen::ir::Type,
    functions: HashMap<&'static str, (cranelift_codegen::ir::FuncRef, usize)>,
}

fn native_module(fty: cranelift_codegen::ir::Type) -> Result<(CodeMemory, Imports), JitError> {
    let mut flags = settings::builder();
    flags.set("use_colocated_libcalls", "false").unwrap();
    flags.set("is_pic", "false").unwrap();
    // optimize both entries with the same floating-point semantics.
    flags.set("opt_level", "speed").unwrap();
    let isa = cranelift_native::builder()
        .map_err(|e| JitError::Codegen(format!("native isa: {e}")))?
        .finish(settings::Flags::new(flags))
        .map_err(|e| JitError::Codegen(format!("isa finish: {e}")))?;
    // the transcendental shims at the runtime precision (f32 kernel -> native f32 libm shims, so
    // no promote/demote around the call). one JITModule per compile, so same-named f32/f64 symbols
    // never collide.
    let shims = if fty == types::F32 {
        shim_table_f32()
    } else {
        shim_table()
    };
    let mut jb = JITBuilder::with_isa(isa, cranelift_module::default_libcall_names());
    for (name, _, ptr) in shims {
        jb.symbol(*name, *ptr);
    }
    let mut memory = CodeMemory(Some(JITModule::new(jb)));
    let module = memory.0.as_mut().unwrap();


    let mut shim_ids: HashMap<&'static str, (FuncId, usize)> = HashMap::new();
    for (name, arity, _) in shims {
        let mut sig = module.make_signature();
        for _ in 0..*arity {
            sig.params.push(AbiParam::new(fty));
        }
        sig.returns.push(AbiParam::new(fty));
        let id = module
            .declare_function(name, Linkage::Import, &sig)
            .map_err(|e| JitError::Codegen(format!("declare shim '{name}': {e}")))?;
        shim_ids.insert(name, (id, *arity));
    }

    // ---- entry: fn(coord, lo, extent, in_bufs, scalars, out_bufs) — 6 pointers ----
    Ok((memory, shim_ids))
}

/// a JIT-compiled `LoweredFn`. owns the `JITModule` (keeps the code mapped) + the native
/// entry point `fn(inputs: *const Sc, outputs: *mut Sc)`.
pub struct CompiledFn<Sc: FieldFloat = f64> {
    // safety: the module is kept only to keep the finalized code memory mapped; after
    // `finalize_definitions` it is read-only and never touched again. the entry point is a
    // bare code pointer (no state), so it is sound to call from many threads concurrently.
    _module: CodeMemory,
    func: unsafe extern "C" fn(*const Sc, *mut Sc),
    n_in: usize,
    n_out: usize,
}

// safety: see the field comment — the only thing shared is an immutable code pointer.
unsafe impl<Sc: FieldFloat> Send for CompiledFn<Sc> {}

// safety: the finalized function body and constants are immutable. each call supplies its own
// argument and result storage.
unsafe impl<Sc: FieldFloat> Sync for CompiledFn<Sc> {}

impl<Sc: FieldFloat> CompiledFn<Sc> {
    /// number of inputs (params) the function expects, in `LoweredFn::params` order.
    pub fn n_inputs(&self) -> usize {
        self.n_in
    }
    /// number of outputs (result components).
    pub fn n_outputs(&self) -> usize {
        self.n_out
    }

    /// evaluate: `inputs` in param order, results written into `out`.
    #[inline]
    pub fn call(&self, inputs: &[Sc], out: &mut [Sc]) {
        assert_eq!(
            inputs.len(),
            self.n_in,
            "CompiledFn::call: input arity mismatch"
        );
        assert_eq!(
            out.len(),
            self.n_out,
            "CompiledFn::call: output arity mismatch"
        );
        // safety: the function reads exactly `n_in` elements from `inputs` and writes exactly
        // `n_out` elements to `out`; the asserts above guarantee both slices are large enough.
        unsafe { (self.func)(inputs.as_ptr(), out.as_mut_ptr()) }
    }
}

/// compile a scalarized `LoweredFn` to native code. params with `array_len` (rank-1 array
/// inputs) are rejected — v1 is the scalar-param source subset.
pub fn compile(lowered: &LoweredFn) -> Result<CompiledFn, JitError> {
    compile_for::<f64>(lowered)
}

/// compile the expression with matching native inputs, results and arithmetic.
pub fn compile_for<Sc: FieldFloat>(lowered: &LoweredFn) -> Result<CompiledFn<Sc>, JitError> {
    let fty = float_type(Sc::PRECISION);
    let stride = std::mem::size_of::<Sc>();
    for p in &lowered.params {
        if p.array_len.is_some() {
            return Err(JitError::Unsupported(format!("array param '{}'", p.name)));
        }
    }
    let n_in = lowered.params.len();
    let n_out = lowered.results.len();

    let (mut memory, shim_ids) = native_module(fty)?;
    let module = memory.0.as_mut().unwrap();
    let ptr_ty = module.target_config().pointer_type();

    let mut ctx = module.make_context();
    ctx.func.signature = Signature::new(module.target_config().default_call_conv);
    ctx.func.signature.params.push(AbiParam::new(ptr_ty)); // inputs
    ctx.func.signature.params.push(AbiParam::new(ptr_ty)); // outputs

    let mut fctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut ctx.func, &mut fctx);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    b.seal_block(entry);
    let inputs_ptr = b.block_params(entry)[0];
    let outputs_ptr = b.block_params(entry)[1];

    // import the shims into this function -> FuncRef by name.
    let mut shim_refs: HashMap<&'static str, (cranelift_codegen::ir::FuncRef, usize)> =
        HashMap::new();
    for (name, (id, arity)) in &shim_ids {
        let fref = module.declare_func_in_func(*id, b.func);
        shim_refs.insert(name, (fref, *arity));
    }
    let shim_refs = MathCalls { fty, functions: shim_refs };

    // load params into the name->slot map.
    let mut vars: HashMap<String, LocalSlot> = HashMap::new();
    for (ii, param) in lowered.params.iter().enumerate() {
        let off = (ii * stride) as i32;
        let v = b
            .ins()
            .load(fty, MemFlags::trusted(), inputs_ptr, off);
        vars.insert(param.name.clone(), LocalSlot::Val(v));
    }

    // translate the body (Let-bindings only in the pointwise path).
    for stmt in &lowered.body {
        match stmt {
            ScalarStmt::Let { name, value, .. } => {
                let v = translate_expr(&mut b, value, &vars, &shim_refs, None)?;
                vars.insert(name.clone(), LocalSlot::Val(v));
            }
            other => {
                return Err(JitError::Unsupported(format!("statement {other:?}")));
            }
        }
    }

    // translate + store each result component.
    for (kk, res) in lowered.results.iter().enumerate() {
        let v = translate_expr(&mut b, res, &vars, &shim_refs, None)?;
        if b.func.dfg.value_type(v) != fty {
            return Err(JitError::Unsupported("source output must be floating point".into()));
        }
        let off = (kk * stride) as i32;
        b.ins().store(MemFlags::trusted(), v, outputs_ptr, off);
    }

    b.ins().return_(&[]);
    b.finalize();

    // ---- define + finalize + extract the code pointer ----
    let func_id = module
        .declare_function("symbi_source", Linkage::Export, &ctx.func.signature)
        .map_err(|e| JitError::Codegen(format!("declare entry: {e}")))?;
    module
        .define_function(func_id, &mut ctx)
        .map_err(|e| JitError::Codegen(format!("define entry: {e:?}")))?;
    module.clear_context(&mut ctx);
    module
        .finalize_definitions()
        .map_err(|e| JitError::Codegen(format!("finalize: {e}")))?;
    let code = module.get_finalized_function(func_id);
    // safety: `code` is the finalized entry whose signature is `(*const Sc, *mut Sc) -> ()`.
    let func: unsafe extern "C" fn(*const Sc, *mut Sc) = unsafe { std::mem::transmute(code) };

    Ok(CompiledFn {
        _module: memory,
        func,
        n_in,
        n_out,
    })
}

#[cfg(test)]
mod tests;
