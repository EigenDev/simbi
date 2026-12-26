// =============================================================================
// kernel.rs
//
// compile a kernel for the requested scalar precision.
//
// usage:
//   cargo check -p symbi-jit
// =============================================================================

use cranelift_codegen::settings::Configurable;
use cranelift_codegen::settings;
use cranelift_codegen::ir::InstBuilder;
use cranelift_module::Module;
use super::{
    AbiParam, CompiledKernel, FuncId, FunctionBuilder, FunctionBuilderContext, HashMap,
    JITBuilder, JITModule, JitError, Linkage, LocalSlot, MemFlags, ScalarExpr, Signature,
    StencilCtx, Value, collect_let_defs, emit_flat_index, shim_table, shim_table_f32,
    translate_expr, translate_stmts, types,
};

/// compile a scalarized stencil kernel. `field_inputs` = the cell-load / stencil-read field keys
/// (input buffer order); `scalar_params` = kernel scalars; `field_writes` is the typed output
/// manifest.
/// the body may carry control flow (`For`/`If`/`Break`, e.g., an `IterateInline` root-find);
/// only generic-dim `For` bounds reject -> caller falls back to the interpreter.
/// compile a kernel at f64 (the default precision). thin wrapper over `compile_kernel_prec`.
pub fn compile_kernel(
    graph: &symbi_ir::graph::Graph,
    field_inputs: &[symbi_ir::InputKey],
    scalar_params: &[symbi_ir::ScalarParam],
    field_writes: &[symbi_ir::KernelWrite],
    ndim: usize,
) -> Result<CompiledKernel, JitError> {
    compile_kernel_prec(
        graph,
        field_inputs,
        scalar_params,
        field_writes,
        ndim,
        symbi_ir::emit::Precision::F64,
    )
}

/// compile a kernel at the given precision. the runtime float type (F64/F32) overrides the graph's
/// f64 element width at every buffer/const/cast boundary; the arithmetic tree is
/// operand-polymorphic, so f32 falls out once the loads/consts/strides carry the f32 width and the
/// transcendentals bind the f32 shims. the driver-ABI pointers stay cosmetically `*const f64`
/// (never dereferenced) — the codegen owns the element stride.
pub fn compile_kernel_prec(
    graph: &symbi_ir::graph::Graph,
    field_inputs: &[symbi_ir::InputKey],
    scalar_params: &[symbi_ir::ScalarParam],
    field_writes: &[symbi_ir::KernelWrite],
    ndim: usize,
    precision: symbi_ir::emit::Precision,
) -> Result<CompiledKernel, JitError> {
    let fty = if matches!(precision, symbi_ir::emit::Precision::F32) {
        types::F32
    } else {
        types::F64
    };
    let fbytes = fty.bytes() as i64;
    let write_nodes: Vec<symbi_ir::graph::NodeId> =
        field_writes.iter().map(|write| write.value).collect();
    let sc = symbi_ir::passes::scalarize::scalarize_kernel(graph, &write_nodes);
    let (n_in, n_out, n_scalar) = (field_inputs.len(), field_writes.len(), scalar_params.len());
    let field_idx: HashMap<String, usize> = field_inputs
        .iter()
        .enumerate()
        .map(|(i, k)| (k.as_str().to_string(), i))
        .collect();

    // ---- module + shims (same setup as `compile`) ----
    let mut flags = settings::builder();
    flags.set("use_colocated_libcalls", "false").unwrap();
    flags.set("is_pic", "false").unwrap();
    // optimize: the JIT'd kernel runs the whole per-cell body (godunov + source) per cell, so the
    // codegen quality matters — Cranelift defaults to `opt_level=none`, which leaves it well behind
    // the AOT rustc `-O` kernels. "speed" enables GVN / licm / redundant-load elimination / better
    // regalloc without FP reassociation or auto-FMA (Cranelift never contracts FMA), so the
    // bit-identity still holds (interp == cranelift).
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
    let mut module = JITModule::new(jb);
    let ptr_ty = module.target_config().pointer_type();
    let psz = ptr_ty.bytes() as i32;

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
    let mut ctx = module.make_context();
    ctx.func.signature = Signature::new(module.target_config().default_call_conv);
    for _ in 0..6 {
        ctx.func.signature.params.push(AbiParam::new(ptr_ty));
    }

    let mut fctx = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut ctx.func, &mut fctx);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    b.seal_block(entry);
    let pr = b.block_params(entry);
    let (coord_ptr, lo_ptr, ext_ptr, in_bufs, scalars_ptr, out_bufs) =
        (pr[0], pr[1], pr[2], pr[3], pr[4], pr[5]);

    let mut shim_refs: HashMap<&'static str, (cranelift_codegen::ir::FuncRef, usize)> =
        HashMap::new();
    for (name, (id, arity)) in &shim_ids {
        let fref = module.declare_func_in_func(*id, b.func);
        shim_refs.insert(name, (fref, *arity));
    }

    // load coord / lo / extent into i64 registers.
    let mut coord_i = Vec::with_capacity(ndim);
    let mut lo_v = Vec::with_capacity(ndim);
    let mut ext_v = Vec::with_capacity(ndim);
    for ax in 0..ndim {
        let o = (ax * 8) as i32;
        coord_i.push(b.ins().load(types::I64, MemFlags::trusted(), coord_ptr, o));
        lo_v.push(b.ins().load(types::I64, MemFlags::trusted(), lo_ptr, o));
        ext_v.push(b.ins().load(types::I64, MemFlags::trusted(), ext_ptr, o));
    }
    let mut coord_vars: HashMap<String, Value> = HashMap::new();
    for ax in 0..ndim {
        coord_vars.insert(format!("_coord_{ax}"), coord_i[ax]);
    }
    // body let-bindings, so a load index referencing a CSE'd integer offset var resolves by recursion.
    let mut let_defs: HashMap<String, &ScalarExpr> = HashMap::new();
    collect_let_defs(&sc.body, &mut let_defs);
    let sctx = StencilCtx {
        in_bufs,
        field_idx: &field_idx,
        lo: &lo_v,
        extent: &ext_v,
        coord_vars: &coord_vars,
        let_defs: &let_defs,
        ndim,
        ptr_ty,
        fty,
    };

    // current-cell flat index, reused for cell loads + output stores. the element stride is the
    // runtime float width (8 bytes f64 / 4 bytes f32).
    let idx0 = emit_flat_index(&mut b, &coord_i, &sctx);
    let idx0_off = b.ins().imul_imm(idx0, fbytes);

    // seed the var map: cell loads, scalars, and `_coord_N` as f64 (for float coord use). these
    // dominate everything (defined in the entry block) so they stay immutable `Val` slots.
    let mut vars: HashMap<String, LocalSlot> = HashMap::new();
    for (i, key) in field_inputs.iter().enumerate() {
        let base = b
            .ins()
            .load(ptr_ty, MemFlags::trusted(), in_bufs, i as i32 * psz);
        let addr = b.ins().iadd(base, idx0_off);
        let v = b.ins().load(fty, MemFlags::trusted(), addr, 0);
        vars.insert(key.as_str().to_string(), LocalSlot::Val(v));
    }
    for (i, name) in scalar_params.iter().enumerate() {
        // scalars stay f64 in the ABI (bind_value yields exact f64); narrow to the kernel
        // precision so they match the f32 arithmetic tree.
        let raw = b
            .ins()
            .load(types::F64, MemFlags::trusted(), scalars_ptr, (i * 8) as i32);
        let v = if fty == types::F32 {
            b.ins().fdemote(types::F32, raw)
        } else {
            raw
        };
        vars.insert(name.as_str().to_string(), LocalSlot::Val(v));
    }
    for ax in 0..ndim {
        let cf = b.ins().fcvt_from_sint(fty, coord_i[ax]);
        vars.insert(format!("_coord_{ax}"), LocalSlot::Val(cf));
    }

    // body (Let/LetMut/Assign/For/If/Break) + outputs.
    let mut next_var: u32 = 0;
    translate_stmts(
        &mut b,
        &sc.body,
        &mut vars,
        &shim_refs,
        &sctx,
        &mut next_var,
        None,
    )?;
    for (k, expr) in sc.outputs.iter().enumerate() {
        let v = translate_expr(&mut b, expr, &vars, &shim_refs, Some(&sctx))?;
        let base = b
            .ins()
            .load(ptr_ty, MemFlags::trusted(), out_bufs, k as i32 * psz);
        let addr = b.ins().iadd(base, idx0_off);
        b.ins().store(MemFlags::trusted(), v, addr, 0);
    }

    b.ins().return_(&[]);
    b.finalize();

    let func_id = module
        .declare_function("symbi_kernel", Linkage::Export, &ctx.func.signature)
        .map_err(|e| JitError::Codegen(format!("declare entry: {e}")))?;
    module
        .define_function(func_id, &mut ctx)
        .map_err(|e| JitError::Codegen(format!("define entry: {e:?}")))?;
    module.clear_context(&mut ctx);
    module
        .finalize_definitions()
        .map_err(|e| JitError::Codegen(format!("finalize: {e}")))?;
    let code = module.get_finalized_function(func_id);
    // safety: the finalized entry has the 6-pointer signature declared above.
    let cell = unsafe {
        std::mem::transmute::<
            *const u8,
            unsafe extern "C" fn(
                *const i64,
                *const i64,
                *const i64,
                *const *const f64,
                *const f64,
                *mut *mut f64,
            ),
        >(code)
    };

    Ok(CompiledKernel {
        _module: module,
        cell,
        ndim,
        n_in,
        n_out,
        n_scalar,
    })
}

/// JIT a traced `GvKernel` (e.g., the combined godunov+source stage) via `compile_kernel`, mapping
/// the kernel's ABI manifest. `writes` are the trace's `(key, runtime, node)` outputs. the bridge
/// for v2 fusion: build the godunov+source `GvKernel` (`splice_fused_sources_to_contribs` /
/// `godunov_stage_gv_with_fused_sources`), JIT it here, dispatch the fused single-pass kernel.
pub fn compile_gv_kernel(
    program: &symbi_ir::KernelProgram,
    ndim: usize,
) -> Result<CompiledKernel, JitError> {
    compile_gv_kernel_prec(program, ndim, symbi_ir::emit::Precision::F64)
}

/// compile a runtime `GvKernel` at the given precision (the reduced-precision runtime-JIT path,
/// e.g. an f32 shaped immersed-body wall). the graph is traced at f64; `precision` overrides the
/// codegen element width.
pub fn compile_gv_kernel_prec(
    program: &symbi_ir::KernelProgram,
    ndim: usize,
    precision: symbi_ir::emit::Precision,
) -> Result<CompiledKernel, JitError> {
    let kernel = program.kernel();
    let field_inputs: Vec<symbi_ir::InputKey> = kernel
        .field_inputs()
        .iter()
        .map(|(k, _)| k.clone())
        .collect();
    compile_kernel_prec(
        kernel.graph(),
        &field_inputs,
        kernel.scalar_params(),
        program.writes(),
        ndim,
        precision,
    )
}
