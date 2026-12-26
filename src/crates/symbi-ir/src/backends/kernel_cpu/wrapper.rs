// =============================================================================
// wrapper.rs
//
// emit kernel entry points and descriptor dispatch.
//
// usage:
//   cargo check -p symbi-ir
// =============================================================================

use super::{emit_expr, rust_type_name};

/// generate the unswitch dispatcher `pub fn {name}__raw(...)`: the same positional
/// signature as a rendered `__raw` kernel (buffers in binding order, grid, dom_lo,
/// scalars in declared order — mirroring `render_source`), forwarding every arg to
/// the `__uswt`/`__uswf` specialization picked by the param-only condition. one
/// branch per kernel call; the loop nests inside the specializations hold the
/// resolved arm inline.
pub(super) fn unswitch_dispatcher(
    prepared: &crate::backends::render::Prepared,
    cand: &crate::passes::unswitch::Candidate,
) -> String {
    let name = &prepared.kernel_name;
    let ndim = prepared.ndim as usize;
    let mut binds: Vec<&crate::emit::FieldBinding> = prepared.bindings.iter().collect();
    binds.sort_by_key(|b| b.buffer_index);
    let mut params: Vec<String> = Vec::new();
    let mut args: Vec<String> = Vec::new();
    for b in &binds {
        let i = b.buffer_index;
        if b.is_output {
            params.push(format!("    field{i}: &mut CpuFieldMut<S>"));
        } else {
            params.push(format!("    field{i}: &CpuField<S>"));
        }
        args.push(format!("field{i}"));
    }
    for aa in 0..ndim {
        params.push(format!("    grid_size_{aa}: i32"));
        args.push(format!("grid_size_{aa}"));
    }
    for aa in 0..ndim {
        params.push(format!("    dom_lo_{aa}: i32"));
        args.push(format!("dom_lo_{aa}"));
    }
    for bind in &prepared.scalar_params {
        let pn = bind.name();
        let elem = prepared
            .param_elem
            .get(&pn)
            .copied()
            .unwrap_or(crate::ElementTy::F64);
        params.push(format!("    {pn}: {}", rust_type_name(elem, true)));
        args.push(pn);
    }
    let mut cond = String::new();
    emit_expr(&mut cond, &cand.cond_expr, true);
    let arg_list = args.join(", ");
    format!(
        "#[doc(hidden)]\n#[allow(non_snake_case, unused_variables, unused_parens)]\n\
         pub fn {name}__raw<S: Scalar + OrderedNumeric + Send + Sync>(\n{}\n) {{\n    \
         if {cond} {{\n        {name}__uswt__raw({arg_list});\n    }} else {{\n        \
         {name}__uswf__raw({arg_list});\n    }}\n}}\n",
        params.join(",\n"),
    )
}

/// generate the descriptor-ABI wrapper `pub fn {name}(inputs, outputs, grid, dom_lo,
/// scalars)` that unpacks the `CpuField`/`CpuFieldMut` descriptors and calls
/// `{name}__raw` with the flat args in the exact `emit_render` order: buffers
/// (by buffer_index) / grid[aa] / dom_lo[aa] / [ndim>=2] buf_extent[bb][aa] /
/// buf_lo[bb][aa] / scalars. buffers split into inputs (is_output=false -> &[f64])
/// and outputs (is_output=true -> &mut [f64], incl. in-place fields). outputs are
/// `split_first_mut`'d into disjoint &mut, with extent/lo hoisted to locals before
/// the call so the &mut data reborrow stays disjoint from the field reads.
pub(super) fn descriptor_wrapper(
    name: &str,
    bindings: &[crate::emit::FieldBinding],
    _ndim: usize,
    scalars: &[crate::ScalarParam],
    scalar_is_int: &[bool],
) -> String {
    // `__raw` takes the view-struct refs directly, so the wrapper's whole job is
    // splitting outputs into disjoint `&mut` and passing the refs through; each
    // buffer's per-axis `lo` / `extent` travels inside its struct.
    let mut binds: Vec<&crate::emit::FieldBinding> = bindings.iter().collect();
    binds.sort_by_key(|b| b.buffer_index);
    let mut buf_kind: Vec<(bool, usize)> = Vec::with_capacity(binds.len());
    let (mut n_in, mut n_out) = (0usize, 0usize);
    for b in &binds {
        if b.is_output {
            buf_kind.push((true, n_out));
            n_out += 1;
        } else {
            buf_kind.push((false, n_in));
            n_in += 1;
        }
    }
    let mut s = String::new();
    s.push_str(&format!(
        "#[allow(unused_variables)]\n\
         pub fn {name}<S: Scalar + OrderedNumeric + Send + Sync>(inputs: &[CpuField<S>], outputs: &mut [CpuFieldMut<S>], \
         grid: &[u32], dom_lo: &[i32], ints: &[i32], scalars: &[S]) {{\n"
    ));
    // split outputs into disjoint `&mut CpuFieldMut<S>` refs. `__o{k}` is already
    // the shape `__raw` takes.
    if n_out > 0 {
        s.push_str("    let mut __rest = &mut *outputs;\n");
        for k in 0..n_out {
            s.push_str(&format!(
                "    let (__o{k}, __next) = __rest.split_first_mut().expect(\"output count\");\n    __rest = __next;\n"
            ));
        }
    }
    s.push_str(&format!("    {name}__raw(\n"));
    // buffers (buffer_index order): one ref per buffer — input is `&inputs[i]`,
    // output is the already-mut `__o{k}` reference.
    for &(is_out, didx) in &buf_kind {
        if is_out {
            s.push_str(&format!("        __o{didx},\n"));
        } else {
            s.push_str(&format!("        &inputs[{didx}],\n"));
        }
    }
    for aa in 0.._ndim {
        s.push_str(&format!("        grid[{aa}] as i32,\n"));
    }
    for aa in 0.._ndim {
        s.push_str(&format!("        dom_lo[{aa}],\n"));
    }
    // route scalar params by element: int (i32/u32) -> ints lane, else scalars.
    let (mut int_idx, mut float_idx) = (0usize, 0usize);
    for i in 0..scalars.len() {
        if scalar_is_int.get(i).copied().unwrap_or(false) {
            s.push_str(&format!("        ints[{int_idx}],\n"));
            int_idx += 1;
        } else {
            s.push_str(&format!("        scalars[{float_idx}],\n"));
            float_idx += 1;
        }
    }
    s.push_str("    );\n}\n");
    s
}
