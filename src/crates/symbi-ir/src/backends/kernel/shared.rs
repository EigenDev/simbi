// =============================================================================
// shared.rs
//
// shared memory indexing and kernel preparation.
//
// usage:
//   cargo check -p symbi-ir
// =============================================================================

use super::{CUDA_TDIM, Prepared};

/// combine per-axis local tile offsets into one flat smem index:
/// `l0 + l1*__tw0 + l2*(__tw0*__tw1)`. the slab is axis-0-fastest, matching the
/// `compute_strides` gmem convention so the cooperative load coalesces.
pub(super) fn smem_flat_index(locals: &[String]) -> String {
    let mut terms = vec![locals[0].clone()];
    for a in 1..locals.len() {
        let stride = (0..a)
            .map(|d| format!("__tw{d}"))
            .collect::<Vec<_>>()
            .join(" * ");
        terms.push(format!("{} * ({stride})", locals[a]));
    }
    terms.join(" + ")
}

/// the block-level smem prelude: one `__shared__` slab per tiled field + a
/// cooperative (block + per-axis halo) prefetch from gmem, ending in
/// `__syncthreads()`. each gmem read is clamped to the field's allocated bounds
/// `[lo, lo+extent-1]` (a thin ternary; `min`/`max` live in <math.h>, which NVRTC
/// leaves out), so a boundary/padding tile cell re-reads a ghost
/// edge, staying in bounds. the tiled fields are cell-centered with shared
/// `lo`/`extent` (true for the
/// rmhd flux prim + wave-speed inputs); the clamp uses the first field's geometry.
pub(super) fn smem_prelude_cuda(ty: &str, ndim: usize, halo: &[u8], tiled: &[(String, u32)]) -> Vec<String> {
    assert_eq!(
        halo.len(),
        ndim,
        "smem_prelude: halo rank {} != ndim {ndim}",
        halo.len()
    );
    assert!(!tiled.is_empty(), "smem_prelude: no tiled fields");
    let buf0 = tiled[0].1; // shared cell-centered geometry for the clamp
    let mut v: Vec<String> = Vec::new();
    v.push("    extern __shared__ unsigned char __smem_raw[];".to_string());
    // per-axis tile widths (block + 2*halo on that axis) and total cell count.
    for a in 0..ndim {
        v.push(format!(
            "    const int __tw{a} = (int)blockDim.{dim} + {two_h};",
            dim = CUDA_TDIM[a],
            two_h = 2 * halo[a] as i32,
        ));
    }
    let tcells_prod = (0..ndim)
        .map(|a| format!("__tw{a}"))
        .collect::<Vec<_>>()
        .join(" * ");
    v.push(format!("    const int __tcells = {tcells_prod};"));
    // one slab per tiled field, packed by byte offset into the single allocation.
    for (slot, (key, _)) in tiled.iter().enumerate() {
        v.push(format!(
            "    {ty}* tile_{key} = reinterpret_cast<{ty}*>(__smem_raw) + {slot} * __tcells;",
        ));
    }
    // linear thread id + block thread count, for the strided cooperative loop.
    let nthr = (0..ndim)
        .map(|a| format!("(int)blockDim.{}", CUDA_TDIM[a]))
        .collect::<Vec<_>>()
        .join(" * ");
    v.push(format!("    const int __nthr = {nthr};"));
    let tid = (0..ndim)
        .map(|a| {
            if a == 0 {
                "(int)threadIdx.x".to_string()
            } else {
                let bd = (0..a)
                    .map(|d| format!("(int)blockDim.{}", CUDA_TDIM[d]))
                    .collect::<Vec<_>>()
                    .join(" * ");
                format!("(int)threadIdx.{} * {bd}", CUDA_TDIM[a])
            }
        })
        .collect::<Vec<_>>()
        .join(" + ");
    v.push(format!("    const int __tid_lin = {tid};"));
    v.push("    for (int __t = __tid_lin; __t < __tcells; __t += __nthr) {".to_string());
    // decompose the flat tile index into per-axis tile coords.
    v.push("        int __t0 = __t % __tw0;".to_string());
    if ndim >= 2 {
        v.push("        int __t1 = (__t / __tw0) % __tw1;".to_string());
    }
    if ndim >= 3 {
        v.push("        int __t2 = __t / (__tw0 * __tw1);".to_string());
    }
    // global coord for each tile cell, then clamp to the field's allocated range.
    for a in 0..ndim {
        v.push(format!(
            "        int __g{a} = ((int)(blockIdx.{dim} * blockDim.{dim}) + dom_lo_{a}) + __t{a} - {h};",
            dim = CUDA_TDIM[a], h = halo[a],
        ));
    }
    for a in 0..ndim {
        v.push(format!(
            "        int __c{a} = (__g{a} < field{buf0}.lo[{a}]) ? field{buf0}.lo[{a}] \
             : ((__g{a} > field{buf0}.lo[{a}] + field{buf0}.extent[{a}] - 1) \
             ? field{buf0}.lo[{a}] + field{buf0}.extent[{a}] - 1 : __g{a});",
        ));
    }
    // store each tiled field's clamped gmem value into its slab slot.
    for (key, buf) in tiled {
        let flat = (0..ndim)
            .map(|a| format!("(__c{a} - field{buf}.lo[{a}]) * field{buf}.strides[{a}]"))
            .collect::<Vec<_>>()
            .join(" + ");
        v.push(format!(
            "        tile_{key}[__t] = field{buf}.data[{flat}];"
        ));
    }
    v.push("    }".to_string());
    v.push("    __syncthreads();".to_string());
    v
}

/// serialize a `Prepared` to the IR blob `build.rs` embeds per kernel (the inverse
/// of `prepared_from_ir`). keeps serde_json contained to symbi-ir: build.rs and
/// the runtime go through these helpers, so the wire format stays internal.
pub fn prepared_to_ir(prepared: &Prepared) -> String {
    super::super::wire::serialize(prepared).expect("prepared_to_ir: Prepared is not serializable")
}

/// deserialize the flat, versioned compiler-generated IR representation.
pub(crate) fn deserialize_prepared(ir: &str) -> Result<Prepared, serde_json::Error> {
    super::super::wire::deserialize(ir)
}

/// deserialize a `Prepared` IR blob — the backend-neutral artifact `build.rs`
/// embeds per kernel. hides serde_json from consumers so the dep stays here;
/// pair with `render(_, &SomeRenderer)`, where the renderer alone picks the
/// backend.
pub fn prepared_from_ir(ir: &str) -> Prepared {
    deserialize_prepared(ir).expect("prepared_from_ir: malformed Prepared IR blob")
}
