// =============================================================================
// hash.rs
//
// identify repeated expression trees by structural hash.
//
// usage:
//   cargo check -p symbi-ir
// =============================================================================

use super::{ConstValue, ScalarExpr, ScalarStmt};

/// the highest `n` among `{prefix}{n}` Let/LetMut declarations already present in
/// `body` (recursing into For bodies). lets the CSE pass continue its numbering
/// above names a prior pass (the scalarizer's hoist) minted with the same prefix,
/// so no temp is declared twice. only declarations can collide — assignments and
/// Var references reuse an existing name, so they're not scanned.
pub(super) fn max_temp_index(body: &[ScalarStmt], prefix: &str) -> Option<usize> {
    fn scan(stmts: &[ScalarStmt], prefix: &str, max: &mut Option<usize>) {
        // derived from `ScalarStmt::binding_name` + `child_stmt_bodies`.
        for s in stmts {
            if let Some(name) = s.binding_name()
                && let Some(idx) = name
                    .strip_prefix(prefix)
                    .and_then(|r| r.parse::<usize>().ok())
            {
                *max = Some(max.map_or(idx, |m: usize| m.max(idx)));
            }
            for body in s.child_stmt_bodies() {
                scan(body, prefix, max);
            }
        }
    }
    let mut max = None;
    scan(body, prefix, &mut max);
    max
}

// ---- bottom-up hashing (no string allocation) ----

/// FxHash-like 64-bit mix. fast, deterministic, low collision in this
/// regime. not cryptographic.
const SEED: u64 = 0xcbf29ce484222325; // fnv-style seed

const PRIME: u64 = 0x100000001b3;

#[inline]
fn mix(h: u64, x: u64) -> u64 {
    (h ^ x).wrapping_mul(PRIME)
}

/// distinct domain tags so structurally different shapes can't
/// accidentally collide (e.g., BinOp vs Select).
const TAG_CONST: u64 = 0x01;

const TAG_VAR: u64 = 0x02;

const TAG_BINOP: u64 = 0x03;

const TAG_UNARYOP: u64 = 0x04;

const TAG_METHODCALL: u64 = 0x05;

const TAG_SELECT: u64 = 0x06;

const TAG_INDEXINTO: u64 = 0x07;

const TAG_FIELDLOADAT: u64 = 0x08;

const TAG_FREECALL: u64 = 0x09;

const TAG_CAST: u64 = 0x0a;

fn hash_str(s: &str) -> u64 {
    let mut h = SEED;
    for b in s.bytes() {
        h = mix(h, b as u64);
    }
    h
}

fn hash_const(v: &ConstValue) -> u64 {
    let mut h = mix(SEED, TAG_CONST);
    match v {
        ConstValue::F64(x) => {
            h = mix(h, 0x64);
            h = mix(h, x.to_bits());
        }
        ConstValue::F32(x) => {
            h = mix(h, 0x32);
            h = mix(h, x.to_bits() as u64);
        }
        ConstValue::I32(x) => {
            h = mix(h, 0x33);
            h = mix(h, *x as u32 as u64);
        }
        ConstValue::U32(x) => {
            h = mix(h, 0x35);
            h = mix(h, *x as u64);
        }
        ConstValue::Bool(b) => {
            h = mix(h, 0x36);
            h = mix(h, *b as u64);
        }
    }
    h
}

/// O(1) per node hash combinator. when called from a bottom-up walk
/// with child hashes already computed, the entire tree's hash table
/// fills in O(N) total work.
pub(super) fn hash_expr_step(e: &ScalarExpr, child_hashes: &[u64]) -> u64 {
    use crate::passes::scalarize::BinaryKind;
    use crate::passes::scalarize::UnaryKind;
    match e {
        ScalarExpr::Const(v) => hash_const(v),
        ScalarExpr::Var(name) => {
            let mut h = mix(SEED, TAG_VAR);
            h = mix(h, hash_str(name));
            h
        }
        ScalarExpr::BinOp(op, _, _) => {
            // children: a, b. commutative ops hash operand-order-independently
            // so `a op b` and `b op a` collapse to a single cse temp. ieee add
            // and mul are bit-commutative, so reusing one order for the other
            // does not perturb the emitted numerics.
            let (op_tag, commutative) = match op {
                BinaryKind::Add => (1, true),
                BinaryKind::Sub => (2, false),
                BinaryKind::Mul => (3, true),
                BinaryKind::Div => (4, false),
                BinaryKind::Eq => (5, true),
                BinaryKind::Ne => (6, true),
                BinaryKind::Lt => (7, false),
                BinaryKind::Le => (8, false),
                BinaryKind::Gt => (9, false),
                BinaryKind::Ge => (10, false),
                BinaryKind::BitOr => (11, true),
                BinaryKind::BitAnd => (12, true),
                BinaryKind::BitXor => (13, true),
            };
            let mut h = mix(SEED, TAG_BINOP);
            h = mix(h, op_tag);
            // sort the two child hashes for commutative ops; keep positional
            // order otherwise. full hash entropy is preserved either way.
            let (first, second) = if commutative && child_hashes[1] < child_hashes[0] {
                (child_hashes[1], child_hashes[0])
            } else {
                (child_hashes[0], child_hashes[1])
            };
            h = mix(h, first);
            h = mix(h, second);
            h
        }
        ScalarExpr::UnaryOp(op, _) => {
            let op_tag = match op {
                UnaryKind::Neg => 1,
                UnaryKind::Not => 2,
            };
            let mut h = mix(SEED, TAG_UNARYOP);
            h = mix(h, op_tag);
            h = mix(h, child_hashes[0]);
            h
        }
        ScalarExpr::Cast { to, .. } => {
            let mut h = mix(SEED, TAG_CAST);
            h = mix(h, *to as u64);
            h = mix(h, child_hashes[0]);
            h
        }
        ScalarExpr::MethodCall { method, .. } => {
            let mut h = mix(SEED, TAG_METHODCALL);
            h = mix(h, hash_str(method));
            for &c in child_hashes {
                h = mix(h, c);
            }
            h
        }
        ScalarExpr::Select { .. } => {
            let mut h = mix(SEED, TAG_SELECT);
            for &c in child_hashes {
                h = mix(h, c);
            }
            h
        }
        ScalarExpr::IndexInto { container, .. } => {
            let mut h = mix(SEED, TAG_INDEXINTO);
            h = mix(h, hash_str(container));
            for &c in child_hashes {
                h = mix(h, c);
            }
            h
        }
        ScalarExpr::FieldLoadAt { field_key, .. } => {
            let mut h = mix(SEED, TAG_FIELDLOADAT);
            h = mix(h, hash_str(field_key));
            for &c in child_hashes {
                h = mix(h, c);
            }
            h
        }
        ScalarExpr::FreeCall { name, .. } => {
            let mut h = mix(SEED, TAG_FREECALL);
            h = mix(h, hash_str(name));
            for &c in child_hashes {
                h = mix(h, c);
            }
            h
        }
    }
}
