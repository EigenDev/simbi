// =============================================================================
// constants.rs
//
// preserve scalar literal bits through equality, hashing, and serialization.
//
// usage:
//   use crate::graph::Graph;
// =============================================================================

use crate::ElementTy;

// ----- op variants -----

/// payload of a `Const` node. one variant per supported `ElementTy`.
///
/// Hash + Eq are implemented over the *bit pattern* of floats.
/// two F64(NaN) values with identical bit
/// patterns compare equal; two NaNs with differing bit patterns compare
/// distinct. this is what hash-cons needs (structural identity).
#[derive(Clone, Debug)]
pub enum ConstValue {
    F64(f64),
    F32(f32),
    I32(i32),
    U32(u32),
    Bool(bool),
}

impl PartialEq for ConstValue {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (ConstValue::F64(a), ConstValue::F64(b)) => a.to_bits() == b.to_bits(),
            (ConstValue::F32(a), ConstValue::F32(b)) => a.to_bits() == b.to_bits(),
            (ConstValue::I32(a), ConstValue::I32(b)) => a == b,
            (ConstValue::U32(a), ConstValue::U32(b)) => a == b,
            (ConstValue::Bool(a), ConstValue::Bool(b)) => a == b,
            _ => false,
        }
    }
}

impl Eq for ConstValue {}

impl std::hash::Hash for ConstValue {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        match self {
            ConstValue::F64(x) => {
                0u8.hash(h);
                x.to_bits().hash(h);
            }
            ConstValue::F32(x) => {
                1u8.hash(h);
                x.to_bits().hash(h);
            }
            ConstValue::I32(x) => {
                2u8.hash(h);
                x.hash(h);
            }
            ConstValue::U32(x) => {
                3u8.hash(h);
                x.hash(h);
            }
            ConstValue::Bool(b) => {
                4u8.hash(h);
                b.hash(h);
            }
        }
    }
}

impl ConstValue {
    /// element type matching the variant.
    pub fn element(&self) -> ElementTy {
        match self {
            ConstValue::F64(_) => ElementTy::F64,
            ConstValue::F32(_) => ElementTy::F32,
            ConstValue::I32(_) => ElementTy::I32,
            ConstValue::U32(_) => ElementTy::U32,
            ConstValue::Bool(_) => ElementTy::Bool,
        }
    }
}

// serde via the float bit pattern. kernels carry
// `ConstValue::F64(f64::NAN)` / `INFINITY` (c2p sentinels), and serde_json maps a
// raw non-finite f64 to `null`; serializing the bits (u64/u32) round-trips every
// value exactly and matches this enum's bit-pattern Hash/Eq.
#[derive(serde::Serialize, serde::Deserialize)]
enum ConstValueRepr {
    F64(u64),
    F32(u32),
    I32(i32),
    U32(u32),
    Bool(bool),
}

impl serde::Serialize for ConstValue {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        let repr = match self {
            ConstValue::F64(x) => ConstValueRepr::F64(x.to_bits()),
            ConstValue::F32(x) => ConstValueRepr::F32(x.to_bits()),
            ConstValue::I32(x) => ConstValueRepr::I32(*x),
            ConstValue::U32(x) => ConstValueRepr::U32(*x),
            ConstValue::Bool(x) => ConstValueRepr::Bool(*x),
        };
        repr.serialize(s)
    }
}

impl<'de> serde::Deserialize<'de> for ConstValue {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Ok(match ConstValueRepr::deserialize(d)? {
            ConstValueRepr::F64(b) => ConstValue::F64(f64::from_bits(b)),
            ConstValueRepr::F32(b) => ConstValue::F32(f32::from_bits(b)),
            ConstValueRepr::I32(v) => ConstValue::I32(v),
            ConstValueRepr::U32(v) => ConstValue::U32(v),
            ConstValueRepr::Bool(v) => ConstValue::Bool(v),
        })
    }
}
