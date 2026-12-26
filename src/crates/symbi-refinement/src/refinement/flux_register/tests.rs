// =============================================================================
// tests.rs
//
// flux register checks.
//
// usage:
//   cargo test -p symbi-refinement --lib tests::
// =============================================================================

use super::*;
use symbi_geometry::Cartesian;
use symbi_xpu::HostMemory;

type Cons1 = ConsFieldsGeneric<1, 1, HostMemory>;

fn cons_filled(domain: &Domain<1>, den: f64, mom: f64, nrg: f64) -> Cons1 {
    let c = Cons1::zeros(domain).unwrap();
    for coord in domain.iter() {
        c.den.view_mut().set(coord, den);
        c.mom[0].view_mut().set(coord, mom);
        c.nrg_field().unwrap().view_mut().set(coord, nrg);
    }
    c
}

fn setup_1d() -> (
    FluxRegister<1, 1, HostMemory>,
    BlockGeometry<Cartesian, f64, 1>,
    BlockGeometry<Cartesian, f64, 1>,
) {
    let interior = Domain::new([Space {
        name: "i",
        lo: 0,
        hi: 10,
    }]);
    let coverage = Domain::new([Space {
        name: "i",
        lo: 3,
        hi: 7,
    }]);
    let reg = FluxRegister::new(&coverage, &interior, true, false, 0).unwrap();
    let coarse_geo =
        BlockGeometry::uniform(Cartesian, [0.0], [0.1], std::array::from_fn(|d| d));
    let fine_geo = BlockGeometry::uniform(Cartesian, [0.0], [0.05], std::array::from_fn(|d| d));
    (reg, coarse_geo, fine_geo)
}

/// the operands a gpu run recorded at the first cell of a refined box's low x register face
/// (x-momentum, the first fine accumulation of a step: the register after two coarse
/// accumulations, the fine coefficient `area * w` and the four fine fluxes), and the results
/// the single device and the old transport recorded there. both register kernels compile
/// `dst + scale * x` to one fused multiply-add (`v_fmac_f64`), which `f64::mul_add` is
const CAPTURED_REGISTER: u64 = 0xbe87c83d621ea656;
const CAPTURED_COEFFICIENT: u64 = 0x3e7dba4cbaa64fec;
const CAPTURED_FINE: u64 = 0x3fb9999999999999;
const LOCAL_RESULT: u64 = 0xbe81d62e0996fcc1;
const OLD_TRANSPORTED_RESULT: u64 = 0xbe81d62e0996fcc0;

#[test]
fn the_transported_unit_reproduces_the_local_fused_accumulation_on_the_captured_operands() {
    let (r, s, f) = (f64::from_bits(CAPTURED_REGISTER), f64::from_bits(CAPTURED_COEFFICIENT), f64::from_bits(CAPTURED_FINE));
    // the fine-face sum in the kernel's order
    let sum = (f + f) + (f + f);
    // the single device: one fused operation on the register
    let local = s.mul_add(sum, r);
    assert_eq!(local.to_bits(), LOCAL_RESULT, "the local accumulation");
    // the old transport: the sender scaled onto a zero unit, the receiver added with 1.0
    let old_unit = s.mul_add(sum, 0.0);
    let old = 1.0f64.mul_add(old_unit, r);
    assert_eq!(old.to_bits(), OLD_TRANSPORTED_RESULT, "the old transported fold");
    assert_ne!(old.to_bits(), local.to_bits(), "the captured operands separate the two protocols; the gate is vacuous");
    // the operand-preserving transport: the sender accumulates the sum onto -0.0 with 1.0,
    // the receiver applies the coefficient that came with it
    let unit = 1.0f64.mul_add(sum, -0.0);
    assert_eq!(unit.to_bits(), sum.to_bits(), "the unit carries the sum exactly");
    let folded = s.mul_add(unit, r);
    assert_eq!(folded.to_bits(), LOCAL_RESULT, "the operand-preserving fold equals the local accumulation");
}

#[test]
fn a_unit_started_at_negative_zero_carries_a_signed_zero_sum_exactly() {
    for sum in [0.0f64, -0.0, 1.0e-300, -2.5] {
        assert_eq!(1.0f64.mul_add(sum, -0.0).to_bits(), sum.to_bits(), "fused: {sum:e}");
        assert_eq!((-0.0 + 1.0 * sum).to_bits(), sum.to_bits(), "separately rounded: {sum:e}");
    }
}

#[test]
fn register_allocates_interface_faces_only() {
    let (reg, _, _) = setup_1d();
    assert!(reg.faces[0].is_some() && reg.faces[1].is_some());
    assert_eq!(reg.domains[0].as_ref().unwrap().spaces[0].lo, 3);
    assert_eq!(reg.domains[1].as_ref().unwrap().spaces[0].lo, 7);

    // coverage flush with the interior boundary: no register face there.
    let interior = Domain::new([Space {
        name: "i",
        lo: 0,
        hi: 10,
    }]);
    let coverage = Domain::new([Space {
        name: "i",
        lo: 0,
        hi: 5,
    }]);
    let touching =
        FluxRegister::<1, 1, HostMemory>::new(&coverage, &interior, true, false, 0).unwrap();
    assert!(touching.faces[0].is_none() && touching.faces[1].is_some());
}

#[test]
fn matching_coarse_and_fine_fluxes_cancel() {
    let (reg, coarse_geo, fine_geo) = setup_1d();
    reg.zero();
    let alloc_c = Domain::new([Space {
        name: "i",
        lo: -2,
        hi: 12,
    }]);
    let alloc_f = Domain::new([Space {
        name: "i",
        lo: 4,
        hi: 16,
    }]);
    let coarse_flux = [cons_filled(&alloc_c, 1.0, 0.5, 2.0)];
    let fine_flux = [cons_filled(&alloc_f, 1.0, 0.5, 2.0)];

    reg.accumulate_coarse(&coarse_flux, &coarse_geo, 0, 1.0);
    reg.accumulate_fine(&fine_flux, &fine_geo, 0, 1.0, 2);

    for idx in [0usize, 1] {
        let dom = reg.domains[idx].as_ref().unwrap();
        let f = reg.faces[idx].as_ref().unwrap();
        for coord in dom.iter() {
            assert!(f.den.view().at(coord).abs() < 1e-14);
            assert!(f.mom[0].view().at(coord).abs() < 1e-14);
            assert!(f.nrg_field().unwrap().view().at(coord).abs() < 1e-14);
        }
    }
}

#[test]
fn apply_signs_and_volume_weighting() {
    let (reg, coarse_geo, _) = setup_1d();
    reg.zero();
    let lo = reg.faces[0].as_ref().unwrap();
    lo.den.view_mut().set([3], 0.1);
    let hi = reg.faces[1].as_ref().unwrap();
    hi.den.view_mut().set([7], 0.3);

    let alloc = Domain::new([Space {
        name: "i",
        lo: -2,
        hi: 12,
    }]);
    let cons = cons_filled(&alloc, 1.0, 0.0, 1.0);
    reg.apply(&cons, &coarse_geo);

    // dx = 0.1 -> inv_vol = 10; lo face corrects cell 2 with -R/V, hi corrects cell 7 with +R/V.
    assert!((*cons.den.view().at([2]) - 0.0).abs() < 1e-13);
    assert!((*cons.den.view().at([7]) - 4.0).abs() < 1e-13);
    // untouched elsewhere.
    assert!((*cons.den.view().at([5]) - 1.0).abs() < 1e-14);
}
