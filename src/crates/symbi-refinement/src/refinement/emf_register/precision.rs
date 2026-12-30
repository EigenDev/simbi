// =============================================================================
// precision.rs
//
// exercise the CT interface kernels in the field precision. a single edge impulse
// fixes both the fine-face averages and the curl on the adjacent coarse face.
//
// usage:
//  cargo test -p symbi-refinement --lib emf_register::precision
// =============================================================================

use super::*;
use crate::refinement::transfer::{prolong_face_field, restrict_bface};
use symbi_xpu::HostMemory;

fn cube<const D: usize>(lo: isize, hi: isize) -> Domain<D> {
    Domain::new(std::array::from_fn(|dd| Space {
        name: axis_name(dd),
        lo,
        hi,
    }))
}

fn edges<const D: usize, Sc: Scalar + OrderedNumeric>() -> EfieldFields<D, HostMemory, Sc> {
    EfieldFields {
        e: std::array::from_fn(|_| Field::zeros(&cube(0, 13)).unwrap()),
    }
}

fn faces<Sc: Scalar + OrderedNumeric>() -> BfaceFields<2, HostMemory, Sc> {
    BfaceFields {
        b: std::array::from_fn(|_| Field::zeros(&cube(0, 13)).unwrap()),
    }
}

fn check_corner<Sc: Scalar + OrderedNumeric>() {
    let coverage = cube(2, 4);
    let interior = cube(0, 6);
    let register = EmfRegister::<2, HostMemory, Sc>::new(&coverage, &interior).unwrap();
    let electric = edges::<2, Sc>();
    register.zero();
    electric[0].view_mut().set([2, 3], Sc::ONE);
    register.accumulate_coarse(&electric, 0.25);
    for value in [3.0, 1.0] {
        electric[0].view_mut().set([4, 6], Sc::from_f64(value));
        register.accumulate_fine(&electric, 0.125);
    }
    let (slab, _) = register.slab_of(2, 0, 0).unwrap();
    assert_eq!(*slab.at([2, 3]), Sc::from_f64(0.25));

    // the fine curl of the mismatch lives on two x-faces and one y-face.
    // averaging gives -1 and +1 in x and -2 in y for inverse spacings 8 and 4.
    let fine = faces::<Sc>();
    fine[0].view_mut().set([4, 5], Sc::from_f64(-2.0));
    fine[0].view_mut().set([4, 6], Sc::from_f64(2.0));
    fine[1].view_mut().set([4, 6], Sc::from_f64(-4.0));
    let coarse = faces::<Sc>();
    restrict_bface(&fine, &coarse, &coverage);
    assert_eq!(*coarse[0].at([2, 2]), -Sc::ONE);
    assert_eq!(*coarse[0].at([2, 3]), Sc::ONE);
    assert_eq!(*coarse[1].at([2, 3]), Sc::from_f64(-2.0));
    assert_eq!(*coarse[1].at([1, 3]), Sc::ZERO);
    register.apply(&coarse, &[8.0, 4.0]);
    assert_eq!(*coarse[1].at([1, 3]), Sc::from_f64(2.0));
    for [ii, jj] in interior.iter() {
        let x = *coarse[0].at([ii + 1, jj]) - *coarse[0].at([ii, jj]);
        let y = *coarse[1].at([ii, jj + 1]) - *coarse[1].at([ii, jj]);
        assert_eq!(x + x + y, Sc::ZERO, "cell {ii} {jj}");
    }
    register.zero();
    assert_eq!(*slab.at([2, 3]), Sc::ZERO);
}

fn check_edge<Sc: Scalar + OrderedNumeric>() {
    let reg = EmfRegister::<3, HostMemory, Sc>::new(&cube(2, 4), &cube(0, 6)).unwrap();
    let electric = edges::<3, Sc>();
    reg.zero();
    electric[2].view_mut().set([2, 3, 2], Sc::ONE);
    reg.accumulate_coarse(&electric, 0.25);
    for (low, high) in [(2.0, 4.0), (0.0, 2.0)] {
        electric[2].view_mut().set([4, 6, 4], Sc::from_f64(low));
        electric[2].view_mut().set([4, 6, 5], Sc::from_f64(high));
        reg.accumulate_fine(&electric, 0.125);
    }
    let (slab, _) = reg.slab_of(2, 0, 0).unwrap();
    assert_eq!(*slab.at([2, 3, 2]), Sc::from_f64(0.25));
    assert_eq!(*slab.at([2, 3, 3]), Sc::ZERO);
}

fn check_prolongation<Sc: Scalar + OrderedNumeric>() {
    let old = faces::<Sc>();
    let new = faces::<Sc>();
    let fine = faces::<Sc>();
    let region = cube(4, 9);
    for dd in 0..2 {
        let base = Sc::from_f64([1.0, -2.0][dd]);
        for coord in old[dd].domain().iter() {
            old[dd].view_mut().set(coord, base);
            new[dd].view_mut().set(coord, base * Sc::from_f64(5.0));
        }
        prolong_face_field(dd, &old.b, &new.b, &fine[dd], &region, 0.25);
        for coord in region.iter() {
            assert_eq!(*fine[dd].at(coord), base + base);
        }
    }
}

#[test]
fn corner_reflux_cancels_restricted_divergence() {
    check_corner::<f32>();
    check_corner::<f64>();
}

#[test]
fn edge_reflux_averages_both_subedges_and_substeps() {
    check_edge::<f32>();
    check_edge::<f64>();
}

#[test]
fn coarse_face_interpolation_respects_the_stage_time() {
    check_prolongation::<f32>();
    check_prolongation::<f64>();
}
