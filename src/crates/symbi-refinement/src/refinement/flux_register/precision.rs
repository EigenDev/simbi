// =============================================================================
// precision.rs
//
// exercise one local interface and the same transfer split at a tile cut.
// each conserved component carries a distinct flux through both half steps.
//
// usage:
//  cargo test -p symbi-refinement --lib flux_register::precision
// =============================================================================

use super::*;
use symbi_xpu::HostMemory;

type Gas<Sc> = ConsFieldsGeneric<2, 3, HostMemory, Sc>;
type Magnetic<Sc> = BfluxFields<2, 3, HostMemory, Sc>;
type Register<Sc> = FluxRegister<2, 3, HostMemory, Sc>;

fn square(lo: isize, hi: isize) -> Domain<2> {
    Domain::new(std::array::from_fn(|dd| Space {
        name: axis_name(dd),
        lo,
        hi,
    }))
}

fn gas<Sc: Scalar + OrderedNumeric>() -> Gas<Sc> {
    let domain = square(0, 12);
    let mut fields = Gas::zeros(&domain).unwrap();
    fields.alloc_chi(&domain).unwrap();
    fields
}

fn magnetic<Sc: Scalar + OrderedNumeric>() -> Magnetic<Sc> {
    BfluxFields {
        f: std::array::from_fn(|_| Field::zeros(&square(0, 12)).unwrap()),
    }
}

fn set_face<Sc: Scalar + OrderedNumeric>(
    fluid: &Gas<Sc>,
    field: &Magnetic<Sc>,
    at: [isize; 2],
    value: f64,
) {
    let components = [
        &fluid.den,
        &fluid.mom[0],
        &fluid.mom[1],
        &fluid.mom[2],
        fluid.nrg_field().unwrap(),
        fluid.chi_field().unwrap(),
        &field.f[2],
    ];
    for (ii, component) in components.iter().enumerate() {
        component
            .view_mut()
            .set(at, Sc::from_f64(value * (ii + 1) as f64));
    }
}

fn check_partition<Sc: Scalar + OrderedNumeric>() {
    let patch = square(2, 4);
    let cut = [[true, false], [false, false]];
    let local = Register::<Sc>::new(&patch, &square(0, 6), true, true, 1).unwrap();
    let sending = Register::<Sc>::new(&patch, &patch, true, true, 1)
        .unwrap()
        .with_contributing_faces(&patch, cut, true, true, 1)
        .unwrap();
    let receiving = Register::<Sc>::receiving_on(&patch, cut, true, true, 1).unwrap();
    let flux = [gas::<Sc>(), gas()];
    let field = [magnetic::<Sc>(), magnetic()];
    let spacing = [0.5, 0.25];
    set_face(&flux[0], &field[0], [2, 3], 1.0);
    for reg in [&local, &receiving] {
        reg.zero_uniform();
        reg.accumulate_coarse_uniform(&flux, &spacing, 0, 0.5);
        reg.accumulate_coarse_uniform_oop(&field, &spacing, 0, 0.5);
    }
    for (low, high) in [(2.0, 4.0), (1.0, 5.0)] {
        set_face(&flux[0], &field[0], [4, 6], low);
        set_face(&flux[0], &field[0], [4, 7], high);
        sending.zero_contributions();
        for reg in [&local, &sending] {
            reg.accumulate_fine_uniform(&flux, &[0.25, 0.125], 0, 0.25);
            reg.accumulate_fine_uniform_oop(&field, &[0.25, 0.125], 0, 0.25);
        }
        let outgoing = sending.contributing();
        let incoming = receiving.inboxes();
        assert_eq!((outgoing.len(), incoming.len()), (1, 1));
        let (face, data, slab) = &outgoing[0];
        let (target, inbox, _) = &incoming[0];
        assert_eq!((*face, *target, data.len(), inbox.len()), (0, 0, 8, 8));
        assert_eq!(*data[7].at([2, 3]), Sc::from_f64(0.03125));
        for (src, dest) in data.iter().zip(inbox) {
            for coord in slab.iter() {
                dest.view_mut().set(coord, *src.at(coord));
            }
        }
        receiving.fold_inboxes();
        assert!(inbox.iter().all(|part| *part.at([2, 3]) == Sc::ZERO));
    }
    // fine minus coarse transport is 3/8 - 1/8. the low cell loses
    // twice the component's scale after division by its volume of 1/8.
    for reg in [&local, &receiving] {
        let updated = gas::<Sc>();
        let cell = BcellFields {
            b: magnetic::<Sc>().f,
        };
        reg.apply_uniform(&updated, &spacing);
        reg.apply_uniform_oop(&cell, &spacing);
        let components = [
            &updated.den,
            &updated.mom[0],
            &updated.mom[1],
            &updated.mom[2],
            updated.nrg_field().unwrap(),
            updated.chi_field().unwrap(),
            &cell.b[2],
        ];
        for (ii, component) in components.iter().enumerate() {
            for coord in square(0, 6).iter() {
                let value = if coord == [1, 3] {
                    -2.0 * (ii + 1) as f64
                } else {
                    0.0
                };
                assert_eq!(
                    *component.at(coord),
                    Sc::from_f64(value),
                    "component {ii} at {coord:?}"
                );
            }
        }
    }
}

#[test]
fn the_gas_dye_and_transverse_field_share_one_reflux_weight() {
    check_partition::<f32>();
    check_partition::<f64>();
}
