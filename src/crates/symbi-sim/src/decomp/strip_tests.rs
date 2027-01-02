// =============================================================================
// strip_tests.rs
//
// check strip indexing, scalar widths and buffer capacity.
//
// usage:
//   cargo test -p symbi-sim --lib decomp::strip_tests
// =============================================================================

// the device strip copy gathers and scatters by element offset: the offsets of a strip are
// the ones a host view addresses, in a field of either width, and they stay inside the field
#[test]
fn strip_offsets_address_the_cells_a_view_addresses_in_either_width() {
    use symbi_algebra::{Domain, Space};
    use symbi_grid::Field;
    use symbi_xpu::HostMemory;
    // a 7 by 5 field with two ghost layers, addressed from (-2, -2)
    let domain = Domain::<2>::new([
        Space {
            name: "x",
            lo: -2,
            hi: 9,
        },
        Space {
            name: "y",
            lo: -2,
            hi: 7,
        },
    ]);
    // the two-deep ghost strip above the interior along x, over the interior rows, and the
    // interior strip that fills it
    let ghost = Domain::<2>::new([
        Space {
            name: "x",
            lo: 7,
            hi: 9,
        },
        Space {
            name: "y",
            lo: 0,
            hi: 5,
        },
    ]);
    let interior = Domain::<2>::new([
        Space {
            name: "x",
            lo: 0,
            hi: 2,
        },
        Space {
            name: "y",
            lo: 0,
            hi: 5,
        },
    ]);
    macro_rules! of_width {
        ($s:ty) => {{
            let field = Field::<$s, 2, HostMemory>::zeros(&domain).expect("a host field");
            for (ordinal, cell) in domain.iter().enumerate() {
                *field.view_mut().at_mut(cell) = ordinal as $s;
            }
            for region in [&ghost, &interior] {
                let offsets: Vec<u32> = super::strip_offsets("source", &domain, region).collect();
                assert_eq!(offsets.len(), region.volume());
                for (cell, offset) in region.iter().zip(&offsets) {
                    assert!((*offset as usize) < domain.volume(), "offset {offset} of {cell:?} lies past the field's {} elements", domain.volume());
                    // the element at the offset is the element the view holds for the cell
                    // safety: the test offsets are drawn from the live host field domain and reads
                    // precede the transfer.
                    let stored = unsafe { *field.as_ptr().add(*offset as usize) };
                    assert_eq!(stored, *field.view().at(cell), "offset {offset} of {cell:?}");
                }
                let mut distinct = offsets.clone();
                distinct.sort_unstable();
                distinct.dedup();
                assert_eq!(distinct.len(), offsets.len(), "two cells of a strip share an offset");
            }
            // the scatter a strip copy performs, on the host: the ghost strip takes the interior strip
            let from: Vec<u32> = super::strip_offsets("source", &domain, &interior).collect();
            let to: Vec<u32> = super::strip_offsets("destination", &domain, &ghost).collect();
            let base = field.as_ptr() as *mut $s;
            for (from, to) in from.iter().zip(&to) {
                // safety: each pair indexes the host fixture's allocation and the serial loop owns
                // all writes.
                unsafe { *base.add(*to as usize) = *base.add(*from as usize) };
            }
            for (source, target) in interior.iter().zip(ghost.iter()) {
                assert_eq!(*field.view().at(target), *field.view().at(source));
            }
        }};
    }
    of_width!(f32);
    of_width!(f64);
}

#[test]
#[should_panic(expected = "lies outside its field's domain")]
fn strip_offsets_refuse_a_region_past_the_field() {
    use symbi_algebra::{Domain, Space};
    let domain = Domain::<2>::new([
        Space {
            name: "x",
            lo: -2,
            hi: 9,
        },
        Space {
            name: "y",
            lo: -2,
            hi: 7,
        },
    ]);
    let past = Domain::<2>::new([
        Space {
            name: "x",
            lo: 8,
            hi: 10,
        },
        Space {
            name: "y",
            lo: 0,
            hi: 5,
        },
    ]);
    let _ = super::strip_offsets("destination", &domain, &past).count();
}

#[test]
fn the_strip_copy_kernel_takes_its_element_type_from_the_fields_width() {
    let (wide, wide_key) = super::halo_copy_kernel(8);
    // the double-precision text and key are the ones the transport has always compiled
    assert_eq!(&*wide, super::HALO_COPY_KERNEL);
    assert_eq!(wide_key, "decomp/halo_copy");
    assert!(
        wide.contains("const double* src")
            && wide.contains("double* dst")
            && !wide.contains("float")
    );
    let (narrow, narrow_key) = super::halo_copy_kernel(4);
    assert_ne!(narrow_key, wide_key, "the two widths share a cache key");
    assert!(
        narrow.contains("const float* src")
            && narrow.contains("float* dst")
            && !narrow.contains("double")
    );
    // the element type is the only difference between the two texts
    assert_eq!(narrow.replace("float", "double"), &*wide);
}

#[test]
#[should_panic(expected = "moves 4- and 8-byte elements")]
fn the_strip_copy_kernel_refuses_another_width() {
    let _ = super::halo_copy_kernel(2);
}

#[test]
fn the_strip_gather_and_scatter_take_their_element_type_and_cache_key_from_the_fields_width() {
    let [
        (wide_gather, wide_gather_key),
        (wide_scatter, wide_scatter_key),
    ] = super::strip_kernels(8);
    // the double-precision texts and keys are the ones the transports have always compiled
    assert_eq!(
        (&*wide_gather, wide_gather_key),
        (super::HALO_GATHER_KERNEL, "decomp/halo_gather")
    );
    assert_eq!(
        (&*wide_scatter, wide_scatter_key),
        (super::HALO_SCATTER_KERNEL, "decomp/halo_scatter")
    );
    assert!(
        wide_gather.contains("const double* src, double* buf")
            && wide_scatter.contains("double* dst, const double* buf")
    );
    let [
        (narrow_gather, narrow_gather_key),
        (narrow_scatter, narrow_scatter_key),
    ] = super::strip_kernels(4);
    let keys = [
        wide_gather_key,
        wide_scatter_key,
        narrow_gather_key,
        narrow_scatter_key,
    ];
    assert!(
        (0..4).all(|ii| (ii + 1..4).all(|jj| keys[ii] != keys[jj])),
        "two strip kernels share a cache key: {keys:?}"
    );
    assert!(
        narrow_gather.contains("const float* src, float* buf") && !narrow_gather.contains("double")
    );
    assert!(
        narrow_scatter.contains("float* dst, const float* buf")
            && !narrow_scatter.contains("double")
    );
    // the element type is the only difference between the texts of the two widths
    assert_eq!(narrow_gather.replace("float", "double"), &*wide_gather);
    assert_eq!(narrow_scatter.replace("float", "double"), &*wide_scatter);
}

#[test]
#[should_panic(expected = "move 4- and 8-byte elements")]
fn the_strip_gather_and_scatter_refuse_another_width() {
    let _ = super::strip_kernels(16);
}

#[test]
fn a_pooled_strip_buffer_serves_the_strips_its_bytes_hold() {
    // a buffer allocated for 100 single-precision cells: 100 offsets, 400 bytes
    assert!(super::strip_pool_serves(100, 400, 100, 4));
    assert!(super::strip_pool_serves(100, 400, 40, 8));
    // the same cell count in double precision needs twice the bytes
    assert!(!super::strip_pool_serves(100, 400, 100, 8));
    assert!(!super::strip_pool_serves(100, 400, 51, 8));
    // a strip of more cells than the offsets hold is refused whatever the bytes
    assert!(!super::strip_pool_serves(100, 1600, 101, 4));
    // a double-precision buffer keeps serving double-precision strips of its own size, and
    // single-precision strips up to its cell count
    assert!(
        super::strip_pool_serves(100, 800, 100, 8) && super::strip_pool_serves(100, 800, 100, 4)
    );
}
