// =============================================================================
// cut_trace.rs
//
// what one tile holds about the first-order flux correction of its last stage,
// in text a second process can compare: the troubled cells of its interior and,
// for every face it shares with a neighboring tile where the cell on either
// side is troubled, the two flags and the flux through the face.
// - a cell is named by its index in the whole grid
// - a face is named by its axis and the whole-grid index of the cell above it,
//   so the two tiles that share a face give it one name
// - `own` is the flag of this tile's interior cell at the face, `ghost` the
//   flag this tile holds in its ghost cell across the face: the neighbor's
//   `own`, once the flags have crossed the cut
// - `flux` is the bits of every component of the flux the tile applied through
//   the face, `high_order` the bits of the high-order flux it saved there
// a face on the whole grid's own boundary, a periodic one included, is left out.
// the fields are read through the host view, so the tile's fields live in host
// memory.
//
// usage:
//  for line in troubled_cut_trace(&store, offset, whole_cells) { ... }
// =============================================================================
use crate::state::FieldStore;
use symbi_xpu::MemorySpace;

/// the trace lines of one tile whose first interior cell sits at `offset` in a grid of `cells`
pub fn troubled_cut_trace<const D: usize, const DOF: usize, M, Sc>(store: &FieldStore<D, DOF, M, Sc>, offset: [isize; D], cells: [usize; D]) -> Vec<String>
where
    M: MemorySpace,
    Sc: symbi_carrier::Scalar + symbi_algebra::OrderedNumeric + Default + Copy + Into<f64>,
{
    let interior = &store.geom.interior;
    let flag = |c: [isize; D]| -> bool { (*store.workspace.fofc_flag.view().at(c)).into() != 0.0 };
    let global = |c: [isize; D]| -> String {
        (0..D).map(|ax| (c[ax] - interior.spaces[ax].lo + offset[ax]).to_string()).collect::<Vec<_>>().join(",")
    };
    let mut lines = Vec::new();
    for c in interior.iter() {
        if flag(c) {
            lines.push(format!("cell at={}", global(c)));
        }
    }
    for ax in 0..D {
        let (lo, hi) = (interior.spaces[ax].lo, interior.spaces[ax].hi);
        let shared_below = offset[ax] > 0;
        let shared_above = offset[ax] + (hi - lo) < cells[ax] as isize;
        let bits = |high_order: bool, c: [isize; D]| -> String {
            let flux = if high_order { &store.workspace.flux_ho[ax] } else { &store.fields.flux[ax] };
            let mut fields = vec![&flux.den];
            fields.extend(flux.nrg_field());
            fields.extend(flux.mom.iter());
            fields.into_iter().map(|field| format!("{:016x}", (*field.view().at(c)).into().to_bits())).collect::<Vec<_>>().join(".")
        };
        for c in interior.iter() {
            let step = |by: isize| -> [isize; D] { std::array::from_fn(|d| c[d] + if d == ax { by } else { 0 }) };
            // the cell above the face indexes the face's flux
            let faces = [(shared_below && c[ax] == lo, "lower", step(-1), c), (shared_above && c[ax] == hi - 1, "upper", step(1), step(1))];
            for (shared, side, across, above) in faces {
                let (own, ghost) = (flag(c), flag(across));
                if shared && (own || ghost) {
                    lines.push(format!(
                        "face axis={ax} at={} side={side} own={} ghost={} flux={} high_order={}",
                        global(above),
                        u8::from(own),
                        u8::from(ghost),
                        bits(false, above),
                        bits(true, above)
                    ));
                }
            }
        }
    }
    lines
}
