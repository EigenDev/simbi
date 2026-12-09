// =============================================================================
// axis_ring.rs
//
// the shared axis edges of a 3D curvilinear grid whose coordinate axis lies on
// the grid: the spherical poles (theta = 0, theta = pi) and the cylindrical
// R = 0 line. every azimuthal copy of an edge lying on the axis is one physical
// segment, so the constrained-transport curl preserves the discrete magnetic
// flux of the cells that touch the axis only when all copies carry one EMF:
// summed over such a cell's faces, the curl leaves dl (E_k+1 - E_k) from the
// two copies bounding its zero-area axis face.
//
// each ring (one pole, one index along the axis) is reconciled to the
// sector-weighted quadrature of its copies around the axis,
//   E = sum_k w_k E_k / sum_k w_k,  w_k = (dphi_{k-1} + dphi_k) / 2,
// with k running over the distinct copies in ascending azimuth. the copy at phi_k serves the two cells beside it, so w_k is its
// share of the ring; on uniform azimuthal spacing every w_k is dphi. the value is
// written to every copy, the closing copy at phi = 2 pi included.
//
// the sum runs in ascending azimuth whatever the partition, so a grid cut
// through its azimuth reconciles bit for bit as the undivided grid does: the
// tiles hand their owned copies (a copy is owned by the tile owning the cell on
// its +phi side) to one assembly that matches them by position.
//
// the theta face on a spherical pole has zero area: the curl carries no flux
// through it and holds its stored value, while the polar flux reads that value
// as its normal field and the face-to-cell average reads it into the ring of
// cells beside the pole. the field across a smooth axis is one cartesian vector
// (B_x, B_y) at each radius, whose azimuthal component around the axis is
//   B_phi(phi) = -B_x sin(phi) + B_y cos(phi),
// its first azimuthal harmonic. each ring of pole faces is therefore derived
// from the azimuthal faces of positive area of the cells beside the pole, at the
// same radial cell: the weighted least-squares fit of
//   B_phi(phi_k) = c - B_x sin(phi_k) + B_y cos(phi_k)
// over the distinct azimuthal faces phi_k of the ring with the sector weights
// w_k of the edge reconciliation, and on the pole face of the cell centered at
// phi_c
//   B_theta = +(B_x cos(phi_c) + B_y sin(phi_c)) at theta = 0,
//   B_theta = -(B_x cos(phi_c) + B_y sin(phi_c)) at theta = pi,
// since theta_hat is (cos(phi), sin(phi), 0) at the north pole and its reverse at
// the south. the constant c takes the part of B_phi an axial current carries.
// on equal azimuthal widths with four or more cells the fit is the discrete
// Fourier coefficient, B_x = -(2/N) sum_k B_phi sin(phi_k) and B_y = (2/N) sum_k
// B_phi cos(phi_k), and the gradient of the field across the axis, which enters
// B_phi in the harmonics 0 and 2, leaves it unchanged: the pole face is second
// order in the distance r sin(dtheta / 2) of the ring's faces from the axis.
//
// usage:
//   let rings = axis_rings(store);            // the rings this tile touches
//   derive_whole_pole_faces(store);           // the pole faces of a tile holding its rings whole
//   derive_pole_faces_across(&stores);        // of tiles sharing rings cut through the azimuth
//   reconcile_whole_rings(store);             // a tile holding every copy of its rings
//   let reconciled = reconcile_across(&stores); // tiles sharing rings cut through the azimuth
//   fold_stage_curl_through_mark(store, kernels, args, &reconciled, hook);
//   restore_rings_from(store, &efield_ho);    // keep the reconciled ring through a redo
// =============================================================================

use std::collections::BTreeMap;

use symbi_algebra::OrderedNumeric;
use symbi_carrier::Scalar;
use symbi_geometry::Geometry;
use symbi_xpu::MemorySpace;

use crate::state::{EfieldFields, FieldStore, Loc};

/// one ring of axis edges on a tile: the copies of the edges along the axis at one pole, over this
/// tile's cells along the axis and around it
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AxisRing {
    /// the edge-EMF slot of the edges lying along the axis
    pub slot: usize,
    /// the grid axis normal to the zero-area face on the axis, and that face's local index
    pub pole_axis: usize,
    pub pole_face: isize,
    /// which end of the pole axis the ring lies at, 0 low and 1 high
    pub pole_side: u8,
    /// the azimuthal grid axis and this tile's local cells on it
    pub ring_axis: usize,
    pub ring_cells: (isize, isize),
    /// the grid axis running along the coordinate axis and this tile's local cells on it
    pub along_axis: usize,
    pub along_cells: (isize, isize),
}

thread_local! {
    // the scans of a store for its rings, and the issues of a reconciliation's evidence, the
    // thread has entered
    static RING_OPERATIONS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// the ring operations the calling thread has entered. every reconciliation, every assembly
/// entry list and every ring query opens with one scan of its store, and each scan counts one,
/// as does each issue of a reconciliation's evidence; the stage of a store without a staggered
/// field enters none
pub fn ring_operations() -> u64 {
    RING_OPERATIONS.with(std::cell::Cell::get)
}

/// the evidence a stage's curl consumes on stores that share an axis ring: every ring those
/// stores touch holds one reconciled edge field on all its copies. a reconciliation across the
/// stores returns it, and the stage that reconciled hands it to the curl of each store it names.
/// it names each store with the edge field it reconciled there, by the count of edge fields the
/// store's stages have produced: a stage that produces a new edge field on a store leaves the
/// evidence of an earlier one behind. the fields are private to this crate, so a caller outside
/// it holds one only from a reconciliation:
///
/// ```compile_fail
/// let forged = symbi_sim::axis_ring::RingsReconciled { stores: Vec::new() };
/// ```
#[derive(Debug)]
pub struct RingsReconciled {
    /// each store by its address, with its count of edge fields produced as the rings were
    /// reconciled
    stores: Vec<(usize, u64)>,
}

impl RingsReconciled {
    /// the evidence for `stores`, whose rings the caller has just reconciled
    pub(crate) fn of<const D: usize, const DOF: usize, Mem, Sc>(stores: &[&FieldStore<D, DOF, Mem, Sc>]) -> Self
    where
        Mem: symbi_xpu::MemoryStorage,
        Sc: Scalar + OrderedNumeric,
    {
        RING_OPERATIONS.with(|count| count.set(count.get() + 1));
        Self { stores: stores.iter().map(|store| (*store as *const FieldStore<D, DOF, Mem, Sc> as usize, edge_fields_produced(store))).collect() }
    }

    /// whether the reconciliation ran over `store` on the edge field it holds
    pub fn covers<const D: usize, const DOF: usize, Mem, Sc>(&self, store: &FieldStore<D, DOF, Mem, Sc>) -> bool
    where
        Mem: symbi_xpu::MemoryStorage,
        Sc: Scalar + OrderedNumeric,
    {
        self.stores.contains(&(store as *const FieldStore<D, DOF, Mem, Sc> as usize, edge_fields_produced(store)))
    }
}

/// the count of edge electric fields the stages folded over `store` have produced
fn edge_fields_produced<const D: usize, const DOF: usize, Mem, Sc>(store: &FieldStore<D, DOF, Mem, Sc>) -> u64
where
    Mem: symbi_xpu::MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    store.workspace.edge_fields_produced.load(std::sync::atomic::Ordering::Relaxed)
}

/// the rings of axis edges a tile touches: none unless the grid is a 3D spherical or cylindrical
/// grid carrying a staggered field whose interior reaches a pole or the R = 0 line
pub fn axis_rings<const D: usize, const DOF: usize, Mem, Sc>(store: &FieldStore<D, DOF, Mem, Sc>) -> Vec<AxisRing>
where
    Mem: symbi_xpu::MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    RING_OPERATIONS.with(|count| count.set(count.get() + 1));
    let g = &store.geom;
    if D != 3 || store.fields.mhd.is_none() || (0..D).any(|ax| g.axes[ax] != ax) {
        return Vec::new();
    }
    // (pole axis, azimuthal axis, axis-running axis): theta, phi, r on the sphere; R, phi, z on
    // the cylinder, where only the low R face can lie on the axis
    let (pole_axis, ring_axis, along_axis, sides): (usize, usize, usize, &[u8]) = match g.coords {
        Geometry::Spherical => (1, 2, 0, &[0, 1]),
        Geometry::Cylindrical => (0, 1, 2, &[0]),
        _ => return Vec::new(),
    };
    let int = &g.interior;
    let ring_cells = (int.spaces[ring_axis].lo, int.spaces[ring_axis].hi);
    let along_cells = (int.spaces[along_axis].lo, int.spaces[along_axis].hi);
    sides
        .iter()
        .filter_map(|&side| {
            let pole_face = if side == 0 { int.spaces[pole_axis].lo } else { int.spaces[pole_axis].hi };
            let mut idx = [0isize; D];
            idx[pole_axis] = pole_face;
            idx[ring_axis] = ring_cells.0;
            idx[along_axis] = along_cells.0;
            let loc: [Loc; D] = std::array::from_fn(|ax| if ax == pole_axis { Loc::Face } else { Loc::Center });
            let x = g.stagger_coord(idx, loc)[pole_axis];
            // the axis is detected on the face position itself: a polar bound computed as pi
            // carries sin(theta) at roundoff
            let on_axis = match g.coords {
                Geometry::Spherical => x.sin() * x.sin() < 1.0e-18,
                _ => x * x < 1.0e-24,
            };
            on_axis.then_some(AxisRing {
                slot: along_axis,
                pole_axis,
                pole_face,
                pole_side: side,
                ring_axis,
                ring_cells,
                along_axis,
                along_cells,
            })
        })
        .collect()
}

/// the reconciled EMF of one ring from its distinct copies in ascending global azimuthal order,
/// each given as (the width of the cell on its +phi side, its EMF)
pub fn ring_value(copies: &[(f64, f64)]) -> f64 {
    let n = copies.len();
    let mut num = 0.0;
    let mut den = 0.0;
    for kk in 0..n {
        let w = 0.5 * (copies[(kk + n - 1) % n].0 + copies[kk].0);
        num += w * copies[kk].1;
        den += w;
    }
    num / den
}

fn edge_index<const D: usize>(ring: &AxisRing, along: isize, k: isize) -> [isize; D] {
    let mut idx = [0isize; D];
    idx[ring.pole_axis] = ring.pole_face;
    idx[ring.along_axis] = along;
    idx[ring.ring_axis] = k;
    idx
}

/// the ring passes read and write the edge EMF from the host: host memory, or the unified and
/// managed device memory, after the device's queued kernels have landed their writes
fn require_host<Mem: MemorySpace>() {
    assert!(
        Mem::IS_HOST_ACCESSIBLE,
        "the shared axis-edge EMF is reconciled through host-accessible memory"
    );
    #[cfg(feature = "gpu")]
    if Mem::IS_DEVICE_ACCESSIBLE {
        symbi_xpu::ctx_sync();
    }
}

/// whether this tile holds every azimuthal copy of its rings: its azimuthal cells span 2 pi
fn holds_whole_ring<const D: usize, const DOF: usize, Mem, Sc>(store: &FieldStore<D, DOF, Mem, Sc>, ring: &AxisRing) -> bool
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    let span: f64 = (ring.ring_cells.0..ring.ring_cells.1)
        .map(|k| {
            let mut idx = [0isize; D];
            idx[ring.ring_axis] = k;
            store.geom.cell_width(idx, ring.ring_axis)
        })
        .sum();
    (span - std::f64::consts::TAU).abs() <= 1.0e-9 * std::f64::consts::TAU
}

/// whether the tile holds every copy of each axis ring it touches (true for a tile touching none)
pub fn holds_whole_rings<const D: usize, const DOF: usize, Mem, Sc>(store: &FieldStore<D, DOF, Mem, Sc>) -> bool
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    axis_rings(store).iter().all(|ring| holds_whole_ring(store, ring))
}

/// reconcile every ring of a tile that holds each ring whole: the undivided grid, or a tile cut
/// only along the axis or away from it. a tile holding part of a ring panics, since its copies
/// can only be reconciled together with the other tiles' (`reconcile_across`)
pub fn reconcile_whole_rings<const D: usize, const DOF: usize, Mem, Sc>(store: &FieldStore<D, DOF, Mem, Sc>)
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    let rings = axis_rings(store);
    if rings.is_empty() {
        return;
    }
    require_host::<Mem>();
    let mhd = store.fields.mhd.as_ref().expect("axis rings carry a staggered field");
    for ring in &rings {
        assert!(
            holds_whole_ring(store, ring),
            "a tile holding part of an axis ring reconciles it only across tiles; this driver \
             folds each tile's stage whole"
        );
        let e = &mhd.efield[ring.slot];
        for along in ring.along_cells.0..ring.along_cells.1 {
            let copies: Vec<(f64, f64)> = (ring.ring_cells.0..ring.ring_cells.1)
                .map(|k| {
                    let mut widx = [0isize; D];
                    widx[ring.ring_axis] = k;
                    (store.geom.cell_width(widx, ring.ring_axis), e.at(edge_index::<D>(ring, along, k)).to_f64())
                })
                .collect();
            let value = Sc::from_f64(ring_value(&copies));
            for k in ring.ring_cells.0..=ring.ring_cells.1 {
                e.set(edge_index::<D>(ring, along, k), value);
            }
        }
    }
}

/// a physical coordinate as an exact ordering key: a tile placed by its own origin and one placed
/// by an index offset put a shared position a few ulp apart, and 1e-9 separates every distinct
/// cell of any admitted grid
fn position_key(x: f64) -> i64 {
    (x * 1.0e9).round() as i64
}

/// reconcile the rings the tiles share, each ring assembled from the copies its tiles own (a copy
/// is owned by the tile owning the cell on its +phi side) in ascending azimuth and written to
/// every tile's copies, so the result is the undivided grid's bit for bit. rings and copies are
/// matched across tiles by position, which holds however a tile was placed on the grid. returns
/// the evidence the curl of each of these stores consumes
pub fn reconcile_across<const D: usize, const DOF: usize, Mem, Sc>(stores: &[&FieldStore<D, DOF, Mem, Sc>]) -> RingsReconciled
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    let per_tile: Vec<Vec<AxisRing>> = stores.iter().map(|s| axis_rings(*s)).collect();
    if per_tile.iter().all(Vec::is_empty) {
        return RingsReconciled::of(stores);
    }
    require_host::<Mem>();
    let along_key = |store: &FieldStore<D, DOF, Mem, Sc>, ring: &AxisRing, along: isize| {
        let mut idx = [0isize; D];
        idx[ring.along_axis] = along;
        (ring.pole_side, position_key(store.geom.cell_coord(idx)[ring.along_axis]))
    };
    // (pole side, position along the axis) -> azimuth of the copy -> (width, EMF)
    let mut rings: BTreeMap<(u8, i64), BTreeMap<i64, (f64, f64)>> = BTreeMap::new();
    for (store, tile_rings) in stores.iter().zip(&per_tile) {
        let mhd = store.fields.mhd.as_ref().expect("axis rings carry a staggered field");
        for ring in tile_rings {
            let e = &mhd.efield[ring.slot];
            for along in ring.along_cells.0..ring.along_cells.1 {
                let copies = rings.entry(along_key(store, ring, along)).or_default();
                for k in ring.ring_cells.0..ring.ring_cells.1 {
                    let mut idx = [0isize; D];
                    idx[ring.ring_axis] = k;
                    let azimuth = store.geom.stagger_coord(idx, [Loc::Face; D])[ring.ring_axis];
                    let copy = (store.geom.cell_width(idx, ring.ring_axis), e.at(edge_index::<D>(ring, along, k)).to_f64());
                    let previous = copies.insert(position_key(azimuth), copy);
                    assert!(previous.is_none(), "two tiles own one axis-edge copy at azimuth {azimuth}");
                }
            }
        }
    }
    let values: BTreeMap<(u8, i64), f64> = rings
        .into_iter()
        .map(|(key, copies)| {
            let ordered: Vec<(f64, f64)> = copies.into_values().collect();
            let span: f64 = ordered.iter().map(|c| c.0).sum();
            assert!(
                (span - std::f64::consts::TAU).abs() <= 1.0e-9 * std::f64::consts::TAU,
                "the tiles hold only part of the axis ring {key:?}: its copies span {span}"
            );
            (key, ring_value(&ordered))
        })
        .collect();
    for (store, tile_rings) in stores.iter().zip(&per_tile) {
        let mhd = store.fields.mhd.as_ref().expect("axis rings carry a staggered field");
        for ring in tile_rings {
            let e = &mhd.efield[ring.slot];
            for along in ring.along_cells.0..ring.along_cells.1 {
                let value = Sc::from_f64(values[&along_key(store, ring, along)]);
                for k in ring.ring_cells.0..=ring.ring_cells.1 {
                    e.set(edge_index::<D>(ring, along, k), value);
                }
            }
        }
    }
    RingsReconciled::of(stores)
}

/// write every ring copy of `src` into the live edge EMF: a redo that recomputes the stage EMF
/// keeps the reconciled axis value the stage accepted
pub fn restore_rings_from<const D: usize, const DOF: usize, Mem, Sc>(store: &FieldStore<D, DOF, Mem, Sc>, src: &EfieldFields<D, Mem, Sc>)
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    let rings = axis_rings(store);
    if rings.is_empty() {
        return;
    }
    require_host::<Mem>();
    let mhd = store.fields.mhd.as_ref().expect("axis rings carry a staggered field");
    for ring in &rings {
        for along in ring.along_cells.0..ring.along_cells.1 {
            for k in ring.ring_cells.0..=ring.ring_cells.1 {
                let idx = edge_index::<D>(ring, along, k);
                mhd.efield[ring.slot].set(idx, *src[ring.slot].at(idx));
            }
        }
    }
}

/// the length of the global ring vector over a grid of `n_cells`: both pole sides, every cell
/// along the axis, every azimuthal copy
pub fn ring_vector_len<const D: usize>(n_cells: [usize; D], coords: Geometry) -> u64 {
    match coords {
        Geometry::Spherical if D == 3 => (2 * n_cells[0] * n_cells[2]) as u64,
        Geometry::Cylindrical if D == 3 => (2 * n_cells[2] * n_cells[1]) as u64,
        _ => 0,
    }
}

fn ring_vector_index<const D: usize>(n_cells: [usize; D], ring: &AxisRing, along: isize, k: isize) -> u64 {
    let n_along = n_cells[ring.along_axis] as u64;
    let n_ring = n_cells[ring.ring_axis] as u64;
    (u64::from(ring.pole_side) * n_along + along as u64) * n_ring + k as u64
}

/// this tile's owned axis-edge copies as (global index, EMF bits) entries of the global ring
/// vector over `n_cells`, for tiles placed on the whole grid by an index offset: every tile that
/// owns a copy supplies it, and no two tiles supply one
pub fn ring_entries<const D: usize, const DOF: usize, Mem, Sc>(store: &FieldStore<D, DOF, Mem, Sc>, n_cells: [usize; D]) -> Vec<(u64, u64)>
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    let rings = axis_rings(store);
    if rings.is_empty() {
        return Vec::new();
    }
    require_host::<Mem>();
    let mhd = store.fields.mhd.as_ref().expect("axis rings carry a staggered field");
    let off = store.geom.index_offset;
    let mut entries = Vec::new();
    for ring in &rings {
        let e = &mhd.efield[ring.slot];
        for along in ring.along_cells.0..ring.along_cells.1 {
            for k in ring.ring_cells.0..ring.ring_cells.1 {
                let index = ring_vector_index(n_cells, ring, along + off[ring.along_axis], k + off[ring.ring_axis]);
                entries.push((index, e.at(edge_index::<D>(ring, along, k)).to_f64().to_bits()));
            }
        }
    }
    entries
}

/// write each of this tile's rings its reconciled EMF from the assembled global ring vector: the
/// copies in ascending global azimuth with the widths of the whole grid's map, so every tile
/// holding a copy computes the undivided grid's value bit for bit
fn apply_assembled<const D: usize, const DOF: usize, Mem, Sc>(store: &FieldStore<D, DOF, Mem, Sc>, n_cells: [usize; D], assembled: &[u64], absent: u64)
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    let rings = axis_rings(store);
    if rings.is_empty() {
        return;
    }
    require_host::<Mem>();
    let mhd = store.fields.mhd.as_ref().expect("axis rings carry a staggered field");
    let off = store.geom.index_offset;
    for ring in &rings {
        let e = &mhd.efield[ring.slot];
        let n_ring = n_cells[ring.ring_axis] as isize;
        for along in ring.along_cells.0..ring.along_cells.1 {
            let copies: Vec<(f64, f64)> = (0..n_ring)
                .map(|kg| {
                    let bits = assembled[ring_vector_index(n_cells, ring, along + off[ring.along_axis], kg) as usize];
                    assert!(bits != absent, "no worker supplied the axis-edge copy {kg} of a ring this tile holds");
                    let mut widx = [0isize; D];
                    widx[ring.ring_axis] = kg - off[ring.ring_axis];
                    (store.geom.cell_width(widx, ring.ring_axis), f64::from_bits(bits))
                })
                .collect();
            let value = Sc::from_f64(ring_value(&copies));
            for k in ring.ring_cells.0..=ring.ring_cells.1 {
                e.set(edge_index::<D>(ring, along, k), value);
            }
        }
    }
}

/// reconcile the rings of a worker's tiles from the assembled global ring vector, every tile
/// writing each of its rings the undivided grid's value. returns the evidence the curl of each
/// of these stores consumes
pub fn reconcile_from_assembly<const D: usize, const DOF: usize, Mem, Sc>(stores: &[&FieldStore<D, DOF, Mem, Sc>], n_cells: [usize; D], assembled: &[u64], absent: u64) -> RingsReconciled
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    for store in stores {
        apply_assembled(store, n_cells, assembled, absent);
    }
    RingsReconciled::of(stores)
}

/// the transverse cartesian field (B_x, B_y) across the polar axis from the azimuthal component
/// around one ring: the weighted least-squares fit of B_phi = c - B_x sin(phi) + B_y cos(phi) to
/// the ring's distinct azimuthal faces in ascending azimuth, each given as (its azimuth, the
/// width of the cell on its +phi side, its B_phi). the weight of a face is the mean width of the
/// two cells beside it. exact on any field of that form on any azimuthal spacing with three or
/// more faces
pub fn transverse_field(faces: &[(f64, f64, f64)]) -> (f64, f64) {
    let n = faces.len();
    assert!(n >= 3, "the transverse field across the axis is fit to three or more azimuthal faces; the ring holds {n}");
    // the normal equations of the basis (1, sin, cos), accumulated in ascending azimuth
    let mut a = [[0.0f64; 4]; 3];
    for kk in 0..n {
        let w = 0.5 * (faces[(kk + n - 1) % n].1 + faces[kk].1);
        let (sin, cos) = faces[kk].0.sin_cos();
        let basis = [1.0, sin, cos];
        for ii in 0..3 {
            for jj in 0..3 {
                a[ii][jj] += w * basis[ii] * basis[jj];
            }
            a[ii][3] += w * basis[ii] * faces[kk].2;
        }
    }
    // elimination on the symmetric positive-definite system
    for ii in 0..3 {
        for jj in ii + 1..3 {
            let factor = a[jj][ii] / a[ii][ii];
            for ll in ii..4 {
                a[jj][ll] -= factor * a[ii][ll];
            }
        }
    }
    let cos_part = a[2][3] / a[2][2];
    let sin_part = (a[1][3] - a[1][2] * cos_part) / a[1][1];
    (-sin_part, cos_part)
}

/// the polar component on the pole face of the cell centered at azimuth `phi`, from the
/// transverse field (B_x, B_y) across the axis: its projection on theta_hat, which is
/// (cos(phi), sin(phi), 0) at theta = 0 (`pole_side` 0) and the reverse at theta = pi
pub fn pole_face_value((bx, by): (f64, f64), phi: f64, pole_side: u8) -> f64 {
    let (sin, cos) = phi.sin_cos();
    let transverse = bx * cos + by * sin;
    if pole_side == 0 { transverse } else { -transverse }
}

/// the rings of a spherical grid's poles: the zero-area faces the transverse field is derived on
fn pole_rings<const D: usize, const DOF: usize, Mem, Sc>(store: &FieldStore<D, DOF, Mem, Sc>) -> Vec<AxisRing>
where
    Mem: symbi_xpu::MemoryStorage,
    Sc: Scalar + OrderedNumeric,
{
    if store.geom.coords != Geometry::Spherical {
        return Vec::new();
    }
    axis_rings(store)
}

/// the cells beside the pole of `ring`, by their index along the pole axis
fn ring_row(ring: &AxisRing) -> isize {
    if ring.pole_side == 0 { ring.pole_face } else { ring.pole_face - 1 }
}

/// whether the tile derives its pole faces alone: every spherical pole ring it touches is held
/// whole (true for a tile touching none)
pub fn holds_whole_pole_rings<const D: usize, const DOF: usize, Mem, Sc>(store: &FieldStore<D, DOF, Mem, Sc>) -> bool
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    pole_rings(store).iter().all(|ring| holds_whole_ring(store, ring))
}

/// the azimuthal face of the cell beside the pole of `ring` at (`along`, `k`): its index, and
/// (its azimuth, the width of the cell on its +phi side)
fn ring_face<const D: usize, const DOF: usize, Mem, Sc>(store: &FieldStore<D, DOF, Mem, Sc>, ring: &AxisRing, along: isize, k: isize) -> ([isize; D], f64, f64)
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    let mut idx = [0isize; D];
    idx[ring.pole_axis] = ring_row(ring);
    idx[ring.along_axis] = along;
    idx[ring.ring_axis] = k;
    (idx, store.geom.stagger_coord(idx, [Loc::Face; D])[ring.ring_axis], store.geom.cell_width(idx, ring.ring_axis))
}

/// write the pole faces this tile holds of `ring` at `along` from the transverse field there
fn write_pole_faces<const D: usize, const DOF: usize, Mem, Sc>(store: &FieldStore<D, DOF, Mem, Sc>, ring: &AxisRing, along: isize, transverse: (f64, f64))
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    let pole = &store.fields.mhd.as_ref().expect("axis rings carry a staggered field").bface[ring.pole_axis];
    for k in ring.ring_cells.0..ring.ring_cells.1 {
        let idx = edge_index::<D>(ring, along, k);
        let phi = store.geom.cell_coord(idx)[ring.ring_axis];
        pole.set(idx, Sc::from_f64(pole_face_value(transverse, phi, ring.pole_side)));
    }
}

/// derive every zero-area pole face of a spherical tile that holds each of its rings whole from
/// the azimuthal faces of the cells beside the pole, radial cell by radial cell. the faces of
/// positive area are read and left as they are, so every magnetic flux and the discrete
/// divergence stand; the value stored on a pole face beforehand enters nothing. a tile holding
/// part of a ring is left as it is: its ring is derived only together with the other tiles'
/// (`derive_pole_faces_across`). returns whether the tile's pole faces are current
pub fn derive_whole_pole_faces<const D: usize, const DOF: usize, Mem, Sc>(store: &FieldStore<D, DOF, Mem, Sc>) -> bool
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    let rings = pole_rings(store);
    if rings.is_empty() {
        return true;
    }
    if !rings.iter().all(|ring| holds_whole_ring(store, ring)) {
        return false;
    }
    require_host::<Mem>();
    let around = &store.fields.mhd.as_ref().expect("axis rings carry a staggered field").bface;
    for ring in &rings {
        for along in ring.along_cells.0..ring.along_cells.1 {
            let faces: Vec<(f64, f64, f64)> = (ring.ring_cells.0..ring.ring_cells.1)
                .map(|k| {
                    let (idx, azimuth, width) = ring_face(store, ring, along, k);
                    (azimuth, width, around[ring.ring_axis].at(idx).to_f64())
                })
                .collect();
            write_pole_faces(store, ring, along, transverse_field(&faces));
        }
    }
    true
}

/// derive the pole faces of the rings the tiles share, each ring assembled from the azimuthal
/// faces its tiles own in ascending azimuth and written to every tile's pole faces, so the
/// result is the undivided grid's bit for bit on tiles placed on the whole grid by an index
/// offset. rings and faces are matched across tiles by position
pub fn derive_pole_faces_across<const D: usize, const DOF: usize, Mem, Sc>(stores: &[&FieldStore<D, DOF, Mem, Sc>])
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    let per_tile: Vec<Vec<AxisRing>> = stores.iter().map(|s| pole_rings(*s)).collect();
    if per_tile.iter().all(Vec::is_empty) {
        return;
    }
    require_host::<Mem>();
    let along_key = |store: &FieldStore<D, DOF, Mem, Sc>, ring: &AxisRing, along: isize| {
        let mut idx = [0isize; D];
        idx[ring.along_axis] = along;
        (ring.pole_side, position_key(store.geom.cell_coord(idx)[ring.along_axis]))
    };
    // (pole side, position along the axis) -> azimuth key of the face -> (azimuth, width, B_phi)
    let mut rings: BTreeMap<(u8, i64), BTreeMap<i64, (f64, f64, f64)>> = BTreeMap::new();
    for (store, tile_rings) in stores.iter().zip(&per_tile) {
        let around = &store.fields.mhd.as_ref().expect("axis rings carry a staggered field").bface;
        for ring in tile_rings {
            for along in ring.along_cells.0..ring.along_cells.1 {
                let faces = rings.entry(along_key(store, ring, along)).or_default();
                for k in ring.ring_cells.0..ring.ring_cells.1 {
                    let (idx, azimuth, width) = ring_face(*store, ring, along, k);
                    let previous = faces.insert(position_key(azimuth), (azimuth, width, around[ring.ring_axis].at(idx).to_f64()));
                    assert!(previous.is_none(), "two tiles own one azimuthal face of a pole ring at azimuth {azimuth}");
                }
            }
        }
    }
    let values: BTreeMap<(u8, i64), (f64, f64)> = rings
        .into_iter()
        .map(|(key, faces)| {
            let ordered: Vec<(f64, f64, f64)> = faces.into_values().collect();
            let span: f64 = ordered.iter().map(|f| f.1).sum();
            assert!(
                (span - std::f64::consts::TAU).abs() <= 1.0e-9 * std::f64::consts::TAU,
                "the tiles hold only part of the pole ring {key:?}: its faces span {span}"
            );
            (key, transverse_field(&ordered))
        })
        .collect();
    for (store, tile_rings) in stores.iter().zip(&per_tile) {
        for ring in tile_rings {
            for along in ring.along_cells.0..ring.along_cells.1 {
                write_pole_faces(*store, ring, along, values[&along_key(store, ring, along)]);
            }
        }
    }
}

/// this tile's owned azimuthal faces of its pole rings as (global index, B_phi bits) entries of
/// the global ring vector over `n_cells`, for tiles placed on the whole grid by an index offset:
/// a face is owned by the tile owning the cell on its +phi side
pub fn pole_ring_entries<const D: usize, const DOF: usize, Mem, Sc>(store: &FieldStore<D, DOF, Mem, Sc>, n_cells: [usize; D]) -> Vec<(u64, u64)>
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    let rings = pole_rings(store);
    if rings.is_empty() {
        return Vec::new();
    }
    require_host::<Mem>();
    let around = &store.fields.mhd.as_ref().expect("axis rings carry a staggered field").bface;
    let off = store.geom.index_offset;
    let mut entries = Vec::new();
    for ring in &rings {
        for along in ring.along_cells.0..ring.along_cells.1 {
            for k in ring.ring_cells.0..ring.ring_cells.1 {
                let index = ring_vector_index(n_cells, ring, along + off[ring.along_axis], k + off[ring.ring_axis]);
                entries.push((index, around[ring.ring_axis].at(ring_face(store, ring, along, k).0).to_f64().to_bits()));
            }
        }
    }
    entries
}

/// derive the pole faces of a worker's tiles from the assembled global ring vector of azimuthal
/// faces: every tile holding part of a ring reads the whole ring in ascending global azimuth
/// with the positions and widths of the whole grid's map, and computes the undivided grid's
/// value bit for bit
pub fn derive_pole_faces_from_assembly<const D: usize, const DOF: usize, Mem, Sc>(stores: &[&FieldStore<D, DOF, Mem, Sc>], n_cells: [usize; D], assembled: &[u64], absent: u64)
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    for store in stores {
        let rings = pole_rings(*store);
        if rings.is_empty() {
            continue;
        }
        require_host::<Mem>();
        let off = store.geom.index_offset;
        for ring in &rings {
            let n_ring = n_cells[ring.ring_axis] as isize;
            for along in ring.along_cells.0..ring.along_cells.1 {
                let faces: Vec<(f64, f64, f64)> = (0..n_ring)
                    .map(|kg| {
                        let bits = assembled[ring_vector_index(n_cells, ring, along + off[ring.along_axis], kg) as usize];
                        assert!(bits != absent, "no worker supplied the azimuthal face {kg} of a pole ring this tile holds");
                        let (_, azimuth, width) = ring_face(*store, ring, along, kg - off[ring.ring_axis]);
                        (azimuth, width, f64::from_bits(bits))
                    })
                    .collect();
                write_pole_faces(*store, ring, along, transverse_field(&faces));
            }
        }
    }
}

/// whether any of the stores touches a spherical pole ring
pub fn touches_pole_rings<const D: usize, const DOF: usize, Mem, Sc>(stores: &[&FieldStore<D, DOF, Mem, Sc>]) -> bool
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    stores.iter().any(|s| !pole_rings(*s).is_empty())
}

/// the values this tile holds on its pole faces, in the order `restore_pole_faces` writes them
pub fn pole_face_values<const D: usize, const DOF: usize, Mem, Sc>(store: &FieldStore<D, DOF, Mem, Sc>) -> Vec<Sc>
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    let rings = pole_rings(store);
    if rings.is_empty() {
        return Vec::new();
    }
    require_host::<Mem>();
    let mhd = store.fields.mhd.as_ref().expect("axis rings carry a staggered field");
    let mut values = Vec::new();
    for ring in &rings {
        for along in ring.along_cells.0..ring.along_cells.1 {
            for k in ring.ring_cells.0..ring.ring_cells.1 {
                values.push(*mhd.bface[ring.pole_axis].at(edge_index::<D>(ring, along, k)));
            }
        }
    }
    values
}

/// write `values` (`pole_face_values`) back to this tile's pole faces: a redo that restores the
/// faces to the stage's anchor and curls them again keeps the pole faces the stage derived
pub fn restore_pole_faces<const D: usize, const DOF: usize, Mem, Sc>(store: &FieldStore<D, DOF, Mem, Sc>, values: &[Sc])
where
    Mem: MemorySpace,
    Sc: Scalar + OrderedNumeric,
{
    if values.is_empty() {
        return;
    }
    let rings = pole_rings(store);
    let mhd = store.fields.mhd.as_ref().expect("axis rings carry a staggered field");
    let mut at = values.iter();
    for ring in &rings {
        for along in ring.along_cells.0..ring.along_cells.1 {
            for k in ring.ring_cells.0..ring.ring_cells.1 {
                mhd.bface[ring.pole_axis].set(edge_index::<D>(ring, along, k), *at.next().expect("one value for each pole face"));
            }
        }
    }
}

#[cfg(test)]
mod pole_face_tests {
    use super::{pole_face_value, transverse_field};
    use std::f64::consts::{PI, TAU};

    /// the faces of a ring of cells with the given widths, starting at azimuth `start`, carrying
    /// `b_phi` at each low face; and the centers of its cells
    fn ring(widths: &[f64], start: f64, b_phi: impl Fn(f64) -> f64) -> (Vec<(f64, f64, f64)>, Vec<f64>) {
        let mut phi = start;
        let mut faces = Vec::new();
        let mut centers = Vec::new();
        for &w in widths {
            faces.push((phi, w, b_phi(phi)));
            centers.push(phi + 0.5 * w);
            phi += w;
        }
        assert!((phi - start - TAU).abs() < 1.0e-12, "the ring spans {}", phi - start);
        (faces, centers)
    }

    fn equal(n: usize) -> Vec<f64> {
        vec![TAU / n as f64; n]
    }

    /// widths in the ratio 1 : 2 : 3 : ... normalized to a full turn
    fn graded(n: usize) -> Vec<f64> {
        let total: f64 = (1..=n).map(|kk| kk as f64).sum();
        (1..=n).map(|kk| TAU * kk as f64 / total).collect()
    }

    /// each transverse orientation alone, both together, and a purely axial field (whose B_phi
    /// vanishes), on equal and unequal azimuthal widths and on a rotated azimuthal grid: the fit
    /// returns the field, and the pole faces hold its projection with opposite signs at the two
    /// poles
    #[test]
    fn the_transverse_field_is_recovered_and_projected_at_both_poles() {
        for (bx, by) in [(1.0, 0.0), (0.0, 1.0), (0.7, -0.4), (0.0, 0.0)] {
            for widths in [equal(4), equal(32), graded(5), graded(12)] {
                for start in [0.0, 0.37, -1.1] {
                    let (faces, centers) = ring(&widths, start, |phi| -bx * phi.sin() + by * phi.cos());
                    let got = transverse_field(&faces);
                    assert!((got.0 - bx).abs() < 1.0e-13 && (got.1 - by).abs() < 1.0e-13, "({bx}, {by}) on {} faces from {start}: {got:?}", widths.len());
                    for &phi in &centers {
                        let want = bx * phi.cos() + by * phi.sin();
                        assert!((pole_face_value(got, phi, 0) - want).abs() < 1.0e-13);
                        assert!((pole_face_value(got, phi, 1) + want).abs() < 1.0e-13);
                    }
                }
            }
        }
    }

    /// the field of an axial current, B_phi the same on every face of the ring, and the
    /// harmonic 2 a gradient across the axis leaves in B_phi: the fit returns the transverse
    /// field alone on equal widths, and rejects the constant on any widths
    #[test]
    fn an_axial_current_and_a_gradient_across_the_axis_leave_the_transverse_field() {
        let (bx, by) = (0.3, -0.8);
        for widths in [equal(4), equal(16), graded(7)] {
            let (faces, _) = ring(&widths, 0.21, |phi| 0.9 - bx * phi.sin() + by * phi.cos());
            let got = transverse_field(&faces);
            assert!((got.0 - bx).abs() < 1.0e-13 && (got.1 - by).abs() < 1.0e-13, "a constant on {} faces: {got:?}", widths.len());
        }
        for n in [4, 16] {
            let (faces, _) = ring(&equal(n), 0.21, |phi| 0.5 * (2.0 * phi).sin() - 0.2 * (2.0 * phi).cos() - bx * phi.sin() + by * phi.cos());
            let got = transverse_field(&faces);
            assert!((got.0 - bx).abs() < 1.0e-13 && (got.1 - by).abs() < 1.0e-13, "harmonic 2 on {n} faces: {got:?}");
        }
        // on unequal widths the harmonic 2 enters the fit at the order of the spacing: measured
        // here so the size is on record beside the exactness above
        let rough = |n: usize| {
            let (faces, _) = ring(&graded(n), 0.21, |phi| 0.5 * (2.0 * phi).sin() - bx * phi.sin() + by * phi.cos());
            let got = transverse_field(&faces);
            (got.0 - bx).hypot(got.1 - by)
        };
        let (coarse, fine) = (rough(12), rough(48));
        assert!(coarse > 1.0e-3, "the graded ring carries no harmonic 2 into the fit: {coarse:e}");
        assert!(fine < 0.5 * coarse, "harmonic 2 on graded rings of 12 and 48 faces: {coarse:e}, {fine:e}");
    }

    /// rotating the azimuthal grid leaves the transverse field, and the pole value at one
    /// physical azimuth, unchanged
    #[test]
    fn a_rotation_of_the_azimuthal_grid_leaves_the_pole_value() {
        let (bx, by) = (-0.6, 0.25);
        let at = PI / 5.0;
        let value = |start: f64| {
            let (faces, _) = ring(&equal(8), start, |phi| -bx * phi.sin() + by * phi.cos());
            pole_face_value(transverse_field(&faces), at, 0)
        };
        assert!((value(0.0) - value(0.4)).abs() < 1.0e-13 && (value(0.0) - (bx * at.cos() + by * at.sin())).abs() < 1.0e-13);
    }
}
