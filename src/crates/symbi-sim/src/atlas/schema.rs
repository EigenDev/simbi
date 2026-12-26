// =============================================================================
// schema.rs
//
// describe stored fields and their allocated domains.
//
// usage:
//   cargo check -p symbi-sim
// =============================================================================

use super::{Domain, Element, PartitionGeometry, Span, TileId, TileLayout, domain_of, spans_of};

/// where a field's values sit. a cell field lives on the tile's cell domain; a
/// face field on axis `d` holds one value per face normal to `d`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FieldKind {
    Cell,
    Face(u8),
    /// a cell field whose exchange covers the `h` ghost layers next to the interior, whatever
    /// halo it is allocated with. it moves at the `Troubled` exchange points and no other:
    /// the troubled-cell flag, which decides the flux on the faces two tiles share.
    CellBand(u8),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldEntry {
    pub name: String,
    pub kind: FieldKind,
    pub element: Element,
}

/// the fields an exchange carries, in wire order.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FieldSchema {
    pub entries: Vec<FieldEntry>,
}

impl FieldSchema {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cell(mut self, name: &str) -> Self {
        self.entries.push(FieldEntry {
            name: name.to_string(),
            kind: FieldKind::Cell,
            element: Element::F64,
        });
        self
    }

    pub fn cell_band(mut self, name: &str, h: u8) -> Self {
        self.entries.push(FieldEntry {
            name: name.to_string(),
            kind: FieldKind::CellBand(h),
            element: Element::F64,
        });
        self
    }

    pub fn face(mut self, name: &str, axis: u8) -> Self {
        self.entries.push(FieldEntry {
            name: name.to_string(),
            kind: FieldKind::Face(axis),
            element: Element::F64,
        });
        self
    }

    /// every field of the schema held in `element`: the schema of a run whose fields are that
    /// precision
    pub fn held_in(mut self, element: Element) -> Self {
        for entry in self.entries.iter_mut() {
            entry.element = element;
        }
        self
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// one field's own domain on one tile. a cell field shares the tile layout
/// and carries the cell halo on every axis. a face field on axis `d` extends
/// the interior by one face on `d`, carries no halo on `d`, and carries a
/// two-cell halo on every transverse axis whatever the cell halo is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldLayout<const D: usize> {
    pub interior: [Span; D],
    pub allocated: [Span; D],
    pub halo: [usize; D],
}

impl<const D: usize> FieldLayout<D> {
    pub const FACE_TRANSVERSE_HALO: usize = 2;

    pub fn of(tile: &TileLayout<D>, kind: FieldKind) -> Self {
        match kind {
            FieldKind::Cell => Self {
                interior: tile.interior,
                allocated: tile.allocated,
                halo: [tile.ng; D],
            },
            FieldKind::CellBand(h) => {
                let h = h as usize;
                Self {
                    interior: tile.interior,
                    allocated: std::array::from_fn(|ax| Span {
                        lo: tile.interior[ax].lo - h as isize,
                        hi: tile.interior[ax].hi + h as isize,
                    }),
                    halo: [h; D],
                }
            }
            FieldKind::Face(d) => {
                let d = d as usize;
                let t = Self::FACE_TRANSVERSE_HALO as isize;
                let interior: [Span; D] = std::array::from_fn(|ax| Span {
                    lo: tile.interior[ax].lo,
                    hi: tile.interior[ax].hi + if ax == d { 1 } else { 0 },
                });
                Self {
                    interior,
                    allocated: std::array::from_fn(|ax| {
                        if ax == d {
                            interior[ax]
                        } else {
                            Span {
                                lo: interior[ax].lo - t,
                                hi: interior[ax].hi + t,
                            }
                        }
                    }),
                    halo: std::array::from_fn(|ax| {
                        if ax == d {
                            0
                        } else {
                            Self::FACE_TRANSVERSE_HALO
                        }
                    }),
                }
            }
        }
    }

    pub fn cell_of_geometry(geom: &PartitionGeometry<D>) -> Self {
        Self::of(
            &TileLayout::of_geometry(TileId(0), geom, [0; D]),
            FieldKind::Cell,
        )
    }

    /// a cell field exchanged over the `h` ghost layers next to the interior, whatever halo it
    /// is allocated with: the layout's allocated span is the interior grown by `h`, so a ghost
    /// strip of width `h` starts at the interior's edge.
    pub fn cell_band_of_geometry(geom: &PartitionGeometry<D>, h: usize) -> Self {
        let interior = spans_of(&geom.interior);
        Self {
            interior,
            allocated: std::array::from_fn(|ax| Span {
                lo: interior[ax].lo - h as isize,
                hi: interior[ax].hi + h as isize,
            }),
            halo: [h; D],
        }
    }

    pub fn face_of_geometry(geom: &PartitionGeometry<D>, d: usize) -> Self {
        Self::of(
            &TileLayout::of_geometry(TileId(0), geom, [0; D]),
            FieldKind::Face(d as u8),
        )
    }

    pub fn allocated_domain(&self) -> Domain<D> {
        domain_of(&self.allocated)
    }
}
