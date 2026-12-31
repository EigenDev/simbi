// =============================================================================
// partition.rs
//
// resolve the requested cuts once at admission. every tiled builder uses the
// same partition as the halo checks and the worker seed regions.
//
// usage:
//   let partition = cfg.partition::<2>()?;
// =============================================================================

use super::layout::whole_grid;
use crate::config::Config;
use crate::kernels::ghost_width;
use std::sync::Arc;
use symbi::sim::decomp::Partition;

pub(crate) enum Root {
    Line(Arc<Partition<1>>),
    Plane(Arc<Partition<2>>),
    Volume(Arc<Partition<3>>),
}

impl Root {
    pub(crate) fn resolve(cfg: &Config) -> Result<Self, String> {
        match cfg.dims {
            1 => Ok(Self::Line(Arc::new(build(cfg)?))),
            2 => Ok(Self::Plane(Arc::new(build(cfg)?))),
            3 => Ok(Self::Volume(Arc::new(build(cfg)?))),
            dims => Err(format!(
                "a {dims}-dimensional grid is outside the supported tile layouts"
            )),
        }
    }
}

/// the Python wire names the dimension at run time. each builder has a fixed dimension.
pub(crate) trait Select<const D: usize> {
    fn select(&self) -> Option<&Arc<Partition<D>>>;
}

macro_rules! dimension {
    ($dim:literal, $variant:ident) => {
        impl Select<$dim> for Root {
            fn select(&self) -> Option<&Arc<Partition<$dim>>> {
                match self {
                    Self::$variant(partition) => Some(partition),
                    _ => None,
                }
            }
        }
    };
}

dimension!(1, Line);
dimension!(2, Plane);
dimension!(3, Volume);

impl Config {
    pub(crate) fn partition<const D: usize>(&self) -> Result<&Arc<Partition<D>>, String>
    where
        Root: Select<D>,
    {
        self.root.as_ref().and_then(Select::select).ok_or_else(|| {
            format!("a {D}-dimensional tile builder requires a matching root partition")
        })
    }
}

/// the tile partition for a decomposed run: the config's explicit per-axis cuts when
/// given, the balanced longest-axis heuristic otherwise. an explicit partition must
/// yield exactly `n_gpus` tiles, since each tile binds one device, and every partition
/// must carry the declared boundaries: an axis periodic on one face only stays uncut.
fn build<const D: usize>(cfg: &Config) -> Result<Partition<D>, String> {
    let n = std::array::from_fn(|ax| cfg.n_cells[ax]);
    let partition = if cfg.decompose.is_empty() {
        Partition::auto(n, cfg.n_gpus)?
    } else {
        if cfg.decompose.len() != D {
            return Err(format!(
                "decompose carries {} axis cut lists for a {D}-dimensional run",
                cfg.decompose.len()
            ));
        }
        let cuts: [Vec<usize>; D] = std::array::from_fn(|ax| cfg.decompose[ax].clone());
        let partition = Partition::explicit(n, cuts)?;
        if partition.n_tiles() != cfg.n_gpus {
            return Err(format!(
                "decompose yields {} tiles for {} gpus; each tile binds one device",
                partition.n_tiles(),
                cfg.n_gpus
            ));
        }
        partition
    };
    // the declared boundaries the cuts must carry
    whole_grid::<D>(cfg).admits_cuts(partition.counts())?;
    // a tile's halo fills from the tiles beside it, so every tile spans at least the halo width
    let ng = ghost_width(cfg);
    let counts = partition.counts();
    for ax in 0..D {
        for kk in 0..counts[ax] {
            let mut tc = [0; D];
            tc[ax] = kk;
            let width = partition.tile_extents(tc)[ax].1;
            if width < ng {
                return Err(format!(
                    "tile {kk} along axis {ax} spans {width} cell(s), fewer than the {ng}-cell halo the \
                     tiles beside it fill; place the cuts so every tile spans at least {ng} cells"
                ));
            }
        }
    }
    Ok(partition)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ragged_plane_keeps_its_partition_and_rejects_other_dimensions() {
        let cuts = Partition::explicit([9, 12], [vec![3], vec![5, 8]]).unwrap();
        let original = Arc::new(cuts);
        let root = Root::Plane(original.clone());
        let selected = Select::<2>::select(&root).unwrap();
        assert!(Arc::ptr_eq(selected, &original));
        assert_eq!(selected.tile_extents([1, 2]), [(3, 6), (8, 4)]);
        assert!(Select::<1>::select(&root).is_none());
        assert!(Select::<3>::select(&root).is_none());
    }
}
