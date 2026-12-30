// =============================================================================
// copies.rs
//
// move primitive and staggered halo values within a rank. sources and
// destinations remain borrowed until the last local transfer completes.
//
// usage:
//   let mut moves = Copies::new(buffer);
//   moves.copy(dst, ghost, src, donor);
//   moves.finish(team)?;
// =============================================================================
use super::super::{buffer::Buffer, exchange::Team};
use symbi_grid::Field;
use symbi_sim::distributed_checkpoint::BlockScalar;
use symbi_xpu::{MemorySpace, Result};

type Site<'a, Sc, Mem> = (&'a Field<Sc, 2, Mem>, [isize; 2]);

pub(super) struct Copies<'a, Sc: BlockScalar, Mem: MemorySpace> {
    _buffer: &'a Buffer<Sc, Mem>,
    moves: Vec<(Site<'a, Sc, Mem>, Site<'a, Sc, Mem>)>,
}

impl<'a, Sc: BlockScalar, Mem: MemorySpace> Copies<'a, Sc, Mem> {
    pub fn new(buffer: &'a Buffer<Sc, Mem>) -> Self {
        Self {
            _buffer: buffer,
            moves: Vec::new(),
        }
    }

    pub fn copy(
        &mut self,
        dst: &'a Field<Sc, 2, Mem>,
        to: [isize; 2],
        src: &'a Field<Sc, 2, Mem>,
        from: [isize; 2],
    ) {
        if std::ptr::eq(dst, src) && to == from {
            return;
        }
        #[cfg(any(test, all(feature = "gpu", feature = "coupled-device")))]
        if self._buffer.seam.is_some() {
            self.moves.push(((dst, to), (src, from)));
            return;
        }
        dst.set(to, *src.at(from));
    }

    pub fn finish(self, _team: &mut Team) -> Result<()> {
        #[cfg(any(test, all(feature = "gpu", feature = "coupled-device")))]
        if let Some(seam) = &self._buffer.seam {
            return _team.ready(seam.copy(self.moves.into_iter()));
        }
        debug_assert!(self.moves.is_empty());
        Ok(())
    }
}
