// =============================================================================
// storage.rs
//
// mesh indices remain common across tiles. one index shared by the
// predictor arrays maps those indices to compact worker-local rows.
// face components occupy consecutive planes in the same order.
//
// usage:
//   let sites = Sites::on(layout);
//   let entry: Rows<Staggered, Mem> = sites.allocate(1)?;
// =============================================================================
use super::tiles::Layout;
use std::{collections::HashMap, ops::Index, sync::Arc};

struct Local {
    keys: Vec<usize>,
    offsets: HashMap<usize, usize>,
}

#[derive(Clone)]
pub(super) struct Sites {
    stride: usize,
    local: Option<Arc<Local>>,
}

impl Sites {
    pub fn all(stride: usize) -> Self {
        Self {
            stride,
            local: None,
        }
    }

    pub fn on(layout: &Layout) -> Self {
        let stride = layout.mesh.size;
        if layout.worker.is_none() {
            return Self::all(stride);
        }
        let plan = &layout.routes.samples;
        let keys: Vec<_> = plan
            .local
            .iter()
            .chain(plan.peers.values().flat_map(|peer| &peer.receive))
            .copied()
            .collect();
        let offsets: HashMap<_, _> = keys
            .iter()
            .enumerate()
            .map(|(ii, &key)| (key, ii))
            .collect();
        debug_assert_eq!(keys.len(), offsets.len());
        Self {
            stride,
            local: Some(Arc::new(Local { keys, offsets })),
        }
    }

    pub fn count(&self) -> usize {
        self.local
            .as_ref()
            .map_or(self.stride, |local| local.keys.len())
    }

    fn offset(&self, key: usize) -> usize {
        let Some(local) = &self.local else {
            return key;
        };
        key / self.stride * local.keys.len() + local.offsets[&(key % self.stride)]
    }
    fn key(&self, offset: usize) -> usize {
        let Some(local) = &self.local else {
            return offset;
        };
        let n = local.keys.len();
        offset / n * self.stride + local.keys[offset % n]
    }
    pub fn allocate<T: Default + symbi_algebra::FieldElement + 'static, Mem: MemorySpace>(
        &self,
        planes: usize,
    ) -> Result<Rows<T, Mem>> {
        let count = self
            .count()
            .checked_mul(planes)
            .ok_or_else(|| super::refusal("predictor row count overflow"))?;
        let domain = Domain::new([index("site").over(count)]);
        Ok(Rows {
            sites: self.clone(),
            data: Field::zeros(&domain)?,
        })
    }
}

use symbi_algebra::{Domain, index};
use symbi_grid::Field;
use symbi_xpu::{HostMemory, MemorySpace, Result};

pub(super) struct Rows<T, Mem: MemorySpace = HostMemory> {
    sites: Sites,
    data: Field<T, 1, Mem>,
}

impl<T: symbi_algebra::FieldElement + Default + 'static, Mem: MemorySpace> Rows<T, Mem> {
    pub fn set(&mut self, key: usize, value: T) {
        self.data.set([self.sites.offset(key) as isize], value);
    }

    #[cfg(any(test, all(feature = "gpu", feature = "coupled-device")))]
    pub fn pointer(&self, key: usize) -> *const T {
        let offset = self.sites.offset(key);
        assert!(offset < self.data.domain().volume());
        self.data.as_mut_ptr().wrapping_add(offset)
    }

    pub fn scratch(&self) -> Result<Self> {
        self.sites.allocate(1)
    }

    #[cfg(test)]
    pub fn all(data: Vec<T>) -> Self {
        let rows = Sites::all(data.len()).allocate(1).unwrap();
        rows.data.upload(&data).unwrap();
        rows
    }

    pub fn contains(&self, ii: usize) -> bool {
        self.sites
            .local
            .as_ref()
            .map_or(ii < self.sites.stride, |local| {
                local.offsets.contains_key(&ii)
            })
    }

    pub fn keys(&self) -> impl Iterator<Item = usize> + use<T, Mem> {
        let sites = self.sites.clone();
        (0..self.data.domain().volume()).map(move |ii| sites.key(ii))
    }

    pub fn fill(&mut self, value: T) {
        for ii in self.keys() {
            self.set(ii, value);
        }
    }
}

impl<T: Copy + Default + 'static, Mem: MemorySpace> Index<usize> for Rows<T, Mem> {
    type Output = T;
    fn index(&self, ii: usize) -> &T {
        self.data.at([self.sites.offset(ii) as isize])
    }
}
