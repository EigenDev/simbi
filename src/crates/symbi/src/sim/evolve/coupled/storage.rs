// =============================================================================
// storage.rs
//
// mesh indices remain common across tiles. one index shared by the
// predictor arrays maps those indices to compact worker-local rows.
// face components occupy consecutive planes in the same order.
//
// usage:
//   let sites = Sites::on(layout);
//   let entry = sites.allocate::<Staggered>(1);
// =============================================================================
use super::tiles::Layout;
use std::{
    collections::HashMap,
    ops::{Index, IndexMut},
    sync::Arc,
};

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
    pub fn allocate<T: Default + Clone>(&self, planes: usize) -> Rows<T> {
        Rows {
            sites: self.clone(),
            data: vec![T::default(); self.count() * planes],
        }
    }
}

#[derive(Clone)]
pub(super) struct Rows<T> {
    sites: Sites,
    data: Vec<T>,
}

impl<T> Rows<T> {
    pub fn all(data: Vec<T>) -> Self {
        Self {
            sites: Sites::all(data.len()),
            data,
        }
    }
    pub fn local_rows(&mut self) -> &mut [T] {
        &mut self.data
    }
    pub fn resident(&self) -> &[T] {
        assert!(self.sites.local.is_none());
        &self.data
    }
    pub fn contains(&self, ii: usize) -> bool {
        self.sites
            .local
            .as_ref()
            .is_none_or(|local| local.offsets.contains_key(&ii))
    }
    pub fn keys(&self) -> impl Iterator<Item = usize> + '_ {
        (0..self.data.len()).map(|ii| self.sites.key(ii))
    }
    pub fn iter_mut(&mut self) -> impl Iterator<Item = (usize, &mut T)> {
        self.data
            .iter_mut()
            .enumerate()
            .map(|(ii, v)| (self.sites.key(ii), v))
    }
    pub fn map(&self, f: impl Fn(usize, &T) -> T) -> Self {
        Self {
            sites: self.sites.clone(),
            data: self
                .keys()
                .zip(&self.data)
                .map(|(ii, v)| f(ii, v))
                .collect(),
        }
    }
    pub fn fill(&mut self, x: T)
    where
        T: Clone,
    {
        self.data.fill(x);
    }
}
impl<T> Index<usize> for Rows<T> {
    type Output = T;
    fn index(&self, ii: usize) -> &T {
        &self.data[self.sites.offset(ii)]
    }
}
impl<T> IndexMut<usize> for Rows<T> {
    fn index_mut(&mut self, ii: usize) -> &mut T {
        &mut self.data[self.sites.offset(ii)]
    }
}
