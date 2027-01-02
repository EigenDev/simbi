// =============================================================================
// stream.rs
//
// an HDF5 checkpoint file under construction. small groups (metadata, mesh, bodies) land as
// trees; large field datasets are declared once at their global shape and filled slab by slab
// from bounded host buffers, so a partitioned run writes each tile's owned block straight into
// the global dataset and never assembles a global array. the file is built under a temporary
// name and takes its final name by rename after every write and the close succeeded, so a
// reader only ever sees complete files. `read_slab` is the matching bounded read for a restart
// that reconstructs a tile from any partition of the same global grid.
//
// a stream created with `create_shared` serves several writing processes: its field datasets
// take their file space at declaration, `seal` closes the file with every header written and
// every field region allocated, and each process then opens the sealed temporary with
// `OwnerWriter` and writes its own boxes at the datasets' byte addresses. the sealed file
// takes its name through `SealedFile::publish`.
//
// usage:
//   let stream = Hdf5Stream::create(Path::new("run.chkpt.h5"))?;
//   stream.write_tree(&metadata_tree)?;
//   stream.declare_f64("level_0/partition_0/hydro/primitives", "rho", &[nz, ny, nx])?;
//   stream.write_slab("level_0/partition_0/hydro/primitives/rho", &[z0, y0, x0], &[dz, dy, dx], &buf)?;
//   stream.publish()?;
// =============================================================================
use std::path::{Path, PathBuf};

use crate::error::{IoError, Result};
use crate::attr::Attr;
use crate::hdf5::{FileOrGroup, FileOrGroupRead, read_group_attrs, read_subtree, write_dataset, write_group_attrs, write_subtree};
use crate::tree::TreeBuf;
use crate::tree::Tree;
use hdf5_metno::{Hyperslab, Selection, SliceOrIndex};

pub struct Hdf5Stream {
    file: Option<hdf5_metno::File>,
    temporary: PathBuf,
    target: PathBuf,
    /// field datasets take their file space when declared, unfilled
    preallocate: bool,
    /// the open handle of each dataset `write_slab` has written, by path: one per dataset,
    /// whatever the number of slabs, held until the file closes
    written: std::collections::HashMap<String, hdf5_metno::Dataset>,
}

/// the temporary name every process of one run derives for a file its workers fill together: a
/// dotfile beside the target, which every checkpoint glob skips.
pub fn shared_temporary_name(target: &Path) -> Result<PathBuf> {
    let file_name = target.file_name().ok_or_else(|| {
        IoError::MissingPath(format!("checkpoint path has no file name: {target:?}"))
    })?;
    Ok(target.with_file_name(format!(".{}.tmp.owners", file_name.to_string_lossy())))
}

/// the temporary name a file is built under: a dotfile beside the target carrying the writer's
/// process id, which every checkpoint glob skips and a crashed writer leaves behind harmlessly.
pub fn temporary_name(target: &Path) -> Result<PathBuf> {
    let file_name = target.file_name().ok_or_else(|| {
        IoError::MissingPath(format!("checkpoint path has no file name: {target:?}"))
    })?;
    Ok(target.with_file_name(format!(
        ".{}.tmp.{}",
        file_name.to_string_lossy(),
        std::process::id()
    )))
}

impl Hdf5Stream {
    /// open the file under its temporary name; a stale temporary from an earlier writer is replaced.
    pub fn create(target: &Path) -> Result<Self> {
        Self::create_at(temporary_name(target)?, target, false)
    }

    /// open the file under the temporary name every worker of the run derives; its field
    /// datasets take their file space when declared, so `seal` leaves a file whose field
    /// regions other processes fill.
    pub fn create_shared(target: &Path) -> Result<Self> {
        Self::create_at(shared_temporary_name(target)?, target, true)
    }

    fn create_at(temporary: PathBuf, target: &Path, preallocate: bool) -> Result<Self> {
        if temporary.exists() {
            std::fs::remove_file(&temporary)?;
        }
        let file = hdf5_metno::File::create(&temporary)
            .map_err(|e| IoError::Backend(format!("create file {temporary:?}: {e}")))?;
        Ok(Self {
            file: Some(file),
            temporary,
            target: target.to_path_buf(),
            preallocate,
            written: std::collections::HashMap::new(),
        })
    }

    fn file(&self) -> &hdf5_metno::File {
        self.file.as_ref().expect("the stream is open until publish")
    }

    /// release every dataset handle and hand over the file, which then closes with no object
    /// of its own left open.
    fn release(&mut self) -> Option<hdf5_metno::File> {
        self.written.clear();
        self.file.take()
    }

    /// write a tree at the root: its attributes, its datasets and its groups, exactly as the
    /// whole-tree backend does.
    pub fn write_tree(&self, tree: &Tree<'_>) -> Result<()> {
        let file = self.file();
        write_group_attrs(file, &tree.attrs)?;
        for ds in &tree.datasets {
            write_dataset(&FileOrGroup::File(file), ds)?;
        }
        for sub in &tree.groups {
            write_subtree(file, sub)?;
        }
        Ok(())
    }

    /// the group at `path` (segments separated by `/`), created along the way when absent.
    fn group(&self, path: &str) -> Result<hdf5_metno::Group> {
        let file = self.file();
        let mut current: Option<hdf5_metno::Group> = None;
        for segment in path.split('/').filter(|s| !s.is_empty()) {
            let next = match &current {
                None => match file.group(segment) {
                    Ok(g) => g,
                    Err(_) => file
                        .create_group(segment)
                        .map_err(|e| IoError::Backend(format!("create group '{segment}': {e}")))?,
                },
                Some(parent) => match parent.group(segment) {
                    Ok(g) => g,
                    Err(_) => parent
                        .create_group(segment)
                        .map_err(|e| IoError::Backend(format!("create group '{segment}': {e}")))?,
                },
            };
            current = Some(next);
        }
        current.ok_or_else(|| IoError::MissingPath(format!("empty group path '{path}'")))
    }

    /// declare an f64 dataset `name` in the group at `group_path` with the global `shape`;
    /// its contents arrive through `write_slab`.
    pub fn declare_f64(&self, group_path: &str, name: &str, shape: &[usize]) -> Result<()> {
        self.declare::<f64>(group_path, name, shape)
    }

    /// declare a field dataset `name` of element `T` in the group at `group_path` with the
    /// global `shape`; its contents arrive through `write_slab`.
    pub fn declare<T: crate::tree::FieldElement>(&self, group_path: &str, name: &str, shape: &[usize]) -> Result<()> {
        let group = self.group(group_path)?;
        let mut builder = group.new_dataset::<T>();
        if self.preallocate {
            builder = builder
                .alloc_time(Some(hdf5_metno::plist::dataset_create::AllocTime::Early))
                .fill_time(hdf5_metno::plist::dataset_create::FillTime::Never);
        }
        builder
            .shape(shape)
            .create(name)
            .map(|_| ())
            .map_err(|e| IoError::Backend(format!("declare dataset '{group_path}/{name}': {e}")))
    }

    /// write `data`, laid out in row-major order over `count`, into the block of the dataset at
    /// `dataset_path` that starts at `start`. the dataset is opened by its path on its first
    /// slab and its handle serves every later one.
    pub fn write_slab<T: crate::tree::FieldElement>(
        &mut self,
        dataset_path: &str,
        start: &[usize],
        count: &[usize],
        data: &[T],
    ) -> Result<()> {
        let volume = slab_volume(dataset_path, start, count)?;
        if data.len() != volume {
            return Err(IoError::ShapeMismatch {
                path: dataset_path.into(),
                expected: vec![volume],
                actual: vec![data.len()],
            });
        }
        if volume == 0 {
            return Ok(());
        }
        if !self.written.contains_key(dataset_path) {
            let opened = self
                .file()
                .dataset(dataset_path)
                .map_err(|e| IoError::Backend(format!("open dataset '{dataset_path}': {e}")))?;
            self.written.insert(dataset_path.to_string(), opened);
        }
        let ds = &self.written[dataset_path];
        check_extent(dataset_path, start, count, &ds.shape())?;
        let view = ndarray::ArrayViewD::from_shape(ndarray::IxDyn(count), data).map_err(|e| {
            IoError::Backend(format!("slab view for '{dataset_path}' over {count:?}: {e}"))
        })?;
        ds.write_slice(view, slab_selection(start, count))
            .map_err(|e| IoError::Backend(format!("write slab of '{dataset_path}' at {start:?} x {count:?}: {e}")))
    }

    /// close the file and give it its final name. the temporary is removed on any failure.
    pub fn publish(mut self) -> Result<PathBuf> {
        let file = self.release().expect("the stream is open until publish");
        if let Err(e) = file.close() {
            let _ = std::fs::remove_file(&self.temporary);
            return Err(IoError::Backend(format!("close {:?}: {e}", self.temporary)));
        }
        if let Err(error) = std::fs::rename(&self.temporary, &self.target) {
            let _ = std::fs::remove_file(&self.temporary);
            return Err(error.into());
        }
        Ok(self.target.clone())
    }
}

impl Hdf5Stream {
    /// close the file under its temporary name: every header is on disk and every declared
    /// field dataset holds its file space, its values still to come from `OwnerWriter`s.
    pub fn seal(mut self) -> Result<SealedFile> {
        let file = self.release().expect("the stream is open until sealed");
        if let Err(e) = file.close() {
            let _ = std::fs::remove_file(&self.temporary);
            return Err(IoError::Backend(format!("close {:?}: {e}", self.temporary)));
        }
        Ok(SealedFile { temporary: Some(self.temporary.clone()), target: self.target.clone() })
    }
}

/// a closed file under its temporary name whose field regions its writers are filling.
pub struct SealedFile {
    temporary: Option<PathBuf>,
    target: PathBuf,
}

impl SealedFile {
    /// give the file its final name. the temporary is removed on failure.
    pub fn publish(mut self) -> Result<PathBuf> {
        let temporary = self.temporary.take().expect("the file is sealed until published");
        if let Err(error) = std::fs::rename(&temporary, &self.target) {
            let _ = std::fs::remove_file(&temporary);
            return Err(error.into());
        }
        Ok(self.target.clone())
    }
}

impl Drop for SealedFile {
    /// a sealed file dropped before `publish` leaves no file behind.
    fn drop(&mut self) {
        if let Some(temporary) = self.temporary.take() {
            let _ = std::fs::remove_file(temporary);
        }
    }
}

/// one process's handle on a sealed file: boxes of the declared field datasets written at
/// their byte addresses. a field dataset is stored contiguous in the element's native bytes,
/// so the element at row-major index `i` sits at `address + i * size_of::<T>()`; processes
/// that write disjoint boxes write disjoint byte ranges.
pub struct OwnerWriter {
    path: PathBuf,
    file: std::fs::File,
    /// per dataset path: stored element, byte address and shape
    extents: std::collections::HashMap<String, (crate::tree::DType, u64, Vec<usize>)>,
    bytes: u64,
    writes: u64,
}

impl OwnerWriter {
    pub fn open(sealed: &Path) -> Result<Self> {
        let file = std::fs::OpenOptions::new().write(true).open(sealed)?;
        Ok(Self { path: sealed.to_path_buf(), file, extents: std::collections::HashMap::new(), bytes: 0, writes: 0 })
    }

    /// the byte address and shape of a dataset, read from its header once; the dataset must be
    /// stored in `T` with its file space allocated.
    fn extent<T: crate::tree::FieldElement>(&mut self, dataset_path: &str) -> Result<(u64, Vec<usize>)> {
        if !self.extents.contains_key(dataset_path) {
            let file = hdf5_metno::File::open(&self.path)
                .map_err(|e| IoError::Backend(format!("open file {:?}: {e}", self.path)))?;
            let ds = file
                .dataset(dataset_path)
                .map_err(|e| IoError::Backend(format!("open dataset '{dataset_path}': {e}")))?;
            let stored = stored_dtype(&ds, dataset_path)?;
            let address = ds
                .offset()
                .ok_or_else(|| IoError::Backend(format!("'{dataset_path}' holds no contiguous file space")))?;
            self.extents.insert(dataset_path.to_string(), (stored, address, ds.shape()));
        }
        let (stored, address, shape) = &self.extents[dataset_path];
        if *stored != T::DTYPE {
            return Err(IoError::TypeMismatch { path: dataset_path.into(), expected: T::DTYPE.name(), actual: stored.name() });
        }
        Ok((*address, shape.clone()))
    }

    /// write `data`, laid out in row-major order over `count`, into the box of the dataset at
    /// `dataset_path` that starts at `start`. trailing axes the box spans whole join into one
    /// run of bytes; each run is one positional write.
    pub fn write_slab<T: crate::tree::FieldElement>(&mut self, dataset_path: &str, start: &[usize], count: &[usize], data: &[T]) -> Result<()> {
        use std::os::unix::fs::FileExt;
        let volume = slab_volume(dataset_path, start, count)?;
        if data.len() != volume {
            return Err(IoError::ShapeMismatch { path: dataset_path.into(), expected: vec![volume], actual: vec![data.len()] });
        }
        if volume == 0 {
            return Ok(());
        }
        let (address, shape) = self.extent::<T>(dataset_path)?;
        check_extent(dataset_path, start, count, &shape)?;
        let rank = shape.len();
        // the first axis of the run: the last axis, moved outward over each axis the box spans whole
        let mut run_axis = rank - 1;
        while run_axis > 0 && start[run_axis] == 0 && count[run_axis] == shape[run_axis] {
            run_axis -= 1;
        }
        let run: usize = count[run_axis..].iter().product();
        let stride: Vec<usize> = (0..rank).map(|ax| shape[ax + 1..].iter().product()).collect();
        let size = std::mem::size_of::<T>();
        // the native bytes of the box's values
        // safety: the supported dataset elements are initialized f32 or f64 values with no
        // padding. the byte view borrows exactly the slice storage through the write.
        let raw = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data)) };
        let mut index = vec![0usize; run_axis];
        for chunk in raw.chunks_exact(run * size) {
            let first: usize = (0..run_axis).map(|ax| (start[ax] + index[ax]) * stride[ax]).sum::<usize>() + start[run_axis] * stride[run_axis];
            self.file.write_all_at(chunk, address + (first * size) as u64)?;
            self.bytes += chunk.len() as u64;
            self.writes += 1;
            for ax in (0..run_axis).rev() {
                index[ax] += 1;
                if index[ax] < count[ax] {
                    break;
                }
                index[ax] = 0;
            }
        }
        Ok(())
    }

    /// the bytes this writer has put in the file
    pub fn bytes_written(&self) -> u64 {
        self.bytes
    }

    /// the positional writes this writer has issued: one per run of contiguous bytes
    pub fn writes(&self) -> u64 {
        self.writes
    }

    /// force this process's writes to the storage device.
    pub fn sync(&self) -> Result<()> {
        Ok(self.file.sync_all()?)
    }
}

impl Drop for Hdf5Stream {
    /// a stream dropped before `publish` leaves no file behind.
    fn drop(&mut self) {
        if let Some(file) = self.release() {
            let _ = file.close();
            let _ = std::fs::remove_file(&self.temporary);
        }
    }
}

/// check rank and arithmetic before indexing a file extent or constructing an HDF5 selection.
fn slab_volume(path: &str, start: &[usize], count: &[usize]) -> Result<usize> {
    if count.is_empty() || start.len() != count.len() {
        return Err(IoError::ShapeMismatch {
            path: path.into(),
            expected: vec![start.len()],
            actual: vec![count.len()],
        });
    }
    count.iter().try_fold(1usize, |volume, &extent| volume.checked_mul(extent))
        .ok_or_else(|| IoError::Backend(format!("{path}: slab size overflows for {count:?}")))
}

fn check_extent(path: &str, start: &[usize], count: &[usize], shape: &[usize]) -> Result<()> {
    if shape.len() != count.len()
        || start.iter().zip(count).zip(shape).any(|((&first, &width), &size)| {
            first.checked_add(width).is_none_or(|end| end > size)
        })
    {
        return Err(IoError::ShapeMismatch {
            path: path.into(),
            expected: shape.to_vec(),
            actual: start.iter().zip(count).map(|(&first, &width)| first.saturating_add(width)).collect(),
        });
    }
    Ok(())
}

fn slab_selection(start: &[usize], count: &[usize]) -> Selection {
    let slices: Vec<SliceOrIndex> = start
        .iter()
        .zip(count)
        .map(|(&s, &c)| SliceOrIndex::SliceCount {
            start: s,
            step: 1,
            count: c,
            block: 1,
        })
        .collect();
    Selection::from(Hyperslab::from(slices))
}

/// the attributes of the group at `group_path` in `path` (the root when empty), without reading
/// any dataset.
pub fn read_attrs(path: &Path, group_path: &str) -> Result<Vec<(String, Attr)>> {
    let file = hdf5_metno::File::open(path)
        .map_err(|e| IoError::Backend(format!("open file {path:?}: {e}")))?;
    let mut out = Vec::new();
    if group_path.is_empty() {
        read_group_attrs(&FileOrGroupRead::File(&file), &mut out)?;
    } else {
        let group = file
            .group(group_path)
            .map_err(|e| IoError::Backend(format!("open group '{group_path}': {e}")))?;
        read_group_attrs(&FileOrGroupRead::Group(&group), &mut out)?;
    }
    Ok(out)
}

/// whether `path` holds a group or dataset at `link_path`, read from the file's links alone
pub fn has_link(path: &Path, link_path: &str) -> Result<bool> {
    let file = hdf5_metno::File::open(path)
        .map_err(|e| IoError::Backend(format!("open file {path:?}: {e}")))?;
    Ok(file.link_exists(link_path))
}

/// the subtree rooted at the group `group_path` in `path`, datasets included: for the small
/// groups (mesh, bodies, tracers) a restart reads whole.
pub fn read_group(path: &Path, group_path: &str) -> Result<TreeBuf> {
    let file = hdf5_metno::File::open(path)
        .map_err(|e| IoError::Backend(format!("open file {path:?}: {e}")))?;
    read_subtree(&file, group_path)
}

/// the shape of the dataset at `dataset_path` in `path`.
pub fn dataset_shape(path: &Path, dataset_path: &str) -> Result<Vec<usize>> {
    let file = hdf5_metno::File::open(path)
        .map_err(|e| IoError::Backend(format!("open file {path:?}: {e}")))?;
    let ds = file
        .dataset(dataset_path)
        .map_err(|e| IoError::Backend(format!("open dataset '{dataset_path}': {e}")))?;
    Ok(ds.shape())
}

/// the element type the dataset at `dataset_path` in `path` is stored in, read from the dataset's
/// header: no field value is read.
pub fn dataset_dtype(path: &Path, dataset_path: &str) -> Result<crate::tree::DType> {
    let file = hdf5_metno::File::open(path)
        .map_err(|e| IoError::Backend(format!("open file {path:?}: {e}")))?;
    let ds = file
        .dataset(dataset_path)
        .map_err(|e| IoError::Backend(format!("open dataset '{dataset_path}': {e}")))?;
    stored_dtype(&ds, dataset_path)
}

fn stored_dtype(ds: &hdf5_metno::Dataset, dataset_path: &str) -> Result<crate::tree::DType> {
    use crate::tree::DType;
    use hdf5_metno::types::{FloatSize, IntSize, TypeDescriptor};
    let descriptor = ds
        .dtype()
        .and_then(|dtype| dtype.to_descriptor())
        .map_err(|e| IoError::Backend(format!("the stored type of '{dataset_path}': {e}")))?;
    match descriptor {
        TypeDescriptor::Float(FloatSize::U8) => Ok(DType::F64),
        TypeDescriptor::Float(FloatSize::U4) => Ok(DType::F32),
        TypeDescriptor::Integer(IntSize::U8) => Ok(DType::I64),
        TypeDescriptor::Unsigned(IntSize::U8) => Ok(DType::U64),
        TypeDescriptor::Unsigned(IntSize::U1) => Ok(DType::U8),
        other => Err(IoError::Backend(format!("'{dataset_path}' is stored as {other}, outside the checkpoint's element types"))),
    }
}

/// read the block of the field dataset at `dataset_path` in `path` that starts at `start` and
/// spans `count`, in row-major order over `count`. the dataset is stored in the element `T`:
/// one stored in another type is refused by its path with both types, before any value is
/// read, so a field is never converted between precisions in passing.
pub fn read_slab<T: crate::tree::FieldElement>(path: &Path, dataset_path: &str, start: &[usize], count: &[usize]) -> Result<Vec<T>> {
    let volume = slab_volume(dataset_path, start, count)?;
    let file = hdf5_metno::File::open(path)
        .map_err(|e| IoError::Backend(format!("open file {path:?}: {e}")))?;
    let ds = file
        .dataset(dataset_path)
        .map_err(|e| IoError::Backend(format!("open dataset '{dataset_path}': {e}")))?;
    let stored = stored_dtype(&ds, dataset_path)?;
    if stored != T::DTYPE {
        return Err(IoError::TypeMismatch { path: dataset_path.into(), expected: T::DTYPE.name(), actual: stored.name() });
    }
    if volume == 0 {
        return Ok(Vec::new());
    }
    check_extent(dataset_path, start, count, &ds.shape())?;
    let arr = ds
        .read_slice::<T, _, ndarray::IxDyn>(slab_selection(start, count))
        .map_err(|e| IoError::Backend(format!("read slab of '{dataset_path}' at {start:?} x {count:?}: {e}")))?;
    Ok(arr.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attr::Attr;
    use crate::hdf5::Hdf5Backend;
    use crate::backend::IoBackend;

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("symbi_io_stream_{}_{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn slabs_assemble_the_global_dataset_and_the_file_publishes_by_rename() {
        let dir = scratch("assemble");
        let target = dir.join("run.h5");
        let mut stream = Hdf5Stream::create(&target).unwrap();
        stream
            .write_tree(&Tree::new("").with_attr("format_version", Attr::Str("test".into())))
            .unwrap();
        stream.declare_f64("level_0/hydro", "rho", &[2, 3, 4]).unwrap();
        // two slabs split along the slowest axis: rows z = 0 and z = 1.
        let lower: Vec<f64> = (0..12).map(|i| i as f64).collect();
        let upper: Vec<f64> = (0..12).map(|i| 100.0 + i as f64).collect();
        stream.write_slab("level_0/hydro/rho", &[0, 0, 0], &[1, 3, 4], &lower).unwrap();
        stream.write_slab("level_0/hydro/rho", &[1, 0, 0], &[1, 3, 4], &upper).unwrap();
        assert!(!target.exists(), "the target appears at publish alone");
        assert!(temporary_name(&target).unwrap().exists());
        let published = stream.publish().unwrap();
        assert_eq!(published, target);
        assert!(!temporary_name(&target).unwrap().exists());
        let tree = Hdf5Backend.read(&target).unwrap();
        let ds = tree.find_group("level_0").unwrap().find_group("hydro").unwrap().find_dataset("rho").unwrap();
        let full = ds.data.as_f64().unwrap();
        assert_eq!(ds.shape, vec![2, 3, 4]);
        assert_eq!(&full[..12], &lower[..]);
        assert_eq!(&full[12..], &upper[..]);
        // a partial column read: y = 1..3, x = 2..4 of the upper row.
        let block = read_slab::<f64>(&target, "level_0/hydro/rho", &[1, 1, 2], &[1, 2, 2]).unwrap();
        assert_eq!(block, vec![106.0, 107.0, 110.0, 111.0]);
        let attrs = read_attrs(&target, "").unwrap();
        assert_eq!(attrs.len(), 1);
        assert_eq!(attrs[0].0, "format_version");
        assert_eq!(dataset_shape(&target, "level_0/hydro/rho").unwrap(), vec![2, 3, 4]);
        let hydro = read_group(&target, "level_0/hydro").unwrap();
        assert_eq!(hydro.datasets.len(), 1);
        assert_eq!(hydro.datasets[0].name, "rho");
    }

    /// the values of a `shape` dataset, each element its row-major index plus `base`
    fn ramp<T: From<u16>>(volume: usize, base: u16) -> Vec<T> {
        (0..volume).map(|ii| T::from(ii as u16 + base)).collect()
    }

    /// the row-major values of the box `start` x `count` cut from `whole` of `shape`
    fn cut<T: Copy>(whole: &[T], shape: &[usize; 3], start: &[usize; 3], count: &[usize; 3]) -> Vec<T> {
        let mut out = Vec::new();
        for kk in start[0]..start[0] + count[0] {
            for jj in start[1]..start[1] + count[1] {
                for ii in start[2]..start[2] + count[2] {
                    out.push(whole[(kk * shape[1] + jj) * shape[2] + ii]);
                }
            }
        }
        out
    }

    #[test]
    fn owner_writers_fill_a_sealed_file_to_the_values_the_stream_writes() {
        let dir = scratch("owners");
        let target = dir.join("field.h5");
        let shape = [5usize, 4, 6];
        let volume: usize = shape.iter().product();
        let wide: Vec<f64> = ramp(volume, 1);
        let narrow: Vec<f32> = ramp(volume, 7);
        // boxes that tile the dataset unevenly: one spanning the two trailing axes whole, one
        // spanning the last axis whole, and two that split the last axis
        let boxes: [([usize; 3], [usize; 3]); 4] = [
            ([0, 0, 0], [2, 4, 6]),
            ([2, 0, 0], [3, 1, 6]),
            ([2, 1, 0], [3, 3, 2]),
            ([2, 1, 2], [3, 3, 4]),
        ];
        assert_eq!(boxes.iter().map(|(_, c)| c.iter().product::<usize>()).sum::<usize>(), volume, "the boxes cover the dataset once");

        let stream = Hdf5Stream::create_shared(&target).unwrap();
        stream.write_tree(&Tree::new("").with_attr("time", 0.25f64)).unwrap();
        stream.declare::<f64>("level_0/fields", "wide", &shape).unwrap();
        stream.declare::<f32>("level_0/fields", "narrow", &shape).unwrap();
        let sealed = stream.seal().unwrap();
        let temporary = shared_temporary_name(&target).unwrap();
        assert!(temporary.exists() && !target.exists(), "a sealed file keeps its temporary name");

        // two writers, each its own handle on the sealed file, the boxes dealt between them
        let mut writers = [OwnerWriter::open(&temporary).unwrap(), OwnerWriter::open(&temporary).unwrap()];
        for (nn, (start, count)) in boxes.iter().enumerate() {
            let writer = &mut writers[nn % 2];
            writer.write_slab("level_0/fields/wide", start, count, &cut(&wide, &shape, start, count)).unwrap();
            writer.write_slab("level_0/fields/narrow", start, count, &cut(&narrow, &shape, start, count)).unwrap();
        }
        assert_eq!(writers.iter().map(OwnerWriter::bytes_written).sum::<u64>(), (volume * 12) as u64);
        // per dataset: one run for the box spanning both trailing axes, three rows of the box
        // spanning the last axis, and nine rows for each of the two boxes that split it
        assert_eq!(writers.iter().map(OwnerWriter::writes).sum::<u64>(), 2 * (1 + 3 + 9 + 9));
        for writer in &writers {
            writer.sync().unwrap();
        }
        assert!(matches!(
            writers[0].write_slab("level_0/fields/wide", &[0, 0, 0], &[1, 1, 1], &[1.0f32]),
            Err(IoError::TypeMismatch { .. })
        ));
        assert!(matches!(
            writers[0].write_slab("level_0/fields/wide", &[4, 0, 0], &[2, 1, 1], &[1.0f64, 2.0]),
            Err(IoError::ShapeMismatch { .. })
        ));
        sealed.publish().unwrap();
        assert!(target.exists() && !temporary.exists());

        assert_eq!(read_slab::<f64>(&target, "level_0/fields/wide", &[0, 0, 0], &shape).unwrap(), wide);
        assert_eq!(read_slab::<f32>(&target, "level_0/fields/narrow", &[0, 0, 0], &shape).unwrap(), narrow);
        let attrs = read_attrs(&target, "").unwrap();
        assert!(attrs.iter().any(|(name, value)| name == "time" && matches!(value, Attr::F64(v) if *v == 0.25)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_sealed_file_dropped_before_its_publication_leaves_nothing() {
        let dir = scratch("sealed_drop");
        let target = dir.join("field.h5");
        let stream = Hdf5Stream::create_shared(&target).unwrap();
        stream.declare::<f64>("level_0", "rho", &[3, 3]).unwrap();
        let sealed = stream.seal().unwrap();
        let temporary = shared_temporary_name(&target).unwrap();
        assert!(temporary.exists());
        drop(sealed);
        assert!(!temporary.exists() && !target.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_slab_of_the_wrong_volume_is_refused_and_a_dropped_stream_leaves_nothing() {
        let dir = scratch("refuse");
        let target = dir.join("run.h5");
        {
            let mut stream = Hdf5Stream::create(&target).unwrap();
            stream.declare_f64("g", "f", &[2, 2]).unwrap();
            let err = stream.write_slab("g/f", &[0, 0], &[2, 2], &[1.0, 2.0, 3.0]).unwrap_err();
            assert!(matches!(err, IoError::ShapeMismatch { .. }), "{err:?}");
        }
        assert!(!target.exists());
        assert!(!temporary_name(&target).unwrap().exists());
    }

    #[test]
    fn a_dataset_is_opened_once_for_all_its_slabs() {
        let dir = scratch("handles");
        let target = dir.join("run.h5");
        let shape = [64usize, 48];
        let whole: Vec<f64> = (0..shape[0] * shape[1]).map(|ii| ii as f64).collect();
        let other: Vec<f32> = whole.iter().map(|v| 0.5 + *v as f32).collect();
        let mut stream = Hdf5Stream::create(&target).unwrap();
        stream.declare::<f64>("level_0/hydro", "rho", &shape).unwrap();
        stream.declare::<f32>("level_0/hydro", "pre", &shape).unwrap();
        stream.declare::<f64>("level_0/hydro", "unwritten", &shape).unwrap();
        assert_eq!(stream.written.len(), 0, "a declared dataset holds no handle");
        // one cell per slab: 3072 slabs of each of two datasets
        let mut slabs = 0;
        for jj in 0..shape[0] {
            for ii in 0..shape[1] {
                let at = jj * shape[1] + ii;
                stream.write_slab("level_0/hydro/rho", &[jj, ii], &[1, 1], &whole[at..at + 1]).unwrap();
                stream.write_slab("level_0/hydro/pre", &[jj, ii], &[1, 1], &other[at..at + 1]).unwrap();
                slabs += 2;
                // the handles follow the datasets written, whatever the slabs
                assert_eq!(stream.written.len(), 2, "after {slabs} slabs");
            }
        }
        assert_eq!(slabs, 6144);
        // a refused slab and a slab of a missing dataset leave the handles as they stand
        assert!(matches!(stream.write_slab("level_0/hydro/rho", &[0, 0], &[1, 2], &[1.0f64]), Err(IoError::ShapeMismatch { .. })));
        assert!(stream.write_slab("level_0/hydro/absent", &[0, 0], &[1, 1], &[1.0f64]).is_err());
        assert!(stream.write_slab("level_0/hydro/rho", &[shape[0], 0], &[1, 1], &[1.0f64]).is_err(), "a slab past the dataset is refused by the library");
        assert_eq!(stream.written.len(), 2);
        let mut held: Vec<&str> = stream.written.keys().map(String::as_str).collect();
        held.sort_unstable();
        assert_eq!(held, ["level_0/hydro/pre", "level_0/hydro/rho"]);
        stream.publish().unwrap();
        assert!(target.exists() && !temporary_name(&target).unwrap().exists());
        assert_eq!(read_slab::<f64>(&target, "level_0/hydro/rho", &[0, 0], &shape).unwrap(), whole);
        assert_eq!(read_slab::<f32>(&target, "level_0/hydro/pre", &[0, 0], &shape).unwrap(), other);
        assert_eq!(dataset_dtype(&target, "level_0/hydro/pre").unwrap(), crate::tree::DType::F32);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_stream_dropped_or_sealed_with_written_datasets_leaves_a_whole_file_or_none() {
        let dir = scratch("handles_released");
        // dropped after a failed slab: the temporary goes
        let target = dir.join("dropped.h5");
        {
            let mut stream = Hdf5Stream::create(&target).unwrap();
            stream.declare::<f64>("g", "f", &[2, 2]).unwrap();
            stream.write_slab("g/f", &[0, 0], &[1, 2], &[1.0, 2.0]).unwrap();
            assert!(stream.write_slab("g/f", &[2, 0], &[1, 2], &[3.0, 4.0]).is_err());
            assert_eq!(stream.written.len(), 1);
        }
        assert!(!target.exists() && !temporary_name(&target).unwrap().exists());
        // the same name written again and published
        let mut again = Hdf5Stream::create(&target).unwrap();
        again.declare::<f64>("g", "f", &[2, 2]).unwrap();
        again.write_slab("g/f", &[0, 0], &[2, 2], &[1.0, 2.0, 3.0, 4.0]).unwrap();
        again.publish().unwrap();
        assert_eq!(read_slab::<f64>(&target, "g/f", &[0, 0], &[2, 2]).unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        // sealed with a written dataset: the slab is in the file the seal hands over
        let shared = dir.join("sealed.h5");
        let mut stream = Hdf5Stream::create_shared(&shared).unwrap();
        stream.declare::<f64>("g", "f", &[2, 2]).unwrap();
        stream.write_slab("g/f", &[0, 0], &[2, 2], &[5.0, 6.0, 7.0, 8.0]).unwrap();
        let sealed = stream.seal().unwrap();
        assert_eq!(read_slab::<f64>(&shared_temporary_name(&shared).unwrap(), "g/f", &[0, 0], &[2, 2]).unwrap(), vec![5.0, 6.0, 7.0, 8.0]);
        sealed.publish().unwrap();
        assert_eq!(read_slab::<f64>(&shared, "g/f", &[0, 0], &[2, 2]).unwrap(), vec![5.0, 6.0, 7.0, 8.0]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_missing_directory_fails_at_create_with_no_file() {
        let target = scratch("missing").join("absent").join("run.h5");
        assert!(Hdf5Stream::create(&target).is_err());
        assert!(!target.exists());
    }

    #[test]
    fn a_restart_refuses_a_dataset_with_fewer_axes_than_the_requested_box() {
        let target = scratch("short_rank").join("run.h5");
        let stream = Hdf5Stream::create(&target).unwrap();
        stream.declare_f64("g", "rho", &[2]).unwrap();
        stream.publish().unwrap();
        let error = read_slab::<f64>(&target, "g/rho", &[0, 0], &[1, 1]).unwrap_err();
        assert!(matches!(error, IoError::ShapeMismatch { path, .. } if path == "g/rho"));
    }

    #[test]
    fn a_distributed_writer_checks_every_axis_before_writing() {
        let target = scratch("bad_owner_box").join("run.h5");
        let stream = Hdf5Stream::create_shared(&target).unwrap();
        stream.declare::<f64>("g", "rho", &[2, 2]).unwrap();
        let sealed = stream.seal().unwrap();
        let mut writer = OwnerWriter::open(&shared_temporary_name(&target).unwrap()).unwrap();
        let error = writer.write_slab("g/rho", &[0, 0], &[1], &[2.0]).unwrap_err();
        assert!(matches!(error, IoError::ShapeMismatch { path, .. } if path == "g/rho"));
        assert_eq!(writer.bytes_written(), 0);
        drop(writer);
        drop(sealed);
        assert!(!target.exists());
    }

    #[test]
    fn overflowing_slab_extents_never_reach_the_backend() {
        let target = scratch("overflow_box").join("run.h5");
        let mut stream = Hdf5Stream::create(&target).unwrap();
        stream.declare_f64("g", "rho", &[2, 2]).unwrap();
        let count = [usize::MAX / 2 + 1, 2];
        assert!(stream.write_slab::<f64>("g/rho", &[0, 0], &count, &[]).is_err());
        stream.publish().unwrap();
        assert!(read_slab::<f64>(&target, "g/rho", &[0, 0], &count).is_err());
        assert!(read_slab::<f64>(&target, "g/rho", &[usize::MAX, 0], &[1, 1]).is_err());
    }

    #[test]
    fn a_slab_past_the_dataset_bounds_is_refused_on_read() {
        let dir = scratch("bounds");
        let target = dir.join("run.h5");
        let mut stream = Hdf5Stream::create(&target).unwrap();
        stream.declare_f64("g", "f", &[2, 2]).unwrap();
        stream.write_slab("g/f", &[0, 0], &[2, 2], &[1.0, 2.0, 3.0, 4.0]).unwrap();
        stream.publish().unwrap();
        assert!(read_slab::<f64>(&target, "g/f", &[1, 0], &[2, 2]).is_err());
        assert_eq!(read_slab::<f64>(&target, "g/f", &[1, 0], &[1, 2]).unwrap(), vec![3.0, 4.0]);
    }

    #[test]
    fn a_field_dataset_keeps_its_element_and_refuses_a_read_in_the_other() {
        let dir = scratch("element");
        let target = dir.join("out.h5");
        let mut stream = Hdf5Stream::create(&target).unwrap();
        stream.write_tree(&Tree::new("").with_group(Tree::new("g"))).unwrap();
        stream.declare::<f32>("g", "narrow", &[2, 2]).unwrap();
        stream.declare::<f64>("g", "wide", &[2, 2]).unwrap();
        stream.write_slab("g/narrow", &[0, 0], &[2, 2], &[1.5f32, 2.5, 3.5, 4.5]).unwrap();
        stream.write_slab("g/wide", &[0, 0], &[2, 2], &[1.5f64, 2.5, 3.5, 4.5]).unwrap();
        stream.publish().unwrap();
        // the stored element is read from the dataset's header
        assert_eq!(dataset_dtype(&target, "g/narrow").unwrap(), crate::tree::DType::F32);
        assert_eq!(dataset_dtype(&target, "g/wide").unwrap(), crate::tree::DType::F64);
        assert_eq!(read_slab::<f32>(&target, "g/narrow", &[1, 0], &[1, 2]).unwrap(), vec![3.5f32, 4.5]);
        assert_eq!(read_slab::<f64>(&target, "g/wide", &[1, 0], &[1, 2]).unwrap(), vec![3.5f64, 4.5]);
        // a read in the other element is refused by the dataset's path with both types, where
        // the library alone would widen or narrow the values in passing
        for (refusal, expected, actual) in [
            (read_slab::<f64>(&target, "g/narrow", &[0, 0], &[2, 2]).map(|_| ()), "f64", "f32"),
            (read_slab::<f32>(&target, "g/wide", &[0, 0], &[2, 2]).map(|_| ()), "f32", "f64"),
        ] {
            match refusal {
                Err(IoError::TypeMismatch { path, expected: e, actual: a }) => assert!(path.starts_with("g/") && e == expected && a == actual, "{path} {e} {a}"),
                other => panic!("the read in the other element returned {other:?}"),
            }
        }
    }
}
