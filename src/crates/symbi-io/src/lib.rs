// =============================================================================
// symbi-io
//
// **schema-driven serialization for symbi**. one `Tree` (the schema graph)
// feeds every output channel:
//
//   - `Hdf5Backend`  — production checkpoint files
//   - `JsonBackend`  — schema introspection (`schema_json`)
//   - `symbi-display`-side table renderer (via `Tree::iter_attrs`)
//
// the writer and reader walk the same Tree — no parallel mirror code, no
// hand-spelled field names in two places. typed `Attr` + `Metadata::with(..)`
// fluent builder keeps examples free of `to_string()` boilerplate.
// `field_layout` exposes the canonical on-disk naming so it
// derives from `RegimeSpec.fields`, spelled in one place for the writer.
//
// design references:
//   - error.rs       : `IoError` (proper enum, replaces `Result<(), String>`)
//   - attr.rs        : `Attr` typed scalar + `Metadata` fluent builder
//   - tree.rs        : `Tree<'a>` / `TreeBuf` / `Dataset` / `DType` / `DataRef`
//   - backend.rs     : `IoBackend` trait
//   - hdf5.rs        : `Hdf5Backend` (production)
//   - json.rs        : `schema_json` (introspection)
//   - field_layout.rs: `RegimeSpec`-driven canonical naming
// =============================================================================

pub mod attr;
pub mod backend;
pub mod error;
pub mod field_layout;
pub mod hdf5;
pub mod stream;
pub mod json;
pub mod tree;

pub use attr::{Attr, Metadata};
pub use backend::IoBackend;
pub use error::{IoError, Result};
pub use field_layout::{component_count, dataset_name, iter_components};
pub use hdf5::{Hdf5Backend, whole_file_reads};
pub use json::schema_json;
pub use tree::{DType, DataBuf, DataRef, Dataset, DatasetBuf, FieldElement, Tree, TreeBuf};
pub use stream::{Hdf5Stream, OwnerWriter, SealedFile, dataset_dtype, dataset_shape, has_link, read_attrs, read_group, read_slab, shared_temporary_name};
