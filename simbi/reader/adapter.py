# =============================================================================
# adapter.py
#
# adapter to make io.Checkpoint compatible with visualization pipeline.
# provides the interface viz expects, with every field evaluated eagerly.
# =============================================================================

import numpy as np
from numpy.typing import NDArray

from simbi.reader.computation import create_computation_pipeline

from .io import (
    Checkpoint,
    MeshGeometry,
    MAGNETIC_COMPONENTS,
    cell_centered_b,
    cell_values,
    face_name,
    face_values,
    get_base_fields,
)


class MeshAdapter:
    """adapter to add coordinate arrays to MeshGeometry."""

    def __init__(self, mesh: MeshGeometry, owned_domain=None):
        self._mesh = mesh
        self._owned_domain = owned_domain
        self._coords_cache = {}

    def _generate_coords(self, axis: int) -> NDArray:
        """generate vertex coordinates for an axis (physical coordinates)."""
        if axis in self._coords_cache:
            return self._coords_cache[axis]

        # get comoving bounds and hypothetical full-domain cell count
        comoving_xmin, comoving_xmax = self._mesh.dims[axis]
        global_cells = self._mesh.global_cells[axis]
        spacing_type = self._mesh.spacing_types[axis]
        spacing_ratio = self._mesh.spacing_ratios[axis]

        # when owned_domain is provided, compute actual patch bounds
        if self._owned_domain is not None:
            # owned_domain indices in global coordinate system
            start_idx = self._owned_domain[0][axis]  # owned_start
            end_idx = self._owned_domain[1][axis]  # owned_fin

            # compute actual number of cells in this patch
            ncells = end_idx - start_idx

            # compute patch comoving bounds from global coordinates
            dx = (comoving_xmax - comoving_xmin) / global_cells
            xmin = comoving_xmin + start_idx * dx
            xmax = comoving_xmin + end_idx * dx
        else:
            # base level: use comoving bounds and global cells
            xmin, xmax = comoving_xmin, comoving_xmax
            ncells = global_cells

        # generate comoving coordinates based on spacing type
        if spacing_type == "linear":
            coords_comoving = np.linspace(xmin, xmax, ncells + 1)
        elif spacing_type == "log":
            coords_comoving = np.logspace(np.log10(xmin), np.log10(xmax), ncells + 1)
        elif spacing_type == "geometric":
            indices = np.arange(ncells + 1, dtype=float)
            if abs(spacing_ratio - 1.0) < 1.0e-12:
                fractions = indices / ncells
            else:
                fractions = np.expm1(indices * np.log(spacing_ratio)) / np.expm1(
                    ncells * np.log(spacing_ratio)
                )
            coords_comoving = xmin + (xmax - xmin) * fractions
        else:
            # default to linear
            coords_comoving = np.linspace(xmin, xmax, ncells + 1)

        # apply the moving-mesh scale factor. homologous expansion scales the length axes; angles
        # (theta/phi) stay fixed. the same rule holds in the writer (symbi-sim checkpoint.rs) and
        # in the volume jacobian (symbi-geometry block.rs). x1 (radial) is the last storage axis;
        # in the reader's storage order z is axis 0 for cylindrical (r, phi, z).
        metric = getattr(self._mesh, "metric", "cartesian").lower()
        radial_axis = self._mesh.ndim - 1
        if "cartesian" in metric:
            scales_this_axis = True  # isotropic: every axis is a length
        elif "cylindrical" in metric:
            # (r, phi, z): r and z scale, phi (the middle axis) stays fixed. 2D assumes (r, z).
            scales_this_axis = axis == radial_axis or axis == 0
        else:  # spherical / default curvilinear: only the radial axis scales
            scales_this_axis = axis == radial_axis
        scale = self._mesh.scale_factor_a if scales_this_axis else 1.0
        coords_physical = coords_comoving * scale

        self._coords_cache[axis] = coords_physical
        return coords_physical

    @property
    def x1v(self) -> NDArray:
        """x1 vertex coordinates (fastest varying, rightmost in storage)."""
        # x1 is the last dimension in storage order (nz, ny, nx)
        axis = self._mesh.ndim - 1
        return self._generate_coords(axis)

    @property
    def x2v(self) -> NDArray:
        """x2 vertex coordinates (middle dimension)."""
        if self._mesh.ndim < 2:
            return np.array([0.0, 1.0])
        # x2 is the second-to-last dimension
        axis = self._mesh.ndim - 2
        return self._generate_coords(axis)

    @property
    def x3v(self) -> NDArray:
        """x3 vertex coordinates (slowest varying, leftmost in storage)."""
        if self._mesh.ndim < 3:
            return np.array([0.0, 1.0])
        # x3 is the first dimension in storage order
        return self._generate_coords(0)

    @property
    def shape(self):
        """pass through shape."""
        return self._mesh.shape

    def __getattr__(self, name):
        """forward other attributes to underlying mesh."""
        return getattr(self._mesh, name)


class SimData:
    """
    adapter wrapping Checkpoint for visualization compatibility.

    provides dict-like access to fields and metadata properties
    that the viz pipeline expects.

    additions:
    - caching of derived field evaluations per (field, level)
    - fast membership checks via available_fields()
    - listing of available derived fields
    """

    def __init__(self, checkpoint: Checkpoint):
        self._checkpoint = checkpoint
        self._base_fields = None  # lazy load on first access
        self._mesh_adapters = {}  # cache mesh adapters per level

        # derived fields pipeline (objects exposing evaluate(level) -> array)
        self._derived_fields = create_computation_pipeline(checkpoint)

        # cache derived field names for quick membership tests
        # pipeline values may be callables/objects; keys give names
        self._derived_names = set(self._derived_fields.keys())

        # cache for evaluated derived fields: (field_name, level) -> ndarray
        self._derived_cache: dict[tuple[str, int], NDArray] = {}

    @property
    def checkpoint(self) -> Checkpoint:
        """access underlying Checkpoint for advanced usage."""
        return self._checkpoint

    @property
    def metadata(self):
        """access metadata."""
        return self._checkpoint.metadata

    @property
    def mesh(self):
        """access base level mesh with coordinate arrays."""
        if 0 not in self._mesh_adapters:
            self._mesh_adapters[0] = MeshAdapter(
                self._checkpoint.base_level().mesh
            )
        return self._mesh_adapters[0]

    @property
    def num_levels(self) -> int:
        """number of refinement levels."""
        return self._checkpoint.num_levels

    def has_refinement(self) -> bool:
        """check if AMR is present."""
        return self._checkpoint.has_refinement

    def hierarchy(self):
        """access AMR hierarchy info."""
        # the checkpoint reader exposes level count and per-level partitions; the box
        # tree lives outside the file, so the hierarchy object is absent
        return None

    def list_derived_fields(self) -> list[str]:
        """return sorted list of available derived field names."""
        return sorted(self._derived_names)

    def derived_refusal(self, field_name: str) -> str | None:
        """why a declared derived field is undefined on the chart and background of this
        checkpoint, from its declaration; None where it is defined."""
        return self._derived_fields[field_name].refusal()

    def available_fields(self, level: int = 0) -> set[str]:
        """
        return set of available field names at a given level.

        includes base primitive fields (unpad) and derived field names.
        """
        if level >= self.num_levels:
            raise ValueError(
                f"level {level} doesn't exist (num_levels={self.num_levels})"
            )

        # base primitives (single-partition assumption)
        level_data = self._checkpoint.levels[level]
        if level_data.num_partitions != 1:
            # fall back to derived names only if partitioning is complex
            return set(self._derived_names)

        partition = level_data.partitions[0]

        base_names = set(partition.hydro.primitives.keys())

        # a staggered component is named for its faces, and stands behind the
        # cell-centered name of a file that stores the faces alone
        if partition.hydro.magnetic is not None:
            for name in partition.hydro.magnetic:
                base_names.update((name, face_name(name)))

        return base_names.union(self._derived_names)

    def get_field(
        self, field_name: str, level: int = 0, crop_to_owned: bool = False
    ) -> NDArray:
        """
        get a field by name from a specific level.

        handles both primitive fields and derived fields like b1_mean.
        stitches together multi-partition data.

        b1, b2, b3 are the cell-centered magnetic components, shaped like rho.
        b1_face, b2_face, b3_face are the staggered face arrays, first physical
        face to last, on a level stored as one partition.

        Uses caching for derived field evaluations.
        """
        if level >= self.num_levels:
            raise ValueError(
                f"level {level} doesn't exist (num_levels={self.num_levels})"
            )

        level_data = self._checkpoint.levels[level]
        halo = level_data.mesh.halo_radius
        cells = tuple(level_data.mesh.global_cells)

        # single partition case
        if level_data.num_partitions == 1:
            partition = level_data.partitions[0]
            staggered = partition.hydro.magnetic or {}

            # get field data
            field_data = None
            magnetic_names = {*MAGNETIC_COMPONENTS, *map(face_name, MAGNETIC_COMPONENTS)}
            if field_name in partition.hydro.primitives:
                field = partition.hydro.primitives[field_name]
                field_data = cell_values(field, cells, halo)
            elif field_name in magnetic_names and partition.hydro.face_refusal:
                raise ValueError(f"field '{field_name}': {partition.hydro.face_refusal}")
            elif field_name in staggered:
                # a file that stores the faces alone: the mean of the two faces of a cell
                field_data = cell_centered_b(partition.hydro, field_name, cells, halo)
            elif field_name in {face_name(name) for name in staggered}:
                field_data = face_values(staggered[field_name[:2]], cells, halo)
            elif field_name in self._derived_names:
                # derived field handling
                cache_key = (field_name, level)
                if cache_key in self._derived_cache:
                    field_data = self._derived_cache[cache_key]
                else:
                    derived_obj = self._derived_fields[field_name]
                    val = derived_obj.evaluate(level)
                    field_data = np.asarray(val)
                    self._derived_cache[cache_key] = field_data
            else:
                raise KeyError(f"field '{field_name}' not found")

            # C++ serialization now writes mesh config that matches the data
            # (refined levels have mesh.global_cells = owned region size)
            # so no embedding/cropping logic needed - just return the data
            return field_data

        # multi-partition stitching
        return self._stitch_partitions(field_name, level)

    def _stitch_partitions(self, field_name: str, level: int) -> NDArray:
        """
        stitch together multi-partition field data for a given level.

        every partition holds the field over its owned cells, the owned blocks lie
        inside the level and share no cell, and on the base level they cover it. a
        refined level keeps zeros over the cells no partition owns, which are the
        cells that level leaves unrefined.
        """
        level_data = self._checkpoint.levels[level]
        halo = level_data.mesh.halo_radius
        global_shape = level_data.mesh.global_cells

        # the faces of neighboring partitions share the face on their common boundary; the
        # cell stitch below places owned cells, so a staggered array is refused by name
        staggered = {
            name
            for partition in level_data.partitions
            for name in (partition.hydro.magnetic or {})
        }
        in_primitives = any(
            field_name in partition.hydro.primitives
            for partition in level_data.partitions
        )
        if field_name in {face_name(name) for name in staggered} or (
            field_name in staggered and not in_primitives
        ):
            raise NotImplementedError(
                f"field '{field_name}' reads staggered faces, which are stitched on "
                f"levels stored as one partition; level {level} holds "
                f"{level_data.num_partitions}"
            )

        # allocate output array for the full mesh domain
        result = np.zeros(global_shape, dtype=np.float64)

        # check if field exists in any partition
        found_field = in_primitives

        if not found_field:
            # try derived fields
            if field_name in self._derived_names:
                # derived fields resolve on single-partition levels
                raise NotImplementedError(
                    f"derived field '{field_name}' not supported "
                    f"for multi-partition levels"
                )
            raise KeyError(f"field '{field_name}' not found in any partition")

        holders = [
            partition.partition_id
            for partition in level_data.partitions
            if field_name in partition.hydro.primitives
        ]
        # the number of partitions that own each cell
        owners = np.zeros(global_shape, dtype=np.int64)

        # stitch each partition into global array
        for partition in level_data.partitions:
            where = f"partition {partition.partition_id} of level {level}"
            if field_name not in partition.hydro.primitives:
                raise ValueError(
                    f"field '{field_name}' is absent from {where}; partitions "
                    f"{holders} hold it, and a stitched field covers every partition"
                )
            # get owned domain (the interior cells)
            owned = partition.owned_domain
            block = (
                f"cells {tuple(int(n) for n in owned.start)} to "
                f"{tuple(int(n) for n in owned.fin)}"
            )
            if owned.ndim != len(global_shape) or any(
                owned.start[ii] < 0 or owned.fin[ii] > global_shape[ii] or owned.fin[ii] < owned.start[ii]
                for ii in range(owned.ndim)
            ):
                raise ValueError(
                    f"{where} owns {block}, outside the level grid "
                    f"{tuple(int(n) for n in global_shape)}"
                )

            # create slice for global array
            slices = tuple(
                slice(owned.start[ii], owned.fin[ii])
                for ii in range(owned.ndim)
            )

            # the stored shape decides the halo, as on a level stored as one partition:
            # the owned block itself, or the block with the halo on every side
            try:
                field_data = cell_values(
                    partition.hydro.primitives[field_name],
                    tuple(int(n) for n in owned.shape),
                    halo,
                )
            except ValueError as exc:
                raise ValueError(f"{where} owns {block}: {exc}") from exc
            if np.any(owners[slices]):
                raise ValueError(
                    f"{where} owns {block}, which overlaps the cells of an earlier "
                    f"partition; each cell of a level has one owner"
                )
            owners[slices] += 1
            result[slices] = field_data

        if level == 0 and not np.all(owners):
            hole = tuple(int(ii) for ii in np.argwhere(owners == 0)[0])
            raise ValueError(
                f"field '{field_name}': the partitions of level 0 leave "
                f"{int(np.sum(owners == 0))} of {owners.size} cells without an owner, "
                f"the first at index {hole}; the base level is covered whole"
            )

        return result

    def get_owned_domain(self, level: int):
        """get the owned domain for a given level (for cropping refined regions)."""
        if level >= self.num_levels:
            raise ValueError(f"level {level} doesn't exist")
        level_data = self._checkpoint.levels[level]
        if level_data.num_partitions != 1:
            raise NotImplementedError(
                "get_owned_domain not supported for multi-partition levels"
            )
        return level_data.partitions[0].owned_domain

    def level_mesh(self, level: int, crop_to_owned: bool = False):
        """
        get mesh for a specific level with coordinate arrays.

        for refined levels, computes actual patch physical bounds from
        owned_domain indices and global coordinate system.
        """
        if level >= self.num_levels:
            raise ValueError(f"level {level} doesn't exist")

        if level not in self._mesh_adapters:
            level_data = self._checkpoint.levels[level]

            # for refined levels, pass owned_domain for coordinate computation
            owned_domain = None
            if level > 0 and level_data.partitions:
                # get owned domain from first partition
                part = level_data.partitions[0]
                owned_domain = (part.owned_domain.start, part.owned_domain.fin)

            self._mesh_adapters[level] = MeshAdapter(
                level_data.mesh, owned_domain=owned_domain
            )

        return self._mesh_adapters[level]

    def __getitem__(self, field_name: str) -> NDArray:
        """dict-like access to base level fields."""
        # a base level stored as several partitions is stitched field by field
        if self._checkpoint.base_level().num_partitions != 1:
            return self.get_field(field_name, level=0)
        if self._base_fields is None:
            # load and cache base-level primitives (unpad)
            self._base_fields = get_base_fields(self._checkpoint, unpad=True)

        # try base fields first
        if field_name in self._base_fields:
            return self._base_fields[field_name]

        # try derived fields
        return self.get_field(field_name, level=0)

    def __contains__(self, field_name: str) -> bool:
        """check if field exists."""
        # faster path: check cached base fields and derived names
        if self._base_fields is not None and field_name in self._base_fields:
            return True
        if field_name in self._derived_names:
            return True

        # fall back to attempting to enumerate available fields for level 0
        try:
            return field_name in self.available_fields(level=0)
        except Exception:
            return False
