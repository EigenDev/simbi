"""
Clean functional HDF5 reader for SIMBI v2.0 checkpoints.

design principles:
- composable parsers (small functions, one responsibility)
- result types (explicit error handling)
- immutable data (frozen dataclasses)
- type safety (full type hints)
- no legacy v1 support

structure mirrors C++ serialization exactly:
/metadata -> Metadata
/level_i/mesh -> MeshGeometry
/level_i/partition_j -> PartitionData
  /hydro/primitives -> primitive fields
  /hydro/magnetic -> face-centered B-fields
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import h5py
import numpy as np
from numpy.typing import NDArray

from simbi.functional import Err, Ok, Result
from simbi.reader.chart import chart_of
from simbi.reader.logging import logger
from simbi.types.input import Metadata, normalize_regime

# =============================================================================
# core types
# =============================================================================


@dataclass(frozen=True)
class Domain:
    """computational domain with ghost zones."""

    start: tuple[int, ...]
    fin: tuple[int, ...]

    @property
    def shape(self) -> tuple[int, ...]:
        """domain extent (inclusive of ghosts)."""
        return tuple(f - s for s, f in zip(self.start, self.fin))

    @property
    def ndim(self) -> int:
        """number of dimensions."""
        return len(self.start)

    def interior(self, halo: int) -> "Domain":
        """remove ghost zones."""
        return Domain(
            start=tuple(s + halo for s in self.start),
            fin=tuple(f - halo for f in self.fin),
        )

    def __repr__(self) -> str:
        ranges = ":".join(f"{s}:{f}" for s, f in zip(self.start, self.fin))
        return f"Domain({ranges})"


@dataclass(frozen=True)
class FieldData:
    """field with computational domain (face or cell-centered)."""

    data: NDArray
    domain: Domain
    name: str
    # the storage axis normal to the faces of a staggered component; None at cell centers
    staggered: Optional[int] = None

    @property
    def shape(self) -> tuple[int, ...]:
        return self.data.shape

    @property
    def ndim(self) -> int:
        return self.data.ndim

    def interior(self, halo: int) -> "FieldData":
        """extract interior (remove ghost zones)."""
        slices = tuple(
            slice(halo, -halo if halo > 0 else None) for _ in range(self.ndim)
        )
        return FieldData(
            data=self.data[slices],
            domain=self.domain.interior(halo),
            name=self.name,
            staggered=self.staggered,
        )


@dataclass(frozen=True)
class HydroFields:
    """hydrodynamic fields for one partition."""

    # rho, p, v1, v2, v3, chi and the cell-centered magnetic components b1, b2, b3
    primitives: dict[str, FieldData]
    # the staggered face arrays, keyed by the cell component each carries (b1, b2, b3 in
    # coordinate order); the accessors publish them as b1_face, b2_face, b3_face
    magnetic: Optional[dict[str, FieldData]]
    # why the stored face arrays are unnamed: a two-axis cylindrical file that records no
    # plane leaves the component of its second face array undecided
    face_refusal: Optional[str] = None

    @property
    def has_magnetic(self) -> bool:
        return self.magnetic is not None and len(self.magnetic) > 0


@dataclass(frozen=True)
class MeshGeometry:
    """mesh coordinate configuration."""

    dims: tuple[tuple[float, float], ...]  # [(x1min, x1max), ...]
    global_cells: tuple[int, ...]  # [nx3, nx2, nx1] in storage order
    spacing_types: tuple[str, ...]  # ["linear", "log", ...]
    spacing_ratios: tuple[float, ...]  # adjacent-cell width ratios
    metric: str  # "cartesian", "spherical", etc.
    halo_radius: int
    coordinate_system: str = "physical"  # "physical" or "comoving"
    scale_factor_a: float = 1.0  # a(t) for moving mesh
    scale_factor_adot: float = 0.0  # da/dt for moving mesh

    @property
    def ndim(self) -> int:
        return len(self.global_cells)

    @property
    def shape(self) -> tuple[int, ...]:
        """alias for global_cells for backward compatibility."""
        return self.global_cells

    @property
    def bounds_min(self) -> tuple[float, ...]:
        return tuple(d[0] for d in self.dims)

    @property
    def bounds_max(self) -> tuple[float, ...]:
        return tuple(d[1] for d in self.dims)


@dataclass(frozen=True)
class PartitionData:
    """data for one partition."""

    owned_domain: Domain
    hydro: HydroFields
    device_id: int
    partition_id: int


@dataclass(frozen=True)
class LevelData:
    """complete data for one refinement level."""

    level_id: int
    mesh: MeshGeometry
    partitions: list[PartitionData]
    iso_cs2: Optional[FieldData] = None
    # the momentum components the level conserves (m1, m2, m3 in stored order), one per
    # stored velocity component; None for a file without conserved datasets
    conserved_momenta: Optional[tuple[str, ...]] = None

    @property
    def num_partitions(self) -> int:
        return len(self.partitions)


@dataclass(frozen=True)
class Checkpoint:
    """complete checkpoint state."""

    metadata: Metadata
    levels: list[LevelData]

    @property
    def num_levels(self) -> int:
        return len(self.levels)

    @property
    def has_refinement(self) -> bool:
        return self.num_levels > 1

    def base_level(self) -> LevelData:
        """convenience accessor for level 0."""
        return self.levels[0]


# =============================================================================
# atomic parsers
# =============================================================================


# =============================================================================
# stored regions: which part of a dataset is the physical grid
# =============================================================================

MAGNETIC_COMPONENTS = ("b1", "b2", "b3")


def face_name(component: str) -> str:
    """the accessor name of the staggered face array of a cell component name."""
    return f"{component}_face"


def face_components(
    dimensions: int, coord_system: str, cyl_plane: str
) -> Optional[tuple[str, ...]]:
    """
    the cell component each stored face array carries, for B1, B2, B3 in order.

    a face array is stored under the number of its grid axis and a cell component under
    its coordinate. the two agree on every grid but the cylindrical (R, z) plane, whose
    second grid axis is z: there B2 carries b3, and b2, the azimuthal component, lives at
    the cell centers alone. `None` for a two-axis cylindrical file that records no plane.
    """
    if "cylindrical" not in coord_system:
        return MAGNETIC_COMPONENTS[:dimensions]
    chart = chart_of(dimensions, coord_system, cyl_plane)
    if chart is None:
        return None
    return tuple(MAGNETIC_COMPONENTS[coordinate] for coordinate in chart.grid_axes)


def staggered_axis(component: str, ndim: int) -> int:
    """the storage axis normal to the faces of a component: b1 on the last axis, b2 on the
    one before it, b3 on the one before that."""
    axis = ndim - int(component[1])
    if axis < 0:
        raise ValueError(f"{component} has no face on a grid of {ndim} axes")
    return axis


def physical_region(
    shape: tuple[int, ...],
    cells: tuple[int, ...],
    halo: int,
    name: str,
    staggered: Optional[int] = None,
) -> tuple[slice, ...]:
    """
    the slices of a stored array that hold the physical grid, decided from the stored shape.

    `cells` is the cell count of the level in storage order and `staggered` the axis that
    carries one face more than cells. a dataset the size of the physical grid is returned
    whole; one that is `halo` wider on both ends of every axis loses that halo; any other
    shape is refused by name.
    """
    want = tuple(n + (1 if ax == staggered else 0) for ax, n in enumerate(cells))
    if tuple(shape) == want:
        return tuple(slice(None) for _ in shape)
    if halo > 0 and tuple(shape) == tuple(n + 2 * halo for n in want):
        return tuple(slice(halo, -halo) for _ in shape)
    raise ValueError(
        f"field '{name}' is stored with shape {tuple(shape)}; the grid holds {want} "
        f"and with its halo of {halo} holds {tuple(n + 2 * halo for n in want)}"
    )


def cell_values(field: FieldData, cells: tuple[int, ...], halo: int) -> NDArray:
    """the physical cells of a stored cell-centered field."""
    return field.data[physical_region(field.shape, cells, halo, field.name)]


def face_values(field: FieldData, cells: tuple[int, ...], halo: int) -> NDArray:
    """
    the physical faces of a stored staggered component, first face to last face.

    a stored domain, written with the first grid axis first, must span the dataset.
    """
    extent = tuple(int(n) for n in field.domain.shape)
    if extent not in (field.shape, field.shape[::-1]):
        raise ValueError(
            f"face field '{field.name}' is stored with shape {field.shape} and a "
            f"domain of extent {extent}"
        )
    axis = field.staggered
    if axis is None:
        axis = staggered_axis(field.name, field.ndim)
    return field.data[
        physical_region(field.shape, cells, halo, face_name(field.name), axis)
    ]


def faces_to_cells(faces: NDArray, axis: int) -> NDArray:
    """the mean of the two faces of each cell along the staggered axis."""
    low = [slice(None)] * faces.ndim
    high = [slice(None)] * faces.ndim
    low[axis], high[axis] = slice(0, -1), slice(1, None)
    return 0.5 * (faces[tuple(low)] + faces[tuple(high)])


def cell_centered_b(
    hydro: "HydroFields", component: str, cells: tuple[int, ...], halo: int
) -> Optional[NDArray]:
    """
    the cell-centered magnetic component over the physical cells: the stored cell
    field, or the mean of the two stored faces of each cell in a file that holds the
    faces alone, the faces being those that carry this component. `None` when the file
    holds neither; a file whose face arrays are unnamed is refused with its reason.
    """
    if component in hydro.primitives:
        return cell_values(hydro.primitives[component], cells, halo)
    if hydro.face_refusal is not None:
        raise ValueError(hydro.face_refusal)
    if hydro.magnetic is not None and component in hydro.magnetic:
        field = hydro.magnetic[component]
        faces = face_values(field, cells, halo)
        axis = field.staggered
        return faces_to_cells(faces, staggered_axis(component, faces.ndim) if axis is None else axis)
    return None


def numbered_groups(parent: h5py.Group, prefix: str) -> Result[list[int], str]:
    """
    the numbers of the subgroups named `prefix`_N, which run from 0 without a gap.

    a file that holds partition_0 and partition_2 has lost partition_1: the number of a
    partition or a level is its place in the sequence, so a gap is an error with the
    absent name.
    """
    numbers = sorted(
        int(name[len(prefix) + 1 :])
        for name in parent.keys()
        if name.startswith(prefix + "_") and name[len(prefix) + 1 :].isdigit()
    )
    for expected, found in enumerate(numbers):
        if found != expected:
            return Err(
                f"{prefix}_{expected} is absent while {prefix}_{found} is present; the "
                f"file holds {', '.join(f'{prefix}_{n}' for n in numbers)}"
            )
    return Ok(numbers)


def read_domain(group: h5py.Group) -> Result[Domain, str]:
    """read domain/start and domain/fin datasets."""
    try:
        if "domain" not in group:
            return Err("no domain subgroup found")

        dom = group["domain"]
        start = tuple(dom["start"][()])
        fin = tuple(dom["fin"][()])
        return Ok(Domain(start=start, fin=fin))
    except Exception as e:
        return Err(f"failed to read domain: {e}")


def read_scalar_field(
    parent: h5py.Group, name: str, py_name: Optional[str] = None
) -> Result[FieldData, str]:
    """read a scalar field dataset (primitives or similar)."""
    try:
        if name not in parent:
            return Err(f"field '{name}' not found")

        data = np.asarray(parent[name][()])

        # infer domain from shape (primitives don't have explicit domains)
        domain = Domain(start=tuple([0] * data.ndim), fin=tuple(data.shape))

        return Ok(FieldData(data=data, domain=domain, name=py_name or name))
    except Exception as e:
        return Err(f"failed to read field '{name}': {e}")


def read_face_field(
    mag_group: h5py.Group, cpp_name: str, py_name: str
) -> Result[FieldData, str]:
    """read face-centered magnetic field (has domain and data subgroups)."""
    try:
        if cpp_name not in mag_group:
            return Err(f"magnetic field '{cpp_name}' not found")

        b_group = mag_group[cpp_name]

        # a face component stored as one dataset spans the dataset
        if isinstance(b_group, h5py.Dataset):
            data = np.asarray(b_group[()])
            domain = Domain(start=tuple([0] * data.ndim), fin=tuple(data.shape))
            return Ok(FieldData(data=data, domain=domain, name=py_name))

        # read domain
        domain_result = read_domain(b_group)
        if domain_result.is_err():
            return Err(
                f"failed to read domain for {cpp_name}: {domain_result.error}"
            )

        # read data
        if "data" not in b_group:
            return Err(f"no data dataset in {cpp_name}")

        data = np.asarray(b_group["data"][()])

        return Ok(
            FieldData(data=data, domain=domain_result.value, name=py_name)
        )
    except Exception as e:
        return Err(f"failed to read magnetic field '{cpp_name}': {e}")


def read_primitives(
    hydro_group: h5py.Group,
) -> Result[dict[str, FieldData], str]:
    """read all primitive fields (cell-centered)."""
    if "primitives" not in hydro_group:
        return Err("no primitives group found")

    prim_group = hydro_group["primitives"]

    # C++ names -> Python names. the cell-centered magnetic components (b1, b2, b3)
    # are written into the primitives group by the rust backend; read them here so
    # they are plottable. for 2.5D MHD the out-of-plane B_phi (b3) lives at cell
    # centers alone — the staggered CT set holds faces for the in-plane components —
    # so this mapping is the path by which `simbi plot --field b3` resolves a field
    # (its absence yields zero fields, dimensions=0).
    field_map = {
        "rho": "rho",
        "pre": "p",
        "chi": "chi",
        "v1": "v1",
        "v2": "v2",
        "v3": "v3",
        "b1": "b1",
        "b2": "b2",
        "b3": "b3",
    }

    fields = {}
    for cpp_name, py_name in field_map.items():
        if cpp_name in prim_group:
            field_result = read_scalar_field(prim_group, cpp_name, py_name)
            if field_result.is_err():
                return Err(field_result.error)
            fields[py_name] = field_result.value

    return Ok(fields) if fields else Err("no primitive fields found")


def read_magnetic_fields(
    hydro_group: h5py.Group,
    components: Optional[tuple[str, ...]] = MAGNETIC_COMPONENTS,
) -> Result[Optional[dict[str, FieldData]], str]:
    """
    read the staggered face arrays B1, B2, B3, keyed by the cell component each carries.

    `components` names that component for each grid axis in order (`face_components`).
    a face array that is present and unreadable is an error. `None` components, a file
    that leaves the naming undecided, reads no face.
    """
    if "magnetic" not in hydro_group:
        return Ok(None)  # not MHD, no error

    mag_group = hydro_group["magnetic"]

    fields = {}
    for grid_axis, cpp_name in enumerate(("B1", "B2", "B3")):
        if cpp_name not in mag_group or components is None:
            continue
        if grid_axis >= len(components):
            return Err(
                f"magnetic field '{cpp_name}' is stored on a grid of {len(components)} axes"
            )
        field_result = read_face_field(mag_group, cpp_name, components[grid_axis])
        if field_result.is_err():
            return Err(field_result.error)
        field = field_result.value
        # the storage order reverses the grid axes: grid axis 0 is the last storage axis
        fields[field.name] = FieldData(
            data=field.data,
            domain=field.domain,
            name=field.name,
            staggered=field.ndim - 1 - grid_axis,
        )

    return Ok(fields) if fields else Ok(None)


def read_partition(
    part_group: h5py.Group,
    partition_id: int,
    components: Optional[tuple[str, ...]] = MAGNETIC_COMPONENTS,
) -> Result[PartitionData, str]:
    """read complete partition data."""
    # read owned domain
    try:
        owned_start = tuple(part_group["owned_start"][()])
        owned_fin = tuple(part_group["owned_fin"][()])
        owned_domain = Domain(start=owned_start, fin=owned_fin)
    except Exception as e:
        return Err(f"failed to read owned domain: {e}")

    # read hydro
    if "hydro" not in part_group:
        return Err("no hydro group in partition")

    hydro_group = part_group["hydro"]

    prims_result = read_primitives(hydro_group)
    if prims_result.is_err():
        return Err(f"failed to read primitives: {prims_result.error}")

    mag_result = read_magnetic_fields(hydro_group, components)
    if mag_result.is_err():
        return Err(f"failed to read magnetic fields: {mag_result.error}")

    face_refusal = None
    if components is None and "magnetic" in hydro_group:
        face_refusal = (
            "this two-axis cylindrical checkpoint records no plane (metadata attribute "
            "'cyl_plane', 'rz' or 'rphi'), so the cell component its second face array "
            "carries is undecided; the stored cell components are available"
        )

    hydro = HydroFields(
        primitives=prims_result.value,
        magnetic=mag_result.value,
        face_refusal=face_refusal,
    )

    device_id = int(part_group.attrs.get("device_id", 0))

    return Ok(
        PartitionData(
            owned_domain=owned_domain,
            hydro=hydro,
            device_id=device_id,
            partition_id=partition_id,
        )
    )


def read_mesh_geometry(mesh_group: h5py.Group, level_group: h5py.Group = None) -> Result[MeshGeometry, str]:
    """read mesh configuration."""
    try:
        global_cells = tuple(mesh_group["global_cells"][()])
        halo_radius = int(mesh_group.attrs.get("halo_width", 2))

        # read geometry
        if "geometry" not in mesh_group:
            return Err("no geometry subgroup")

        geo = mesh_group["geometry"]
        metric_val = geo.attrs.get("metric", "cartesian")
        metric = (
            metric_val.decode("utf-8")
            if isinstance(metric_val, bytes)
            else str(metric_val)
        )

        # read dimensions
        rank = len(global_cells)
        dims = []
        spacing_types = []
        spacing_ratios = []

        for dd in range(rank):
            dim_group = geo[f"dim_{dd}"]
            start = float(dim_group.attrs["start"])
            end = float(dim_group.attrs["end"])
            dims.append((start, end))

            spacing_type_val = dim_group.attrs.get("type", "linear")
            spacing_types.append(
                spacing_type_val.decode("utf-8")
                if isinstance(spacing_type_val, bytes)
                else str(spacing_type_val)
            )
            spacing_ratios.append(float(dim_group.attrs.get("ratio", 1.0)))

        # read motion state from level group if present
        coordinate_system = "physical"
        scale_factor_a = 1.0
        scale_factor_adot = 0.0

        if level_group is not None:
            coord_sys_val = level_group.attrs.get("coordinate_system")
            if coord_sys_val:
                coordinate_system = (
                    coord_sys_val.decode("utf-8")
                    if isinstance(coord_sys_val, bytes)
                    else str(coord_sys_val)
                )
            scale_factor_a = float(level_group.attrs.get("scale_factor_a", 1.0))
            scale_factor_adot = float(level_group.attrs.get("scale_factor_adot", 0.0))

        return Ok(
            MeshGeometry(
                dims=tuple(dims),
                global_cells=global_cells,
                spacing_types=tuple(spacing_types),
                spacing_ratios=tuple(spacing_ratios),
                metric=metric,
                halo_radius=halo_radius,
                coordinate_system=coordinate_system,
                scale_factor_a=scale_factor_a,
                scale_factor_adot=scale_factor_adot,
            )
        )
    except Exception as e:
        return Err(f"failed to read mesh geometry: {e}")


def conserved_momenta(level_group: h5py.Group) -> Optional[tuple[str, ...]]:
    """the names of the momentum datasets a level conserves; None without the group."""
    if "conserved" not in level_group:
        return None
    return tuple(name for name in ("m1", "m2", "m3") if name in level_group["conserved"])


def admitted_velocity_counts(metadata: Metadata) -> tuple[int, ...]:
    """
    the numbers of velocity components a level of this regime, grid and background
    stores, as the run dispatches them: three for a magnetized gas and on three grid
    axes; one for a gas on a line; for a gas on a plane two (one per grid axis) or three
    (with the velocity off the plane), except that the curved cylindrical (R, z) plane
    and the kerr spherical (r, theta) plane carry the azimuthal momentum and store three.
    """
    ndim, regime = metadata.dimensions, metadata.regime
    if "mhd" in regime or ndim == 3:
        return (3,)
    if ndim == 1:
        return (1,)
    spacetime = metadata.spacetime or "minkowski"
    chart = chart_of(ndim, metadata.coord_system, metadata.cyl_plane or "")
    if chart is not None and spacetime != "minkowski":
        if (chart.system, chart.grid_axes) == ("cylindrical", (0, 2)):
            return (3,)
        if chart.system == "spherical" and spacetime == "kerr_ks":
            return (3,)
    return (2, 3)


def velocity_layout(level: "LevelData", metadata: Metadata) -> tuple[int, Optional[str]]:
    """
    the number of velocity components a level stores, and why its datasets contradict
    one another (None where they agree).

    a level stores its velocity as v1..vk in every partition and conserves one momentum
    component per velocity component, m1..mk, with k one of `admitted_velocity_counts`.

    the count is read from four pieces together: the momentum names, the velocity names
    of each partition, the regime and the admitted layouts. a velocity vector that stops
    short of an admitted count the momenta name is a level with a missing primitive: the
    count is the one the momenta name and the absent component is reported when a
    quantity reads it. every other disagreement is a contradiction, returned with the
    names found, and the count is the largest any piece names so that each component a
    caller might ask for exists as a name.
    """
    regime, ndim = metadata.regime, metadata.dimensions
    admitted = admitted_velocity_counts(metadata)
    stored = [
        tuple(name for name in ("v1", "v2", "v3") if name in partition.hydro.primitives)
        for partition in level.partitions
    ]
    velocity = stored[0] if stored else ()
    momenta = level.conserved_momenta
    prefix = lambda names, stem: names == tuple(f"{stem}{ii + 1}" for ii in range(len(names)))
    found = f"level {level.level_id} stores {', '.join(velocity) or 'no velocity component'}"
    if momenta is not None:
        found += f" and conserves {', '.join(momenta) or 'no momentum component'}"
    largest = max([len(velocity), len(momenta or ()), min(admitted)])
    rule = (
        f"a {regime} level on {ndim} grid ax{'is' if ndim == 1 else 'es'} stores"
        f" {' or '.join(str(n) for n in admitted)} velocity components, v1 onward, and"
        f" conserves one momentum component for each"
    )
    if any(names != velocity for names in stored):
        return largest, f"the partitions of level {level.level_id} store different velocity components {stored}; {rule}"
    if not prefix(velocity, "v") or (momenta is not None and not prefix(momenta, "m")):
        return largest, f"{found}; {rule}"
    if momenta is None:
        # a file without conserved datasets: the admitted layouts and the primitives
        # decide. where one layout is admitted, a shorter vector lacks a primitive
        if len(velocity) in admitted:
            return len(velocity), None
        if len(admitted) == 1 and len(velocity) < admitted[0]:
            return admitted[0], None
        return largest, f"{found}; {rule}"
    if len(momenta) not in admitted or len(velocity) > len(momenta):
        return largest, f"{found}; {rule}"
    return len(momenta), None


# attributes the writer records on every checkpoint and began to record after
# `spacetime` (2026-07-12): the element type of the field datasets (2026-11-22)
RECORDED_AFTER_SPACETIME = ("field_precision",)
# the scalars a curved background records beside its name, zero values included
BACKGROUND_SCALARS = {
    "minkowski": (),
    "schwarzschild_ks": ("schwarzschild_mass",),
    "kerr_ks": ("schwarzschild_mass", "kerr_spin"),
}


def background_refusal(attrs: Any) -> Optional[str]:
    """
    why the background metadata of a checkpoint contradicts itself; None where it is
    whole.

    the writer records `spacetime` on every checkpoint since 2026-07-12 and, on a curved
    background, the scalars of its metric (`schwarzschild_mass`, and `kerr_spin` on
    kerr), a zero mass included. a file from before that date records none of the three
    and reads as flat. a file that carries a later attribute and no `spacetime`, a
    curved file without one of its scalars, and a flat file with a nonzero one are each
    refused with the name of the attribute.

    the mass is a finite number, zero or positive. a run starts on a curved background
    with a positive mass; zero is kept as the massless curved chart, flat space in the
    coordinate basis. the spin is the specific angular momentum a = J / M in the units
    of the mass, a finite number of either sign (the sign is the sense of rotation about
    +z) with |a| <= M, the range a run starts with: a horizon exists.
    """
    if "spacetime" not in attrs:
        later = [name for name in RECORDED_AFTER_SPACETIME if name in attrs]
        scalars = [name for name in ("schwarzschild_mass", "kerr_spin") if name in attrs]
        if later or scalars:
            return (
                f"metadata records no 'spacetime' beside {(later + scalars)!r}; the writer"
                f" records the background on every checkpoint that carries those"
            )
        return None
    value = attrs["spacetime"]
    spacetime = value.decode("utf-8") if isinstance(value, bytes) else str(value)
    for name in BACKGROUND_SCALARS.get(spacetime, ()):
        if name not in attrs:
            return (
                f"metadata records spacetime '{spacetime}' and no '{name}'; a checkpoint"
                f" on that background records it, a zero value included"
            )
    for name in BACKGROUND_SCALARS.get(spacetime, ()):
        value = float(attrs[name])
        if not np.isfinite(value):
            return (
                f"metadata records {name} = {value!r} on spacetime '{spacetime}'; the"
                f" scalars of a background are finite numbers"
            )
        if name == "schwarzschild_mass" and value < 0.0:
            return (
                f"metadata records schwarzschild_mass = {value!r} on spacetime"
                f" '{spacetime}'; the mass of a background is zero or positive"
            )
    if spacetime == "kerr_ks":
        mass, spin = float(attrs["schwarzschild_mass"]), float(attrs["kerr_spin"])
        if abs(spin) > mass:
            return (
                f"metadata records kerr_spin = {spin!r} beside schwarzschild_mass ="
                f" {mass!r} on spacetime 'kerr_ks'; a run starts with |kerr_spin| <="
                f" schwarzschild_mass, the range in which the hole has a horizon"
            )
    if spacetime == "minkowski":
        for name in ("schwarzschild_mass", "kerr_spin"):
            if name in attrs and float(attrs[name]) != 0.0:
                return (
                    f"metadata records spacetime 'minkowski' and {name} ="
                    f" {float(attrs[name])!r}; a flat checkpoint records no such scalar"
                )
    return None


def read_level(
    level_group: h5py.Group,
    level_id: int,
    components: Optional[tuple[str, ...]] = MAGNETIC_COMPONENTS,
) -> Result[LevelData, str]:
    """read complete level data."""
    # read mesh
    if "mesh" not in level_group:
        return Err(f"no mesh in level_{level_id}")

    mesh_result = read_mesh_geometry(level_group["mesh"], level_group)
    if mesh_result.is_err():
        return Err(
            f"failed to read mesh for level_{level_id}: {mesh_result.error}"
        )

    # read all partitions
    numbers = numbered_groups(level_group, "partition")
    if numbers.is_err():
        return Err(f"level_{level_id}: {numbers.error}")
    partitions = []
    for partition_id in numbers.value:
        part_result = read_partition(
            level_group[f"partition_{partition_id}"], partition_id, components
        )
        # a partition that is present and unreadable fails the read with its reason: a
        # stitched field with the partition left out would show zero holes
        if part_result.is_err():
            return Err(
                f"level_{level_id} partition_{partition_id}: {part_result.error}"
            )
        partitions.append(part_result.value)

    if not partitions:
        return Err(f"no valid partitions in level_{level_id}")

    iso_cs2 = None
    if "iso_cs2" in level_group:
        cs2_result = read_scalar_field(level_group, "iso_cs2")
        if cs2_result.is_err():
            return Err(f"failed to read iso_cs2 for level_{level_id}: {cs2_result.error}")
        iso_cs2 = cs2_result.value

    return Ok(
        LevelData(
            level_id=level_id,
            mesh=mesh_result.value,
            partitions=partitions,
            iso_cs2=iso_cs2,
            conserved_momenta=conserved_momenta(level_group),
        )
    )


def read_metadata(meta_group: h5py.Group) -> Result[Metadata, str]:
    """read simulation metadata."""
    try:
        attrs = meta_group.attrs
        refused = background_refusal(attrs)
        if refused is not None:
            return Err(refused)

        # helper to decode bytes to str
        def decode_str(val):
            return val.decode("utf-8") if isinstance(val, bytes) else str(val)

        # read boundary conditions if present
        bcs = ()
        if "boundary_conditions" in meta_group:
            bc_group = meta_group["boundary_conditions"]
            num_bcs = len(
                [k for k in bc_group.attrs.keys() if k.startswith("bc_")]
            )
            bcs = tuple(
                decode_str(bc_group.attrs[f"bc_{i}"]) for i in range(num_bcs)
            )
        elif "boundary_conditions" in attrs:
            bcs = tuple(
                boundary.strip()
                for boundary in decode_str(attrs["boundary_conditions"]).split(",")
                if boundary.strip()
            )

        return Ok(
            Metadata(
                # time
                time=float(attrs["time"]),
                dt=float(attrs["dt"]),
                dlogt=float(attrs["dlogt"]),
                tend=float(attrs["tend"]),
                iteration=int(attrs["iteration"]),
                checkpoint_index=int(attrs["checkpoint_index"]),
                # physics
                gamma=float(attrs["gamma"]),
                cfl=float(attrs["cfl"]),
                plm_theta=float(attrs["plm_theta"]),
                viscosity=float(attrs.get("viscosity", 0.0)),
                resistivity=float(attrs.get("resistivity", 0.0)),
                # domain
                dimensions=int(attrs["dimensions"]),
                coord_system=decode_str(attrs["coord_system"]),
                halo_radius=int(attrs["halo_radius"]),
                # flags
                is_mhd=bool(attrs["is_mhd"]),
                is_relativistic=bool(attrs.get("is_relativistic", False)),
                # enums
                regime=normalize_regime(decode_str(attrs["regime"])),
                solver=decode_str(attrs["solver"]),
                reconstruction=decode_str(attrs["reconstruction"]),
                timestepping=decode_str(attrs["timestepping"]),
                # optional
                checkpoint_interval=float(
                    attrs.get("checkpoint_interval", 0.0)
                ),
                x1_spacing=decode_str(attrs.get("x1_spacing", "linear")),
                x1_spacing_ratio=float(attrs.get("x1_spacing_ratio", 1.0)),
                x2_spacing=decode_str(attrs.get("x2_spacing", "linear")),
                x2_spacing_ratio=float(attrs.get("x2_spacing_ratio", 1.0)),
                x3_spacing=decode_str(attrs.get("x3_spacing", "linear")),
                x3_spacing_ratio=float(attrs.get("x3_spacing_ratio", 1.0)),
                boundary_conditions=bcs,
                cyl_plane=decode_str(attrs["cyl_plane"]) if "cyl_plane" in attrs else "",
                initial_time=float(attrs.get("initial_time", attrs["time"])),
                sound_speed=(
                    float(attrs["sound_speed"])
                    if "sound_speed" in attrs
                    else None
                ),
                eos=decode_str(attrs.get("eos", "")),
                wb_reconstruction=(
                    bool(attrs["wb_reconstruction"])
                    if "wb_reconstruction" in attrs
                    else None
                ),
                spacetime=decode_str(attrs.get("spacetime", "minkowski")),
                schwarzschild_mass=float(attrs.get("schwarzschild_mass", 0.0)),
                kerr_spin=float(attrs.get("kerr_spin", 0.0)),
                equilibrium_target=decode_str(attrs.get("equilibrium_target", "")),
                poynting_energy_flux=bool(attrs.get("poynting_energy_flux", False)),
                ct_method=decode_str(attrs.get("ct_method", "")),
                coupled_rk3=bool(attrs.get("coupled_rk3", False)),
                ppm_flatten_onset=(
                    float(attrs["ppm_flatten_onset"]) if "ppm_flatten_onset" in attrs else None
                ),
                ppm_flatten_full=(
                    float(attrs["ppm_flatten_full"]) if "ppm_flatten_full" in attrs else None
                ),
            )
        )
    except Exception as e:
        return Err(f"failed to read metadata: {e}")


# =============================================================================
# top-level reader
# =============================================================================


def read_checkpoint(filename: str) -> Result[Checkpoint, str]:
    """read complete checkpoint file (v2.0 only)."""
    try:
        with h5py.File(filename, "r") as f:
            # check version
            version = f.attrs.get("format_version", "unknown")
            # handle bytes or string
            version_str = (
                version.decode("utf-8")
                if isinstance(version, bytes)
                else str(version)
            )
            if not version_str.startswith("2"):
                return Err(
                    f"unsupported format version: {version_str}. "
                    "only v2.0 is supported. use legacy reader for v1.0."
                )

            # read metadata
            if "metadata" not in f:
                return Err("no metadata group")

            meta_result = read_metadata(f["metadata"])
            if meta_result.is_err():
                return Err(f"failed to read metadata: {meta_result.error}")

            metadata = meta_result.value
            components = face_components(
                metadata.dimensions, metadata.coord_system, metadata.cyl_plane
            )

            # read all levels. a level that is present and unreadable fails the read
            # with its reason: a refined plot with its fine level left out looks like
            # missing physics
            numbers = numbered_groups(f, "level")
            if numbers.is_err():
                return Err(numbers.error)
            levels = []
            for level_id in numbers.value:
                level_result = read_level(f[f"level_{level_id}"], level_id, components)
                if level_result.is_err():
                    return Err(level_result.error)
                levels.append(level_result.value)

            if not levels:
                return Err("no valid levels found")

            return Ok(
                Checkpoint(
                    metadata=meta_result.value,
                    levels=levels,
                )
            )

    except FileNotFoundError:
        return Err(f"file not found: {filename}")
    except Exception as e:
        return Err(f"failed to read checkpoint '{filename}': {e}")


# =============================================================================
# convenience accessors
# =============================================================================


def get_base_fields(
    checkpoint: Checkpoint, unpad: bool = True, magnetic: str = "cell"
) -> dict[str, NDArray]:
    """
    extract base-level fields as simple dict[str, array].

    useful for visualization and analysis that works from whole fields.
    assumes single partition at level 0.

    magnetic field names, in coordinate order ((B_R, B_phi, B_z) on every cylindrical grid):
      b1, b2, b3                 cell-centered components, shaped like rho. with
                                 `unpad=True` a file that stores the faces alone gives
                                 the mean of the two faces of each cell.
      b1_face, b2_face, b3_face  the staggered face arrays of the same components, first
                                 physical face to last, one entry more than cells along
                                 the normal axis. the faces are stored without halo, so
                                 `unpad` leaves them whole. on the cylindrical (R, z)
                                 plane the axial faces, stored as B2, are b3_face, and
                                 b2, the azimuthal component, has no faces.
    `magnetic="face"` keeps the earlier naming for a caller written against it: b1, b2,
    b3 hold the staggered face arrays where the file stores them, numbered by grid axis.
    a two-axis cylindrical file that records no plane refuses that request with its
    reason, the component of its second face array being undecided.
    """
    if magnetic not in ("cell", "face"):
        raise ValueError(f"magnetic must be 'cell' or 'face', got {magnetic!r}")
    base = checkpoint.base_level()
    if base.num_partitions != 1:
        raise ValueError(
            f"get_base_fields requires single partition, "
            f"got {base.num_partitions}"
        )

    partition = base.partitions[0]
    cells = tuple(base.mesh.global_cells)
    halo = base.mesh.halo_radius
    if magnetic == "face" and partition.hydro.face_refusal is not None:
        raise ValueError(f"get_base_fields(magnetic='face'): {partition.hydro.face_refusal}")

    fields = {}
    for name, field in partition.hydro.primitives.items():
        fields[name] = cell_values(field, cells, halo) if unpad else field.data

    if partition.hydro.has_magnetic:
        for name, field in partition.hydro.magnetic.items():
            faces = face_values(field, cells, halo) if unpad else field.data
            fields[face_name(name)] = faces
            if magnetic == "face":
                # the earlier naming follows the grid axis of the stored array
                grid_name = name if field.staggered is None else f"b{field.ndim - field.staggered}"
                fields[grid_name] = faces
            elif name not in fields and unpad:
                fields[name] = cell_centered_b(partition.hydro, name, cells, halo)

    return fields
