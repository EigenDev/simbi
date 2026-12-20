# =============================================================================
# analytic_checkpoint.py
#
# writes one level of a version 2 checkpoint from arrays the caller evaluates
# in closed form, for tests of derived quantities against analytic states.
# - `grid` builds the cell edges and midpoints of each grid axis, independent of
#   the reader's coordinate generation
# - `write_state` stores the given cell arrays (storage order, first grid axis
#   last) with a halo of sentinel values around them
#
# usage:
#   edges, mid = grid([(1.0, 3.0), (-1.0, 2.0)], (7, 5))
#   R, z = mid[0][None, :], mid[1][:, None]
#   path = write_state(tmp_path, "nmhd", "cylindrical", [(1.0, 3.0), (-1.0, 2.0)], (7, 5),
#                      {"rho": rho, "p": p, "v1": vR, "v2": vphi, "v3": vz}, cyl_plane="rz")
#   sim = SimData(read_checkpoint(str(path)).unwrap())
# =============================================================================

import h5py
import numpy as np

GAMMA = 5.0 / 3.0
HALO = 2
# the value of every halo cell: a read that reaches the halo fails on values
SENTINEL = -99.0
STORED_NAME = {"p": "pre"}


def grid(bounds, cells, spacing=None):
    """the cell edges and midpoints of each grid axis, in grid order. `cells` is the
    cell count of each grid axis in grid order; `spacing` is "linear" or "log" an axis."""
    spacing = spacing or ["linear"] * len(cells)
    edges = []
    for (lo, hi), count, kind in zip(bounds, cells, spacing):
        if kind == "log":
            edges.append(lo * (hi / lo) ** (np.arange(count + 1) / count))
        else:
            edges.append(lo + (hi - lo) * np.arange(count + 1) / count)
    return edges, [0.5 * (e[1:] + e[:-1]) for e in edges]


def write_state(
    directory,
    regime,
    coord_system,
    bounds,
    cells,
    fields,
    *,
    cyl_plane=None,
    spacing=None,
    spacetime=None,
    mass=None,
    spin=None,
    conserved=None,
    gamma=GAMMA,
    name="state.h5",
):
    """
    one level, one partition. `bounds` and `cells` are in grid order; every array of
    `fields` has the storage shape `cells[::-1]`. names: rho, p, v1, v2, v3, b1, b2, b3,
    chi. `spacetime`, `mass` and `spin` are recorded as the writer of a curved run
    records them. `conserved` holds the cell arrays of the conserved datasets of the
    level (den, m1, m2, m3, nrg), stored with the same halo.
    """
    ndim = len(cells)
    shape = tuple(cells[::-1])
    spacing = spacing or ["linear"] * ndim
    path = directory / name
    with h5py.File(path, "w") as file:
        file.attrs["format_version"] = "2.0"
        metadata = file.create_group("metadata")
        metadata.attrs.update(
            time=0.0, dt=0.01, dlogt=0.0, tend=1.0, iteration=0,
            checkpoint_index=0, gamma=gamma, cfl=0.3, plm_theta=1.5,
            dimensions=ndim, coord_system=coord_system, halo_radius=HALO,
            is_mhd="mhd" in regime, is_relativistic=regime in ("rhd", "rmhd"),
            regime=regime, eos="ideal",
            solver="hlle", reconstruction="plm", timestepping="rk2",
        )
        if cyl_plane is not None:
            metadata.attrs["cyl_plane"] = cyl_plane
        if spacetime is not None:
            metadata.attrs["spacetime"] = spacetime
        if mass is not None:
            metadata.attrs["schwarzschild_mass"] = mass
        if spin is not None:
            metadata.attrs["kerr_spin"] = spin
        level = file.create_group("level_0")
        mesh = level.create_group("mesh")
        # the level stores its cell counts in storage order and its axes in that order too
        mesh["global_cells"] = shape
        mesh.attrs["halo_width"] = HALO
        geometry = mesh.create_group("geometry")
        geometry.attrs["metric"] = coord_system
        for storage_axis in range(ndim):
            grid_axis = ndim - 1 - storage_axis
            geometry.create_group(f"dim_{storage_axis}").attrs.update(
                start=bounds[grid_axis][0], end=bounds[grid_axis][1], type=spacing[grid_axis]
            )
        partition = level.create_group("partition_0")
        partition["owned_start"] = (0,) * ndim
        partition["owned_fin"] = shape
        primitives = partition.create_group("hydro/primitives")
        for field, values in fields.items():
            values = np.broadcast_to(np.asarray(values, dtype=float), shape)
            primitives[STORED_NAME.get(field, field)] = np.pad(values, HALO, constant_values=SENTINEL)
        if conserved is not None:
            group = level.create_group("conserved")
            for field, values in conserved.items():
                values = np.broadcast_to(np.asarray(values, dtype=float), shape)
                group[field] = np.pad(values, HALO, constant_values=SENTINEL)
    return path
