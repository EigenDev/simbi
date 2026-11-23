# =============================================================================
# test_field_precision_arms.py
#
# every flat cartesian arm a single-precision run admits, through the ordinary
# `simbi run`: newtonian and relativistic MHD of an ideal gas in one, two and
# three dimensions on a periodic box. the state is smooth and moving, and each
# staggered component varies along every axis but its own, so the seeded faces
# carry zero divergence and every axis of the grid takes part in the update:
# in one dimension the transverse field varies along the line, and in three
# the field and the flow vary along the third axis.
# each arm runs in f64 and in f32 and holds
# - every field dataset stored and named in the run's precision
# - the transverse field moved, and in three dimensions the state varies along
#   the third axis
# - the face divergence, computed here from the stored faces in double
#   precision, at the precision's roundoff
# - the f32 pressure on the f64 run's to accumulated single-precision rounding,
#   and apart from it by far more than double roundoff
# - a scheduled f32 checkpoint resumed with no precision flag at the bits of
#   the uninterrupted run
#
# run: pytest -m simulation simbi/simulation/tests/test_field_precision_arms.py
# =============================================================================
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph

pytestmark = [pytest.mark.simulation, ph.cpu_only]

CELLS = {1: (32, 1, 1), 2: (16, 12, 1), 3: (10, 8, 6)}
END_TIME, INTERVAL = "0.12", "0.05"
DTYPE = {"f32": np.float32, "f64": np.float64}

ARM = '''
import json
import math
import os
from functools import partial
from typing import Annotated

from simbi import ProblemParam, SimbiProblem
from simbi.types import BoundaryCondition, CoordSystem, Regime, Solver

DIMS = int(os.environ["ARM_DIMS"])
CELLS = {1: (32, 1, 1), 2: (16, 12, 1), 3: (10, 8, 6)}[DIMS]
TAU = 2.0 * math.pi


def gas(x, y, z):
    return (
        1.0 + 0.2 * math.sin(TAU * x),
        0.05 + 0.1 * math.sin(TAU * y),
        0.1 * math.cos(TAU * x) + 0.1 * math.sin(TAU * z),
        0.1 * math.sin(TAU * x),
        1.0 + 0.1 * math.cos(TAU * x),
    )


def field(axis, x, y, z):
    # each component is uniform along its own axis: the seeded faces carry zero divergence
    if axis == 0:
        return 0.3 + 0.1 * math.sin(TAU * y) + 0.1 * math.sin(TAU * z)
    if axis == 1:
        return 0.2 + 0.1 * math.sin(TAU * x) + 0.05 * math.sin(TAU * z)
    return 0.1 + 0.1 * math.cos(TAU * x) + 0.1 * math.sin(TAU * y)


class Arm(SimbiProblem):
    adiabatic_index: Annotated[float, ProblemParam(5.0 / 3.0, description="adiabatic index")]
    resolution: Annotated[tuple[int, int, int], ProblemParam(CELLS, description="grid resolution")]
    bounds: Annotated[list[tuple[float, float]], ProblemParam([(0.0, 1.0)] * DIMS, description="domain boundaries")]
    coord_system: Annotated[CoordSystem, ProblemParam(CoordSystem.CARTESIAN, description="coordinate system")]
    regime: Annotated[Regime, ProblemParam(Regime(os.environ["ARM_REGIME"]), description="physics regime")]
    solver: Annotated[Solver, ProblemParam(Solver.HLLE, description="numerical solver")]
    boundary_conditions: Annotated[list[BoundaryCondition], ProblemParam([BoundaryCondition.PERIODIC], description="boundary conditions")]
    end_time: Annotated[float, ProblemParam(0.12, cli=True, checkpoint_safe=True, description="end time")]
    gpus: Annotated[int, ProblemParam(int(os.environ.get("ARM_TILES", "1")), ge=1, checkpoint_safe=True, description="in-process tiles")]
    decompose: Annotated[list[list[int]], ProblemParam(json.loads(os.environ.get("ARM_CUTS", "[]")), checkpoint_safe=True, description="the cell each axis is cut at")]

    def initial_primitive_state(self):
        ni, nj, nk = CELLS
        cells = (ni, nj, nk)

        def at(index, axis, staggered):
            # the coordinate of a cell center, or of the lower face on the staggered axis; an axis
            # the grid lacks sits at zero
            if axis >= DIMS:
                return 0.0
            return (index + (0.0 if staggered else 0.5)) / cells[axis]

        def gas_state():
            for kk in range(nk):
                for jj in range(nj):
                    for ii in range(ni):
                        yield gas(at(ii, 0, False), at(jj, 1, False), at(kk, 2, False))

        def b_field(axis):
            for kk in range(nk + (axis == 2)):
                for jj in range(nj + (axis == 1)):
                    for ii in range(ni + (axis == 0)):
                        yield field(axis, at(ii, 0, axis == 0), at(jj, 1, axis == 1), at(kk, 2, axis == 2))

        return (gas_state, partial(b_field, 0), partial(b_field, 1), partial(b_field, 2))
'''


def _run(script: Path, out: Path, regime: str, dims: int, *flags: str) -> None:
    cmd = ["-m", "simbi.cli", "run", str(script), "--data-directory", str(out), "--end-time", END_TIME, "--checkpoint-interval", INTERVAL, *flags]
    env = dict(ph.environment(), ARM_DIMS=str(dims), ARM_REGIME=regime)
    done = subprocess.run([sys.executable, *cmd], capture_output=True, text=True, timeout=900, env=env)
    assert done.returncode == 0, f"{regime} {dims}D {' '.join(flags)} failed:\n{done.stdout[-1500:]}\n{done.stderr[-3000:]}"


def _only(out: Path, pattern: str) -> Path:
    found = sorted(out.glob(pattern))
    assert len(found) == 1, f"{out} holds {sorted(p.name for p in out.glob('*.h5'))}"
    return found[0]


def _fields(path: Path) -> dict[str, np.ndarray]:
    """the datasets a run's field precision governs: the conserved state, the saved primitives and the faces"""
    out = {}
    with h5py.File(path, "r") as f:
        f["level_0"].visititems(lambda name, item: out.__setitem__(name, item[()]) if isinstance(item, h5py.Dataset) else None)
    return {name: data for name, data in out.items() if name.startswith("conserved/") or "/primitives/" in name or "/magnetic/" in name and name.endswith("/data")}


def _clock(path: Path) -> tuple[int, float]:
    with h5py.File(path, "r") as f:
        return int(f["level_0"].attrs["iteration"]), float(f["level_0"].attrs["time"])


def _named(path: Path) -> str:
    with h5py.File(path, "r") as f:
        named = f["metadata"].attrs["field_precision"]
    return named.decode() if isinstance(named, bytes) else str(named)


def _face(fields: dict[str, np.ndarray], axis: int) -> np.ndarray:
    return np.asarray(fields[f"partition_0/hydro/magnetic/B{axis + 1}/data"], dtype=np.float64)


def _divergence(fields: dict[str, np.ndarray], dims: int) -> float:
    """the largest face divergence of the stored faces times the first axis's cell width, over the
    field's scale, in double precision: storage runs from the last axis to the first, and the faces
    of an axis are one longer along it"""
    cells = CELLS[dims][:dims]
    total = np.zeros(cells[::-1])
    for axis in range(dims):
        face = _face(fields, axis).reshape([cells[a] + (a == axis) for a in range(dims)][::-1])
        total += np.diff(face, axis=dims - 1 - axis) * (cells[axis] / cells[0])
    return float(np.abs(total).max() / 0.3)


@pytest.mark.parametrize(("regime", "dims"), [("nmhd", 1), ("nmhd", 2), ("nmhd", 3), ("rmhd", 1), ("rmhd", 2), ("rmhd", 3)])
def test_a_flat_magnetized_arm_runs_in_both_precisions(tmp_path: Path, regime: str, dims: int) -> None:
    script = tmp_path / "arm.py"
    script.write_text(ARM)
    _run(script, tmp_path / "wide", regime, dims)
    _run(script, tmp_path / "narrow", regime, dims, "--field-precision", "f32")
    final = {"f64": _only(tmp_path / "wide", "*final*.h5"), "f32": _only(tmp_path / "narrow", "*final*.h5")}
    steps = _clock(final["f64"])[0]
    assert steps >= 6 and _clock(final["f64"])[1] == float(END_TIME) == _clock(final["f32"])[1], f"clocks {_clock(final['f64'])} and {_clock(final['f32'])}"
    for precision, path in final.items():
        fields, initial = _fields(path), _fields(_only(path.parent, "*000_000*.h5"))
        assert sum("/magnetic/" in name for name in fields) == dims and any("/primitives/" in name for name in fields), sorted(fields)
        wrong = {name: str(data.dtype) for name, data in fields.items() if data.dtype != DTYPE[precision]}
        assert not wrong and _named(path) == precision, f"{precision}: {wrong}, named {_named(path)}"
        epsilon = float(np.finfo(DTYPE[precision]).eps)
        # the transverse field moved: its saved cell value along the second axis
        moved = float(np.abs(fields["partition_0/hydro/primitives/b2"].astype(np.float64) - initial["partition_0/hydro/primitives/b2"]).max())
        assert moved > 1.0e-3, f"{precision}: the transverse field moved by {moved:e}"
        if dims == 1:
            # the normal field of a line is uniform and stays so to the bit
            assert np.unique(_face(fields, 0)).size == 1, f"{precision}: the normal field of the line varies"
        else:
            assert any((_face(fields, axis) != _face(initial, axis)).any() for axis in range(dims)), f"{precision}: the faces never moved"
            assert _divergence(initial, dims) <= 2.0 * epsilon, f"{precision}: the seeded faces carry a divergence {_divergence(initial, dims):e}"
            assert _divergence(fields, dims) <= 4.0 * steps * epsilon, f"{precision}: face divergence {_divergence(fields, dims):e} after {steps} steps"
        if dims == 3:
            # the third axis takes part: the pressure, seeded uniform along it, varies along it.
            # the saved initial pressure is the one the recovery returns from the seeded conserved
            # state: uniform along the axis to the recovery's convergence and the precision's
            # rounding (measured 1.3e-13 in f64 and 4.8e-7 in f32 for the relativistic gas). the
            # evolved variation measures 1.0e-2 (relativistic) and 2.4e-2 (newtonian)
            pressure = fields["partition_0/hydro/primitives/pre"].astype(np.float64)
            seeded = initial["partition_0/hydro/primitives/pre"].astype(np.float64)
            core = (slice(3, -3),) * 3
            assert float(np.abs(np.diff(seeded[core], axis=0)).max()) <= 1.0e-6, "the pressure is seeded varying along the third axis"
            assert float(np.abs(np.diff(pressure[core], axis=0)).max()) > 1.0e-3, f"{precision}: the pressure stayed uniform along the third axis"
    # the two precisions are two runs of one state
    narrow, wide = _fields(final["f32"]), _fields(final["f64"])
    assert sorted(narrow) == sorted(wide)
    name = "partition_0/hydro/primitives/pre"
    gap = float(np.abs(narrow[name].astype(np.float64) - wide[name]).max() / np.abs(wide[name]).max())
    assert 1.0e3 * np.finfo(np.float64).eps < gap <= 8.0 * steps * np.finfo(np.float32).eps, f"the pressures differ by {gap:e} after {steps} steps"
    # a scheduled single-precision checkpoint resumes with no flag at the uninterrupted bits
    scheduled = sorted(p for p in (tmp_path / "narrow").glob("*.h5") if "final" not in p.name and "000_000" not in p.name)
    assert scheduled and 0 < _clock(scheduled[0])[0] < _clock(final["f32"])[0], f"no checkpoint inside the run: {[p.name for p in scheduled]}"
    _run(script, tmp_path / "resumed", regime, dims, "--checkpoint", str(scheduled[0]))
    resumed = _fields(_only(tmp_path / "resumed", "*final*.h5"))
    for key, data in narrow.items():
        assert data.dtype == resumed[key].dtype and data.tobytes() == resumed[key].tobytes(), f"resumed f32: {key} differs in {int((data != resumed[key]).sum())} values"
    assert _clock(_only(tmp_path / "resumed", "*final*.h5")) == _clock(final["f32"])
