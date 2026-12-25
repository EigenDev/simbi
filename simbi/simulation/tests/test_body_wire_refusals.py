# =============================================================================
# test_body_wire_refusals.py
#
# the immersed-body wire a python problem hands the backend, where a supplied
# value cannot be read, on validation and on a run:
# - a rigid shape whose wire json cannot serialize (a numpy scalar radius
#   given through `Shape.from_wire`) is refused with the field path; the same
#   wire with a python float runs and moves the body force away from the
#   run without a shape, so the refusal guards a value that changes the result
# - a shape of an unknown kind is refused with the parser's list of kinds
# - a magnetic slip group missing a scale is refused with the field path
# every refusal is a `ValueError` raised before any file is written.
#
# run: pytest -m simulation simbi/simulation/tests/test_body_wire_refusals.py
# =============================================================================
from dataclasses import replace
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation import runner
from simbi.types.bodies import ImmersedBodyConfig
from simbi.types.shape import Shape
from simbi_configs.examples.ibm.magnetic_slip_sink import MagneticSlipBondiSink
from simbi_configs.examples.ibm.tumbling_body import TumblingBody

pytestmark = [
    pytest.mark.simulation,
    pytest.mark.skipif(runner._load_backend("cpu") is None, reason="rust cpu_ext backend not built"),
]

SHAPE_PATH = "immersed_bodies[0].rigid.shape"
# every kind the shape parser reads
SHAPE_KINDS = ("sphere", "box", "cylinder", "union", "intersect", "complement", "translated", "rotated")


def _card(shape: Shape | None, directory: Path) -> TumblingBody:
    """the tumbling card held still on a 16-cell cube, its shape replaced by `shape`"""

    class StillCard(TumblingBody):
        @property
        def immersed_bodies(self) -> list[ImmersedBodyConfig]:
            return [
                replace(body, two_way_coupling=False, rigid=replace(body.rigid, omega=0.0, shape=shape))
                for body in super().immersed_bodies
            ]

    return StillCard(resolution=(16, 16, 16), end_time=1e-6, data_directory=directory)


def _sphere_wire(radius) -> Shape:
    return Shape.from_wire({"kind": "sphere", "center": [0.0, 0.0, 0.0], "radius": radius})


def _force(directory: Path) -> float:
    (final,) = directory.glob("*final*.h5")
    with h5py.File(final, "r") as checkpoint:
        return float(checkpoint["body_diagnostics/force"][0, 0, 0])


def _assert_refused_before_output(problem, directory: Path, *fragments: str) -> None:
    """validation and a run of `problem` each raise a `ValueError` holding every fragment, and the
    data directory holds no file afterwards"""
    for entry in (runner.validate_problem, lambda p: runner.run(p, max_steps=1)):
        with pytest.raises(ValueError) as refused:
            entry(problem)
        said = " ".join(str(refused.value).split())
        for fragment in fragments:
            assert fragment in said, f"the refusal reads {said!r}"
    written = sorted(path.name for path in directory.rglob("*") if path.is_file()) if directory.exists() else []
    assert written == [], f"a refused request wrote {written}"


def test_a_shape_wire_that_cannot_cross_to_the_backend_is_refused_by_name(tmp_path: Path) -> None:
    # the premise: the wire holds a numpy scalar, which the json encoder of the boundary cannot write
    wire = _sphere_wire(np.float32(0.5))
    assert isinstance(wire.to_wire()["radius"], np.float32)
    _assert_refused_before_output(_card(wire, tmp_path / "float32"), tmp_path / "float32", SHAPE_PATH, "float32")


def test_a_supplied_shape_changes_the_run_against_an_absent_one(tmp_path: Path) -> None:
    # the control the refusal stands beside: a wire of python floats reaches the backend, and the
    # body it describes acts on the gas differently from the analytic sphere of an absent shape
    for case, shape in (("native", _sphere_wire(0.5)), ("absent", None)):
        problem = _card(shape, tmp_path / case)
        runner.validate_problem(problem)
        runner.run(problem, max_steps=1)
    native, absent = _force(tmp_path / "native"), _force(tmp_path / "absent")
    assert np.isfinite(native) and np.isfinite(absent)
    assert native != absent, f"the supplied sphere left the body force at the absent shape's {absent}"


def test_a_shape_of_an_unknown_kind_is_refused_with_the_kinds_the_parser_reads(tmp_path: Path) -> None:
    _assert_refused_before_output(
        _card(Shape.from_wire({"kind": "torus"}), tmp_path / "torus"), tmp_path / "torus",
        SHAPE_PATH, "unknown kind 'torus'", *SHAPE_KINDS,
    )


def test_a_magnetic_slip_group_missing_a_scale_is_refused_by_name(tmp_path: Path) -> None:
    class RawSlipSink(MagneticSlipBondiSink):
        @property
        def immersed_bodies(self) -> list[ImmersedBodyConfig]:
            return [replace(body, magnetic={"slip": {"diffusivity_ratio": 2.0}}) for body in super().immersed_bodies]

    directory = tmp_path / "slip"
    problem = RawSlipSink(resolution=(16, 16, 16), r_acc_scale=2.0, shell_cells=2.0, data_directory=directory)
    _assert_refused_before_output(problem, directory, "immersed_bodies[0].magnetic.slip.shell_width")
