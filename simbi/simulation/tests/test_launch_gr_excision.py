# =============================================================================
# test_launch_gr_excision.py
#
# relativistic gas on a black hole's horizon-penetrating charts through
# `simbi launch`, with horizon excision. the bondi inflow onto a schwarzschild
# hole in the kerr-schild box (3d) and on the radial line (1d) launches on two
# workers and on uneven workers whose cuts pass through the excised region, and
# resumes onto another partition, publishing the single grid's state bit for
# bit; the excision changes the run. host tiles resumed from a checkpoint keep
# its stored primitives, the excision floor included, as the single grid does.
# a tracer population on the curved spacetime is refused by name before any
# output. the box on a hole spinning at a = 0.5 M (kerr-schild, excised)
# launches, resumes and matches the single grid; the spin and the excision
# change the run. the z = 0 plane of the box (2d cartesian kerr-schild) has no
# baked kernel on the single grid and is refused on launch by name. the excised
# box under a refined slab clear of the core, on a static and a spinning hole,
# launches on two workers and on four uneven workers that leave the workers
# around the core without the slab, and resumes onto them, publishing every
# level of the single hierarchy bit for bit; the excision changes the run.
# a stage of the excised line rejected on the worker that lies wholly inside the
# excised radius, and a stage of the excised box rejected on one of four
# workers that share the core, is replayed by every worker from the entry of its step,
# to the bits of the clean launch whose step is capped at the replay's
# timestep.
# every run is a fresh process on the session's backend and placement
# (parity_harness); the host tiles involve no launch and run under the local
# placement.
#
# run: pytest -m simulation simbi/simulation/tests/test_launch_gr_excision.py
#      (SIMBI_PARITY_BACKEND / SIMBI_PARITY_PLACEMENT select the session, parity_harness.py)
# =============================================================================

import os
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard
from simbi.simulation.tests.test_launch_refined_numerics import _all_levels

pytestmark = pytest.mark.simulation

STEPS = 8
BOX = ("simbi_configs.examples.grhd.gr_bondi_cartesian", "GrBondiCartesian")
BOX_RESOLUTION = (24, 24, 24)
BOX_FIELDS = {"domain_radius": "0.12", "excision_radius": "1.6"}
LINE = ("simbi_configs.examples.grhd.gr_bondi", "GrBondi")
LINE_RESOLUTION = (128,)
LINE_FIELDS = {"excision_radius": "1.4"}


def _reference_run(module: str, cls: str, resolution, out: Path, steps: int, fields: str = "", check: bool = True) -> subprocess.CompletedProcess:
    """the single-grid run of `cls` on the session's backend; `fields` are extra constructor
    arguments, `excision_radius=1.4`"""
    extra = f", {fields}" if fields else ""
    snippet = f"""
import sys
from simbi.simulation import runner
from {module} import {cls}
runner.run({cls}(resolution={resolution!r}, data_directory=sys.argv[1], checkpoint_interval=1e9{extra}), compute_mode={ph.BACKEND!r}, max_steps=int(sys.argv[2]))
"""
    return ph.python(ph.snippet_args(snippet, str(out), str(steps)), f"{cls} on one device", timeout=600, check=check)


def _script_reference(module: str, cls: str, resolution, out: Path, steps: int, fields: str = "") -> Path:
    """the single grid's final checkpoint"""
    _reference_run(module, cls, resolution, out, steps, fields)
    files = sorted(out.glob("*final*.h5"))
    assert len(files) == 1, f"expected one final checkpoint in {out}, found {files}"
    return files[0]


def _script_launch(script: str, resolution: tuple[int, ...], out: Path, steps: int, workers: int, cuts=None, shape=None,
                   checkpoint: Path | None = None, flags: list[str] | None = None) -> Path:
    """the launch on the session's backend and placement without the experimental opt-in; its final
    checkpoint"""
    args = ["--max-steps", str(steps), "--resolution", ",".join(str(r) for r in resolution), "--checkpoint-interval", "1e9"]
    if checkpoint is not None:
        args += ["--checkpoint", str(checkpoint)]
    args += flags or []
    return ph.launch(script, out, workers, cuts=cuts, shape=shape, args=args, env=ph.environment(), timeout=600).final


def _script(module: str) -> str:
    return module.replace(".", "/") + ".py"


def _flags(fields: dict[str, str]) -> list[str]:
    return [item for name, value in fields.items() for item in (f"--{name.replace('_', '-')}", value)]


def _kwargs(fields: dict[str, str]) -> str:
    return ", ".join(f"{name}={value}" for name, value in fields.items())


def _iteration(path: Path) -> int:
    with h5py.File(path, "r") as f:
        return int(f["level_0"].attrs["iteration"])


def _assert_same(got: Path, want: Path, label: str) -> None:
    """every level dataset bit for bit, a difference raised as a NumericalDisagreement"""
    ph.disagreement(_assert_same_levels, got, want, label)


def _assert_same_levels(got: Path, want: Path, label: str) -> None:
    xs, ys = _all_levels(got), _all_levels(want)
    assert "level_0/conserved/den" in ys, f"{label}: the reference publishes no density; the comparison is vacuous"
    assert xs.keys() == ys.keys(), f"{label}: datasets {sorted(set(xs) ^ set(ys))} differ"
    for name, x in xs.items():
        np.testing.assert_array_equal(x, ys[name], err_msg=f"{label}: {name}")


@pytest.mark.parametrize(
    ("case", "resolution", "fields", "uneven"),
    [
        (BOX, BOX_RESOLUTION, BOX_FIELDS, [[11], [13], []]),
        # the cut at cell 4 lies inside the excised radius (faces at r = 100^(k/128), r_exc = 1.4)
        (LINE, LINE_RESOLUTION, LINE_FIELDS, [[4, 64]]),
    ],
    ids=["box", "line"],
)
def test_an_excised_relativistic_launch_matches_the_single_grid(tmp_path: Path, case, resolution, fields, uneven) -> None:
    module, cls = case
    # the radial problem takes its cell count as a scalar
    declared = resolution if len(resolution) > 1 else resolution[0]
    want = _script_reference(module, cls, declared, tmp_path / "single", STEPS, fields=_kwargs(fields))
    bare = _script_reference(module, cls, declared, tmp_path / "bare", STEPS, fields=_kwargs({**fields, "excision_radius": "0.0"}))
    assert not np.array_equal(_all_levels(want)["level_0/conserved/den"], _all_levels(bare)["level_0/conserved/den"]), (
        "the excision left the run unchanged; the gate is vacuous"
    )
    if case == LINE:
        # premise: an uneven cut passes through the excised region of the radial line
        with h5py.File(want, "r") as f:
            dim = f["level_0/mesh/geometry/dim_0"].attrs
            start, end = float(dim["start"]), float(dim["end"])
        cut_radius = start * (end / start) ** (uneven[0][0] / resolution[0])
        assert cut_radius < float(fields["excision_radius"]), f"the cut at r = {cut_radius:.3f} misses the excised region"
    two = {"workers": 2, "shape": (2,) + (1,) * (len(resolution) - 1)}
    _assert_same(_script_launch(_script(module), resolution, tmp_path / "two", STEPS, **two, flags=_flags(fields)), want, "two workers")
    workers = int(np.prod([len(cuts) + 1 for cuts in uneven]))
    many = {"workers": workers, "cuts": uneven}
    _assert_same(
        _script_launch(_script(module), resolution, tmp_path / "uneven", STEPS, **many, flags=_flags(fields)),
        want,
        f"{workers} uneven workers",
    )
    first = _script_launch(_script(module), resolution, tmp_path / "first", STEPS // 2, **two, flags=_flags(fields))
    written_at = _iteration(first)
    assert 0 < written_at < STEPS
    # `max_steps` caps the absolute root iteration: the resumed launch steps from written_at to STEPS
    resumed = _script_launch(
        _script(module), resolution, tmp_path / "resumed", STEPS, **many, checkpoint=first, flags=_flags(fields)
    )
    _assert_same(resumed, want, f"resumed onto {workers} uneven workers")


def test_a_tracer_population_on_a_curved_spacetime_is_refused(tmp_path: Path) -> None:
    module, cls = LINE
    script = tmp_path / "traced.py"
    script.write_text(
        "from pydantic import computed_field\n"
        f"from {module} import {cls}\n\n\n"
        f"class Traced({cls}):\n"
        "    @computed_field\n"
        "    @property\n"
        "    def n_tracers(self) -> int:\n"
        "        return 100\n"
    )
    env = ph.environment()
    env["PYTHONPATH"] = os.pathsep.join([str(tmp_path), os.getcwd(), os.environ.get("PYTHONPATH", "")])
    done = ph.launch(script, tmp_path / "out", 2, shape=(2,), args=["--max-steps", "1", "--resolution", "128", "--checkpoint-interval", "1e9"],
                     env=env, timeout=600, expect_ok=False)
    assert done.returncode != 0, f"the launch ran tracers on a curved spacetime:\n{done.stdout}"
    flat = " ".join((done.stdout + done.stderr).split())
    assert "requires a flat cartesian chart until curvilinear decomposed transport geometry is wired; got (spherical, schwarzschild_ks)" in flat, flat[-2000:]
    assert not list((tmp_path / "out").glob("*.h5")), "a checkpoint was published"


def _tiles(out: Path, gpus: int, steps: int, checkpoint: Path | None = None, decompose=None) -> Path:
    module, cls = LINE
    extra = "".join(
        [f", checkpoint_file={str(checkpoint)!r}" if checkpoint is not None else "", f", decompose={decompose!r}" if decompose is not None else ""]
    )
    snippet = (
        "import sys\n"
        "from simbi.simulation import runner\n"
        f"from {module} import {cls}\n"
        f"runner.run({cls}(resolution={LINE_RESOLUTION[0]}, gpus={gpus}, checkpoint_interval=1e9, data_directory=sys.argv[1], "
        f"{_kwargs(LINE_FIELDS)}{extra}), compute_mode={ph.BACKEND!r}, max_steps={steps})\n"
    )
    ph.python(ph.snippet_args(snippet, str(out)), f"{gpus} host tiles", timeout=600, devices=gpus)
    files = sorted(out.glob("*final*.h5"))
    assert len(files) == 1, f"expected one final checkpoint in {out}, found {files}"
    return files[0]


@ph.local_only
def test_excised_host_tiles_resume_on_the_stored_primitives(tmp_path: Path) -> None:
    module, cls = LINE
    want = _script_reference(module, cls, LINE_RESOLUTION[0], tmp_path / "single", STEPS, fields=_kwargs(LINE_FIELDS))
    _assert_same(_tiles(tmp_path / "fresh", 2, STEPS), want, "two host tiles")
    first = _tiles(tmp_path / "first", 2, STEPS // 2)
    written_at = _iteration(first)
    assert 0 < written_at < STEPS
    # `max_steps` caps the absolute root iteration: the resumed tiles step from written_at to STEPS
    _assert_same(_tiles(tmp_path / "resumed", 3, STEPS, checkpoint=first, decompose=[[40, 90]]), want, "resumed onto three uneven host tiles")


# the bondi box on a spinning hole, and the unexcised z = 0 plane of the box
GR_VARIANTS = """
from typing import Annotated

from pydantic import computed_field

import simbi.expression as expr
from simbi import ProblemParam
from simbi.types import BoundaryCondition, Spacetime
from simbi_configs.examples.grhd.gr_bondi_cartesian import GrBondiCartesian


class KerrBondiBox(GrBondiCartesian):
    \"\"\"the bondi box on a hole spinning at a = 0.5 M about +z, r_+ = 1.866 M\"\"\"

    spacetime: Annotated[Spacetime, ProblemParam(Spacetime.KERR_KS, description="spinning")]
    kerr_spin: Annotated[float, ProblemParam(0.5, description="spin")]


class RefinedBondiBox(GrBondiCartesian):
    \"\"\"the bondi box at domain_radius 0.24 (L = 3.6 M) under a refined slab y >= 2.1 M, outside the
    horizon of either hole; a cut at x cell 11 crosses the slab\"\"\"

    refinement_enabled: Annotated[bool, ProblemParam(True, description="refined")]
    refinement_max_levels: Annotated[int, ProblemParam(2, description="levels")]
    refinement_regions: Annotated[list[list[float]], ProblemParam([[-3.6, 3.6, 2.1, 3.6, -3.6, 3.6]], description="slab")]
    refinement_ratios: Annotated[list[int], ProblemParam([2], description="ratios")]


class RefinedKerrBondiBox(RefinedBondiBox):
    \"\"\"the refined box on a hole spinning at a = 0.5 M about +z\"\"\"

    spacetime: Annotated[Spacetime, ProblemParam(Spacetime.KERR_KS, description="spinning")]
    kerr_spin: Annotated[float, ProblemParam(0.5, description="spin")]


class BondiPlane(GrBondiCartesian):
    \"\"\"the z = 0 plane of the bondi box, unexcised, its faces held at the ambient gas at rest\"\"\"

    resolution: Annotated[tuple[int, int], ProblemParam((48, 48), cli=True, description="grid")]
    excision_radius: Annotated[float, ProblemParam(0.0, cli=True, description="unexcised")]
    boundary_conditions: Annotated[list[str], ProblemParam([BoundaryCondition.DYNAMIC] * 4, description="driven")]

    def setup(self) -> None:
        super().setup()
        self.bounds = self.bounds[:2]

    def _reservoir(self) -> dict:
        return expr.boundary([self.rho_ambient, 0.0, 0.0, self.p_ambient], dim=2)

    @computed_field
    @property
    def bx3_inner_expressions(self) -> dict | None:
        return None

    @computed_field
    @property
    def bx3_outer_expressions(self) -> dict | None:
        return None

    def initial_primitive_state(self):
        nx, ny = self.resolution

        def gas():
            for _ in range(nx * ny):
                yield (self.rho_ambient, 0.0, 0.0, self.p_ambient)

        return gas
"""
# name: (class, resolution, launch fields, uneven cuts, whether the run excises)
VARIANT_CASES = {
    "kerr-box": ("KerrBondiBox", BOX_RESOLUTION, BOX_FIELDS, [[11], [13], []], True),
}


@pytest.fixture
def gr_variants(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "gr_variants.py").write_text(GR_VARIANTS)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), os.getcwd(), os.environ.get("PYTHONPATH", "")]))
    return tmp_path / "gr_variants.py"


@pytest.mark.parametrize("case", list(VARIANT_CASES))
def test_a_spinning_box_launches_as_the_single_grid(tmp_path: Path, gr_variants: Path, case: str) -> None:
    cls, resolution, fields, uneven, excised = VARIANT_CASES[case]
    script = tmp_path / f"launched_{cls.lower()}.py"
    script.write_text(f"from gr_variants import {cls} as Base\n\n\nclass Launched{cls}(Base):\n    pass\n")
    want = _script_reference("gr_variants", cls, resolution, tmp_path / "single", STEPS, fields=_kwargs(fields))
    den = _all_levels(want)["level_0/conserved/den"]
    assert not np.all(den == den.flat[0]), f"{case}: the gas never moved off the uniform start; the comparison is vacuous"
    if excised:
        bare = _script_reference("gr_variants", cls, resolution, tmp_path / "bare", STEPS, fields=_kwargs({**fields, "excision_radius": "0.0"}))
        assert not np.array_equal(den, _all_levels(bare)["level_0/conserved/den"]), f"{case}: the excision left the run unchanged"
        module, base = BOX
        static = _script_reference(module, base, resolution, tmp_path / "static", STEPS, fields=_kwargs(fields))
        assert not np.array_equal(den, _all_levels(static)["level_0/conserved/den"]), f"{case}: the spin left the run unchanged"
    two = {"workers": 2, "shape": (2,) + (1,) * (len(resolution) - 1)}
    _assert_same(_script_launch(str(script), resolution, tmp_path / "two", STEPS, **two, flags=_flags(fields)), want, f"{case}: two workers")
    workers = int(np.prod([len(cuts) + 1 for cuts in uneven]))
    many = {"workers": workers, "cuts": uneven}
    _assert_same(
        _script_launch(str(script), resolution, tmp_path / "uneven", STEPS, **many, flags=_flags(fields)), want, f"{case}: {workers} uneven workers"
    )
    first = _script_launch(str(script), resolution, tmp_path / "first", STEPS // 2, **two, flags=_flags(fields))
    written_at = _iteration(first)
    assert 0 < written_at < STEPS
    # `max_steps` caps the absolute root iteration: the resumed launch steps from written_at to STEPS
    resumed = _script_launch(str(script), resolution, tmp_path / "resumed", STEPS, **many, checkpoint=first, flags=_flags(fields))
    _assert_same(resumed, want, f"{case}: resumed onto {workers} uneven workers")


def test_the_plane_of_the_box_is_refused_on_launch_as_on_the_single_grid(tmp_path: Path, gr_variants: Path) -> None:
    # the single grid bakes no GR-hydro kernel for the 2d cartesian chart; the launch refuses the
    # same combination by name before any output
    single = _reference_run("gr_variants", "BondiPlane", (48, 48), tmp_path / "single", 1, check=False)
    assert single.returncode != 0, f"the single grid ran the 2d cartesian kerr-schild plane:\n{single.stdout[-2000:]}"
    assert "no baked GR-hydro kernel" in single.stderr, single.stderr[-3000:]
    script = tmp_path / "launched_bondiplane.py"
    script.write_text("from gr_variants import BondiPlane as Base\n\n\nclass LaunchedBondiPlane(Base):\n    pass\n")
    done = ph.launch(script, tmp_path / "out", 2, shape=(2, 1), args=["--max-steps", "1", "--resolution", "48,48", "--checkpoint-interval", "1e9"],
                     env=ph.environment(), timeout=600, expect_ok=False)
    assert done.returncode != 0, f"the launch ran the 2d cartesian kerr-schild plane:\n{done.stdout}"
    flat = " ".join((done.stdout + done.stderr).split())
    assert "the schwarzschild_ks spacetime on the 2-dimensional cartesian chart is outside the distributed first release" in flat, flat[-2000:]
    assert not list((tmp_path / "out").glob("*.h5")), "a checkpoint was published"


REFINED_FIELDS = {"domain_radius": "0.24", "excision_radius": "1.6"}


@pytest.mark.parametrize("cls", ["RefinedBondiBox", "RefinedKerrBondiBox"])
def test_a_refined_excised_box_launches_as_the_single_hierarchy(tmp_path: Path, gr_variants: Path, cls: str) -> None:
    script = tmp_path / f"launched_{cls.lower()}.py"
    script.write_text(f"from gr_variants import {cls} as Base\n\n\nclass Launched{cls}(Base):\n    pass\n")
    want = _script_reference("gr_variants", cls, BOX_RESOLUTION, tmp_path / "single", STEPS, fields=_kwargs(REFINED_FIELDS))
    levels = _all_levels(want)
    assert "level_1/conserved/den" in levels, f"{cls}: the single hierarchy published no fine level; the refined arm is vacuous"
    bare = _script_reference("gr_variants", cls, BOX_RESOLUTION, tmp_path / "bare", STEPS, fields=_kwargs({**REFINED_FIELDS, "excision_radius": "0.0"}))
    assert not np.array_equal(levels["level_0/conserved/den"], _all_levels(bare)["level_0/conserved/den"]), f"{cls}: the excision left the run unchanged"
    two = {"workers": 2, "shape": (2, 1, 1)}
    _assert_same(_script_launch(str(script), BOX_RESOLUTION, tmp_path / "two", STEPS, **two, flags=_flags(REFINED_FIELDS)), want, f"{cls}: two workers")
    # the y cut at 13 leaves the workers around the excised core without the fine slab
    many = {"workers": 4, "cuts": [[11], [13], []]}
    _assert_same(
        _script_launch(str(script), BOX_RESOLUTION, tmp_path / "uneven", STEPS, **many, flags=_flags(REFINED_FIELDS)), want, f"{cls}: four uneven workers"
    )
    first = _script_launch(str(script), BOX_RESOLUTION, tmp_path / "first", STEPS // 2, **two, flags=_flags(REFINED_FIELDS))
    written_at = _iteration(first)
    assert 0 < written_at < STEPS
    resumed = _script_launch(str(script), BOX_RESOLUTION, tmp_path / "resumed", STEPS, **many, checkpoint=first, flags=_flags(REFINED_FIELDS))
    _assert_same(resumed, want, f"{cls}: resumed onto four uneven workers")


REJECTED_STEP = 3
# name: (case, resolution, launch fields, uneven cuts, the worker whose stage is rejected)
REJECTED = {
    # worker 0 of the line owns cells 0..4, every one inside the excised radius
    "line": (LINE, LINE_RESOLUTION, LINE_FIELDS, [[4, 64]], 0),
    # the cuts at x cell 11 and y cell 13 of 24 pass through the excised core, so each of the
    # four workers owns a part of it
    "box": (BOX, BOX_RESOLUTION, BOX_FIELDS, [[11], [13], []], 3),
}


def _injected(case, resolution, fields, out: Path, steps: int, workers: int, inject: str | None, cuts=None, shape=None) -> ph.Launch:
    """the excised case launched to `steps` accepted steps under the injected fault when given"""
    args = ["--max-steps", str(steps), "--resolution", ",".join(str(r) for r in resolution), "--checkpoint-interval", "1e9", *_flags(fields)]
    return ph.launch(_script(case[0]), out, workers, cuts=cuts, shape=shape, args=args, env=ph.environment(inject), timeout=600)


@pytest.mark.parametrize("name", list(REJECTED))
def test_an_excised_stage_rejected_on_one_worker_replays_from_the_entry_of_its_step(tmp_path: Path, name: str) -> None:
    """the launch stops after the step whose last stage one worker rejects. every worker counts
    the rejection, the replay runs on a reduced timestep, and every level equals the clean launch
    whose step is capped at that timestep, which no rollback touched"""
    case, resolution, fields, uneven, rejected = REJECTED[name]
    steps, alone = REJECTED_STEP + 1, (1,) * len(resolution)
    clean = _injected(case, resolution, fields, tmp_path / "clean", steps, 1, None, shape=alone)
    assert clean.reports() == {0: (steps, 0)}, f"{name}: (steps, rejections) per worker {clean.reports()}"
    one = _injected(case, resolution, fields, tmp_path / "one", steps, 1, f"reject:0:{REJECTED_STEP}:1", shape=alone)
    assert one.reports() == {0: (steps, 1)}, f"{name}: (steps, rejections) per worker {one.reports()}"
    with h5py.File(one.final, "r") as fr, h5py.File(clean.final, "r") as fc:
        accepted = float(fr["level_0"].attrs["dt"])
        assert accepted < float(fc["level_0"].attrs["dt"]), f"{name}: the rejection left the timestep unreduced; the replay is never exercised"
        dim = fr["level_0/mesh/geometry/dim_0"].attrs
        start, end = float(dim["start"]), float(dim["end"])
    den, replayed = _all_levels(clean.final)["level_0/conserved/den"], _all_levels(one.final)["level_0/conserved/den"]
    assert not np.array_equal(den, replayed), f"{name}: the rejection left the run unchanged; the gate is vacuous"
    if name == "line":
        # the premise: the rejected worker's outer face lies inside the excised radius
        outer = start * (end / start) ** (uneven[0][0] / resolution[0])
        assert outer < float(fields["excision_radius"]), f"the rejected worker reaches r = {outer:.3f}, outside the excised region"
    capped = _injected(case, resolution, fields, tmp_path / "capped", steps, 1, f"cap:{REJECTED_STEP}:{int(np.float64(accepted).view(np.uint64))}", shape=alone)
    assert capped.reports() == {0: (steps, 0)}, f"{name}: the capped control rejected a step"
    _assert_same(one.final, capped.final, f"{name}: one worker, a rejected stage against the capped clean launch")
    workers = int(np.prod([len(cuts) + 1 for cuts in uneven]))
    many = _injected(case, resolution, fields, tmp_path / "many", steps, workers, f"reject:{rejected}:{REJECTED_STEP}:1", cuts=uneven)
    assert many.reports() == {w: (steps, 1) for w in range(workers)}, f"{name}: (steps, rejections) per worker {many.reports()}: a worker kept out of the rollback"
    _assert_same(many.final, capped.final, f"{name}: a rejected stage on {workers} uneven workers against the capped clean launch")

