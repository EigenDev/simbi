# =============================================================================
# test_coupled_rk3.py
#
# exercise the periodic predictor through the problem, runner and checkpoint.
# usage: python -m pytest -m simulation simbi/simulation/tests/test_coupled_rk3.py
# =============================================================================
from math import cos, sin, tau

import h5py
import numpy as np
import pytest

from simbi.simulation import runner
from simbi.simulation.tests.parity_harness import BACKEND
from simbi.types import BoundaryCondition
from simbi_configs.examples.srmhd.magnetic_blast import MagneticBomb

STEP = 1 / 512
PATCH = dict(
    refinement_enabled=True,
    refinement_max_levels=2,
    refinement_regions=[[0.25, 0.75, 0.25, 0.75]],
    refinement_ratios=[2],
)
CARRY = "coupled_rk3_carry_v1_0_0"


class PeriodicFlow(MagneticBomb):
    def initial_primitive_state(self):
        nx, ny = self.resolution

        def gas():
            for jj in range(ny):
                for ii in range(nx):
                    x = tau * (ii + 0.5) / nx
                    y = tau * (jj + 0.5) / ny
                    yield (1.0, 0.003 + 0.015 * sin(y), -0.006 + 0.015 * cos(x), 0.0, 1.0)

        def faces(axis):
            for jj in range(ny + (axis == 1)):
                for ii in range(nx + (axis == 0)):
                    x = tau * (ii + 0.5) / nx
                    y = tau * (jj + 0.5) / ny
                    yield (0.3 * cos(y), 0.4 * sin(x + 0.3), 0.2 * (1 + 0.3 * sin(x) * cos(y)))[axis]

        return gas, lambda: faces(0), lambda: faces(1), lambda: faces(2)


def _line(directory, **changes):
    settings = dict(
        data_directory=directory, resolution=(16, 16), bounds=[(0.0, 1.0)] * 2,
        boundary_conditions=[BoundaryCondition.PERIODIC], timestepping="rk3",
        max_dt=STEP, end_time=3 * STEP, checkpoint_interval=1.0,
    )
    if "checkpoint_file" not in changes:
        settings["coupled_rk3"] = True
    return PeriodicFlow(**(settings | changes))


def test_request_reaches_the_execution_dictionary(tmp_path):
    for enabled in [True, False]:
        problem = _line(tmp_path, coupled_rk3=enabled)
        assert runner.to_execution_dict(problem)["coupled_rk3"] is enabled
    assert not MagneticBomb().coupled_rk3


def _run(directory, cap=5, **changes):
    problem = _line(directory, **changes)
    runner.validate_problem(problem, compute_mode=BACKEND)
    if BACKEND == "gpu":
        device = runner._load_backend(BACKEND)
        launches = device.device_launch_count()
    runner.run(problem, compute_mode=BACKEND, max_steps=cap)
    if BACKEND == "gpu":
        assert device.device_launch_count() > launches, f"no device launch in {directory}"
    (result,) = directory.glob("*final*.h5")
    return result


def _arrays(checkpoint):
    fields = {}

    def collect(name, dataset):
        if name.startswith("level_") and isinstance(dataset, h5py.Dataset):
            fields[name] = dataset[...]

    checkpoint.visititems(collect)
    return fields


@pytest.mark.simulation
@pytest.mark.parametrize("refined", [False, True])
@pytest.mark.parametrize("precision", ["f32", "f64"])
def test_predictor_and_restart_preserve_compensated_fields(tmp_path, precision, refined):
    settings = dict(field_precision=precision, **(PATCH if refined else {}))
    uninterrupted = _run(tmp_path / "all", **settings)
    segment = _run(tmp_path / "first", cap=1, **settings)
    resumed = _run(tmp_path / "second", checkpoint_file=segment, **settings)
    with h5py.File(segment) as first, h5py.File(uninterrupted) as full, h5py.File(resumed) as last:
        assert first["level_0"].attrs["iteration"] == 1
        for checkpoint, steps in ((full, 3), (last, 2)):
            meta = checkpoint["metadata"].attrs
            assert bool(meta["coupled_rk3"]) and bool(meta["poynting_energy_flux"])
            assert meta["coupled_predicted"] == steps
            assert meta["coupled_ordinary"] == meta["coupled_corrected"] == 0
            assert meta["coupled_retries"] == 0
            for ll in range(1 + refined):
                level = checkpoint[f"level_{ll}"]
                assert level.attrs["iteration"] == 3 * (2**ll)
                assert level.attrs["time"] == 3 * STEP
                (carry,) = (level[key] for key in level if key.startswith("coupled_rk3_carry_v1_"))
                assert carry.dtype == np.dtype("float32" if precision == "f32" else "float64")
                assert carry.shape == (16, 16, 6) and np.any(carry[...])
                gas = level["partition_0/hydro/primitives"]
                assert np.all(gas["pre"][...] > 0) and np.any(gas["v3"][...])
                faces = level["partition_0/hydro/magnetic"]
                normal_x = faces["B1/data"][...]
                normal_y = faces["B2/data"][...]
                assert normal_x.shape == (16, 17) and normal_y.shape == (17, 16)
                # the transverse seed has zero net magnetic flux per cell.
                # allow rounding in four face differences over six child steps.
                net = np.diff(normal_x, axis=1) + np.diff(normal_y, axis=0)
                scale = max(np.abs(normal_x).max(), np.abs(normal_y).max())
                assert scale > 0
                assert np.abs(net).max() <= 64 * np.finfo(normal_x.dtype).eps * scale
        _assert_same_fields(full, last)


def _assert_same_fields(full, last):
    reference, actual = _arrays(full), _arrays(last)
    assert reference and reference.keys() == actual.keys()
    for name, values in reference.items():
        assert np.all(np.isfinite(values)), name
        assert actual[name].dtype == values.dtype and actual[name].shape == values.shape
        assert actual[name].tobytes() == values.tobytes(), name


@pytest.mark.simulation
@pytest.mark.parametrize("change", [
    dict(timestepping="rk2"), dict(plm_theta=1.2), dict(solver="hlld"),
    dict(ct_method="uct"), dict(boundary_conditions=[BoundaryCondition.OUTFLOW]),
    dict(adiabatic_index=1.5), dict(reconstruction="pcm"), dict(decompose=[[8], []]),
    dict(resolution=(16, 20)),
])
def test_incompatible_requests_stop_before_output(tmp_path, change):
    problem = _line(tmp_path, **change)
    for call in (
        lambda p: runner.validate_problem(p, compute_mode=BACKEND),
        lambda p: runner.run(p, compute_mode=BACKEND, max_steps=5),
    ):
        with pytest.raises(ValueError, match="coupled_rk3"):
            call(problem)
    assert not list(tmp_path.rglob("*.h5"))


@pytest.mark.simulation
@pytest.mark.parametrize("field", ["passive_scalar", "tracer_cohort"])
def test_predictor_checks_the_sampled_seed_before_building_a_grid(tmp_path, monkeypatch, field):
    pulls = []

    def samples(problem):
        for ii in range(np.prod(problem.resolution)):
            pulls.append(ii)
            yield 0

    monkeypatch.setattr(PeriodicFlow, field, samples)
    problem = _line(tmp_path / "out")
    reason = "coupled_rk3 requires a run without dye or tracer populations"
    with pytest.raises(RuntimeError, match=reason) as launched:
        runner.run(problem, compute_mode=BACKEND, max_steps=1)
    assert len(pulls) == 16 * 16
    assert not list(tmp_path.rglob("*.h5"))
    pulls.clear()
    with pytest.raises(ValueError, match=reason) as checked:
        runner.validate_problem(problem, compute_mode=BACKEND)
    assert checked.value.args == launched.value.args
    assert pulls == [0]
    assert not list(tmp_path.rglob("*.h5"))


@pytest.mark.simulation
@pytest.mark.parametrize("patch", [
    [2 / 16, 12 / 16, 4 / 16, 12 / 16],
    [4 / 16, 12 / 16, 4 / 16, 14 / 16],
])
def test_the_resident_predictor_checks_parent_clearance_before_allocation(tmp_path, patch):
    problem = _line(tmp_path / "out", **(PATCH | {"refinement_regions": [patch]}))
    with pytest.raises(ValueError, match="three parent cells of clearance") as validated:
        runner.validate_problem(problem, compute_mode=BACKEND)
    assert not (tmp_path / "out").exists()
    with pytest.raises(ValueError) as ran:
        runner.run(problem, compute_mode=BACKEND, max_steps=1)
    assert str(validated.value) == str(ran.value)
    assert not list(tmp_path.rglob("*.h5"))


@pytest.mark.simulation
def test_exactly_three_parent_cells_supply_the_resident_patch(tmp_path):
    patch = [[3 / 16, 13 / 16, 3 / 16, 13 / 16]]
    path = _run(tmp_path, cap=1, **(PATCH | {"refinement_regions": patch}))
    with h5py.File(path) as step:
        assert step["metadata"].attrs["coupled_predicted"] == 1
        assert step["level_1"].attrs["iteration"] == 2
        assert step["level_1"].attrs["time"] == step["level_0"].attrs["time"] == STEP


@pytest.mark.simulation
def test_a_missing_predictor_residual_stops_the_restart(tmp_path):
    first = _run(tmp_path / "first", cap=1)
    with h5py.File(first, "r+") as handle:
        del handle["level_0"][CARRY]
    with pytest.raises((ValueError, RuntimeError), match="RK3 carry"):
        _run(tmp_path / "second", checkpoint_file=first)
    assert not list((tmp_path / "second").rglob("*.h5"))


@pytest.mark.simulation
def test_default_rk3_still_uses_ordinary_transport(tmp_path):
    if BACKEND == "gpu":
        with pytest.raises(ValueError, match="RK3 requires"):
            _run(tmp_path / "ordinary", coupled_rk3=False)
        assert not list(tmp_path.rglob("*.h5"))
        return
    ordinary = _run(tmp_path / "ordinary", coupled_rk3=False)
    coupled = _run(tmp_path / "coupled")
    with h5py.File(ordinary) as old, h5py.File(coupled) as new:
        assert not old["metadata"].attrs.get("coupled_rk3", False)
        assert CARRY not in old["level_0"]
        key = "level_0/partition_0/hydro/primitives/pre"
        assert old["level_0"].attrs["time"] == new["level_0"].attrs["time"] == 3 * STEP
        assert np.any(old[key][...] != new[key][...])


@pytest.mark.simulation
def test_restart_preserves_every_periodic_face_and_the_predictor(tmp_path):
    from simbi.simulation.problem import ConfigError

    segment = _run(tmp_path / "start", cap=1)
    conditions = [BoundaryCondition.PERIODIC] * 3 + [BoundaryCondition.OUTFLOW]
    for key, change in [
        ("boundary_conditions", conditions),
        ("coupled_rk3", False),
    ]:
        with pytest.raises(ConfigError, match=key):
            _run(tmp_path / key, checkpoint_file=segment, **{key: change})
        assert not list((tmp_path / key).rglob("*.h5"))


@pytest.mark.simulation
@pytest.mark.parametrize("damage", ["width", "precision", "nonfinite"])
def test_corrupt_predictor_history_stops_before_publication(tmp_path, damage):
    first = _run(tmp_path / "first", cap=1, **PATCH)
    with h5py.File(first, "r+") as handle:
        child = handle["level_1"]
        (key,) = (key for key in child if key.startswith("coupled_rk3_carry_v1_"))
        carry = child[key][...]
        assert carry.dtype == np.float64 and np.any(carry)
        if damage == "width":
            carry = carry[:, :, :-1]
        elif damage == "precision":
            carry = carry.astype("float32")
        else:
            carry[-1, -1, -1] = np.nan
        del child[key]
        child[key] = carry
    with pytest.raises((ValueError, RuntimeError), match="RK3 carry"):
        _run(tmp_path / "second", checkpoint_file=first, **PATCH)
    assert not list((tmp_path / "second").rglob("*.h5"))


@pytest.mark.simulation
def test_fine_padding_is_published_without_steering_the_march(tmp_path):
    sparse = _run(tmp_path / "sparse", **PATCH)
    frequent = _run(tmp_path / "frequent", checkpoint_interval=STEP, **PATCH)
    clocks = set()
    for path in frequent.parent.glob("*.h5"):
        with h5py.File(path) as check:
            for ll in range(2):
                level = check[f"level_{ll}"]
                assert level.attrs["time"] == check["level_0"].attrs["time"]
                assert level.attrs["iteration"] == (2**ll) * check["level_0"].attrs["iteration"]
            clocks.add(check["level_0"].attrs["time"])
    assert clocks == {0.0, STEP, 2 * STEP, 3 * STEP}
    with h5py.File(sparse) as left, h5py.File(frequent) as right:
        _assert_same_fields(left, right)


@pytest.mark.simulation
def test_reduced_worker_checks_the_real_rmhd_row_after_agreement(tmp_path):
    from math import prod

    problem = _line(tmp_path / "out", coupled_rk3=False, timestepping="rk2")
    observed = []

    def cells(lo, shape):
        observed.append("cells")
        return 4, [1.0, 0.0, 0.0, 1.0] * prod(shape)

    def points(component, lo, shape):
        return [0.0] * prod(shape)

    with pytest.raises(RuntimeError, match="a primitive row of 4 entries on the rmhd regime"):
        runner._load_backend("cpu").launch_worker(
            prim_gen=iter(()),
            staggered_bfields=[],
            sim_info=runner.to_execution_dict(problem),
            launch=dict(
                worker=0, workers=1, owner=[0], cuts=[[], []],
                rendezvous=str(tmp_path / "workers.addr"), credential=0,
                bind="127.0.0.1", advertise="127.0.0.1", staging_cells=0,
            ),
            prim_cells=cells,
            face_points=points,
            reductions=dict(
                kinds=["max"], local=lambda *_: 1.0, bind=observed.append,
            ),
        )
    assert observed == [[1.0], "cells"]
    assert not list(tmp_path.rglob("*.h5"))


@pytest.mark.simulation
@pytest.mark.parametrize(("axis", "length"), [(0, 272), (1, 272), (2, 256)])
@pytest.mark.parametrize("extra", [-1, 1])
def test_magnetic_generator_shape_is_checked_before_indexing(tmp_path, axis, length, extra):
    problem = _line(tmp_path / "out")
    gas, faces = runner._get_iterators(problem)
    assert problem.resolution == (16, 16)
    consumed = []

    def incorrect_field():
        for ii in range(length + extra):
            consumed.append(ii)
            # a repeated transverse plane can start here. a different value
            # makes the first excess point decisive on every axis.
            yield 0.5 if ii == length else 0.25
        if extra > 0:
            raise AssertionError("read beyond the first excess magnetic value")

    faces[axis] = incorrect_field()
    with pytest.raises(RuntimeError) as refused:
        runner._load_backend("cpu").run_simulation(
            prim_gen=gas,
            staggered_bfields=faces,
            sim_info=runner.to_execution_dict(problem),
            a=lambda t: 1.0,
            adot=lambda t: 0.0,
        )
    assert f"magnetic component {axis}" in str(refused.value)
    assert f"expected {length}" in str(refused.value)
    assert len(consumed) == length + extra
    assert not list(tmp_path.rglob("*.h5"))


@pytest.mark.simulation
def test_repeated_transverse_plane_matches_the_compact_seed(tmp_path, monkeypatch):
    from itertools import chain

    reference = _run(tmp_path / "compact", cap=1)
    original = PeriodicFlow.initial_primitive_state

    def padded_seed(self):
        gas, bx, by, bz = original(self)
        plane = list(bz())
        assert len(plane) == 256 and min(plane) < max(plane)
        return gas, bx, by, lambda: chain(plane, plane)

    monkeypatch.setattr(PeriodicFlow, "initial_primitive_state", padded_seed)
    result = _run(tmp_path / "padded", cap=1)
    with h5py.File(reference) as compact, h5py.File(result) as padded:
        assert compact["level_0"].attrs["iteration"] == padded["level_0"].attrs["iteration"] == 1
        _assert_same_fields(compact, padded)


@pytest.mark.simulation
@pytest.mark.parametrize(("padding", "reason"), [
    (1, "incomplete"), (255, "incomplete"), (256, "differs"), (257, "excess"),
])
def test_transverse_padding_must_repeat_one_complete_plane(tmp_path, padding, reason):
    problem = _line(tmp_path / "out")
    gas, faces = runner._get_iterators(problem)
    plane = list(faces[2])
    assert len(plane) == 256 and plane[-1] != 0.0
    consumed = []

    def invalid():
        yield from plane
        for ii in range(padding):
            consumed.append(ii)
            if padding == len(plane) and ii == padding - 1:
                yield -plane[ii]
            else:
                yield plane[ii % len(plane)]
        if padding >= len(plane):
            raise AssertionError("read past the first inconsistent or excess value")

    faces[2] = invalid()
    with pytest.raises(RuntimeError, match=f"magnetic component 2.*{reason}"):
        runner._load_backend("cpu").run_simulation(
            prim_gen=gas,
            staggered_bfields=faces,
            sim_info=runner.to_execution_dict(problem),
            a=lambda t: 1.0,
            adot=lambda t: 0.0,
        )
    assert len(consumed) == padding
    assert not list(tmp_path.rglob("*.h5"))
