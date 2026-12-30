# =============================================================================
# test_ct_timestepping.py
#
# check constrained transport time integration at validation and launch.
# usage: pytest -m simulation simbi/simulation/tests/test_ct_timestepping.py
# =============================================================================

import h5py
import numpy as np
import pytest

from simbi.simulation.runner import run, validate_problem
from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.fixtures.mhd_energy_conservation import MhdEnergyConservation

pytestmark = pytest.mark.simulation


@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("options", [{"timestepping": "rk3"}, {"order": 3}])
@pytest.mark.parametrize("entry", ["validate", "run"])
def test_rk3_admission_precedes_ct_output(tmp_path, options, entry, precision):
    problem = MhdEnergyConservation(
        resolution=(32, 8, 1), data_directory=tmp_path, field_precision=precision, **options
    )
    assert problem.timestepping.value == "rk3"
    if ph.BACKEND == "cpu" and "timestepping" in options:
        if entry == "validate":
            validate_problem(problem, compute_mode="cpu")
            assert not list(tmp_path.rglob("*.h5"))
        else:
            run(problem, compute_mode="cpu", max_steps=1)
            (final,) = tmp_path.glob("*.final.h5")
            with h5py.File(final) as checkpoint:
                meta = checkpoint["metadata"].attrs
                assert meta["poynting_energy_flux"] and meta["timestepping"] == "rk3"
                assert meta["iteration"] == 1 and meta["time"] > 0
        return
    with pytest.raises(ValueError, match="MHD constrained transport supports Euler and RK2.*RK3"):
        if entry == "validate":
            validate_problem(problem, compute_mode=ph.BACKEND)
        else:
            run(problem, compute_mode=ph.BACKEND, max_steps=1)
    assert not list(tmp_path.rglob("*.h5"))


@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("scheme", ["rk1", "rk2"])
def test_admitted_ct_scheme_completes_a_step(tmp_path, scheme, precision, monkeypatch):
    if ph.BACKEND == "gpu" and precision == "f32":
        monkeypatch.setenv("SIMBI_F32_DEVICE", "1")
    problem = MhdEnergyConservation(
        resolution=(32, 8, 1), data_directory=tmp_path, field_precision=precision, timestepping=scheme
    )
    assert problem.timestepping.value == scheme
    validate_problem(problem, compute_mode=ph.BACKEND)
    run(problem, compute_mode=ph.BACKEND, max_steps=1)
    (final,) = tmp_path.glob("*.final.h5")
    with h5py.File(final, "r") as checkpoint:
        grid = checkpoint["level_0"]
        assert checkpoint["metadata"].attrs["field_precision"] == precision
        assert grid["partition_0/hydro/primitives/rho"].dtype.name == {"f32": "float32", "f64": "float64"}[precision]
        assert grid.attrs["iteration"] == 1
        assert grid.attrs["time"] > 0.0


@ph.cpu_only
@pytest.mark.parametrize("devices", [1, 2])
def test_rk3_preserves_the_isothermal_precision_refusal(tmp_path, devices, monkeypatch):
    from simbi_configs.examples.isothermal.imhd_orszag_tang import IsothermalOrszagTang

    monkeypatch.setenv("SYMBI_GPU_OVERSUBSCRIBE", "1")
    problem = IsothermalOrszagTang(
        resolution=(24, 20, 1), data_directory=tmp_path, timestepping="rk3",
        field_precision="f32", gpus=devices,
    )
    with pytest.raises(RuntimeError, match="field_precision = f32 with the imhd regime"):
        run(problem, compute_mode="cpu", max_steps=1)
    assert not list(tmp_path.rglob("*.h5"))


def _vortex(regime, dimensions):
    from simbi.simulation.tests.fixtures.rmhd_vortex import RelativisticVortex
    from simbi.simulation.tests.fixtures.rmhd_vortex_3d import RelativisticVortex3D
    from simbi_configs.examples.isothermal.imhd_orszag_tang import IsothermalOrszagTang
    from simbi_configs.examples.newtonian.nmhd_orszag_tang import NewtonianOrszagTang
    from simbi_configs.examples.isothermal.imhd_orszag_tang_3d import IsothermalOrszagTang3D
    from simbi_configs.examples.newtonian.nmhd_orszag_tang_3d import NewtonianOrszagTang3D

    return {
        ("rmhd", 2): RelativisticVortex,
        ("rmhd", 3): RelativisticVortex3D,
        ("nmhd", 2): NewtonianOrszagTang,
        ("imhd", 2): IsothermalOrszagTang,
        ("nmhd", 3): NewtonianOrszagTang3D,
        ("imhd", 3): IsothermalOrszagTang3D,
    }[regime, dimensions]


@ph.cpu_only
@pytest.mark.parametrize(("dimensions", "method"), [(2, "contact"), (3, "uct")])
@pytest.mark.parametrize(
    ("regime", "precision", "scheme"),
    [
        ("nmhd", "f32", "rk3"), ("nmhd", "f64", "rk3"), ("imhd", "f64", "rk3"),
        *(("rmhd", precision, scheme) for precision in ("f32", "f64") for scheme in ("rk1", "rk2", "rk3")),
    ],
)
def test_vortex_keeps_the_discrete_divergence_across_driver_cuts(
    tmp_path, precision, regime, dimensions, method, scheme, monkeypatch, capfd
):
    from simbi.simulation.tests.test_launch import _same_state

    monkeypatch.setenv("SYMBI_GPU_OVERSUBSCRIBE", "1")
    problem_type = _vortex(regime, dimensions)
    cells = (24, 20, 1) if dimensions == 2 else (24, 12, 10)
    cuts = [[11], []] if dimensions == 2 else [[11], [], []]
    steps = 3
    paths = []
    for name, layout in [("single", {}), ("tiles", {"gpus": 2, "decompose": cuts})]:
        directory = tmp_path / name
        problem = problem_type(
            resolution=cells,
            ct_method=method,
            data_directory=directory,
            timestepping=scheme,
            field_precision=precision,
            **layout,
        )
        assert problem.gpus == (1 if name == "single" else 2)
        validate_problem(problem, compute_mode="cpu")
        run(problem, compute_mode="cpu", max_steps=steps)
        if name == "tiles":
            assert "running 2 host tiles" in capfd.readouterr().err
        (final,) = directory.glob("*.final.h5")
        paths.append(final)

    script = problem_type.__module__.replace(".", "/") + ".py"
    launched = ph.launch(
        script, tmp_path / "workers", 2, cuts=cuts, timeout=120,
        args=["--max-steps", str(steps), "--resolution", ",".join(map(str, cells)), "--ct-method", method,
              "--timestepping", scheme, "--field-precision", precision],
    )
    assert launched.exits == {0: 0, 1: 0}
    paths.append(launched.final)
    for path in paths:
        with h5py.File(path, "r") as checkpoint:
            meta = checkpoint["metadata"].attrs
            assert meta["timestepping"] == ("euler" if scheme == "rk1" else scheme) and meta["field_precision"] == precision
            assert meta["iteration"] == steps and meta["time"] > 0
            field = checkpoint["level_0/partition_0/hydro/magnetic"]
            assert meta["solver"] == "hlld" and meta["ct_method"] == method
            assert meta["dimensions"] == dimensions
            assert bool(meta["poynting_energy_flux"]) == (regime == "rmhd")
            gas = checkpoint["level_0/partition_0/hydro/primitives"]
            for name in ("rho", "pre") if regime == "rmhd" else ("rho",):
                values = gas[name][()]
                assert np.isfinite(values).all() and np.min(values) > 0
            shape = tuple(reversed(cells[:dimensions]))
            divergence = np.zeros(shape)
            scale = 0.0
            dtype = np.dtype({"f32": "float32", "f64": "float64"}[precision])
            for dd in range(dimensions):
                faces = field[f"B{dd + 1}/data"][()]
                assert faces.dtype == dtype
                part = cells[dd] * np.diff(faces, axis=-1 - dd)
                assert part.shape == shape
                if dd == 0:
                    # the x derivative starts at zero. require a resolved
                    # change on the cells touching the partition boundary.
                    assert np.max(np.abs(part[..., 10:12])) > 1e-4
                divergence += part
                scale += cells[dd] * np.max(np.abs(faces))
            assert np.max(np.abs(divergence)) < 16 * steps * np.finfo(dtype).eps * scale
    for path in paths[1:]:
        _same_state(path, paths[0], f"{regime} {scheme} {precision}")


@ph.cpu_only
@pytest.mark.parametrize(("scheme", "last_stage"), [("rk1", 0), ("rk2", 1), ("rk3", 2)])
@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("method", ["contact", "uct"])
def test_energy_correction_and_retry_cross_a_worker_cut(tmp_path, scheme, precision, last_stage, method):
    from simbi.simulation.tests.test_launch import _same_state

    def launch(name, workers, fault=None):
        result = ph.launch(
            "simbi/simulation/tests/fixtures/rmhd_vortex.py", tmp_path / name, workers,
            cuts=[[11], []] if workers == 2 else [[], []],
            args=["--max-steps", "3", "--resolution", "24,20,1", "--ct-method", method,
                  "--timestepping", scheme, "--field-precision", precision],
            env=ph.environment(fault), timeout=120,
        )
        retries = int(bool(fault and fault.startswith("reject:")))
        assert result.reports() == {rank: (3, retries) for rank in range(workers)}
        with h5py.File(result.final) as checkpoint:
            meta = checkpoint["metadata"].attrs
            assert meta["poynting_energy_flux"] and meta["timestepping"] == ("euler" if scheme == "rk1" else scheme)
            assert meta["field_precision"] == precision and meta["ct_method"] == method
            level = checkpoint["level_0"]
            return result.final, float(level.attrs["dt"])

    clean, full = launch("clean", 1)
    # the final stage marks the last cell of the left tile.
    fault = f"trouble:2:{last_stage}:10:7"
    one, _ = launch("marked", 1, fault)
    cut, _ = launch("neighbor", 2, fault)
    with h5py.File(clean) as base, h5py.File(one) as corrected:
        key = "level_0/conserved/nrg"
        halo = int(base["level_0/mesh"].attrs["halo_width"])
        neighbor = (halo + 7, halo + 11)
        assert base[key][neighbor] != corrected[key][neighbor]
    _same_state(cut, one, "corrected shared face")

    retried, accepted = launch("retry", 2, f"reject:1:2:{last_stage}")
    assert 0 < accepted == full / 2
    bits = int(np.float64(accepted).view(np.uint64))
    capped, _ = launch("capped", 1, f"cap:2:{bits}")
    _same_state(retried, capped, "replayed final stage")


def _leaf_integrals(checkpoint, dimensions, regime):
    """integrate the periodic unit box with its central half refined by two."""
    from math import fsum

    from simbi.simulation.tests.test_launch_refined import _levels

    fields = _levels(checkpoint)
    components = ["den", "m1", "m2", "m3"]
    if regime != "imhd":
        components.append("nrg")
    if dimensions == 2:
        components.append("b3")
    totals = {}
    for name in components:
        coarse = fields[f"level_0/conserved/{name}"]
        fine = fields[f"level_1/conserved/{name}"]
        assert coarse.shape == fine.shape and coarse.ndim == dimensions
        assert all(size % 4 == 0 for size in coarse.shape)
        coarse[tuple(slice(size // 4, 3 * size // 4) for size in coarse.shape)] = 0
        totals[name] = (fsum(coarse.flat) + fsum(fine.flat) / 2**dimensions) / coarse.size
    return totals


@ph.cpu_only
@pytest.mark.parametrize(("regime", "reconstruction", "scheme", "precision"), [
    ("imhd", "plm", "rk3", "f64"),
    *(("nmhd", "plm", "rk3", width) for width in ("f32", "f64")),
    *(("rmhd", recon, step, width)
      for recon in ("pcm", "plm")
      for step in ("rk1", "rk2", "rk3")
      for width in ("f32", "f64")),
])
@pytest.mark.parametrize(("dimensions", "method"), [(2, "contact"), (3, "uct")])
def test_refined_vortex_subcycles_and_restarts_across_a_cut(
    tmp_path, regime, dimensions, method, monkeypatch, capfd, reconstruction, scheme, precision
):
    from simbi.simulation.tests.test_launch_refined import _assert_same_levels

    monkeypatch.setenv("SYMBI_GPU_OVERSUBSCRIBE", "1")
    problem_type = _vortex(regime, dimensions)
    cells = (24, 24, 1) if dimensions == 2 else (16, 16, 16)
    cuts = [[cells[0] // 2 - 1]] + [[] for _ in range(dimensions - 1)]
    steps = 2
    regions = [[0.25, 0.75] * dimensions]

    dtype = np.dtype({"f32": "float32", "f64": "float64"}[precision])

    def march(name, count, **layout):
        directory = tmp_path / name
        problem = problem_type(
            resolution=cells, data_directory=directory, timestepping=scheme, ct_method=method,
            refinement_enabled=True, refinement_max_levels=2, refinement_ratios=[2],
            refinement_regions=regions, reconstruction=reconstruction, field_precision=precision, **layout,
        )
        validate_problem(problem, compute_mode="cpu")
        run(problem, compute_mode="cpu", max_steps=count)
        (final,) = directory.glob("*.final.h5")
        return final

    reference = march("single", steps)
    (initial,) = reference.parent.glob("*.000_000.h5")
    with h5py.File(initial) as start, h5py.File(reference) as checkpoint:
        assert start["metadata"].attrs["iteration"] == 0
        before = _leaf_integrals(start, dimensions, regime)
        after = _leaf_integrals(checkpoint, dimensions, regime)
        # the unit box has order-one density, pressure and magnetic field.
        # scale vanishing momentum and vertical flux by the same unit.
        # one coarse and two fine steps per interval, up to three RK stages
        # each, plus restriction and reflux. sum the stored fields in double.
        tolerance = 1e-12 if precision == "f64" else 16 * steps * np.finfo(dtype).eps
        for name, total in before.items():
            assert abs(after[name] - total) < tolerance * max(1.0, abs(total)), name
        meta = checkpoint["metadata"].attrs
        assert meta["timestepping"] == ("euler" if scheme == "rk1" else scheme)
        assert meta["ct_method"] == method
        assert meta["reconstruction"] == reconstruction
        assert bool(meta["poynting_energy_flux"]) == (regime == "rmhd")
        assert meta["time"] > 0
        assert meta["field_precision"] == precision
        for level, ratio in [("level_0", 1), ("level_1", 2)]:
            grid = checkpoint[level]
            assert grid.attrs["time"] == meta["time"]
            assert grid.attrs["iteration"] == ratio * steps
            ng = int(grid["mesh"].attrs["halo_width"])
            gas = grid["partition_0/hydro/primitives"]
            for name in ("rho",) if regime == "imhd" else ("rho", "pre"):
                values = gas[name][(slice(ng, -ng),) * dimensions]
                assert values.dtype == dtype
                assert np.isfinite(values).all() and np.min(values) > 0.0
            field = grid["partition_0/hydro/magnetic"]
            # both levels span the same number of cells in each direction.
            divergence = np.zeros(tuple(reversed(cells[:dimensions])))
            scale = 0.0
            for dd in range(dimensions):
                faces = field[f"B{dd + 1}/data"][()]
                assert faces.dtype == dtype
                part = ratio * cells[dd] * np.diff(faces.astype(np.float64), axis=-1 - dd)
                assert part.shape == divergence.shape
                if dd == 0:
                    assert np.max(np.abs(part)) > 1e-4
                divergence += part
                scale += ratio * cells[dd] * np.max(np.abs(faces))
            assert np.max(np.abs(divergence)) < 32 * ratio * steps * np.finfo(dtype).eps * scale

    tiles = march("tiles", steps, gpus=2, decompose=cuts)
    assert "running 2 host tiles" in capfd.readouterr().err
    _assert_same_levels(reference, tiles, "refined host tiles")
    first = march("first", 1)
    with h5py.File(first) as checkpoint:
        assert checkpoint["level_0"].attrs["iteration"] == 1
    # the launch supplies the refinement geometry. the checkpoint supplies
    # the time integrator and CT method when resuming on the new partition.
    script = tmp_path / "refined.py"
    script.write_text(f"""
from typing import Annotated
from simbi import ProblemParam
from {problem_type.__module__} import {problem_type.__name__} as Base

class RefinedVortex(Base):
    refinement_enabled: Annotated[bool, ProblemParam(True)]
    refinement_max_levels: Annotated[int, ProblemParam(2)]
    refinement_ratios: Annotated[list[int], ProblemParam([2])]
    refinement_regions: Annotated[list[list[float]], ProblemParam({regions})]
""")
    resumed = ph.launch(
        script, tmp_path / "workers", 2, cuts=cuts, timeout=120,
        args=["--max-steps", str(steps), "--resolution", ",".join(map(str, cells)), "--checkpoint", str(first)],
    )
    assert resumed.exits == {0: 0, 1: 0}
    with h5py.File(resumed.final) as checkpoint:
        assert checkpoint["metadata"].attrs["field_precision"] == precision
        assert checkpoint["metadata"].attrs["reconstruction"] == reconstruction
    _assert_same_levels(reference, resumed.final, "repartitioned restart")


@ph.cpu_only
@pytest.mark.parametrize("regime", ["nmhd", "rmhd"])
def test_refined_rk3_refuses_a_precision_mismatch_before_writing(tmp_path, regime):
    problem = _vortex(regime, 2)(
        resolution=(24, 24, 1), data_directory=tmp_path, timestepping="rk3",
        field_precision="f32", refinement_enabled=True, refinement_max_levels=2,
        refinement_ratios=[2], refinement_regions=[[0.25, 0.75] * 2],
    )
    validate_problem(problem, compute_mode="cpu")
    run(problem, compute_mode="cpu", max_steps=1)
    (saved,) = tmp_path.glob("*.final.h5")
    with h5py.File(saved, "r+") as checkpoint:
        hydro = checkpoint["level_1"]
        original = hydro["conserved/den"][()]
        assert original.dtype == np.float32
        del hydro["conserved/den"]
        hydro.create_dataset("conserved/den", data=original.astype(np.float64))
    output = tmp_path / "mismatched"
    again = _vortex(regime, 2)(
        resolution=(24, 24, 1), data_directory=output, checkpoint_file=str(saved), timestepping="rk3",
        field_precision="f32", refinement_enabled=True, refinement_max_levels=2,
        refinement_ratios=[2], refinement_regions=[[0.25, 0.75] * 2],
    )
    with pytest.raises(RuntimeError, match=r"level_1.*den.*(f32|float32)"):
        run(again, compute_mode="cpu", max_steps=2)
    assert not list(output.rglob("*.h5"))
