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


@ph.cpu_only
@pytest.mark.parametrize(("dimensions", "method"), [(2, "contact"), (3, "uct")])
@pytest.mark.parametrize(
    ("regime", "precision"),
    [("nmhd", "f32"), ("nmhd", "f64"), ("imhd", "f64"), ("rmhd", "f32"), ("rmhd", "f64")],
)
def test_rk3_vortex_keeps_the_discrete_divergence_across_driver_cuts(
    tmp_path, precision, regime, dimensions, method, monkeypatch, capfd
):
    from simbi.simulation.tests.fixtures.rmhd_vortex import RelativisticVortex
    from simbi.simulation.tests.fixtures.rmhd_vortex_3d import RelativisticVortex3D
    from simbi.simulation.tests.test_launch import _same_state
    from simbi_configs.examples.isothermal.imhd_orszag_tang import IsothermalOrszagTang
    from simbi_configs.examples.newtonian.nmhd_orszag_tang import NewtonianOrszagTang
    from simbi_configs.examples.isothermal.imhd_orszag_tang_3d import IsothermalOrszagTang3D
    from simbi_configs.examples.newtonian.nmhd_orszag_tang_3d import NewtonianOrszagTang3D

    monkeypatch.setenv("SYMBI_GPU_OVERSUBSCRIBE", "1")
    problem_type = {
        ("rmhd", 2): RelativisticVortex,
        ("rmhd", 3): RelativisticVortex3D,
        ("nmhd", 2): NewtonianOrszagTang,
        ("imhd", 2): IsothermalOrszagTang,
        ("nmhd", 3): NewtonianOrszagTang3D,
        ("imhd", 3): IsothermalOrszagTang3D,
    }[regime, dimensions]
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
            timestepping="rk3",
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
              "--timestepping", "rk3", "--field-precision", precision],
    )
    assert launched.exits == {0: 0, 1: 0}
    paths.append(launched.final)
    for path in paths:
        with h5py.File(path, "r") as checkpoint:
            meta = checkpoint["metadata"].attrs
            assert meta["timestepping"] == "rk3" and meta["field_precision"] == precision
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
        _same_state(path, paths[0], f"{regime} RK3 {precision}")


@ph.cpu_only
@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("method", ["contact", "uct"])
def test_rk3_energy_correction_and_retry_cross_a_worker_cut(tmp_path, precision, method):
    from simbi.simulation.tests.test_launch import _same_state

    def launch(name, workers, fault=None):
        result = ph.launch(
            "simbi/simulation/tests/fixtures/rmhd_vortex.py", tmp_path / name, workers,
            cuts=[[11], []] if workers == 2 else [[], []],
            args=["--max-steps", "3", "--resolution", "24,20,1", "--ct-method", method,
                  "--timestepping", "rk3", "--field-precision", precision],
            env=ph.environment(fault), timeout=120,
        )
        retries = int(bool(fault and fault.startswith("reject:")))
        assert result.reports() == {rank: (3, retries) for rank in range(workers)}
        with h5py.File(result.final) as checkpoint:
            meta = checkpoint["metadata"].attrs
            assert meta["poynting_energy_flux"] and meta["timestepping"] == "rk3"
            assert meta["field_precision"] == precision and meta["ct_method"] == method
            level = checkpoint["level_0"]
            return result.final, float(level.attrs["dt"])

    clean, full = launch("clean", 1)
    # the final stage marks the last cell of the left tile.
    fault = "trouble:2:2:10:7"
    one, _ = launch("marked", 1, fault)
    cut, _ = launch("neighbor", 2, fault)
    with h5py.File(clean) as base, h5py.File(one) as corrected:
        key = "level_0/conserved/nrg"
        halo = int(base["level_0/mesh"].attrs["halo_width"])
        neighbor = (halo + 7, halo + 11)
        assert base[key][neighbor] != corrected[key][neighbor]
    _same_state(cut, one, "corrected shared face")

    retried, accepted = launch("retry", 2, "reject:1:2:2")
    assert 0 < accepted == full / 2
    bits = int(np.float64(accepted).view(np.uint64))
    capped, _ = launch("capped", 1, f"cap:2:{bits}")
    _same_state(retried, capped, "replayed final stage")
