# =============================================================================
# test_poynting_energy_flux.py
#
# check the blast's CT energy transport across the public run and
# checkpoint boundary.
#
# usage:
#   python -m pytest -m simulation simbi/simulation/tests/test_poynting_energy_flux.py
# =============================================================================
import h5py
import numpy as np
import pytest

from simbi.simulation import runner
from simbi.types import CtMethod, Solver
from simbi_configs.examples.srmhd.magnetic_blast import MagneticBomb


def _blast(directory, cap, **settings):
    problem = MagneticBomb(
        resolution=(64, 64),
        data_directory=directory,
        checkpoint_interval=1e9,
        **settings,
    )
    runner.run(problem, compute_mode="cpu", max_steps=cap)
    files = list(directory.glob("*final*.h5"))
    assert len(files) == 1
    with h5py.File(files[0]) as checkpoint:
        level = checkpoint["level_0"]
        assert int(level.attrs["iteration"]) == cap
        gas = level["partition_0/hydro/primitives"]
        state = {name: np.asarray(gas[name]) for name in ("rho", "v1", "v2", "v3", "pre", "b1", "b2", "b3")}
        assert all(np.all(np.isfinite(values)) for values in state.values())
        assert np.all(state["pre"] > 0)
        assert np.all(state["v3"] == 0) and np.all(state["b3"] == 0)
        assert np.any(state["v1"] != 0)
        scheme = settings.get("timestepping", "rk2")
        assert checkpoint["metadata"].attrs["timestepping"] == ("euler" if scheme == "rk1" else scheme)
        method = bool(checkpoint["metadata"].attrs["poynting_energy_flux"])
        return files[0], method, float(level.attrs["time"]), state


@pytest.mark.simulation
@pytest.mark.parametrize("solver", [Solver.HLLE, Solver.HLLD])
@pytest.mark.parametrize("ct", [CtMethod.CONTACT, CtMethod.UCT])
@pytest.mark.parametrize("scheme", ["rk1", "rk2", "rk3"])
@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("reconstruction", ["pcm", "plm"])
def test_blast_uses_ct_energy_and_preserves_it_on_restart(tmp_path, solver, ct, scheme, precision, reconstruction):
    settings = dict(solver=solver, ct_method=ct, timestepping=scheme,
                    field_precision=precision, reconstruction=reconstruction)
    first, enabled, t_first, _ = _blast(tmp_path / "first", 1, **settings)
    assert enabled and t_first > 0
    with h5py.File(first) as checkpoint:
        meta = checkpoint["metadata"].attrs
        assert meta["reconstruction"] == reconstruction
        assert meta["solver"] == solver.value and meta["ct_method"] == ct.value
    _, enabled, time, direct = _blast(tmp_path / "direct", 2, **settings)
    runner.validate_problem(MagneticBomb(checkpoint_file=first, resolution=(64, 64), **settings))
    _, retained, resumed_time, resumed = _blast(tmp_path / "resume", 2, checkpoint_file=first, **settings)
    assert enabled and retained
    assert resumed_time == time > t_first
    for name in direct:
        assert direct[name].tobytes() == resumed[name].tobytes(), name
    if reconstruction == "pcm":
        _, _, _, linear = _blast(tmp_path / "linear", 2, **{**settings, "reconstruction": "plm"})
        assert not np.array_equal(direct["rho"], linear["rho"])


@pytest.mark.simulation
@pytest.mark.parametrize("missing", [False, True])
@pytest.mark.parametrize("scheme", ["rk1", "rk2", "rk3"])
def test_a_checkpoint_with_a_different_energy_method_refuses_restart(tmp_path, missing, scheme):
    first, enabled, _, _ = _blast(tmp_path / "first", 1, timestepping=scheme)
    assert enabled
    with h5py.File(first, "r+") as handle:
        attrs = handle["metadata"].attrs
        if missing:
            del attrs["poynting_energy_flux"]
        else:
            attrs.modify("poynting_energy_flux", False)
    problem = MagneticBomb(checkpoint_file=first, resolution=(64, 64), data_directory=tmp_path / "switch", timestepping=scheme)
    for call in (runner.validate_problem, lambda p: runner.run(p, compute_mode="cpu", max_steps=2)):
        with pytest.raises(ValueError, match="poynting_energy_flux"):
            call(problem)
    assert not list((tmp_path / "switch").rglob("*.h5"))

    from simbi.simulation.tests import parity_harness as ph

    workers = ph.launch(
        "simbi_configs/examples/srmhd/magnetic_blast.py", tmp_path / "workers", 2,
        cuts=[[31], []], args=["--checkpoint", str(first), "--max-steps", "2"],
        timeout=120, expect_ok=False,
    )
    assert workers.returncode != 0 and not workers.files
    assert "poynting_energy_flux = false" in workers.stderr


@pytest.mark.simulation
@pytest.mark.parametrize("change, expected", [
    (dict(adiabatic_index=1.5), False),
    (dict(decompose=[[128], []]), True),
    (dict(field_precision="f32"), True),
    (dict(timestepping="rk1"), True),
    (dict(reconstruction="pcm"), True),
])
def test_blast_selects_energy_transport_from_the_physics(tmp_path, change, expected):
    problem = MagneticBomb(data_directory=tmp_path, **change)
    runner.validate_problem(problem)
    runner.run(problem, compute_mode="cpu", max_steps=1)
    files = list(tmp_path.glob("*final*.h5"))
    assert len(files) == 1
    with h5py.File(files[0]) as checkpoint:
        assert int(checkpoint["level_0"].attrs["iteration"]) == 1
        assert bool(checkpoint["metadata"].attrs["poynting_energy_flux"]) == expected


@pytest.mark.simulation
@pytest.mark.parametrize("scheme", ["rk1", "rk2", "rk3"])
def test_a_cut_request_alone_preserves_energy_transport(tmp_path, scheme):
    from simbi.simulation.tests.test_field_precision_launch import _same

    reference, enabled, time, _ = _blast(tmp_path / "whole", 2, timestepping=scheme)
    cuts = [[16], []]
    path, retained, end, _ = _blast(tmp_path / "cut", 2, timestepping=scheme, decompose=cuts)
    assert enabled and retained and end == time > 0
    _same(reference, path, "energy transport on the same grid with an explicit cut")


@pytest.mark.simulation
@pytest.mark.parametrize("component", ["v_z", "B_z"])
@pytest.mark.parametrize("scheme", ["rk1", "rk2", "rk3"])
def test_an_out_of_plane_value_after_the_seed_sample_is_transported(tmp_path, component, scheme):
    class TiltedBlast(MagneticBomb):
        def initial_primitive_state(self):
            gas, bx, by, bz = super().initial_primitive_state()

            def velocity():
                for ii, (rho, vx, vy, vz, pre) in enumerate(gas()):
                    yield rho, vx, vy, 1e-8 if ii == 15 else vz, pre

            def field():
                # both faces of the padded axis describe the same transverse field.
                cells = self.resolution[0] * self.resolution[1]
                values = np.asarray(list(bz()))
                assert values.size == 2 * cells
                assert np.count_nonzero(values) == 0
                values[[15, cells + 15]] = 1e-8
                yield from values

            return (velocity if component == "v_z" else gas, bx, by, field if component == "B_z" else bz)

    problem = TiltedBlast(resolution=(32, 32), timestepping=scheme, data_directory=tmp_path)
    runner.run(problem, compute_mode="cpu", max_steps=1)
    files = list(tmp_path.glob("*final*.h5"))
    assert len(files) == 1
    with h5py.File(files[0]) as checkpoint:
        assert int(checkpoint["level_0"].attrs["iteration"]) == 1
        assert checkpoint["metadata"].attrs["poynting_energy_flux"]
        field = "v3" if component == "v_z" else "b3"
        values = np.asarray(checkpoint["level_0/partition_0/hydro/primitives"][field])
        assert np.isfinite(values).all()
        assert np.count_nonzero(values) > 1


@pytest.mark.simulation
@pytest.mark.parametrize("scheme", ["rk1", "rk2", "rk3"])
def test_the_padded_field_cannot_conflict_with_its_first_plane(tmp_path, scheme):
    class ConflictingBlast(MagneticBomb):
        def initial_primitive_state(self):
            gas, bx, by, bz = super().initial_primitive_state()

            def field():
                for ii, value in enumerate(bz()):
                    yield 1e-8 if ii == 15 else value

            return gas, bx, by, field

    problem = ConflictingBlast(resolution=(32, 32), timestepping=scheme, data_directory=tmp_path)
    with pytest.raises(RuntimeError, match="magnetic component 2 differs at transverse cell 15"):
        runner.run(problem, compute_mode="cpu", max_steps=1)
    assert not list(tmp_path.glob("*.h5"))


@pytest.mark.simulation
def test_the_cpu_device_check_precedes_the_energy_choice_on_a_multi_gpu_request(tmp_path):
    problem = MagneticBomb(
        data_directory=tmp_path,
        gpus=2,
        decompose=[[128], []],
    )
    for call in (runner.validate_problem, lambda p: runner.run(p, compute_mode="cpu", max_steps=1)):
        with pytest.raises(ValueError, match="gpus=2 requested, but this is a cpu build"):
            call(problem)
    assert not list(tmp_path.rglob("*.h5"))


@pytest.mark.simulation
@pytest.mark.parametrize("solver", [Solver.HLLE, Solver.HLLD])
@pytest.mark.parametrize("ct", [CtMethod.CONTACT, CtMethod.UCT])
@pytest.mark.parametrize("scheme", ["rk1", "rk2", "rk3"])
def test_oblique_cube_selects_ct_energy(tmp_path, solver, ct, scheme):
    from simbi.simulation.cellwise import magnetized_state_from_points
    from simbi_configs.examples.srmhd.rmhd_orszag_tang import OrszagTang

    class Cube(OrszagTang):
        def initial_primitive_state(self):
            def cell(ii, jj, kk):
                return (1.0, 0.02 * jj, 0.01 * kk, 0.03 * ii, 0.5)

            def face(axis, ii, jj, kk):
                return (0.1 * kk, 0.02 * ii, 0.03 * jj)[axis]

            return magnetized_state_from_points(self.resolution, cell, face)

    problem = Cube(
        resolution=(8, 10, 12), bounds=[(0.0, 1.0)] * 3, adiabatic_index=4 / 3,
        solver=solver, ct_method=ct, timestepping=scheme, data_directory=tmp_path, end_time=1.0,
    )
    runner.validate_problem(problem)
    runner.run(problem, compute_mode="cpu", max_steps=1)
    files = list(tmp_path.glob("*final*.h5"))
    assert len(files) == 1
    with h5py.File(files[0]) as checkpoint:
        assert int(checkpoint["level_0"].attrs["iteration"]) == 1
        gas = checkpoint["level_0/partition_0/hydro/primitives"]
        for name in ("v1", "v2", "v3", "b1", "b2", "b3", "pre"):
            values = np.asarray(gas[name])
            # stored arrays include two ghost cells at each boundary.
            assert values.shape == (16, 14, 12)
            values = values[2:-2, 2:-2, 2:-2]
            assert values.shape == (12, 10, 8)
            assert np.isfinite(values).all() and np.ptp(values) > 1e-6
        assert np.min(gas["pre"]) > 0
        assert checkpoint["metadata"].attrs["poynting_energy_flux"]

        assert checkpoint["metadata"].attrs["timestepping"] == ("euler" if scheme == "rk1" else scheme)
        faces = checkpoint["level_0/partition_0/hydro/magnetic"]
        divergence = np.zeros((12, 10, 8))
        scale = 0.0
        for dd, count in enumerate((8, 10, 12)):
            field = faces[f"B{dd + 1}/data"][()]
            part = count * np.diff(field, axis=-1-dd)
            assert part.shape == divergence.shape
            divergence += part
            scale += count * np.max(np.abs(field))
        assert np.max(np.abs(divergence)) < 48 * np.finfo(float).eps * scale


@pytest.mark.simulation
@pytest.mark.parametrize("change", [
    dict(adiabatic_index=1.5),
    dict(field_precision="f32", adiabatic_index=1.5),
    dict(reconstruction="ppm"),
    dict(resistivity=0.01),
    dict(solver=Solver.HLLC),
])
def test_relativistic_rk3_requires_ct_energy_before_launch(tmp_path, change):
    from pydantic import computed_field

    class ResistiveBlast(MagneticBomb):
        @computed_field
        @property
        def resistivity(self) -> float:
            return 0.01

    cls = ResistiveBlast if "resistivity" in change else MagneticBomb
    settings = {} if cls is ResistiveBlast else change
    problem = cls(resolution=(32, 32), data_directory=tmp_path, timestepping="rk3", **settings)
    for key, requested in change.items():
        assert getattr(problem, key) == requested
    for call in (runner.validate_problem, lambda p: runner.run(p, compute_mode="cpu", max_steps=1)):
        with pytest.raises(ValueError, match="RK3.*Poynting"):
            call(problem)
    assert not list(tmp_path.rglob("*.h5"))


@pytest.mark.simulation
@pytest.mark.parametrize("scheme", ["rk1", "rk2", "rk3"])
@pytest.mark.parametrize("precision", ["f32", "f64"])
@pytest.mark.parametrize("method", [CtMethod.CONTACT, CtMethod.UCT])
def test_blast_restarts_on_two_workers_with_the_same_face_work(tmp_path, scheme, precision, method):
    from simbi.simulation.tests import parity_harness as ph
    from simbi.simulation.tests.test_field_precision_launch import _same

    settings = dict(timestepping=scheme, field_precision=precision, solver=Solver.HLLE, ct_method=method)
    first, enabled, start, _ = _blast(tmp_path / "first", 1, **settings)
    reference, retained, end, _ = _blast(tmp_path / "continuous", 2, **settings)
    assert enabled and retained and end > start > 0

    workers = ph.launch(
        "simbi_configs/examples/srmhd/magnetic_blast.py", tmp_path / "workers", 2,
        cuts=[[31], []], args=["--checkpoint", str(first), "--max-steps", "2"], timeout=120,
    )
    assert workers.exits == {0: 0, 1: 0}
    with h5py.File(workers.final) as checkpoint:
        meta = checkpoint["metadata"].attrs
        assert meta["poynting_energy_flux"] and meta["timestepping"] == ("euler" if scheme == "rk1" else scheme)
        assert meta["solver"] == "hlle" and meta["ct_method"] == method.value
        assert meta["field_precision"] == precision
    _same(workers.final, reference, "one grid to two workers")


@pytest.mark.simulation
def test_rk3_restart_accepts_only_the_exact_field_precision_gamma(tmp_path):
    settings = dict(timestepping="rk3", field_precision="f32")
    first, enabled, _, _ = _blast(tmp_path / "first", 1, **settings)
    assert enabled
    gamma = np.float32(4 / 3)
    with h5py.File(first) as checkpoint:
        assert float(checkpoint["metadata"].attrs["gamma"]) == float(gamma) != 4 / 3
    for value in (gamma, np.nextafter(gamma, np.float32(1)), np.nextafter(gamma, np.float32(2))):
        with h5py.File(first, "r+") as checkpoint:
            checkpoint["metadata"].attrs.modify("gamma", float(value))
        problem = MagneticBomb(resolution=(64, 64), data_directory=tmp_path / "restart", checkpoint_file=first)
        if value == gamma:
            runner.validate_problem(problem)
        else:
            with pytest.raises(ValueError, match="poynting_energy_flux"):
                runner.validate_problem(problem)
    assert not list((tmp_path / "restart").rglob("*.h5"))
