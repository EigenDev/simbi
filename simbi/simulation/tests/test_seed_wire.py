# =============================================================================
# test_seed_wire.py
#
# the python -> rust initial-perturbation wire. the payload is a state delta
# carrying one expression per primitive component, read positionally by the
# backend, so a missing or extra component silently shifts every one after it.
# a complete payload is density, one delta per stored velocity in primitive
# order, and the pressure on an energy-evolving gas. a flat newtonian or
# isothermal plane may store a third velocity: the cartesian, (r, theta) and
# (R, z) planes; the (R, phi) disk stores its two. where the declaration fixes
# the layout the wire check is exact. on an (r, theta) or (R, z) newtonian
# plane the row width selects it: the wire check admits both complete widths,
# validation resolves the exact one from the first row it already reads, and
# the backend makes the same check on launch.
#
# also the residual gate that stands in for an explicit momentum projection: the
# backend applies the declared delta and nothing else, so whether the seeded
# state carries a coherent drift or spin is a property of the mode table. random
# phases make both negligible (measured |L_net|/L_pool = 4.7e-3 and
# |P_net|/P_pool = 1.1e-2 on the composite grid, giving a coherent xi of ~6e-4
# and an S contribution of ~4e-7 against a lock value near unity). a table built
# coherently would break that, and this is what would catch it.
# =============================================================================
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from simbi.simulation import runner
from simbi.simulation.runner import _validate_perturbation_payload

_CONFIG = (
    Path(__file__).resolve().parents[3]
    / "simbi_configs"
    / "science"
    / "projects"
    / "porous_turbulent_accretor.py"
)


def valid_payload(dim: int = 3, *, isothermal: bool = False) -> dict:
    """the shape a config emits: one expression per evolved primitive component."""
    import simbi.expression as expr

    graph = expr.ExprGraph()
    zero = expr.constant(0.0, graph)
    outputs = [zero] + [expr.variable(f"x{ax + 1}", graph) for ax in range(dim)]
    if not isothermal:
        outputs.append(zero)
    payload = graph.compile(outputs).serialize_equilibrium(dim=dim)
    return {
        "perturbation_expressions": payload,
        "dimensionality": dim,
        "isothermal": isothermal,
        "is_mhd": False,
    }


def test_valid_payload_passes() -> None:
    _validate_perturbation_payload(valid_payload())


def test_absent_perturbation_is_the_common_case() -> None:
    # every config emits an empty payload by default; it must cross untouched.
    _validate_perturbation_payload({})
    _validate_perturbation_payload({"perturbation_expressions": {}})


def test_mhd_is_rejected() -> None:
    bad = valid_payload() | {"is_mhd": True}
    with pytest.raises(ValueError, match="div\\(B\\)"):
        _validate_perturbation_payload(bad)


def test_component_count_must_match_the_regime() -> None:
    bad = valid_payload()
    bad["perturbation_expressions"]["outputs"] = bad["perturbation_expressions"][
        "outputs"
    ][:-1]
    with pytest.raises(ValueError, match="expected 5 primitive components"):
        _validate_perturbation_payload(bad)


def test_isothermal_carries_no_pressure_slot() -> None:
    _validate_perturbation_payload(valid_payload(dim=2, isothermal=True))
    # the same payload on an energy-bearing run is one component short.
    short = valid_payload(dim=2, isothermal=True) | {"isothermal": False}
    with pytest.raises(ValueError, match="expected 4 primitive components"):
        _validate_perturbation_payload(short)


def test_dimension_mismatch_is_rejected() -> None:
    bad = valid_payload(dim=2) | {"dimensionality": 3}
    with pytest.raises(ValueError, match="2-dimensional"):
        _validate_perturbation_payload(bad)


def test_a_non_dict_payload_is_rejected() -> None:
    with pytest.raises(ValueError, match="serialized expression dictionary"):
        _validate_perturbation_payload({"perturbation_expressions": [1, 2, 3]})


def plane_payload(
    outputs: int,
    *,
    regime: str,
    declared: int | None = None,
    coord: str = "cartesian",
    spacetime: str = "minkowski",
    dim: int = 2,
) -> dict:
    """a payload of `outputs` constant components on a `dim`-dimensional grid of the named
    regime, with the keys the frontend's model dictionary carries for the layout"""
    import simbi.expression as expr
    from simbi.types.input import CoordSystem, Regime, Spacetime

    graph = expr.ExprGraph()
    payload = graph.compile([expr.constant(0.0, graph) for _ in range(outputs)]).serialize_equilibrium(dim=dim)
    return {
        "perturbation_expressions": payload,
        "dimensionality": dim,
        "regime": Regime(regime),
        "coord_system": CoordSystem(coord),
        "spacetime": Spacetime(spacetime),
        "velocity_components": declared,
        "isothermal": regime == "isothermal",
        "is_mhd": False,
    }


# the newtonian planes whose rows select the layout: (r, theta), and (R, z) under both of
# its names
CURVILINEAR = ["spherical", "cylindrical", "axis_cylindrical"]
DISK = "planar_cylindrical"
# rho, the velocities, the pressure
ROW_OF_TWO = (1.0, 0.1, 0.2, 1.0)
ROW_OF_THREE = (1.0, 0.1, 0.2, 0.3, 1.0)


@pytest.mark.parametrize("coord", ["cartesian", *CURVILINEAR])
def test_a_newtonian_plane_takes_one_delta_per_stored_velocity(coord: str) -> None:
    # three stored velocities: (drho, dv1, dv2, dv3, dp)
    _validate_perturbation_payload(plane_payload(5, regime="newtonian", coord=coord, declared=3))
    # two stored velocities: (drho, dv1, dv2, dp)
    _validate_perturbation_payload(plane_payload(4, regime="newtonian", coord=coord, declared=2))
    _validate_perturbation_payload(plane_payload(4, regime="newtonian", coord=coord))


@pytest.mark.parametrize("coord", ["cartesian", *CURVILINEAR])
def test_a_declared_velocity_count_fixes_the_newtonian_width(coord: str) -> None:
    # four outputs on three stored velocities read two ways, a third velocity or the pressure
    with pytest.raises(ValueError, match="has 4 outputs; expected 5 primitive components"):
        _validate_perturbation_payload(plane_payload(4, regime="newtonian", coord=coord, declared=3))
    with pytest.raises(ValueError, match="has 5 outputs; expected 4 primitive components"):
        _validate_perturbation_payload(plane_payload(5, regime="newtonian", coord=coord, declared=2))


def test_the_cartesian_newtonian_plane_stores_a_third_velocity_by_declaration_alone() -> None:
    with pytest.raises(ValueError, match="has 5 outputs; expected 4 primitive components"):
        _validate_perturbation_payload(plane_payload(5, regime="newtonian"))


@pytest.mark.parametrize("coord", CURVILINEAR)
def test_an_undeclared_curvilinear_newtonian_plane_takes_either_complete_tuple(coord: str) -> None:
    # the row width selects the layout there and the backend reads it: both complete tuples
    # cross, and every other width is refused before the rows are read
    _validate_perturbation_payload(plane_payload(4, regime="newtonian", coord=coord))
    _validate_perturbation_payload(plane_payload(5, regime="newtonian", coord=coord))
    for outputs in (0, 1, 2, 3, 6, 7):
        with pytest.raises(ValueError, match=f"has {outputs} outputs; expected 4 or 5 primitive components"):
            _validate_perturbation_payload(plane_payload(outputs, regime="newtonian", coord=coord))


@pytest.mark.parametrize("coord", ["cartesian", *CURVILINEAR])
def test_an_isothermal_plane_with_a_third_velocity_takes_the_complete_and_the_short_tuple(coord: str) -> None:
    # complete: (drho, dv1, dv2, dv3); a pure third-component delta is (0, 0, 0, dv3)
    _validate_perturbation_payload(plane_payload(4, regime="isothermal", coord=coord, declared=3))
    # short: (drho, dv1, dv2) writes the first two stored velocities
    _validate_perturbation_payload(plane_payload(3, regime="isothermal", coord=coord, declared=3))
    for outputs in (0, 1, 2, 5, 6):
        with pytest.raises(ValueError, match=f"has {outputs} outputs; expected 4 primitive components"):
            _validate_perturbation_payload(plane_payload(outputs, regime="isothermal", coord=coord, declared=3))


@pytest.mark.parametrize("coord", ["cartesian", *CURVILINEAR])
def test_an_isothermal_plane_of_two_velocities_takes_the_grid_tuple_alone(coord: str) -> None:
    for declared in (None, 2):
        _validate_perturbation_payload(plane_payload(3, regime="isothermal", coord=coord, declared=declared))
        for outputs in (2, 4, 5):
            with pytest.raises(ValueError, match=f"has {outputs} outputs; expected 3 primitive components"):
                _validate_perturbation_payload(plane_payload(outputs, regime="isothermal", coord=coord, declared=declared))


def test_the_cylindrical_disk_takes_one_delta_per_grid_axis() -> None:
    # the (R, phi) disk stores (v_R, v_phi) whatever the run declares
    for declared in (None, 2, 3):
        _validate_perturbation_payload(plane_payload(4, regime="newtonian", coord=DISK, declared=declared))
        _validate_perturbation_payload(plane_payload(3, regime="isothermal", coord=DISK, declared=declared))
        with pytest.raises(ValueError, match="has 5 outputs; expected 4 primitive components"):
            _validate_perturbation_payload(plane_payload(5, regime="newtonian", coord=DISK, declared=declared))
        with pytest.raises(ValueError, match="has 4 outputs; expected 3 primitive components"):
            _validate_perturbation_payload(plane_payload(4, regime="isothermal", coord=DISK, declared=declared))


@pytest.mark.parametrize("coord", CURVILINEAR)
def test_the_first_row_resolves_the_width_of_an_inferred_layout(coord: str) -> None:
    resolve = runner._validate_perturbation_against_row
    # the valid pairs: a row of two velocities with four outputs, of three with five
    resolve(plane_payload(4, regime="newtonian", coord=coord), ROW_OF_TWO)
    resolve(plane_payload(5, regime="newtonian", coord=coord), ROW_OF_THREE)
    with pytest.raises(ValueError, match="has 5 outputs; expected 4 primitive components"):
        resolve(plane_payload(5, regime="newtonian", coord=coord), ROW_OF_TWO)
    with pytest.raises(ValueError, match="has 4 outputs; expected 5 primitive components"):
        resolve(plane_payload(4, regime="newtonian", coord=coord), ROW_OF_THREE)


def test_the_row_resolution_leaves_every_other_verdict_to_its_owner() -> None:
    resolve = runner._validate_perturbation_against_row
    # a run without a perturbation
    resolve({}, ROW_OF_THREE)
    resolve({"perturbation_expressions": {}}, ROW_OF_THREE)
    # a layout the declaration fixes was checked exactly on the wire
    resolve(plane_payload(5, regime="newtonian", declared=3), ROW_OF_THREE)
    resolve(plane_payload(4, regime="isothermal", declared=3), (1.0, 0.1, 0.2, 0.3))
    resolve(plane_payload(4, regime="newtonian", coord=DISK), ROW_OF_TWO)
    # a row of a width the layout has no form for is the backend's to refuse by name
    resolve(plane_payload(5, regime="newtonian", coord="spherical"), (1.0, 0.1, 0.2, 0.3, 0.4, 1.0))


def _counting_plane(outputs: int, row: tuple[float, ...]):
    """a flat newtonian (r, theta) plane of uniform `row`s declaring `outputs` constant deltas, an
    unperturbed one with zero outputs, with the counts of its payload evaluations, started row
    iterators and pulled rows"""
    from typing import Annotated, Any

    from pydantic import computed_field

    import simbi.expression as expr
    from simbi import ProblemParam, SimbiProblem
    from simbi.types import BoundaryCondition, CoordSystem, Regime

    counts = {"payloads": 0, "iterators": 0, "rows": 0}

    class CountingPlane(SimbiProblem):
        resolution: Annotated[tuple[int, ...], ProblemParam((8, 8), description="grid")]
        bounds: Annotated[list[tuple[float, float]], ProblemParam([(1.0, 2.0), (0.25, 1.25)], description="box")]
        coord_system: Annotated[CoordSystem, ProblemParam(CoordSystem.SPHERICAL, description="chart")]
        regime: Annotated[Regime, ProblemParam(Regime.NEWTONIAN, description="regime")]
        adiabatic_index: Annotated[float | None, ProblemParam(5.0 / 3.0, description="gamma")]
        boundary_conditions: Annotated[list[Any], ProblemParam([BoundaryCondition.OUTFLOW], description="walls")]
        end_time: Annotated[float, ProblemParam(1.0, description="t")]

        @computed_field
        @property
        def perturbation_expressions(self) -> dict:
            counts["payloads"] += 1
            if outputs == 0:
                return {}
            x1, _x2 = expr.coords(2)
            graph = x1._graph
            return graph.compile([expr.constant(0.01, graph) for _ in range(outputs)]).serialize_equilibrium(dim=2)

        def initial_primitive_state(self):
            def gas():
                counts["iterators"] += 1
                for _ in range(64):
                    counts["rows"] += 1
                    yield row

            return gas

    return CountingPlane, counts


@pytest.mark.parametrize(("outputs", "row", "refusal"), [
    (4, ROW_OF_THREE, "has 4 outputs; expected 5 primitive components"),
    (5, ROW_OF_TWO, "has 5 outputs; expected 4 primitive components"),
])
def test_validation_refuses_a_width_the_rows_contradict_from_the_row_it_already_read(
    tmp_path: Path, outputs: int, row: tuple[float, ...], refusal: str
) -> None:
    plane, counts = _counting_plane(outputs, row)
    problem = plane(data_directory=str(tmp_path / "out"))
    # what validation reads on its way to the first-row check: the generator samples, the
    # serialized payload, one fresh iterator and its first row
    runner._validate_generator(problem)
    runner.to_execution_dict(problem)
    rows, _ = runner._get_iterators(problem)
    runner._check_first_tuple(problem, rows)
    read = dict(counts)
    assert read["payloads"] >= 1 and read["iterators"] >= 1 and read["rows"] >= 1, f"the fixture counted nothing: {read}"
    for key in counts:
        counts[key] = 0
    with pytest.raises(ValueError, match=refusal):
        runner.validate_problem(problem)
    assert counts == read, f"validation read {counts} where its existing steps read {read}"
    assert not (tmp_path / "out").exists() and not list(tmp_path.iterdir()), "validation wrote files"


@pytest.mark.parametrize(("outputs", "row"), [(4, ROW_OF_TWO), (5, ROW_OF_THREE)])
@pytest.mark.simulation
def test_validation_passes_the_width_the_rows_take(tmp_path: Path, capsys, outputs: int, row: tuple[float, ...]) -> None:
    plane, _ = _counting_plane(outputs, row)
    runner.validate_problem(plane(data_directory=str(tmp_path / "out")))
    assert "validation passed" in capsys.readouterr().out
    assert not (tmp_path / "out").exists() and not list(tmp_path.iterdir()), "validation wrote files"


def _recording_backend(monkeypatch) -> list[dict]:
    """the keyword arguments of each call validation makes to the backend's entry"""
    from types import SimpleNamespace

    calls: list[dict] = []
    monkeypatch.setattr(runner, "_load_backend", lambda _mode: SimpleNamespace(validate_simulation=lambda **kwargs: calls.append(kwargs)))
    return calls


@pytest.mark.parametrize(("outputs", "row"), [(0, ROW_OF_TWO), (0, ROW_OF_THREE), (4, ROW_OF_TWO), (5, ROW_OF_THREE)])
def test_validation_hands_the_backend_the_first_row_width_of_a_fresh_start(
    tmp_path: Path, monkeypatch, outputs: int, row: tuple[float, ...]
) -> None:
    plane, counts = _counting_plane(outputs, row)
    problem = plane(data_directory=str(tmp_path / "out"))
    runner._validate_generator(problem)
    wire = runner.to_execution_dict(problem)
    rows, _ = runner._get_iterators(problem)
    runner._check_first_tuple(problem, rows)
    read = dict(counts)
    for key in counts:
        counts[key] = 0
    calls = _recording_backend(monkeypatch)
    runner.validate_problem(problem)
    # the backend decides the layout of the rows from the width of the one validation read
    assert calls == [{"sim_info": wire, "first_row_width": len(row)}]
    assert counts == read, f"validation read {counts} where its existing steps read {read}"
    assert not list(tmp_path.iterdir()), "validation wrote files"


def test_validation_resolves_the_checkpoint_before_planning_the_row(tmp_path: Path, monkeypatch) -> None:
    from simbi.simulation import checkpoint

    calls = _recording_backend(monkeypatch)
    path = tmp_path / "earlier.h5"
    path.touch()
    restored, _ = _counting_plane(0, ROW_OF_THREE)
    request, _ = _counting_plane(0, ROW_OF_TWO)
    resumed = restored(data_directory=str(tmp_path / "out"), checkpoint_file=str(path))
    monkeypatch.setattr(checkpoint, "merge_with_checkpoint", lambda problem, file: resumed)
    runner.validate_problem(request(data_directory=str(tmp_path / "out"), checkpoint_file=str(path)))
    assert calls == [{"sim_info": runner.to_execution_dict(resumed), "first_row_width": len(ROW_OF_THREE)}]
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.simulation
@pytest.mark.parametrize(("precision", "solver", "reason"), [
    ("f32", "hlle", "field_precision = f32 with a gas row of 5 primitive columns"),
    ("f64", "hllc", "a solver other than hlle with three velocity components"),
])
def test_validation_matches_the_unperturbed_gas_layout_at_execution(tmp_path, precision, solver, reason):
    plane, _ = _counting_plane(0, ROW_OF_THREE)
    problem = plane(data_directory=str(tmp_path / "out"), field_precision=precision, solver=solver)
    with pytest.raises(ValueError, match=reason) as validated:
        runner.validate_problem(problem)
    assert not list(tmp_path.iterdir())
    with pytest.raises(RuntimeError, match=reason) as executed:
        runner.run(problem, compute_mode="cpu", max_steps=1)
    assert str(validated.value) == str(executed.value)
    assert not list(tmp_path.rglob("*.h5"))


@pytest.mark.simulation
@pytest.mark.parametrize(("precision", "row"), [("f32", ROW_OF_TWO), ("f64", ROW_OF_THREE)])
def test_the_admitted_velocity_layout_reaches_the_checkpoint(tmp_path, precision, row):
    import h5py

    plane, _ = _counting_plane(0, row)
    problem = plane(data_directory=str(tmp_path / "out"), field_precision=precision, solver="hlle")
    runner.validate_problem(problem)
    assert not list(tmp_path.iterdir())
    runner.run(problem, compute_mode="cpu", max_steps=1)
    (final,) = (tmp_path / "out").glob("*final*.h5")
    with h5py.File(final) as run:
        assert run["level_0"].attrs["iteration"] == 1
        assert run["metadata"].attrs["field_precision"] == precision
        gas = run["level_0/partition_0/hydro/primitives"]
        assert ("v3" in gas) == (len(row) == 5)
        assert gas["v2"].dtype.itemsize == (4 if precision == "f32" else 8)


@pytest.mark.simulation
@pytest.mark.parametrize(("cuts", "reason"), [
    ([[1], []], "tile 0 along axis 0 spans 1 cell(s), fewer than the 2-cell halo"),
    ([[3, 5], []], "decompose yields 3 tiles for 2 gpus"),
])
def test_validation_and_execution_reject_the_same_tile_layout(tmp_path, monkeypatch, cuts, reason):
    monkeypatch.setenv("SYMBI_GPU_OVERSUBSCRIBE", "1")
    plane, _ = _counting_plane(0, ROW_OF_TWO)
    problem = plane(data_directory=str(tmp_path / "out"), gpus=2, decompose=cuts)
    with pytest.raises(RuntimeError) as executed:
        runner.run(problem, compute_mode="cpu", max_steps=1)
    assert reason in str(executed.value)
    with pytest.raises(ValueError) as checked:
        runner.validate_problem(problem)
    assert str(checked.value) == str(executed.value)
    assert not list(tmp_path.rglob("*.h5"))


@pytest.mark.simulation
def test_admitted_unequal_tiles_use_the_planned_cut(tmp_path, monkeypatch, capfd):
    import h5py

    monkeypatch.setenv("SYMBI_GPU_OVERSUBSCRIBE", "1")
    monkeypatch.setenv("SIMBI_EXPLAIN_PLAN", "1")
    plane, _ = _counting_plane(0, ROW_OF_TWO)
    problem = plane(data_directory=str(tmp_path / "out"), gpus=2, decompose=[[3], []])
    runner.validate_problem(problem)
    assert not list(tmp_path.iterdir())
    runner.run(problem, compute_mode="cpu", max_steps=1)
    assert "driver=host-tiles tiles=2 cuts=[3; ]" in capfd.readouterr().err
    (final,) = (tmp_path / "out").glob("*final*.h5")
    with h5py.File(final) as run:
        assert run["level_0"].attrs["iteration"] == 1


def _worker_request(tmp_path, **changes):
    return dict(
        worker=0,
        workers=2,
        owner=[0, 1],
        cuts=[[3], []],
        rendezvous=str(tmp_path / "workers.addr"),
        credential=0,
        bind="127.0.0.1",
        advertise="127.0.0.1",
        staging_cells=0,
    ) | changes


@pytest.mark.simulation
@pytest.mark.parametrize(("changes", "reason"), [
    (dict(owner=[0, 2]), "tile owner WorkerId(2)"),
    (dict(owner=[0, 0]), "worker 1 holds no tile"),
    (dict(worker=2), "worker 2 is outside the 2 workers"),
    (dict(owner=[0, 2**32 + 1]), "tile owner 4294967297 exceeds"),
    (dict(bind="invalid-address"), "bind address 'invalid-address'"),
    (dict(cuts=[[1], []]), "fewer than the 2-cell halo"),
])
def test_worker_preflight_precedes_seed_and_rendezvous(tmp_path, changes, reason):
    plane, _ = _counting_plane(0, ROW_OF_TWO)
    problem = plane(data_directory=str(tmp_path / "out"))
    pulls = []

    def unread():
        pulls.append(1)
        raise AssertionError("an invalid worker request started seeding")
        yield

    with pytest.raises(RuntimeError) as refused:
        runner._load_backend("cpu").launch_worker(
            prim_gen=unread(),
            staggered_bfields=[],
            sim_info=runner.to_execution_dict(problem),
            launch=_worker_request(tmp_path, **changes),
        )
    assert reason in str(refused.value)
    assert not pulls
    assert not list(tmp_path.iterdir())


@pytest.mark.simulation
@pytest.mark.parametrize("worker", [False, True], ids=["local", "worker"])
@pytest.mark.parametrize(("rows", "reason"), [
    ([ROW_OF_TWO[:2]], "a primitive row of 2 entries"),
    ([ROW_OF_TWO, ROW_OF_TWO[:2]], "primitive row 1 has 2 entries where row 0 has 4"),
    ([ROW_OF_TWO] * 65, "expected 64"),
    ([ROW_OF_TWO] * 63, "prim_gen yielded 63 cells, expected 64"),
])
def test_invalid_primitive_stream_stops_at_the_first_decisive_pull(tmp_path, worker, rows, reason):
    plane, _ = _counting_plane(0, ROW_OF_TWO)
    problem = plane(data_directory=str(tmp_path / "out"))
    assert problem.resolution == (8, 8)
    consumed = []

    def gas():
        for row in rows:
            consumed.append(row)
            yield row
        if len(rows) != 63:
            raise AssertionError("read beyond an invalid primitive row")

    backend = runner._load_backend("cpu")
    args = dict(prim_gen=gas(), staggered_bfields=[], sim_info=runner.to_execution_dict(problem))
    with pytest.raises(RuntimeError) as refused:
        if worker:
            backend.launch_worker(**args, launch=_worker_request(tmp_path))
        else:
            backend.run_simulation(**args, a=lambda t: 1.0, adot=lambda t: 0.0)
    assert reason in str(refused.value)
    assert consumed == rows
    assert not list(tmp_path.rglob("*.h5"))
    assert not (tmp_path / "workers.addr").exists()


@pytest.mark.simulation
@pytest.mark.parametrize(("field", "name"), [
    ("chi_field", "passive_scalar"),
    ("cohort_field", "tracer_cohort"),
])
def test_scalar_read_stops_at_the_first_excess_cell(tmp_path, field, name):
    plane, _ = _counting_plane(0, ROW_OF_TWO)
    problem = plane(data_directory=str(tmp_path / "out"), coord_system="cartesian")
    assert problem.resolution == (8, 8)

    def values():
        yield from [1] * 65
        raise AssertionError("read beyond the first excess scalar")

    with pytest.raises(RuntimeError, match=f"{name} yielded 65 values for 64 interior cells"):
        runner._load_backend("cpu").run_simulation(
            prim_gen=iter([ROW_OF_TWO] * 64),
            staggered_bfields=[],
            sim_info=runner.to_execution_dict(problem) | dict(n_tracers=3),
            a=lambda t: 1.0,
            adot=lambda t: 0.0,
            **{field: values()},
        )
    assert not list(tmp_path.rglob("*.h5"))


@pytest.mark.parametrize("spacetime", ["minkowski", "schwarzschild_ks", "kerr_ks"])
def test_a_relativistic_plane_keeps_one_delta_per_grid_axis(spacetime: str) -> None:
    _validate_perturbation_payload(plane_payload(4, regime="rhd", spacetime=spacetime))
    with pytest.raises(ValueError, match="has 5 outputs; expected 4 primitive components"):
        _validate_perturbation_payload(plane_payload(5, regime="rhd", spacetime=spacetime))
    with pytest.raises(ValueError, match="has 5 outputs; expected 4 primitive components"):
        _validate_perturbation_payload(plane_payload(5, regime="rhd", spacetime=spacetime, declared=3))


@pytest.mark.parametrize(("regime", "dim", "width"), [("newtonian", 1, 3), ("newtonian", 3, 5), ("isothermal", 1, 2), ("isothermal", 3, 4)])
def test_a_line_and_a_volume_keep_their_single_width(regime: str, dim: int, width: int) -> None:
    _validate_perturbation_payload(plane_payload(width, regime=regime, dim=dim))
    for outputs in (width - 1, width + 1):
        with pytest.raises(ValueError, match=f"has {outputs} outputs; expected {width} primitive components"):
            _validate_perturbation_payload(plane_payload(outputs, regime=regime, dim=dim))
        with pytest.raises(ValueError, match=f"has {outputs} outputs; expected {width} primitive components"):
            _validate_perturbation_payload(plane_payload(outputs, regime=regime, dim=dim, declared=3))


def _problem():
    if not _CONFIG.is_file():
        pytest.skip("the porous accretor config is not present in this checkout")
    spec = importlib.util.spec_from_file_location("_pta_wire", _CONFIG)
    module = importlib.util.module_from_spec(spec)
    sys.modules["_pta_wire"] = module
    spec.loader.exec_module(module)
    return module.PorousTurbulentAccretor(
        seed_epsilon=1.0 / 16.0, initial_profile="hydrostatic"
    )


def test_the_seed_carries_no_coherent_drift_or_spin() -> None:
    """the backend applies the declared delta verbatim, so a net linear or angular
    momentum in the seed survives into the run -- and net L is CONSERVED while the
    random pool decays, so a coherent axis only grows in relative terms. random
    phases keep both far below the scale where they could contaminate the support
    measurement; a mode table built with correlated phases or directions would not,
    and would show up here rather than as a slow spin-up mid-run."""
    problem = _problem()
    rows = np.asarray(problem._seed_mode_table())
    onset, width = problem._seed_taper()
    gamma, gm = problem.adiabatic_index, problem.central_mass
    rho_inf, cs_inf = problem.ambient_density, problem.ambient_sound_speed

    def ramp(t):
        t = np.clip(t, 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t), 6.0 * t * (1.0 - t)

    def field(points):
        radius = np.linalg.norm(points, axis=1)
        step, dstep = ramp((radius - onset) / width)
        envelope, d_envelope = 1.0 - step, -dstep / width
        rhat = points / np.maximum(radius, 1e-300)[:, None]
        out = np.zeros_like(points)
        for row in rows:
            kk, ee, amp, phase, r_cut = row[:3], row[3:6], row[6], row[7], row[8]
            ff, dff = envelope.copy(), d_envelope.copy()
            if r_cut > 0.0:
                half = 0.5 * r_cut
                cut, dcut = ramp((radius - half) / half)
                dff = dff * (1.0 - cut) + ff * (-dcut / half)
                ff = ff * (1.0 - cut)
            theta = points @ kk + phase
            out += amp * (
                ff[:, None] * np.cross(kk, ee) * np.cos(theta)[:, None]
                + dff[:, None] * np.cross(rhat, ee) * np.sin(theta)[:, None]
            )
        return out

    # the composite the backend seeds: root plus each level, minus covered cells.
    regions = problem.refinement_regions or []
    box = problem.domain_radius * problem.bondi_radius
    cells = 24  # coarse per level; the ratio is a bulk statistic, not a resolved one
    l_net, l_pool = np.zeros(3), 0.0
    p_net, p_pool = np.zeros(3), 0.0
    for level in range(len(regions) + 1):
        half = box if level == 0 else regions[level - 1][1]
        dx = 2.0 * half / cells
        axis = -half + (np.arange(cells) + 0.5) * dx
        zz, yy, xx = np.meshgrid(axis, axis, axis, indexing="ij")
        points = np.stack([xx.ravel(), yy.ravel(), zz.ravel()], axis=1)
        if level < len(regions):
            points = points[~np.all(np.abs(points) < regions[level][1], axis=1)]
        radius = np.linalg.norm(points, axis=1)
        rho = rho_inf * (
            1.0 + (gamma - 1.0) * gm / (cs_inf**2 * np.maximum(radius, 1e-12))
        ) ** (1.0 / (gamma - 1.0))
        mass = rho * dx**3
        vel = field(points)
        ang = np.cross(points, vel)
        l_net += (mass[:, None] * ang).sum(axis=0)
        l_pool += (mass * np.linalg.norm(ang, axis=1)).sum()
        p_net += (mass[:, None] * vel).sum(axis=0)
        p_pool += (mass * np.linalg.norm(vel, axis=1)).sum()

    spin = np.linalg.norm(l_net) / l_pool
    drift = np.linalg.norm(p_net) / p_pool
    assert l_pool > 0.0 and p_pool > 0.0, "the seed carries no circulation to measure"
    assert spin < 0.05, (
        f"the seed carries a coherent angular momentum of {spin:.3%} of its "
        "circulation pool; net L is conserved while the pool decays, so this sets a "
        "floor on the measured support"
    )
    assert drift < 0.10, (
        f"the seed carries a coherent drift of {drift:.3%} of its momentum pool, "
        "which acts as an imposed wind on the accretor"
    )
