# =============================================================================
# test_validate_problem.py
#
# dry-run validation must build the production payload and call the rust
# preflight entry point without entering the simulation runner.
# =============================================================================

import argparse
import hashlib
import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated

import pytest

import simbi.expression as expr
from simbi import ProblemParam
from simbi.simulation import runner
from simbi.simulation.runner import to_execution_dict
from simbi.types import CoordSystem
from simbi_configs.examples.newtonian.sod import SodProblem


def test_validate_problem_calls_rust_preflight(monkeypatch, capsys) -> None:
    from simbi.types.input import Eos, Reconstruction

    problem = SimpleNamespace(
        checkpoint_file=None,
        passive_scalar=lambda: None,
        tracer_cohort=lambda: None,
        # the feature handshake reads the physics knobs every real SimbiProblem
        # carries; the fake declares the defaults so the handshake is exercised
        # (and passes) rather than bypassed.
        eos=Eos.IDEAL,
        reconstruction=Reconstruction.PLM,
    )
    calls: list[dict[str, object]] = []
    backend = SimpleNamespace(
        validate_simulation=lambda **kwargs: calls.append(kwargs)
    )

    monkeypatch.setattr(runner, "_validate_generator", lambda _problem: None)
    monkeypatch.setattr(runner, "to_execution_dict", lambda _problem: {"name": "probe"})
    monkeypatch.setattr(runner, "_get_iterators", lambda _problem: (iter([(1.0, 0.0, 1.0)]), []))
    monkeypatch.setattr(runner, "_check_first_tuple", lambda _problem, iterator: iterator)
    monkeypatch.setattr(runner, "_load_backend", lambda _mode: backend)

    runner.validate_problem(problem)

    assert calls == [{"sim_info": {"name": "probe"}, "first_row_width": 3}]
    assert "validation passed" in capsys.readouterr().out


@pytest.mark.simulation
def test_validate_problem_writes_no_output_directory(tmp_path) -> None:
    output = tmp_path / "must-not-exist"
    runner.validate_problem(SodProblem(data_directory=str(output)))
    assert not output.exists()


def test_execution_dict_records_the_exact_config_source() -> None:
    payload = to_execution_dict(SodProblem())
    source = Path(inspect.getsourcefile(SodProblem)).resolve()

    assert Path(payload["config_source"]).resolve() == source
    assert payload["config_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()


@pytest.mark.simulation
def test_rust_preflight_rejects_bare_source_payload() -> None:
    import simbi.libs.cpu_ext as backend

    payload = to_execution_dict(SodProblem())
    payload["source_expressions"] = [{"outputs": [0], "nodes": []}]

    with pytest.raises(ValueError, match="missing field `kind`"):
        backend.validate_simulation(sim_info=payload)


@pytest.mark.simulation
def test_rust_preflight_rejects_bare_boundary_payload() -> None:
    import simbi.libs.cpu_ext as backend

    payload = to_execution_dict(SodProblem())
    payload["boundary_conditions"][0] = "dynamic"
    payload["bx1_inner_expressions"] = {"outputs": [0], "nodes": []}

    with pytest.raises(ValueError, match="missing field `kind`"):
        backend.validate_simulation(sim_info=payload)


def test_scalar_sample_rejects_nonfinite_magnetic_field() -> None:
    with pytest.raises(ValueError, match="Bz.*finite"):
        runner._check_first_scalar("Probe", "Bz", iter([float("nan")]))


def test_scalar_sample_rejects_empty_passive_scalar() -> None:
    with pytest.raises(ValueError, match="passive scalar.*yielded nothing"):
        runner._check_first_scalar("Probe", "passive scalar", iter(()))


def test_execution_dict_preserves_source_collection_order() -> None:
    class MultipleSources(SodProblem):
        @property
        def source_expressions(self):
            return [
                {
                    "kind": "raw",
                    "dim": 1,
                    "target": target,
                    "outputs": [0],
                    "nodes": [{"op": "CONSTANT", "value": value}],
                }
                for target, value in (("den", 1.0), ("mom", 2.0), ("nrg", 3.0))
            ]

    payload = to_execution_dict(MultipleSources())
    assert [source["target"] for source in payload["source_expressions"]] == [
        "den",
        "mom",
        "nrg",
    ]


def test_compiled_expression_exposes_only_typed_serializers() -> None:
    graph = expr.ExprGraph()
    compiled = graph.compile([expr.constant(1.0, graph)])
    assert not hasattr(compiled, "serialize")


def test_execution_dict_rejects_bare_boundary_serialize() -> None:
    class BareBoundary(SodProblem):
        @property
        def bx1_inner_expressions(self):
            return {"outputs": [0], "nodes": []}

    with pytest.raises(ValueError, match="bx1_inner_expressions.*missing `kind`"):
        to_execution_dict(BareBoundary())


@pytest.mark.parametrize(
    ("kind", "count", "expected"),
    [
        ("force", 1, 2),
        ("cooling", 2, 1),
        ("relax", 2, 3),
        ("sponge", 4, 5),
        ("inject", 3, 4),
    ],
)
def test_execution_dict_rejects_source_arity(
    kind: str, count: int, expected: int
) -> None:
    payload = {
        "source_expressions": [{
            "kind": kind,
            "dim": 2,
            "outputs": list(range(count)),
        }],
        "isothermal": False,
    }
    with pytest.raises(ValueError, match=rf"expected {expected}"):
        runner._validate_expression_payloads(payload)


def test_expression_validation_rejects_rotating_frame_in_curvilinear_coordinates() -> None:
    payload = {
        "source_expressions": [
            {
                "kind": "rotating_frame",
                "dim": 2,
                "outputs": [0, 1, 2],
            }
        ],
        "coord_system": "spherical",
        "isothermal": False,
    }
    with pytest.raises(ValueError, match="requires cartesian"):
        runner._validate_expression_payloads(payload)


def test_expression_validation_accepts_cartesian_enum_for_rotating_frame() -> None:
    payload = {
        "source_expressions": [
            {
                "kind": "rotating_frame",
                "dim": 2,
                "outputs": [0, 1, 2],
            }
        ],
        "coord_system": CoordSystem.CARTESIAN,
        "isothermal": False,
    }
    runner._validate_expression_payloads(payload)


@pytest.mark.simulation
def test_rust_preflight_accepts_tabulated_source_payload() -> None:
    import simbi.libs.cpu_ext as backend

    graph = expr.ExprGraph()
    radius = expr.variable("x1", graph)
    acceleration = expr.tabulated_1d(
        radius,
        [1.0, 2.0, 4.0],
        [-1.0, -0.5, -0.25],
        bounds=expr.TableBounds.CLAMP,
    )
    payload = to_execution_dict(SodProblem())
    payload["source_expressions"] = [
        graph.compile([acceleration]).serialize_source(
            expr.SourceKind.RAW,
            dim=1,
            target=expr.ConservedField.MOMENTUM,
        )
    ]
    backend.validate_simulation(sim_info=payload)


def test_execution_dict_rejects_boundary_arity() -> None:
    payload = {
        "bx1_inner_expressions": {
            "kind": "dirichlet",
            "dim": 2,
            "outputs": [0, 1, 2],
        },
        "isothermal": False,
        "is_mhd": False,
    }
    with pytest.raises(ValueError, match="expected 4 primitive"):
        runner._validate_expression_payloads(payload)


def test_percent_in_cli_description_formats_cleanly() -> None:
    class PercentDescription(SodProblem):
        pad: Annotated[
            float,
            ProblemParam(0.01, cli=True, description="add a 1% pad"),
        ]

    parser = argparse.ArgumentParser()
    PercentDescription.setup_cli(parser)
    assert "1% pad" in parser.format_help()


@pytest.mark.parametrize("target", [None, "temperature", ""])
def test_raw_source_requires_a_conserved_target(target) -> None:
    payload = {
        "source_expressions": [{
            "kind": "raw",
            "dim": 2,
            "target": target,
            "outputs": [0],
        }],
    }
    with pytest.raises(ValueError, match="raw.*target"):
        runner._validate_expression_payloads(payload)


def test_isothermal_raw_source_rejects_energy_target() -> None:
    payload = {
        "source_expressions": [{
            "kind": "raw",
            "dim": 2,
            "target": "nrg",
            "outputs": [0],
        }],
        "isothermal": True,
    }
    with pytest.raises(ValueError, match="energy equation"):
        runner._validate_expression_payloads(payload)


@pytest.mark.parametrize("kind", ["force", "cooling", "relax"])
def test_relativistic_regime_rejects_newtonian_source_laws(kind: str) -> None:
    # these kinds bake the newtonian conservation law into the term they emit, so the
    # conserved state they push toward is one a relativistic evolution does not store.
    counts = {"force": 2, "cooling": 1, "relax": 3}
    payload = {
        "source_expressions": [{
            "kind": kind,
            "dim": 2,
            "outputs": list(range(counts[kind])),
        }],
        "is_relativistic": True,
    }
    with pytest.raises(ValueError, match="relativistic"):
        runner._validate_expression_payloads(payload)


def test_relativistic_regime_accepts_the_sponge() -> None:
    # the sponge relaxes toward a reference given in PRIMITIVES, and the regime converts
    # it through its own conservation law. nothing newtonian is baked into the wire, so
    # the kind carries over to a relativistic evolution unchanged.
    payload = {
        "source_expressions": [{
            "kind": "sponge",
            "dim": 2,
            "outputs": list(range(5)),
        }],
        "is_relativistic": True,
    }
    runner._validate_expression_payloads(payload)


@pytest.mark.parametrize(
    ("kind", "target", "count"),
    [("raw", "nrg", 1), ("inject", None, 4)],
)
def test_relativistic_regime_accepts_conserved_sources(
    kind: str, target: str | None, count: int
) -> None:
    source = {
        "kind": kind,
        "dim": 2,
        "outputs": list(range(count)),
    }
    if target is not None:
        source["target"] = target
    runner._validate_expression_payloads(
        {
            "source_expressions": [source],
            "is_relativistic": True,
        }
    )


def test_isothermal_raw_density_source_is_valid() -> None:
    runner._validate_expression_payloads(
        {
            "source_expressions": [{
                "kind": "raw",
                "dim": 2,
                "target": "den",
                "outputs": [0],
            }],
            "isothermal": True,
        }
    )


@pytest.mark.simulation
@pytest.mark.parametrize("key", [
    "adiabatic_index", "checkpoint_file", "ct_method", "eos", "spacetime",
    "plm_theta", "viscosity", "resistivity", "velocity_components", "gpus",
    "max_steps", "checkpoint_index", "diagnostic_interval", "conservation_receipts",
    "refinement_regions", "outward_only_walls", "viscous_stress", "decompose",
    "body_system", "immersed_bodies",
])
def test_a_malformed_execution_value_cannot_select_a_default(key):
    from simbi.libs import cpu_ext

    wire = to_execution_dict(SodProblem())
    cpu_ext.validate_simulation(sim_info=wire)
    wire[key] = object()
    with pytest.raises(ValueError, match=key):
        cpu_ext.validate_simulation(sim_info=wire)


@pytest.mark.simulation
@pytest.mark.parametrize("body,field", [
    (object(), "immersed_bodies"),
    ({"mass": "bad"}, "mass"),
    ({"position": "bad"}, "position"),
    ({"magnetic": {"slip": "bad"}}, "slip"),
    ({"rigid": {"spin_axis": [1.0, 2.0]}}, "spin_axis"),
    ({"accretion": {"sink_rate": "bad"}}, "sink_rate"),
])
def test_malformed_body_fields_are_refused_by_name(body, field):
    from simbi.libs import cpu_ext

    wire = to_execution_dict(SodProblem())
    wire["immersed_bodies"] = [body]
    with pytest.raises(ValueError, match=field):
        cpu_ext.validate_simulation(sim_info=wire)
