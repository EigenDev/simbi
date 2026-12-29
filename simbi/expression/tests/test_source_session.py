# =============================================================================
# test_source_session.py
#
# exercise admission, composition and replay through the Python authoring API.
#
# usage:
#   python -m pytest -m simulation simbi/expression/tests/test_source_session.py
# =============================================================================

import json
import subprocess
import sys

import pytest

from simbi.expression import (
    ExprGraph,
    SourceSession,
    SourceSnapshot,
    cooling,
    force,
    inject,
    parameter,
    pressure,
)


pytestmark = pytest.mark.simulation


def laws():
    gravity, loss = ExprGraph(), ExprGraph()
    return (
        force([parameter(0, gravity)], dim=1, params=[2.0]),
        cooling([parameter(0, loss) * pressure(loss)], dim=1, params=[3.0]),
    )


CELL = dict(rho=4.0, vel_0=-0.5, pre=2.0)


def test_force_and_loss_share_one_energy_kernel_and_rebind_independently():
    gravity, loss = laws()
    session = SourceSession(gravity, loss)
    gravity["params"][0] = -100
    kernels = session.explain()
    assert set(kernels) == {"mom", "nrg"}
    assert set(kernels["nrg"].inputs) == {"rho", "vel_0", "pre", "p0", "p1"}
    assert kernels["nrg"].components == 1
    assert kernels["nrg"].nodes > 1
    assert kernels["nrg"].backend in {"jit", "interpreter"}
    assert "nrg_source(" in session.cuda_source("nrg")

    sample = session.inspect(**CELL)
    assert sample.verify(mom=[8], nrg=[-10])
    changed = session.bind(4, 1)
    assert changed.inspect(**CELL).verify(mom=[16], nrg=[-10])
    assert changed.inspect(**dict(CELL, pre=4)).verify(mom=[16], nrg=[-12])
    assert changed.sources == [dict(laws()[0], params=[4]), dict(loss, params=[1])]
    assert SourceSession(*changed.sources).inspect(**CELL).verify(mom=[16], nrg=[-10])
    assert sample.session.parameters == (2, 3)
    assert sample.verify(mom=[8], nrg=[-10])
    assert changed.shares_plan(session)


def test_snapshot_survives_a_fresh_interpreter():
    sample = SourceSession(*laws()).bind(1, 5).inspect(**CELL)
    program = """
import sys
from simbi.expression import SourceSnapshot
sample = SourceSnapshot.from_json(sys.stdin.read())
assert sample.verify(mom=[4], nrg=[-12])
print(sample.to_json())
"""
    run = subprocess.run(
        [sys.executable, "-c", program],
        input=sample.to_json(),
        capture_output=True,
        text=True,
        timeout=30,
        check=True,
    )
    assert json.loads(run.stdout) == json.loads(sample.to_json())
    bad = json.loads(run.stdout)
    bad["rates"]["nrg"][0] = 1
    with pytest.raises(ValueError, match="nrg"):
        SourceSnapshot.from_json(json.dumps(bad))


@pytest.mark.parametrize("bad", [(), (1,), (1, 2, 3), (1, float("nan"))])
def test_rebinding_checks_every_parameter(bad):
    with pytest.raises(ValueError, match="parameter"):
        SourceSession(*laws()).bind(*bad)


def test_omissions_extra_reads_and_wrong_rates_are_detected():
    plan = SourceSession(*laws())
    with pytest.raises(ValueError, match="pre"):
        plan.inspect(rho=1, vel_0=3)
    with pytest.raises(ValueError, match="vel_1"):
        plan.inspect(**CELL, vel_1=1)
    with pytest.raises(ValueError, match="finite"):
        plan.inspect(**dict(CELL, pre=float("inf")))
    with pytest.raises(ValueError, match="nonfinite"):
        plan.inspect(**dict(CELL, pre=1e308))
    sample = plan.inspect(**CELL)
    for wrong in (dict(mom=[8]), dict(mom=[8], nrg=[-9]), dict(mom=[8, 0], nrg=[-10])):
        with pytest.raises(ValueError, match="mom|nrg"):
            sample.verify(**wrong)
    with pytest.raises(ValueError):
        sample.verify(mom=[8], nrg=[-9], atol=float("inf"))
    assert sample.verify(mom=[8], nrg=[-9.9999], atol=1e-3)


def test_session_observes_the_same_source_door_as_a_configured_run():
    gravity, loss = laws()
    with pytest.raises(ValueError, match="source_expressions.*output node"):
        SourceSession(gravity, dict(loss, outputs=[100]))
    with pytest.raises(ValueError, match="dimension"):
        SourceSession(gravity, dict(loss, dim=2))
    with pytest.raises(ValueError, match="relativistic"):
        SourceSession(gravity, regime="rhd")
    with pytest.raises(ValueError, match="energy"):
        SourceSession(loss, regime="isothermal")
    with pytest.raises(ValueError, match="source"):
        SourceSession()
    with pytest.raises(ValueError, match="gamma"):
        SourceSession(gravity, gamma=1.0)


def test_constant_injection_and_multicomponent_targets():
    planar = inject([1, 2, -3, 4], dim=2)
    with pytest.raises(ValueError, match=r"mom.*expected: 3, got: 2"):
        SourceSession(planar, regime="rmhd")
    assert (
        SourceSession(planar, regime="rhd")
        .inspect()
        .verify(den=[1], mom=[2, -3], nrg=[4])
    )
    plan = SourceSession(inject([1, 2, -3, 5, 4], dim=3), regime="rmhd")
    assert plan.reads == ()
    assert plan.inspect().verify(den=[1], mom=[2, -3, 5], nrg=[4])
    with pytest.raises(ValueError, match="unknown source"):
        plan.cuda_source("temperature")


def test_rayleigh_taylor_problem_reports_gravity_and_work_at_a_named_cell():
    from simbi_configs.examples.newtonian.rt import RayleighTaylor

    problem = RayleighTaylor(g0=0.25)
    session = SourceSession.from_problem(problem)
    assert session.sources == problem.source_expressions
    assert session.regime == problem.regime.value
    assert session.gamma == problem.adiabatic_index
    assert session.explain()["mom"].components == 2
    assert session.inspect(rho=4, vel_0=7, vel_1=-2).verify(mom=[0, -1], nrg=[2])
    curved = problem.model_copy(update={"spacetime": "schwarzschild_ks"})
    with pytest.raises(ValueError, match="Minkowski"):
        SourceSession.from_problem(curved)


def test_retained_bindings_are_independent_on_another_python_thread():
    from concurrent.futures import ThreadPoolExecutor

    base = SourceSession(*laws())
    with ThreadPoolExecutor(max_workers=1) as pool:
        sample = pool.submit(base.bind(1, 5).inspect, **CELL).result(timeout=10)
    assert sample.session.shares_plan(base)
    assert sample.verify(mom=[4], nrg=[-12])
    assert base.inspect(**CELL).verify(mom=[8], nrg=[-10])
