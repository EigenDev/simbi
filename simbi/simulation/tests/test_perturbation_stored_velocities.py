# =============================================================================
# test_perturbation_stored_velocities.py
#
# which stored component each output of a declared initial perturbation
# changes. a uniform two-dimensional box seeds a row of distinct dyadic values
# and declares one constant, signed, unequal delta per output, so every stored
# value of the raw initial checkpoint names the delta it received. each sum is
# exactly representable; the backend reads a cell's primitive back from the
# conserved state before it adds the delta, so a stored value agrees with its
# sum to the rounding of that round trip.
# the contract: the grid dimension fixes where an output is evaluated; the
# stored velocity layout fixes what it changes. a complete payload is density,
# one delta per stored velocity in primitive order, and the pressure on the
# adiabatic gas. an isothermal plane that stores a third velocity also takes
# the short payload of density and two deltas, which writes the first two
# stored velocities and leaves the third as seeded.
# covered here:
# - two and three stored velocities on the cartesian, (r, theta) and (R, z)
#   planes, adiabatic and isothermal; on (R, z) the stored order is
#   (v_R, v_phi, v_z). the cartesian plane and every isothermal plane store
#   the third velocity by declaration, the (r, theta) and (R, z) adiabatic
#   planes by the width of their rows. the (R, phi) disk stores its two
#   in-plane velocities (v_R, v_phi)
# - a third delta alone, an explicit zero third delta, the short payload
# - the single grid, two host tiles and two launched workers, compared raw
# - every other width: a run refuses it in the frontend where the declaration
#   fixes the layout and in the backend where the row width selects it;
#   validation alone refuses it from the first row and writes no file
# - the (R, z) plane with rows of (v_R, v_z), under both of its names: the
#   backend refuses a perturbation there by name, in validation from the width
#   of the first row and on launch from the rows, through the public entry and
#   through `simbi run --validate`; the unperturbed plane validates and runs
# - the checks a run applies to its velocity count on the (r, theta) plane:
#   a solver other than hlle on three velocities, the azimuthal shear on two,
#   and a declared target on a swirl run. validation refuses each
#   from the width of the first row with the text of the run's refusal, and
#   the supported twin of each validates and runs
# - the local sound speed, which keeps the value of the seeded row
# - a resumed run, which holds the perturbation once
#
# run: pytest -m simulation simbi/simulation/tests/test_perturbation_stored_velocities.py
#      (SIMBI_PARITY_BACKEND / SIMBI_PARITY_PLACEMENT select the session, parity_harness.py)
# =============================================================================

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from simbi.simulation.tests import parity_harness as ph
from simbi.simulation.tests.test_launch import bounded_processes  # noqa: F401  the autouse process guard
from simbi.simulation.tests.test_launch_refined_numerics import _all_levels

pytestmark = pytest.mark.simulation

SETTINGS = "SIMBI_PERTURBED_BOX"
BOX = '''
import json
import os
from typing import Annotated, Any

from pydantic import computed_field

import simbi.expression as expr
from simbi import ProblemParam, SimbiProblem
from simbi.types import BoundaryCondition, CoordSystem, Regime, Solver

OV: dict[str, Any] = json.loads(os.environ["SIMBI_PERTURBED_BOX"])


class PerturbedBox(SimbiProblem):
    """a uniform box with one constant delta per output of its declared perturbation"""

    resolution: Annotated[tuple[int, ...], ProblemParam((8, 8), cli=True, description="grid")]
    bounds: Annotated[list[tuple[float, float]], ProblemParam([(1.0, 2.0), (0.25, 1.25)], description="box")]
    coord_system: Annotated[CoordSystem, ProblemParam(CoordSystem(OV["coord"]), description="chart")]
    regime: Annotated[Regime, ProblemParam(Regime(OV["regime"]), description="regime")]
    velocity_components: Annotated[int | None, ProblemParam(OV.get("declared"), description="stored velocities")]
    adiabatic_index: Annotated[float | None, ProblemParam(OV.get("gamma"), description="gamma")]
    sound_speed: Annotated[float | None, ProblemParam(OV.get("cs"), description="cs")]
    boundary_conditions: Annotated[list[Any], ProblemParam([BoundaryCondition.OUTFLOW], description="walls")]
    end_time: Annotated[float, ProblemParam(1.0, cli=True, checkpoint_safe=True, description="t")]
    solver: Annotated[Solver, ProblemParam(Solver(OV.get("solver", "hlle")), description="solver")]
    viscous_stress: Annotated[str | None, ProblemParam(OV.get("viscous_stress"), description="stress model")]
    viscous_boundaries: Annotated[list[str] | None, ProblemParam(OV.get("viscous_boundaries"), description="shear faces")]

    @computed_field
    @property
    def viscosity(self) -> float:
        return float(OV.get("viscosity", 0.0))

    @computed_field
    @property
    def locally_isothermal(self) -> bool:
        return bool(OV.get("locally_isothermal", False))

    @computed_field
    @property
    def equilibrium_expressions(self) -> dict:
        target = OV.get("target")
        if target is None:
            return {}
        x1, _x2 = expr.coords(2)
        graph = x1._graph
        return graph.compile([expr.constant(float(value), graph) for value in target]).serialize_equilibrium(dim=2)

    @computed_field
    @property
    def perturbation_expressions(self) -> dict:
        deltas = OV.get("deltas")
        if deltas is None:
            return {}
        x1, _x2 = expr.coords(2)
        graph = x1._graph
        return graph.compile([expr.constant(float(value), graph) for value in deltas]).serialize_equilibrium(dim=2)

    def initial_primitive_state(self):
        count = 1
        for cells in self.resolution:
            count *= cells
        row = tuple(OV["row"])

        def gas():
            for _ in range(count):
                yield row

        return gas
'''

# the seeded row and the deltas: dyadic values whose sums are exact. the deltas of a complete
# payload are pairwise distinct, so two outputs wired to each other's slots move both stored
# values away from their sums
RHO, PRE = 1.25, 2.5
VEL = (0.0625, -0.03125, 0.015625)
D_RHO, D_PRE = 0.25, -0.75
D_VEL = (0.375, -0.125, 0.5)
PRIMITIVES = "level_0/partition_0/hydro/primitives/"
MOMENTA = "level_0/conserved/m"
# the relative rounding of one pass through the conserved state: a reciprocal density and a
# product on a velocity, the difference of the total and the kinetic energy on the pressure,
# each a few units in the last place. measured on these rows: zero. the smallest delta is 0.125
# against values of order one, fourteen decades above this bound
ROUND_TRIP = 16.0 * float(np.finfo(float).eps)


def layout(regime: str, stored: int, deltas, coord: str = "cartesian", declared: int | None = None,
           trailing: float | None = None, locally_isothermal: bool = False, solver: str = "hlle",
           shear: bool = False, target: list[float] | None = None) -> dict:
    """the settings of one box: `stored` velocities in its rows, `deltas` the payload outputs, the
    `solver`, the azimuthal `shear` with a zero-torque condition on every face, and a declared
    stationary `target` of density, one velocity per grid axis and the pressure"""
    gas = regime == "newtonian"
    row = [RHO, *VEL[:stored]] + ([PRE] if gas else []) + ([trailing] if trailing is not None else [])
    shear_settings = {"viscous_stress": "azimuthal_shear", "viscous_boundaries": ["zero_torque"] * 4, "viscosity": 1.0e-3} if shear else {}
    return {
        "regime": regime, "coord": coord, "declared": declared, "row": row, "deltas": deltas, "stored": stored,
        "gamma": 5.0 / 3.0 if gas else None, "cs": None if gas or locally_isothermal else 1.0,
        "locally_isothermal": locally_isothermal, "solver": solver, "target": target, **shear_settings,
    }


def stored_after(settings: dict, velocity_deltas, density: float = D_RHO, pressure: float = D_PRE) -> dict[str, float]:
    """the stored primitives of `settings` once density, the listed velocities and the pressure
    took their deltas; a velocity the list omits keeps its seeded value"""
    want = {"rho": RHO + density}
    for kk in range(settings["stored"]):
        want[f"v{kk + 1}"] = VEL[kk] + (velocity_deltas[kk] if kk < len(velocity_deltas) else 0.0)
    if settings["regime"] == "newtonian":
        want["pre"] = PRE + pressure
    return want


def arm(settings: dict, velocity_deltas, drivers=("single",), **received) -> tuple[dict, dict[str, float], tuple[str, ...]]:
    return settings, stored_after(settings, velocity_deltas, **received), drivers


EVERY_DRIVER = ("single", "tiles", "launched")
GAS3 = [D_RHO, *D_VEL, D_PRE]
ISO3 = [D_RHO, *D_VEL]
assert len(set(GAS3)) == 5 and 0.0 not in GAS3, f"the complete gas deltas {GAS3} repeat a value or hold a zero"
assert len(set(ISO3)) == 4 and 0.0 not in ISO3, f"the complete isothermal deltas {ISO3} repeat a value or hold a zero"
# name: (settings, the stored value of each primitive, the drivers compared)
ARMS = {
    # two stored velocities, the control: (drho, dv1, dv2[, dp])
    "gas two velocities": arm(layout("newtonian", 2, [D_RHO, *D_VEL[:2], D_PRE]), D_VEL[:2], EVERY_DRIVER),
    "isothermal two velocities": arm(layout("isothermal", 2, [D_RHO, *D_VEL[:2]]), D_VEL[:2], EVERY_DRIVER),
    # three stored velocities, the complete payload: (drho, dv1, dv2, dv3[, dp])
    # the cartesian plane stores the third velocity by declaration, the curvilinear adiabatic
    # planes by rows of five entries
    "gas three velocities": arm(layout("newtonian", 3, GAS3, declared=3), D_VEL, EVERY_DRIVER),
    "gas (r, theta) three velocities": arm(layout("newtonian", 3, GAS3, coord="spherical"), D_VEL),
    "gas (R, z) three velocities": arm(layout("newtonian", 3, GAS3, coord="cylindrical"), D_VEL, EVERY_DRIVER),
    "gas (R, z) three velocities, axis name": arm(layout("newtonian", 3, GAS3, coord="axis_cylindrical"), D_VEL),
    # the (R, phi) disk stores (v_R, v_phi)
    "gas (R, phi) disk": arm(layout("newtonian", 2, [D_RHO, *D_VEL[:2], D_PRE], coord="planar_cylindrical"), D_VEL[:2]),
    "isothermal (R, phi) disk": arm(layout("isothermal", 2, [D_RHO, *D_VEL[:2]], coord="planar_cylindrical"), D_VEL[:2]),
    "isothermal three velocities": arm(layout("isothermal", 3, ISO3, declared=3), D_VEL, EVERY_DRIVER),
    "isothermal (r, theta) three velocities": arm(layout("isothermal", 3, ISO3, coord="spherical", declared=3), D_VEL),
    "isothermal (R, z) three velocities": arm(layout("isothermal", 3, ISO3, coord="cylindrical", declared=3), D_VEL),
    # a third delta alone, the axial one on (R, z): every other stored value stays as seeded
    "gas third velocity alone": arm(
        layout("newtonian", 3, [0.0, 0.0, 0.0, D_VEL[2], 0.0], declared=3), (0.0, 0.0, D_VEL[2]), density=0.0, pressure=0.0),
    "isothermal third velocity alone": arm(
        layout("isothermal", 3, [0.0, 0.0, 0.0, D_VEL[2]], declared=3), (0.0, 0.0, D_VEL[2]), density=0.0),
    "isothermal (R, z) axial velocity alone": arm(
        layout("isothermal", 3, [0.0, 0.0, 0.0, D_VEL[2]], coord="cylindrical", declared=3), (0.0, 0.0, D_VEL[2]), EVERY_DRIVER,
        density=0.0),
    # an explicit zero third delta leaves the third stored velocity as seeded
    "gas zero third delta": arm(layout("newtonian", 3, [D_RHO, *D_VEL[:2], 0.0, D_PRE], declared=3), D_VEL[:2]),
    "isothermal zero third delta": arm(layout("isothermal", 3, [D_RHO, *D_VEL[:2], 0.0], declared=3), D_VEL[:2]),
    # the short isothermal payload on three stored velocities writes the first two
    "isothermal short payload": arm(layout("isothermal", 3, [D_RHO, *D_VEL[:2]], declared=3), D_VEL[:2], EVERY_DRIVER),
    "isothermal (R, z) short payload": arm(
        layout("isothermal", 3, [D_RHO, *D_VEL[:2]], coord="cylindrical", declared=3), D_VEL[:2], EVERY_DRIVER),
}

FRONTEND, BACKEND = "frontend", "backend"
# name: (settings, the side that refuses, the refusal text)
REFUSALS = {
    # an energy gas takes the complete tuple alone: four outputs on three stored velocities
    # read as a third velocity or as the pressure
    "gas three velocities declared, four outputs": (
        layout("newtonian", 3, [D_RHO, *D_VEL[:2], D_PRE], declared=3), FRONTEND,
        "perturbation_expressions has 4 outputs; expected 5 primitive components"),
    # on a curvilinear adiabatic plane the row width selects the layout, so both complete
    # widths cross the frontend and the backend refuses the one its rows do not take
    "gas (r, theta) three velocities by row width, four outputs": (
        layout("newtonian", 3, [D_RHO, *D_VEL[:2], D_PRE], coord="spherical"), BACKEND,
        "perturbation_expressions supplies 4 component(s); this run needs 5"),
    "gas (R, z) three velocities by row width, four outputs": (
        layout("newtonian", 3, [D_RHO, *D_VEL[:2], D_PRE], coord="cylindrical"), BACKEND,
        "perturbation_expressions supplies 4 component(s); this run needs 5"),
    "gas (r, theta) two velocities by row width, five outputs": (
        layout("newtonian", 2, GAS3, coord="spherical"), BACKEND,
        "perturbation_expressions supplies 5 component(s); this run needs 4"),
    "gas two velocities, five outputs": (
        layout("newtonian", 2, GAS3), FRONTEND,
        "perturbation_expressions has 5 outputs; expected 4 primitive components"),
    "gas two velocities declared, five outputs": (
        layout("newtonian", 2, GAS3, declared=2), FRONTEND,
        "perturbation_expressions has 5 outputs; expected 4 primitive components"),
    "gas (R, phi) disk, five outputs": (
        layout("newtonian", 2, GAS3, coord="planar_cylindrical"), FRONTEND,
        "perturbation_expressions has 5 outputs; expected 4 primitive components"),
    "gas three velocities, six outputs": (
        layout("newtonian", 3, [*GAS3, 0.0], declared=3), FRONTEND,
        "perturbation_expressions has 6 outputs; expected 5 primitive components"),
    # an isothermal payload ends with its last velocity delta
    "isothermal two velocities, a pressure output": (
        layout("isothermal", 2, [D_RHO, *D_VEL[:2], D_PRE]), FRONTEND,
        "perturbation_expressions has 4 outputs; expected 3 primitive components"),
    "isothermal three velocities, five outputs": (
        layout("isothermal", 3, [*ISO3, D_PRE], declared=3), FRONTEND,
        "perturbation_expressions has 5 outputs; expected 4 primitive components"),
    "isothermal three velocities, two outputs": (
        layout("isothermal", 3, [D_RHO, D_VEL[0]], declared=3), FRONTEND,
        "perturbation_expressions has 2 outputs; expected 4 primitive components"),
    # the (R, z) plane with rows of (v_R, v_z) refuses a perturbation by name
    "gas (R, z) two velocities": (
        layout("newtonian", 2, [D_RHO, *D_VEL[:2], D_PRE], coord="cylindrical"), BACKEND,
        "a declared equilibrium or a seeded perturbation with rows of two velocity components (v_r, v_z) on the cylindrical (r, z) plane"),
    "isothermal (R, z) two velocities": (
        layout("isothermal", 2, [D_RHO, *D_VEL[:2]], coord="cylindrical"), BACKEND,
        "a declared equilibrium or a seeded perturbation with rows of two velocity components (v_r, v_z) on the cylindrical (r, z) plane"),
}


# name: (settings, the refusal of validation, or None where it passes). validation reads the
# first row, so on a plane whose rows select the layout it refuses the width a launch would
VALIDATIONS = {
    "(r, theta) two velocities, four outputs": (layout("newtonian", 2, [D_RHO, *D_VEL[:2], D_PRE], coord="spherical"), None),
    "(r, theta) two velocities, five outputs": (
        layout("newtonian", 2, GAS3, coord="spherical"), "perturbation_expressions has 5 outputs; expected 4 primitive components"),
    "(r, theta) three velocities, five outputs": (layout("newtonian", 3, GAS3, coord="spherical"), None),
    "(r, theta) three velocities, four outputs": (
        layout("newtonian", 3, [D_RHO, *D_VEL[:2], D_PRE], coord="spherical"),
        "perturbation_expressions has 4 outputs; expected 5 primitive components"),
    "(R, z) three velocities, five outputs": (layout("newtonian", 3, GAS3, coord="cylindrical"), None),
    "(R, z) three velocities, four outputs": (
        layout("newtonian", 3, [D_RHO, *D_VEL[:2], D_PRE], coord="cylindrical"),
        "perturbation_expressions has 4 outputs; expected 5 primitive components"),
    "(R, z) by its axis name, three velocities, five outputs": (layout("newtonian", 3, GAS3, coord="axis_cylindrical"), None),
    "(R, z) by its axis name, three velocities, four outputs": (
        layout("newtonian", 3, [D_RHO, *D_VEL[:2], D_PRE], coord="axis_cylindrical"),
        "perturbation_expressions has 4 outputs; expected 5 primitive components"),
    "(R, phi) disk, four outputs": (layout("newtonian", 2, [D_RHO, *D_VEL[:2], D_PRE], coord="planar_cylindrical"), None),
    "(R, phi) disk, five outputs": (
        layout("newtonian", 2, GAS3, coord="planar_cylindrical"), "perturbation_expressions has 5 outputs; expected 4 primitive components"),
    "isothermal (R, phi) disk, three outputs": (layout("isothermal", 2, [D_RHO, *D_VEL[:2]], coord="planar_cylindrical"), None),
    # the isothermal (R, z) plane that declares its third velocity takes the complete and the short payload
    "isothermal (R, z) three velocities, four outputs": (layout("isothermal", 3, ISO3, coord="cylindrical", declared=3), None),
    "isothermal (R, z) three velocities, three outputs": (layout("isothermal", 3, [D_RHO, *D_VEL[:2]], coord="cylindrical", declared=3), None),
    "isothermal (R, z) by its axis name, three velocities, three outputs": (
        layout("isothermal", 3, [D_RHO, *D_VEL[:2]], coord="axis_cylindrical", declared=3), None),
    # the scope a received width decides beyond the layout: the lifted newtonian plane's solver, the
    # azimuthal shear's velocity count and a declared target on a swirl run, each beside the
    # supported twin that keeps the case from passing for a refusal of everything
    "(r, theta) three velocities, five outputs, hllc": (
        layout("newtonian", 3, GAS3, coord="spherical", solver="hllc"),
        "a solver other than hlle with three velocity components on the"),
    "(r, theta) two velocities, four outputs, hllc": (
        layout("newtonian", 2, [D_RHO, *D_VEL[:2], D_PRE], coord="spherical", solver="hllc"), None),
    "(r, theta) two velocities, four outputs, azimuthal shear": (
        layout("newtonian", 2, [D_RHO, *D_VEL[:2], D_PRE], coord="spherical", shear=True),
        "the azimuthal shear on the"),
    "(r, theta) three velocities, five outputs, azimuthal shear": (
        layout("newtonian", 3, GAS3, coord="spherical", shear=True), None),
    "(r, theta) three velocities, five outputs, declared target": (
        layout("newtonian", 3, GAS3, coord="spherical", target=[RHO, *VEL[:2], PRE]),
        "a declared stationary target on a swirl run"),
    "(r, theta) two velocities, four outputs, declared target": (
        layout("newtonian", 2, [D_RHO, *D_VEL[:2], D_PRE], coord="spherical", target=[RHO, *VEL[:2], PRE]), None),
}

# the backend's reason for refusing a perturbation on (R, z) rows of two velocities
TWO_VELOCITY_REASON = "a declared equilibrium or a seeded perturbation with rows of two velocity components (v_r, v_z) on the cylindrical (r, z) plane"


def _axial_plane(chart: str, regime: str, mode: str) -> dict:
    """the (R, z) plane named `chart` with rows of (v_R, v_z): unperturbed (`plain`), or with the
    complete payload of that row under an inferred count, a declared count of two, or an
    isothermal row that ends with a closure value"""
    deltas = None if mode == "plain" else [D_RHO, *D_VEL[:2]] + ([D_PRE] if regime == "newtonian" else [])
    return layout(regime, 2, deltas, coord=chart, declared=2 if mode == "declared" else None, trailing=1.0 if mode == "closure value" else None)


# name: (settings, whether validation and the launch refuse it)
AXIAL_TWO_VELOCITIES = {
    f"{chart}, {regime}, {mode}": (_axial_plane(chart, regime, mode), mode != "plain")
    for chart in ("cylindrical", "axis_cylindrical")
    for regime in ("newtonian", "isothermal")
    for mode in ("plain", "inferred", "declared", "closure value")
    if mode != "closure value" or regime == "isothermal"
}


@pytest.fixture
def box(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "perturbed_box.py").write_text(BOX)
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), os.getcwd(), os.environ.get("PYTHONPATH", "")]))
    return tmp_path / "perturbed_box.py"


def _environment(settings: dict) -> dict[str, str]:
    return {**ph.environment(), SETTINGS: json.dumps(settings)}


def _run(settings: dict, out: Path, gpus: int = 1, steps: int = 1, resume: Path | None = None, check: bool = True):
    """the box of `settings` through the public entry in a fresh process, one device or `gpus`
    host tiles, from a fresh start or resumed from `resume`"""
    restored = f", checkpoint_file={str(resume)!r}" if resume is not None else ""
    snippet = (
        "import sys\n"
        "from simbi.simulation import runner\n"
        "from perturbed_box import PerturbedBox\n"
        f"runner.run(PerturbedBox(gpus={gpus}, checkpoint_interval=1e9, data_directory=sys.argv[1]{restored}), "
        f"compute_mode=sys.argv[2], max_steps={steps})\n"
    )
    return ph.python(ph.snippet_args(snippet, str(out), ph.BACKEND), f"perturbed box on {gpus} device(s)", env=_environment(settings),
                     devices=gpus, check=check)


def _launch(box: Path, settings: dict, out: Path) -> None:
    """the box of `settings` on two launched workers, one tile each, under the default admission"""
    script = box.parent / "launched_box.py"
    script.write_text("from perturbed_box import PerturbedBox as Base\n\n\nclass LaunchedBox(Base):\n    pass\n")
    args = ["--max-steps", "1", "--resolution", "8,8", "--checkpoint-interval", "1e9"]
    ph.launch(script, out, workers=2, shape=(2, 1), args=args, env=_environment(settings))


def _published(out: Path) -> tuple[Path, Path]:
    """the initial checkpoint and the final one"""
    start = [p for p in out.glob("*.h5") if "final" not in p.name]
    final = sorted(out.glob("*final*.h5"))
    assert len(start) == 1 and len(final) == 1, f"expected an initial and a final checkpoint in {out}: {sorted(out.glob('*.h5'))}"
    return start[0], final[0]


def _assert_stored(levels: dict[str, np.ndarray], want: dict[str, float], label: str, evolved: bool = False) -> None:
    """every cell of every stored primitive holds its expected value, and the file stores the
    velocities the layout names: the primitives and one conserved momentum per velocity. the
    initial checkpoint holds each sum to one round trip through the conserved state; an `evolved`
    uniform state has made that trip at every stage of its steps"""
    stored = {name[len(PRIMITIVES):] for name in levels if name.startswith(PRIMITIVES)}
    assert stored == set(want), f"{label}: the checkpoint stores the primitives {sorted(stored)} where the layout names {sorted(want)}"
    velocities = sum(name.startswith("v") for name in want)
    momenta = sum(name.startswith(MOMENTA) for name in levels)
    assert momenta == velocities, f"{label}: {momenta} conserved momenta beside {velocities} stored velocities"
    for name, value in want.items():
        cells = levels[PRIMITIVES + name]
        assert cells.size == 64, f"{label}: {name} holds {cells.size} interior cells of the 8 x 8 grid"
        # a second delta, or a delta on another slot, stands eleven decades above the bound of
        # the evolved state
        np.testing.assert_allclose(cells, value, rtol=1e-12 if evolved else ROUND_TRIP, atol=0.0, err_msg=f"{label}: {name}")


def _assert_same(got: dict[str, np.ndarray], want: dict[str, np.ndarray], label: str) -> None:
    assert got.keys() == want.keys(), f"{label}: datasets {sorted(set(got) ^ set(want))} differ"
    for name, cells in want.items():
        np.testing.assert_array_equal(got[name], cells, err_msg=f"{label}: {name}")


@pytest.mark.parametrize("name", list(ARMS))
def test_each_output_changes_its_own_stored_component(tmp_path: Path, box: Path, name: str) -> None:
    settings, want, drivers = ARMS[name]
    # the premise: the seeded row holds the velocities the layout names, every value distinct,
    # and the nonzero deltas are pairwise distinct, so each stored sum names its own output
    assert len(want) == 1 + settings["stored"] + (settings["regime"] == "newtonian")
    assert len(set(settings["row"])) == len(settings["row"])
    moving = [delta for delta in settings["deltas"] if delta != 0.0]
    assert moving and len(set(moving)) == len(moving), f"{name}: the nonzero deltas {moving} repeat a value"
    _run(settings, tmp_path / "single")
    single = _all_levels(_published(tmp_path / "single")[0])
    _assert_stored(single, want, f"{name}: single grid")
    if "tiles" in drivers:
        _run(settings, tmp_path / "tiles", gpus=2)
        tiles = _all_levels(_published(tmp_path / "tiles")[0])
        _assert_stored(tiles, want, f"{name}: two host tiles")
        ph.disagreement(_assert_same, tiles, single, f"{name}: two host tiles against the single grid")
    if "launched" in drivers:
        _launch(box, settings, tmp_path / "launched")
        launched = _all_levels(_published(tmp_path / "launched")[0])
        _assert_stored(launched, want, f"{name}: two launched workers")
        ph.disagreement(_assert_same, launched, single, f"{name}: two launched workers against the single grid")


@ph.local_only
def test_a_zero_third_delta_and_the_short_payload_store_the_same_state(tmp_path: Path, box: Path) -> None:
    _run(ARMS["isothermal zero third delta"][0], tmp_path / "zero")
    _run(ARMS["isothermal short payload"][0], tmp_path / "short")
    zero, short = (_all_levels(_published(tmp_path / which)[0]) for which in ("zero", "short"))
    assert PRIMITIVES + "v3" in short, "the short payload ran on a layout without a third stored velocity"
    _assert_same(zero, short, "an explicit zero third delta against the short payload")


@ph.local_only
@pytest.mark.parametrize("name", list(REFUSALS))
def test_every_other_width_is_refused(tmp_path: Path, box: Path, name: str) -> None:
    settings, side, text = REFUSALS[name]
    done = _run(settings, tmp_path / "refused", check=False)
    said = done.stdout + done.stderr
    assert done.returncode != 0, f"{name}: the run was accepted"
    assert text in said, f"{name}: the refusal reads\n{said[-2000:]}"
    # the frontend's payload check raises a ValueError naming the outputs; the backend's refusal
    # names the components the payload supplies or the layout it refuses
    frontend = "perturbation_expressions has" in said
    assert frontend == (side == FRONTEND), f"{name}: refused by the {'frontend' if frontend else 'backend'}, expected the {side}"
    assert not list((tmp_path / "refused").glob("*.h5")), f"{name}: a refused run wrote a checkpoint"


def _validate(settings: dict, tmp_path: Path, name: str) -> subprocess.CompletedProcess:
    """`runner.validate_problem` of the box of `settings` in a fresh process, which writes nothing
    into `tmp_path`"""
    before = sorted(path.name for path in tmp_path.iterdir())
    snippet = (
        "import sys\n"
        "from simbi.simulation import runner\n"
        "from perturbed_box import PerturbedBox\n"
        "runner.validate_problem(PerturbedBox(checkpoint_interval=1e9, data_directory=sys.argv[1]), compute_mode=sys.argv[2])\n"
    )
    validated = ph.python(ph.snippet_args(snippet, str(tmp_path / "validated"), ph.BACKEND), f"validation of {name}",
                          env=_environment(settings), check=False)
    written = sorted(path.name for path in tmp_path.iterdir() if path.name != "__pycache__")
    assert written == before, f"{name}: validation wrote {sorted(set(written) - set(before))}"
    return validated


@ph.local_only
@pytest.mark.parametrize("name", list(VALIDATIONS))
def test_validation_gives_the_verdict_of_the_launch(tmp_path: Path, box: Path, name: str) -> None:
    settings, refusal = VALIDATIONS[name]
    validated = _validate(settings, tmp_path, name)
    said = validated.stdout + validated.stderr
    launched = _run(settings, tmp_path / "launched", check=False)
    if refusal is None:
        assert validated.returncode == 0 and "validation passed" in said, f"{name}: validation refused\n{said[-2000:]}"
        assert launched.returncode == 0, f"{name}: the launch refused what validation passed\n{launched.stderr[-2000:]}"
    else:
        assert validated.returncode != 0 and refusal in said, f"{name}: validation said\n{said[-2000:]}"
        assert launched.returncode != 0, f"{name}: the launch accepted what validation refused"
        assert not list((tmp_path / "launched").glob("*.h5")), f"{name}: the refused launch wrote a checkpoint"


@ph.local_only
@pytest.mark.parametrize("name", list(AXIAL_TWO_VELOCITIES))
def test_the_two_velocity_axial_plane_validates_as_it_launches(tmp_path: Path, box: Path, name: str) -> None:
    settings, refused = AXIAL_TWO_VELOCITIES[name]
    # the premise: rows of two velocities, and a payload of that row's complete width when perturbed
    assert settings["stored"] == 2 and settings["coord"] in ("cylindrical", "axis_cylindrical")
    assert refused == (settings["deltas"] is not None)
    if refused:
        assert len(settings["deltas"]) == 3 + (settings["regime"] == "newtonian")
    validated = _validate(settings, tmp_path, name)
    launched = _run(settings, tmp_path / "launched", check=False)
    for stage, done in (("validation", validated), ("launch", launched)):
        said = done.stdout + done.stderr
        if refused:
            assert done.returncode != 0, f"{name}: the {stage} accepted a perturbation on rows of two velocities"
            assert TWO_VELOCITY_REASON in said, f"{name}: the {stage} said\n{said[-2000:]}"
            assert "perturbation_expressions has" not in said, f"{name}: the frontend's payload check refused in the {stage}\n{said[-2000:]}"
        else:
            assert done.returncode == 0, f"{name}: the {stage} refused the unperturbed plane\n{said[-2000:]}"
    if refused:
        assert not list((tmp_path / "launched").glob("*.h5")), f"{name}: the refused launch wrote a checkpoint"
    else:
        assert "validation passed" in validated.stdout, f"{name}: validation printed\n{validated.stdout[-1000:]}"
        assert len(list((tmp_path / "launched").glob("*.h5"))) == 2, f"{name}: the launch published {sorted((tmp_path / 'launched').glob('*.h5'))}"


@ph.local_only
@pytest.mark.parametrize(("mode", "refused"), [("inferred", True), ("plain", False)])
def test_the_command_line_validation_refuses_the_two_velocity_axial_plane(tmp_path: Path, box: Path, mode: str, refused: bool) -> None:
    settings = _axial_plane("cylindrical", "newtonian", mode)
    before = sorted(path.name for path in tmp_path.iterdir())
    done = ph.python(["-m", "simbi.cli", "run", str(box), "--validate", "--data-directory", str(tmp_path / "validated")],
                     f"simbi run --validate, {mode}", env=_environment(settings), check=False)
    # the reason ends a traceback wrapped to the terminal width: read it with its whitespace collapsed
    said = " ".join((done.stdout + done.stderr).split())
    written = sorted(path.name for path in tmp_path.iterdir() if path.name != "__pycache__")
    assert written == before, f"simbi run --validate wrote {sorted(set(written) - set(before))}"
    if refused:
        assert done.returncode != 0 and TWO_VELOCITY_REASON in said, f"simbi run --validate said\n{said[-2000:]}"
    else:
        assert done.returncode == 0 and "validation passed" in said, f"simbi run --validate refused the unperturbed plane\n{said[-2000:]}"


@ph.local_only
@pytest.mark.parametrize("stored", [2, 3])
def test_the_local_sound_speed_keeps_the_seeded_row(tmp_path: Path, box: Path, stored: int) -> None:
    # a locally isothermal row ends with the pressure that sets cs^2 = p / rho of the seeded state
    declared = 3 if stored == 3 else None
    deltas = [D_RHO, *D_VEL[:stored]]
    perturbed = layout("isothermal", stored, deltas, declared=declared, trailing=1.5, locally_isothermal=True)
    plain = dict(perturbed, deltas=None)
    _run(perturbed, tmp_path / "perturbed")
    _run(plain, tmp_path / "plain")
    got, want = (_all_levels(_published(tmp_path / which)[0]) for which in ("perturbed", "plain"))
    assert "level_0/iso_cs2" in want, "the run stores no local sound speed"
    # the premise: the stored cs^2 is p / rho of the seeded row
    np.testing.assert_allclose(want["level_0/iso_cs2"], 1.5 / RHO, rtol=1e-14, atol=0.0)
    np.testing.assert_array_equal(got["level_0/iso_cs2"], want["level_0/iso_cs2"], err_msg="the perturbation moved the local sound speed")
    # the density and every stored velocity took their deltas
    _assert_stored(got, stored_after(perturbed, D_VEL[:stored]), f"locally isothermal, {stored} stored velocities")
    assert not np.array_equal(got[PRIMITIVES + "rho"], want[PRIMITIVES + "rho"]), "the perturbation left the density unchanged"


@ph.local_only
@pytest.mark.parametrize("name", ["gas three velocities", "isothermal three velocities", "isothermal short payload"])
def test_a_resumed_run_holds_the_perturbation_once(tmp_path: Path, box: Path, name: str) -> None:
    settings, want, _ = ARMS[name]
    _run(settings, tmp_path / "whole", steps=2)
    start, final = _published(tmp_path / "whole")
    _run(settings, tmp_path / "resumed", steps=2, resume=start)
    resumed = sorted((tmp_path / "resumed").glob("*final*.h5"))
    assert len(resumed) == 1, f"{name}: the resumed run published {sorted((tmp_path / 'resumed').glob('*.h5'))}"
    got, whole = _all_levels(resumed[0]), _all_levels(final)
    # the premise: both runs reached the second step, past the restored state
    assert int(whole["level_0@iteration"]) == 2 and int(got["level_0@iteration"]) == 2, f"{name}: the runs stopped before step 2"
    # the uniform box stays uniform, so a perturbation laid again on the resume would show as a
    # second delta on every stored component
    _assert_stored(whole, want, f"{name}: uninterrupted run at step 2", evolved=True)
    _assert_same(got, whole, f"{name}: resumed run against the uninterrupted one")
