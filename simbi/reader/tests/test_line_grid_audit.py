# =============================================================================
# test_line_grid_audit.py
#
# every declared derived quantity on one grid axis: the cartesian line, the
# cylindrical radial line and the spherical radial line, for the gas (one stored
# velocity component) and the magnetized gas (three): newtonian, relativistic
# and isothermal.
# each quantity returns a finite array over the cells or fails with
# FieldComputationError and a reason; the reason is the one its declaration
# reports. the quantities with a closed form on a line are checked against it:
# - u = W |v| over the three stored components, with a negative normal velocity
#   and a transverse one; u1, u2, u3 keep the signs
# - vorticity is the physical component of curl v along z
# - j = x S_y on the cartesian line, R S_phi and r S_phi on the radial lines
# - mass_flux = 4 pi r^2 rho v_r with r the distance from the origin
# - q_criterion = -(dv_x / dx)^2 / 2, the square of the normal strain
# every declared name carries a label in the visualization table.
#
# run: pytest simbi/reader/tests/test_line_grid_audit.py
# =============================================================================

import numpy as np
import pytest

from simbi.reader.adapter import SimData
from simbi.reader.computation import ANY_SYSTEM, FieldComputationError
from simbi.reader.io import read_checkpoint
from simbi.reader.tests.analytic_checkpoint import grid, write_state
from simbi.viz.utility import FIELD_MAP

CELLS = 9
BOUNDS = [(1.0, 3.0)]
SYSTEMS = ("cartesian", "cylindrical", "spherical")
REGIMES = ("newtonian", "nmhd", "rhd", "rmhd", "isothermal", "imhd")
# rounding of sums and products of order-one numbers over a few operations
ROUNDING = 5e-13


def line(tmp_path, regime, system, spacing="linear"):
    """a line whose stored components all vary: v1 < 0 on every cell, and the magnetized
    gas carries both transverse velocity components and all three field components."""
    _, mid = grid(BOUNDS, (CELLS,), [spacing])
    x = mid[0]
    fields = {"rho": 1.0 + 0.1 * x, "p": 0.5 + 0.05 * x, "v1": -0.4 + 0.02 * x, "chi": 0.3 + 0.0 * x}
    if "mhd" in regime:
        fields.update(v2=0.3 - 0.01 * x, v3=0.1 + 0.01 * x, b1=0.2 + 0.0 * x, b2=0.3 * x, b3=0.1 * x)
    path = write_state(tmp_path, regime, system, BOUNDS, (CELLS,), fields, spacing=[spacing], name=f"{system}-{regime}.h5")
    return SimData(read_checkpoint(str(path)).unwrap()), x, fields


def close(actual, expected, scale=1.0):
    actual = np.asarray(actual)
    assert actual.shape == (CELLS,), actual.shape
    error = float(np.max(np.abs(actual - expected)))
    assert error <= ROUNDING * scale, error


def velocity_of(fields):
    return [fields[name] for name in ("v1", "v2", "v3") if name in fields]


def lorentz(regime, fields):
    if regime not in ("rhd", "rmhd"):
        return 1.0
    return 1.0 / np.sqrt(1.0 - sum(v**2 for v in velocity_of(fields)))


@pytest.mark.parametrize("system", SYSTEMS)
@pytest.mark.parametrize("regime", REGIMES)
def test_every_declared_quantity_gives_cell_values_or_its_declared_refusal(tmp_path, regime, system):
    sim, _, _ = line(tmp_path, regime, system)
    names = sim.list_derived_fields()
    refused = []
    for name in names:
        declared = sim.derived_refusal(name)
        if declared is None:
            values = np.asarray(sim.get_field(name))
            assert values.shape == (CELLS,), (name, values.shape)
            assert np.all(np.isfinite(values)), name
            assert np.array_equal(values, sim[name]), name
        else:
            with pytest.raises(FieldComputationError) as caught:
                sim.get_field(name)
            assert str(caught.value) == declared and f"'{name}'" in declared, name
            with pytest.raises(FieldComputationError):
                sim[name]
            refused.append(name)
    # the plane diagnostic has no line; the gradient tensor is cartesian; the isothermal
    # closures have no energy equation
    expected = ["okubo_weiss"] if system == "cartesian" else ["okubo_weiss", "q_criterion"]
    if regime in ("isothermal", "imhd"):
        expected = ["energy"] + expected
    assert refused == expected
    # the audit covers the components of each stored vector
    count = 3 if "mhd" in regime else 1
    for stem in ("u", "m"):
        assert [name for name in names if name in (f"{stem}1", f"{stem}2", f"{stem}3")] == [
            f"{stem}{ii + 1}" for ii in range(count)
        ]


@pytest.mark.parametrize("system", SYSTEMS)
@pytest.mark.parametrize("regime", REGIMES)
def test_four_velocity_magnitude_is_the_norm_of_its_signed_components(tmp_path, regime, system):
    sim, _, fields = line(tmp_path, regime, system)
    vel = velocity_of(fields)
    w = lorentz(regime, fields)
    speed = np.sqrt(sum(v**2 for v in vel))
    close(sim.get_field("v"), speed)
    close(sim.get_field("W"), w)
    close(sim.get_field("u"), w * speed)
    for ii, component in enumerate(vel):
        close(sim.get_field(f"u{ii + 1}"), w * component)
    # the normal component is negative on every cell and u is positive: the two differ by
    # more than the sign where a transverse component is stored
    assert np.all(sim.get_field("u1") < 0.0) and np.all(sim.get_field("u") > 0.0)
    if "mhd" in regime:
        assert np.min(sim.get_field("u") - np.abs(sim.get_field("u1"))) > 0.05


@pytest.mark.parametrize("regime", REGIMES)
@pytest.mark.parametrize("spacing", ("linear", "log"))
def test_cartesian_line_positions_and_operators(tmp_path, regime, spacing):
    sim, x, fields = line(tmp_path, regime, "cartesian", spacing)
    rho = fields["rho"]
    # v_r = sign(x) v_x at y = z = 0, and x > 0 on this line
    close(sim.get_field("mass_flux"), 4.0 * np.pi * x**2 * rho * fields["v1"], scale=1e3)
    # x S_y - y S_x at y = 0
    transverse = sim.get_field("m2") if "mhd" in regime else 0.0
    close(sim.get_field("j"), x * transverse, scale=16.0)
    close(sim.get_field("j_spec"), x * transverse / rho, scale=16.0)
    if "mhd" in regime:
        assert np.min(np.abs(sim.get_field("j"))) > 0.1
    else:
        assert not np.any(sim.get_field("j"))
    # v_x = -0.4 + 0.02 x, v_y = 0.3 - 0.01 x, v_z = 0.1 + 0.01 x
    close(sim.get_field("div_v"), 0.02)
    close(sim.get_field("q_criterion"), -0.5 * 0.02**2)
    close(sim.get_field("vorticity1"), 0.0)
    close(sim.get_field("vorticity2"), -0.01 if "mhd" in regime else 0.0)
    close(sim.get_field("vorticity3"), -0.01 if "mhd" in regime else 0.0)
    close(sim.get_field("vorticity"), -0.01 if "mhd" in regime else 0.0)
    close(sim.get_field("Sigma"), rho)
    with pytest.raises(FieldComputationError, match=r"'okubo_weiss' is undefined on the cartesian \(x\) grid.*across a plane"):
        sim.get_field("okubo_weiss")


@pytest.mark.parametrize("system", ("cylindrical", "spherical"))
@pytest.mark.parametrize("regime", REGIMES)
def test_radial_line_positions_and_operators(tmp_path, regime, system):
    sim, r, fields = line(tmp_path, regime, system)
    rho = fields["rho"]
    close(sim.get_field("mass_flux"), 4.0 * np.pi * r**2 * rho * fields["v1"], scale=1e3)
    # the azimuthal component is the second on the cylindrical chart and the third on the
    # spherical one, whose line lies on the equator
    azimuthal = 2 if system == "cylindrical" else 3
    swirl = sim.get_field(f"m{azimuthal}") if "mhd" in regime else 0.0
    close(sim.get_field("j"), r * swirl, scale=16.0)
    close(sim.get_field("j_spec"), r * swirl / rho, scale=16.0)
    if "mhd" not in regime:
        assert not np.any(sim.get_field("j"))
        close(sim.get_field("vorticity"), 0.0)
        return
    # a rigid rotation v_phi = Omega r, the state the differences reproduce to rounding:
    # the component of curl v along z is (1 / R) d(R v_phi) / dR = 2 Omega on the
    # cylindrical line and -omega_theta = (1 / r) d(r v_phi) / dr = 2 Omega on the equator
    # of the spherical one
    omega = 0.1
    rigid = dict(fields, v1=-0.1 * r, v2=0.0 * r, v3=0.0 * r)
    rigid[f"v{azimuthal}"] = omega * r
    path = write_state(tmp_path, regime, system, BOUNDS, (CELLS,), rigid, name="rigid.h5")
    rotating = SimData(read_checkpoint(str(path)).unwrap())
    close(rotating.get_field("vorticity"), 2.0 * omega)
    close(rotating.get_field("vorticity_magnitude"), 2.0 * omega)
    # the uniform contraction v_r = -0.1 r under it
    close(rotating.get_field("div_v"), -0.1 * (2.0 if system == "cylindrical" else 3.0))


@pytest.mark.parametrize("regime", ("newtonian", "nmhd", "isothermal", "imhd"))
def test_a_quantity_that_is_one_number_fills_the_cells(tmp_path, regime):
    sim, _, _ = line(tmp_path, regime, "cartesian")
    for name in ("W", "enthalpy"):
        values = sim.get_field(name)
        assert values.shape == (CELLS,) and np.array_equal(values, np.ones(CELLS)), name


def test_dimensional_restrictions_are_read_from_the_declarations(tmp_path):
    sim, _, _ = line(tmp_path, "rmhd", "spherical")
    specs = {name: derived.spec for name, derived in sim._derived_fields.items()}
    assert specs["okubo_weiss"].undefined == (
        (ANY_SYSTEM, 1, "it is built from the velocity gradients across a plane"),
    )
    for name in ("Sigma", "j_spec"):
        assert [(system, axes) for system, axes, _ in specs[name].undefined] == [("spherical", 3)], name
    # every other declaration is defined wherever its basis is
    assert sorted(name for name, spec in specs.items() if spec.undefined) == ["Sigma", "j_spec", "okubo_weiss"]
    assert sim.derived_refusal("mass_flux") is None
    assert "defined on the cartesian chart" in sim.derived_refusal("q_criterion")


@pytest.mark.parametrize("regime", REGIMES)
def test_every_declared_quantity_has_a_visualization_label(tmp_path, regime):
    sim, _, _ = line(tmp_path, regime, "cartesian")
    assert [name for name in sim.list_derived_fields() if name not in FIELD_MAP] == []
    # the labels that state a definition agree with the declared one
    assert FIELD_MAP["u"] == r"$\Gamma \beta$"
    assert FIELD_MAP["vorticity"] == r"$(\nabla \times \mathbf{v})_z$"
    assert FIELD_MAP["mass_flux"] == r"$4 \pi r^2 \rho v_r$"
