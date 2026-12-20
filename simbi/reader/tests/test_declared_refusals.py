# =============================================================================
# test_declared_refusals.py
#
# the declaration of a derived quantity is the one source of the reason it is
# unavailable on a checkpoint. on every regime, grid and background below, for
# every declared name:
# - derived_refusal(name) is None and the quantity evaluates to finite values
#   over the cells, through get_field and dictionary access, or
# - derived_refusal(name) is a reason and evaluation raises FieldComputationError
#   with that same text.
# a quantity that is defined and whose input datasets are absent raises
# CheckpointIntegrityError and keeps a refusal of None: the file is incomplete,
# the definition is not.
#
# grids: one, two and three axes of the cartesian, cylindrical and spherical
# charts, the cylindrical plane as (R, z), as (R, phi) and without its name.
# regimes: newtonian, nmhd, rhd, rmhd, isothermal, imhd. backgrounds: flat for
# every regime, schwarzschild and kerr for the relativistic ones.
#
# run: pytest simbi/reader/tests/test_declared_refusals.py
# =============================================================================

import numpy as np
import pytest

from simbi.reader.adapter import SimData
from simbi.reader.computation import CheckpointIntegrityError, FieldComputationError
from simbi.reader.io import read_checkpoint
from simbi.reader.tests.analytic_checkpoint import write_state

# label: coordinate system, bounds, cells, plane attribute. every cell lies outside r = 2,
# the horizon of the curved backgrounds, where the static observer of mach_static exists
GRIDS = {
    "cartesian x": ("cartesian", [(3.0, 5.0)], (9,), None),
    "cartesian (x, y)": ("cartesian", [(3.0, 5.0), (-1.0, 2.0)], (7, 5), None),
    "cartesian (x, y, z)": ("cartesian", [(3.0, 5.0), (-1.0, 2.0), (0.5, 1.5)], (6, 5, 4), None),
    "cylindrical R": ("cylindrical", [(3.0, 5.0)], (9,), None),
    "cylindrical (R, z)": ("cylindrical", [(3.0, 5.0), (-1.0, 2.0)], (7, 5), "rz"),
    "cylindrical (R, phi)": ("cylindrical", [(3.0, 5.0), (0.0, 6.0)], (7, 5), "rphi"),
    "cylindrical plane without its name": ("cylindrical", [(3.0, 5.0), (-1.0, 2.0)], (7, 5), None),
    "cylindrical (R, phi, z)": ("cylindrical", [(3.0, 5.0), (0.0, 6.0), (-1.0, 2.0)], (6, 5, 4), None),
    "spherical r": ("spherical", [(3.0, 9.0)], (9,), None),
    "spherical (r, theta)": ("spherical", [(3.0, 9.0), (0.6, 2.4)], (7, 5), None),
    "spherical (r, theta, phi)": ("spherical", [(3.0, 9.0), (0.6, 2.4), (0.0, 6.0)], (6, 5, 4), None),
}
REGIMES = ("newtonian", "nmhd", "rhd", "rmhd", "isothermal", "imhd")
BACKGROUNDS = {"flat": (None, None, None), "schwarzschild": ("schwarzschild_ks", 1.0, None), "kerr": ("kerr_ks", 1.0, 0.5)}
CASES = [
    (grid, regime, background)
    for grid in GRIDS
    for regime in REGIMES
    for background in BACKGROUNDS
    if background == "flat" or regime in ("rhd", "rmhd")
]


def checkpoint(tmp_path, grid, regime, background, omit=()):
    system, bounds, cells, plane = GRIDS[grid]
    spacetime, mass, spin = BACKGROUNDS[background]
    ndim = len(cells)
    count = 3 if ("mhd" in regime or ndim == 3) else ndim
    # the curved (R, z) plane and the kerr (r, theta) plane store three components
    if spacetime and ndim == 2 and (plane == "rz" or (system == "spherical" and spacetime == "kerr_ks")):
        count = 3
    # small angular components: on a curved background they are coordinate rates
    sizes = (0.02, 0.04, 0.06) if system == "cartesian" else (0.05, 0.004, 0.003)
    fields = {"rho": 1.2, "p": 0.4, "chi": 0.3, **{f"v{ii + 1}": sizes[ii] for ii in range(count)}}
    if "mhd" in regime:
        fields.update(b1=0.2, b2=0.03, b3=0.01)
    for name in omit:
        del fields[name]
    path = write_state(
        tmp_path, regime, system, bounds, cells, fields,
        cyl_plane=plane, spacetime=spacetime, mass=mass, spin=spin,
    )
    return SimData(read_checkpoint(str(path)).unwrap()), cells


@pytest.mark.parametrize("grid, regime, background", CASES)
def test_the_declared_refusal_is_the_reason_evaluation_gives(tmp_path, grid, regime, background):
    sim, cells = checkpoint(tmp_path, grid, regime, background)
    names = sim.list_derived_fields()
    assert len(names) > 20
    defined = 0
    for name in names:
        declared = sim.derived_refusal(name)
        if declared is None:
            values = np.asarray(sim.get_field(name))
            # a column integral along z drops that axis
            column = name in ("Sigma", "j_spec") and len(cells) == 3
            assert values.shape == (cells[::-1][1:] if column else cells[::-1]), name
            assert np.all(np.isfinite(values)), name
            assert np.array_equal(values, sim[name]), name
            defined += 1
            continue
        assert f"'{name}'" in declared, declared
        for read in (sim.get_field, sim.__getitem__):
            with pytest.raises(FieldComputationError) as caught:
                read(name)
            assert type(caught.value) is FieldComputationError and str(caught.value) == declared, name
    # every checkpoint here defines the scalars at least
    assert defined >= 1 and sim.derived_refusal("enthalpy") is None


@pytest.mark.parametrize("regime", ("isothermal", "imhd"))
@pytest.mark.parametrize("grid", ("cartesian x", "cylindrical (R, z)", "spherical (r, theta, phi)"))
def test_the_isothermal_energy_is_refused_by_its_declaration(tmp_path, grid, regime):
    sim, _ = checkpoint(tmp_path, grid, regime, "flat")
    reason = f"derived field 'energy' is undefined in the {regime} regime: its closure has no energy equation"
    assert sim.derived_refusal("energy") == reason
    with pytest.raises(FieldComputationError, match="'energy' is undefined in the"):
        sim.get_field("energy")
    # the quantities that read the pressure p = cs^2 rho keep their values
    for name in ("mach", "ptot", "enthalpy_density"):
        assert sim.derived_refusal(name) is None and np.all(np.isfinite(sim.get_field(name))), name


@pytest.mark.parametrize("grid", ("cartesian (x, y, z)", "cylindrical (R, phi, z)", "spherical (r, theta)"))
@pytest.mark.parametrize("regime", ("rhd", "rmhd"))
def test_geometric_restrictions_on_a_curved_background_are_declared(tmp_path, grid, regime):
    sim, _ = checkpoint(tmp_path, grid, regime, "schwarzschild")
    for name, reason in (
        ("u1", "the component of the four-vector in the coordinate basis carries a shift term"),
        ("div_v", "its flat operator or position formula leaves out the spatial metric"),
        ("mass_flux", "its flat operator or position formula leaves out the spatial metric"),
        ("q_criterion", "its flat operator leaves out the spatial metric"),
    ):
        declared = sim.derived_refusal(name)
        assert declared is not None and reason in declared and "schwarzschild_ks" in declared, name
        with pytest.raises(FieldComputationError) as caught:
            sim.get_field(name)
        assert str(caught.value) == declared
    assert sim.derived_refusal("W") is None and sim.derived_refusal("energy") is None


@pytest.mark.parametrize("regime, omit, name, field", [
    ("rhd", ("p",), "energy", "p"),
    ("newtonian", ("chi",), "chi_dens", "chi"),
    ("rmhd", ("b3",), "pmag", "b3"),
    ("isothermal", ("p",), "mach", "p"),
])
def test_an_absent_input_dataset_is_an_integrity_error_beside_a_refusal_of_none(tmp_path, regime, omit, name, field):
    sim, _ = checkpoint(tmp_path, "cartesian (x, y)", regime, "flat", omit=omit)
    assert sim.derived_refusal(name) is None
    for read in (sim.get_field, sim.__getitem__):
        with pytest.raises(CheckpointIntegrityError, match=rf"'{name}' needs base field '{field}'"):
            read(name)
