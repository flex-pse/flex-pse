"""AncillaryLoad: a given electrical draw that is billed but never scheduled."""

import pyomo.environ as pyo
import pytest
from pyomo.environ import units as pyunits

import flexops as fo
from flexcore.config.io import dump_spec
from flexcore.exceptions import FlexConfigError
from flexcore.solvers import get_solver
from flexops.costing import currency_units
from flexops.testing import UnitModelTestHarness, dummy_time_block
from flexops.unit_models import AncillaryLoad


class TestAncillaryLoad(UnitModelTestHarness):
    """A 2 MW constant load draws 2000 kW at every step."""

    expected_dof = 0
    expected_solution = {f"power_electrical[{t}]": 2000.0 for t in range(3)}

    def configure(self):
        m = dummy_time_block(3)
        m.unit = AncillaryLoad(load=2 * pyunits.MW)
        return m, m.unit


def built_load(load) -> list[float]:
    """Return the fixed load of an AncillaryLoad on a three-step horizon."""
    m = dummy_time_block(3)
    m.source = pyo.Param(m.time_block.time_index, initialize=4.0, units=pyunits.kW)
    m.unit = AncillaryLoad(load=m.source if load == "component" else load)
    assert all(x.fixed for x in m.unit.load.values())
    return [pyo.value(x) for x in m.unit.load.values()]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("load", "expected"),
    [
        (5, [5, 5, 5]),
        ([1.0, 0, 3.0], [1, 0, 3]),
        ([1 * pyunits.kW, 500 * pyunits.W, 1 * pyunits.MW], [1, 0.5, 1000]),
        ("component", [4, 4, 4]),
    ],
    ids=["plain_number_is_kw", "plain_profile", "profile_with_units", "component"],
)
def test_load_is_a_constant_or_a_profile(load, expected):
    assert built_load(load) == pytest.approx(expected)


@pytest.mark.unit
@pytest.mark.parametrize(
    "load",
    [None, [1.0, 2.0], -1.0, [1.0, float("nan"), 1.0], 3 * pyunits.kWh],
    ids=["missing", "wrong_length", "negative", "nan", "energy_not_power"],
)
def test_a_bad_load_raises_naming_the_field(load):
    with pytest.raises(FlexConfigError) as excinfo:
        built_load(load)
    assert excinfo.value.field == "load"


@pytest.mark.unit
def test_a_load_changed_in_place_survives_a_saved_spec(tmp_path):
    m = dummy_time_block(3)
    m.unit = AncillaryLoad(load=[1.0, 2.0, 3.0])
    m.unit.load[1].fix(9.0)
    dump_spec(fo.emit_model(m), tmp_path / "spec.json")

    rebuilt = fo.build_model(tmp_path / "spec.json")

    load = [pyo.value(x) for x in rebuilt.unit.load.values()]
    assert load == pytest.approx([1, 9, 3])


@pytest.mark.component
@pytest.mark.needs_highs
def test_the_load_is_bought_from_the_grid():
    """10 kW then 20 kW for an hour each, at 0.10 USD/kWh, costs 3 USD."""
    m = pyo.ConcreteModel()
    m.time_block = fo.TimeBlock(
        start_date="2025-01-01",
        end_date="2025-01-01T02:00",
        time_step=1 * pyunits.hr,
    )
    m.costing = fo.FlexCosting(
        time_block=m.time_block,
        energy_prices={"electrical": 0.1 * currency_units("USD") / pyunits.kWh},
    )
    m.power = fo.SimpleResource(resource="electricity", units="kW")
    p = m.plant = fo.PlantBlock(time_block=m.time_block)
    p.electricity = fo.Resource(property_package=m.power)
    p.grid = fo.GridConnection()
    p.hvac = fo.AncillaryLoad(load=[10, 20])
    fo.connect_utilities(p)
    pyo.TransformationFactory("network.expand_arcs").apply_to(m)
    m.costing.cost_process()
    m.objective = pyo.Objective(expr=m.costing.aggregate_operating_cost)

    get_solver(model=m).solve(m)

    assert pyo.value(m.objective) == pytest.approx(3.0)
