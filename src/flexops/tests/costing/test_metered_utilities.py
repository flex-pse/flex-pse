"""Utilities billed where they cross the plant boundary, and charged holdups.

The grid and the gas main are outside the plant. A utility resource with a meter
exchanges its utility with them, and FlexCosting bills the tariff on the net
import summed over every metered node. Power made on site, by a CHP or solar,
balances inside the resource and never reaches the tariff. A holdup node can be
charged for what it holds and what passes through it.
"""

import pyomo.environ as pyo
import pytest
from idaes.core import declare_process_block_class
from pyomo.common.config import ConfigValue
from pyomo.environ import units as pyunits
from pyomo.network import Arc

from flexcore import nomenclature as nm
from flexcore.exceptions import FlexConfigError
from flexcore.solvers import get_solver
from flexops import FlexCosting, PlantBlock, SimpleUtility, TimeBlock
from flexops.core.ops_block import OpsBlockData
from flexops.core.resources import Resource, verify_resources
from flexops.core.task_block import Task
from flexops.costing.opex import currency_units
from flexops.properties.simple_aqueous import SimpleAqueousFlow
from flexops.tests.core.test_resource_terms import GasBurner
from flexops.unit_models import Feed, Product, Tank

_USD = currency_units("USD")
_HOURS = 3


@declare_process_block_class("Load")
class LoadData(OpsBlockData):
    """A unit drawing a fixed electrical power, like a blower or a pump."""

    CONFIG = OpsBlockData.CONFIG()
    CONFIG.declare("kw", ConfigValue(default=0.0, description="Fixed draw, kW."))

    def build(self) -> None:
        super().build()
        tb = self._find_time_block()
        self.power_electrical = pyo.Var(tb.time_index, units=pyunits.kW)
        self.power_electrical.fix(self.config.kw)
        self.register_power(self.power_electrical)


@declare_process_block_class("Generator")
class GeneratorData(OpsBlockData):
    """An on-site generator, like a CHP: draws a negative power up to a capacity."""

    supplies_power = True
    CONFIG = OpsBlockData.CONFIG()
    CONFIG.declare("kw", ConfigValue(default=0.0, description="Capacity, kW."))

    def build(self) -> None:
        super().build()
        tb = self._find_time_block()
        self.power_electrical = pyo.Var(
            tb.time_index, bounds=(-self.config.kw, 0.0), units=pyunits.kW
        )
        self.register_power(self.power_electrical)


Load = globals()["Load"]
Generator = globals()["Generator"]


def _model(**prices):
    """A plant with a 3-hour TimeBlock and a FlexCosting with flat prices."""
    m = pyo.ConcreteModel()
    m.time_block = TimeBlock(
        start_date="2025-07-08",
        end_date=f"2025-07-08T{_HOURS:02d}:00",
        time_step=1 * pyunits.hr,
    )
    m.properties = SimpleAqueousFlow()
    m.power = SimpleUtility(resource="electricity")
    m.gas = SimpleUtility(resource="natural_gas")
    m.costing = FlexCosting(
        time_block=m.time_block,
        energy_prices={"electrical": 0.10 * _USD / pyunits.kWh, **prices},
    )
    m.plant = PlantBlock(time_block=m.time_block)
    return m


def _connect(m, node, *units):
    """Connect each unit's utility port from a utility resource's outlet."""
    name = node.utility_name
    for unit in units:
        m.plant.add_component(
            f"{unit.local_name}_{name}",
            Arc(source=node.outlet, destination=unit.component(f"utility_{name}")),
        )


def _finish(m, extra_cost=0):
    pyo.TransformationFactory("network.expand_arcs").apply_to(m)
    m.costing.cost_process()
    m.objective = pyo.Objective(expr=m.costing.aggregate_operating_cost + extra_cost)
    pyo.assert_optimal_termination(get_solver(model=m, prefer="highs").solve(m))


def _hourly(component):
    return [pyo.value(component[t]) for t in sorted(component.index_set())]


def _site(m, *, chp_kw, meter=True):
    """A blower and pumps (500 kW), and a CHP on an electricity resource."""
    p = m.plant
    p.blower = Load(kw=300.0)
    p.pumps = Load(kw=200.0)
    p.chp = Generator(kw=chp_kw)
    p.electricity = Resource(property_package=m.power, meter=meter)
    _connect(m, p.electricity, p.blower, p.pumps, p.chp)
    return p


# --- the meter bills only what crosses the boundary -------------------------


@pytest.mark.component
@pytest.mark.needs_highs
def test_the_tariff_bills_the_net_import_not_what_units_draw():
    """500 kW drawn, 350 kW made on site by the CHP: the grid bills 150 kW."""
    m = _model()
    p = _site(m, chp_kw=350.0)

    _finish(m)

    assert _hourly(p.chp.power_electrical) == pytest.approx([-350.0] * _HOURS)
    assert _hourly(p.electricity.meter_import) == pytest.approx([150.0] * _HOURS)
    assert _hourly(m.costing.aggregate_electrical_power) == pytest.approx(
        [150.0] * _HOURS
    )
    # 150 kW x 3 h x $0.10/kWh
    assert pyo.value(m.costing.opex.electricity_cost) == pytest.approx(45.0)


@pytest.mark.component
@pytest.mark.needs_highs
def test_an_island_meter_makes_the_chp_cover_every_kw():
    m = _model()
    p = _site(m, chp_kw=600.0, meter={"max_import": 0.0})

    _finish(m)

    assert _hourly(p.chp.power_electrical) == pytest.approx([-500.0] * _HOURS)
    assert pyo.value(m.costing.opex.electricity_cost) == pytest.approx(0.0)


@pytest.mark.component
@pytest.mark.needs_highs
def test_an_import_limit_binds_on_the_meter():
    m = _model()
    p = _site(m, chp_kw=600.0, meter={"max_import": 100 * pyunits.kW})
    # running the CHP has a cost, so the solve imports up to the limit first
    chp_cost = sum(-p.chp.power_electrical[t] for t in m.time_block.time_index)

    _finish(m, extra_cost=chp_cost * _USD / pyunits.kW)

    assert _hourly(p.electricity.meter_import) == pytest.approx([100.0] * _HOURS)
    assert _hourly(p.chp.power_electrical) == pytest.approx([-400.0] * _HOURS)


@pytest.mark.component
@pytest.mark.needs_highs
def test_an_export_is_a_negative_net_import():
    m = _model()
    p = m.plant
    p.pumps = Load(kw=200.0)
    p.chp = Generator(kw=500.0)
    p.electricity = Resource(property_package=m.power, meter={"max_export": None})
    _connect(m, p.electricity, p.pumps, p.chp)
    for t in m.time_block.time_index:
        p.chp.power_electrical[t].fix(-500.0)

    _finish(m)

    assert _hourly(p.electricity.meter_export) == pytest.approx([300.0] * _HOURS)
    assert _hourly(m.costing.aggregate_electrical_power) == pytest.approx(
        [-300.0] * _HOURS
    )


@pytest.mark.unit
def test_export_is_off_by_default():
    m = _model()
    p = _site(m, chp_kw=10.0)

    assert all(p.electricity.meter_export[t].fixed for t in m.time_block.time_index)
    assert p.electricity.meter_import[0].ub is None


@pytest.mark.component
@pytest.mark.needs_highs
def test_gas_is_billed_at_its_meter():
    m = _model(natural_gas=0.25 * _USD / pyunits.m**3)
    p = m.plant
    p.boiler = GasBurner()
    p.gas_main = Resource(property_package=m.gas, meter=True)
    _connect(m, p.gas_main, p.boiler)
    for t in m.time_block.time_index:
        p.boiler.fuel_usage_natural_gas[t].fix(10.0)

    _finish(m)

    # 10 m3/hr x 3 h x $0.25/m3
    assert pyo.value(m.costing.opex.fuel_cost_natural_gas) == pytest.approx(7.5)


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_fuel_with_no_meter_is_internal_and_needs_no_price():
    """Gas stored on site, with no meter, is never billed, so needs no price."""
    m = _model()  # no natural_gas price: a billed fuel would raise
    p = m.plant
    p.boiler = GasBurner()
    p.gas_bag = Resource(
        property_package=m.gas, holdup={"initial": 100.0, "end": "free"}
    )
    _connect(m, p.gas_bag, p.boiler)
    for t in m.time_block.time_index:
        p.boiler.fuel_usage_natural_gas[t].fix(10.0)

    _finish(m)

    assert m.costing._fuel_names == []
    assert _hourly(p.gas_bag.level) == pytest.approx([90.0, 80.0, 70.0])


@pytest.mark.unit
def test_a_draw_left_unconnected_raises_at_costing():
    """Once electricity has a resource, an unconnected blower would be free."""
    m = _model()
    p = _site(m, chp_kw=350.0)
    p.forgotten = Load(kw=50.0)
    pyo.TransformationFactory("network.expand_arcs").apply_to(m)

    with pytest.raises(FlexConfigError, match="forgotten") as excinfo:
        m.costing.cost_process()

    assert "neither supplied nor billed" in str(excinfo.value)
    assert excinfo.value.field == "port"


@pytest.mark.unit
def test_in_a_task_only_the_units_that_draw_connect():
    """A tank inside a task draws no power, so only the blower connects."""
    m = _model()
    p = _site(m, chp_kw=350.0)
    p.aeration = Task()
    p.aeration.blower = Load(kw=100.0)
    p.aeration.basin = Tank(property_package=m.properties)
    p.aeration_power = Arc(
        source=p.electricity.outlet, destination=p.aeration.blower.utility_electricity
    )

    assert p.aeration.basin.find_component("utility_electricity") is None
    verify_resources(m)


@pytest.mark.unit
def test_a_task_that_draws_nothing_needs_no_connection():
    m = _model()
    _site(m, chp_kw=350.0)
    m.plant.storage = Task()
    m.plant.storage.first = Tank(property_package=m.properties)
    m.plant.storage.second = Tank(property_package=m.properties)
    m.plant.storage.link = Arc(
        source=m.plant.storage.first.outlet, destination=m.plant.storage.second.inlet
    )

    verify_resources(m)


@pytest.mark.unit
def test_an_unconnected_unit_in_a_task_still_raises():
    m = _model()
    _site(m, chp_kw=350.0)
    m.plant.aeration = Task()
    m.plant.aeration.blower = Load(kw=100.0)

    with pytest.raises(FlexConfigError, match="aeration.blower"):
        verify_resources(m)


@pytest.mark.unit
def test_a_draw_fixed_at_zero_needs_no_connection():
    m = _model()
    _site(m, chp_kw=350.0)
    m.plant.idle = Load(kw=0.0)

    verify_resources(m)


@pytest.mark.unit
def test_a_model_with_no_utility_resource_bills_unit_draws_as_before():
    m = _model()
    m.plant.blower = Load(kw=300.0)
    m.costing.cost_process()

    con = m.costing.eq_aggregate_power[0, "electrical"]
    assert "blower.power_electrical" in str(con.body)


@pytest.mark.component
@pytest.mark.needs_highs
def test_an_island_with_no_meter_needs_no_electricity_price():
    """No electricity resource has a meter, so nothing is bought or billed."""
    m = pyo.ConcreteModel()
    m.time_block = TimeBlock(
        start_date="2025-07-08",
        end_date=f"2025-07-08T{_HOURS:02d}:00",
        time_step=1 * pyunits.hr,
    )
    m.power = SimpleUtility(resource="electricity")
    # a gas price only: the plant buys gas, never grid power
    m.costing = FlexCosting(
        time_block=m.time_block,
        energy_prices={"natural_gas": 0.25 * _USD / pyunits.m**3},
    )
    m.plant = PlantBlock(time_block=m.time_block)
    _site(m, chp_kw=600.0, meter=None)

    _finish(m)

    assert pyo.value(m.costing.opex.electricity_cost) == pytest.approx(0.0)
    assert _hourly(m.plant.chp.power_electrical) == pytest.approx([-500.0] * _HOURS)


@pytest.mark.unit
def test_a_metered_plant_with_no_price_still_raises():
    m = pyo.ConcreteModel()
    m.time_block = TimeBlock(
        start_date="2025-07-08",
        end_date=f"2025-07-08T{_HOURS:02d}:00",
        time_step=1 * pyunits.hr,
    )
    m.power = SimpleUtility(resource="electricity")
    # a gas price only: the plant buys gas, never grid power
    m.costing = FlexCosting(
        time_block=m.time_block,
        energy_prices={"natural_gas": 0.25 * _USD / pyunits.m**3},
    )
    m.plant = PlantBlock(time_block=m.time_block)
    _site(m, chp_kw=350.0)
    pyo.TransformationFactory("network.expand_arcs").apply_to(m)

    with pytest.raises(FlexConfigError, match="Nothing prices the 'electrical'"):
        m.costing.cost_process()


@pytest.mark.unit
def test_a_meter_on_a_material_stream_is_refused():
    m = _model()

    with pytest.raises(FlexConfigError, match="material stream") as excinfo:
        m.plant.water = Resource(property_package=m.properties, meter=True)

    assert excinfo.value.field == "meter"


@pytest.mark.unit
def test_a_fuel_cannot_be_exported():
    m = _model()

    with pytest.raises(FlexConfigError, match="can't be exported"):
        m.plant.gas = Resource(property_package=m.gas, meter={"max_export": 5.0})


@pytest.mark.unit
@pytest.mark.parametrize(
    ("meter", "match"),
    [
        ({"max_import": 5 * pyunits.m**3 / pyunits.hr}, "convertible"),
        ({"limit": 1.0}, "unknown keys"),
        (3, "must be True"),
    ],
)
def test_a_bad_meter_is_refused(meter, match):
    m = _model()

    # Pyomo wraps an option's own error in a ValueError, keeping its message
    with pytest.raises((FlexConfigError, ValueError), match=match):
        m.plant.power = Resource(property_package=m.power, meter=meter)


# --- charging a holdup -----------------------------------------------------


def _pond(m, **prices):
    """A Feed filling a pond in the first hour and a Product draining it after."""
    p = m.plant
    p.well = Feed(property_package=m.properties)
    p.pond = Resource(
        property_package=m.properties,
        holdup={"initial": 0.0, **prices},
        costing_package=m.costing,
    )
    p.sink = Product(property_package=m.properties)
    p.fill = Arc(source=p.well.outlet_a, destination=p.pond.inlet)
    p.drain = Arc(source=p.pond.outlet, destination=p.sink.inlet_a)
    for t, (supply, demand) in enumerate([(10.0, 0.0), (0.0, 5.0), (0.0, 5.0)]):
        p.well.withdrawal[t].fix(supply)
        p.sink.delivery[t].fix(demand)
    return p


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_holdup_is_charged_for_what_it_holds_and_what_enters():
    m = _model()
    p = _pond(m, holding_price=0.01, throughput_price=0.5)

    _finish(m)

    assert _hourly(p.pond.level) == pytest.approx([10.0, 5.0, 0.0])
    opex = m.costing.opex
    # $0.01 per m3 per hour x (10 + 5 + 0) m3 x 1 h
    assert pyo.value(opex.scalar_cost_plant_pond_holding) == pytest.approx(0.15)
    # $0.5 per m3 x 10 m3 entering
    assert pyo.value(opex.scalar_cost_plant_pond_throughput) == pytest.approx(5.0)


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_holding_price_moves_storage_to_just_in_time():
    """With a holding price, the solve fills the pond as late as it can."""
    m = _model()
    p = _pond(m, holding_price=1.0)
    for t in m.time_block.time_index:
        p.well.withdrawal[t].unfix()
        p.well.withdrawal[t].setub(10.0)

    _finish(m)

    assert _hourly(p.pond.level) == pytest.approx([0.0, 0.0, 0.0])
    assert _hourly(p.well.withdrawal) == pytest.approx([0.0, 5.0, 5.0])


@pytest.mark.unit
def test_a_holdup_price_needs_a_costing_package():
    m = _model()

    with pytest.raises(FlexConfigError, match="costing_package") as excinfo:
        m.plant.pond = Resource(
            property_package=m.properties, holdup={"holding_price": 1.0}
        )

    assert excinfo.value.field == "costing_package"


@pytest.mark.unit
def test_a_holdup_price_must_be_a_number():
    m = _model()

    with pytest.raises((FlexConfigError, ValueError), match="number"):
        m.plant.pond = Resource(
            property_package=m.properties,
            holdup={"holding_price": "cheap"},
            costing_package=m.costing,
        )


@pytest.mark.unit
def test_an_unpriced_holdup_registers_no_cost():
    m = _model()
    _pond(m)

    assert not m.costing._registered_scalar_costs


@pytest.mark.unit
def test_the_meter_is_a_utility_resources_supply():
    """A meter that can import counts as a supply, so a lone pump doesn't warn."""
    import warnings

    m = _model()
    m.plant.pumps = Load(kw=200.0)
    m.plant.electricity = Resource(property_package=m.power, meter=True)
    _connect(m, m.plant.electricity, m.plant.pumps)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pyo.TransformationFactory("network.expand_arcs").apply_to(m)


@pytest.mark.unit
def test_nomenclature_names_the_electricity_resource():
    assert nm.ELECTRICITY_RESOURCE == "electricity"
