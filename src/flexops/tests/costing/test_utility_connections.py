"""Utilities billed where they cross the plant boundary.

The grid and the gas main are outside the plant. A ``GridConnection`` or a
``GasConnection`` on a utility resource trades the utility with them, and
FlexCosting bills each utility on its connections' net import. Power made on site,
by a CHP or solar, balances inside the resource and never reaches the tariff.
"""

import warnings

import pyomo.environ as pyo
import pytest
from pyomo.environ import units as pyunits
from pyomo.network import Arc

from flexcore import nomenclature as nm
from flexcore.exceptions import FlexConfigError
from flexcore.solvers import get_solver
from flexops import FlexCosting, PlantBlock, SimpleResource, TimeBlock
from flexops.core.resources import Resource, connect_utilities, verify_resources
from flexops.costing.opex import currency_units
from flexops.properties.simple_aqueous import SimpleAqueousFlow
from flexops.tests.fixtures.utility_units import (
    GasBurner,
    Generator,
    Load,
    utility_package,
)
from flexops.unit_models import (
    Feed,
    GasConnection,
    GridConnection,
    Product,
    Tank,
    UtilityConnectionData,
)

_USD = currency_units("USD")
_HOURS = 3


def _model(export_prices=None, **prices):
    """A plant with a 3-hour TimeBlock and a FlexCosting with flat prices."""
    m = pyo.ConcreteModel()
    m.time_block = TimeBlock(
        start_date="2025-07-08",
        end_date=f"2025-07-08T{_HOURS:02d}:00",
        time_step=1 * pyunits.hr,
    )
    m.properties = SimpleAqueousFlow()
    m.costing = FlexCosting(
        time_block=m.time_block,
        energy_prices={"electrical": 0.10 * _USD / pyunits.kWh, **prices},
        export_prices=export_prices,
    )
    m.plant = PlantBlock(time_block=m.time_block)
    return m


def _finish(m, extra_cost=0):
    pyo.TransformationFactory("network.expand_arcs").apply_to(m)
    m.costing.cost_process()
    m.objective = pyo.Objective(expr=m.costing.aggregate_operating_cost + extra_cost)
    pyo.assert_optimal_termination(get_solver(model=m, prefer="highs").solve(m))


def _hourly(component):
    return [pyo.value(component[t]) for t in sorted(component.index_set())]


def _site(m, *, chp_kw, grid=True, **limits):
    """A blower and pumps (500 kW), and a CHP, on an electricity resource."""
    p = m.plant
    p.blower = Load(kw=300.0)
    p.pumps = Load(kw=200.0)
    p.chp = Generator(kw=chp_kw)
    p.electricity = Resource(property_package=utility_package(m, "electricity"))
    if grid:
        p.grid = GridConnection(**limits)
    connect_utilities(p)
    return p


def _gas_main(m):
    """A boiler on a gas main, so a natural-gas price has something behind it."""
    p = m.plant
    p.boiler = GasBurner()
    p.natural_gas = Resource(property_package=utility_package(m, "natural_gas"))
    p.gas_main = GasConnection()
    connect_utilities(p)


# --- the connection bills only what crosses the boundary --------------------


@pytest.mark.component
@pytest.mark.needs_highs
def test_the_tariff_bills_the_net_import_not_what_units_draw():
    """500 kW drawn, 350 kW made on site by the CHP: the grid bills 150 kW."""
    m = _model()
    p = _site(m, chp_kw=350.0)

    _finish(m)

    assert _hourly(p.chp.power_electrical) == pytest.approx([-350.0] * _HOURS)
    assert _hourly(p.grid.grid_import) == pytest.approx([150.0] * _HOURS)
    assert _hourly(m.costing.aggregate_electrical_power) == pytest.approx(
        [150.0] * _HOURS
    )
    # 150 kW x 3 h x $0.10/kWh
    assert pyo.value(m.costing.opex.electricity_cost) == pytest.approx(45.0)


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_zero_import_limit_makes_the_chp_cover_every_kw():
    m = _model()
    p = _site(m, chp_kw=600.0, max_import=0 * pyunits.kW, max_export=0 * pyunits.kW)

    _finish(m)

    assert _hourly(p.chp.power_electrical) == pytest.approx([-500.0] * _HOURS)
    assert pyo.value(m.costing.opex.electricity_cost) == pytest.approx(0.0)


@pytest.mark.component
@pytest.mark.needs_highs
def test_an_import_limit_binds_on_the_connection():
    m = _model()
    p = _site(m, chp_kw=600.0, max_import=100 * pyunits.kW, max_export=0 * pyunits.kW)
    # running the CHP has a cost, so the solve imports up to the limit first
    chp_cost = sum(-p.chp.power_electrical[t] for t in m.time_block.time_index)

    _finish(m, extra_cost=chp_cost * _USD / pyunits.kW)

    assert _hourly(p.grid.grid_import) == pytest.approx([100.0] * _HOURS)
    assert _hourly(p.chp.power_electrical) == pytest.approx([-400.0] * _HOURS)


@pytest.mark.component
@pytest.mark.needs_highs
def test_an_export_is_a_negative_net_import():
    m = _model()
    p = m.plant
    p.pumps = Load(kw=200.0)
    p.chp = Generator(kw=500.0)
    p.electricity = Resource(property_package=utility_package(m, "electricity"))
    p.grid = GridConnection()
    connect_utilities(p)
    for t in m.time_block.time_index:
        p.chp.power_electrical[t].fix(-500.0)

    _finish(m)

    assert _hourly(p.grid.net_import) == pytest.approx([-300.0] * _HOURS)
    assert _hourly(m.costing.aggregate_electrical_power) == pytest.approx(
        [-300.0] * _HOURS
    )


@pytest.mark.component
@pytest.mark.needs_highs
def test_with_an_export_price_the_connection_never_imports_and_exports_at_once():
    """Selling below the buying price, both at once would only lose money."""
    m = _model(export_prices={"electrical": 0.04 * _USD / pyunits.kWh})
    p = m.plant
    p.pumps = Load(kw=200.0)
    p.chp = Generator(kw=500.0)
    p.electricity = Resource(property_package=utility_package(m, "electricity"))
    p.grid = GridConnection()
    connect_utilities(p)
    for t in m.time_block.time_index:
        p.chp.power_electrical[t].fix(-500.0)

    _finish(m)

    assert _hourly(p.grid.grid_import) == pytest.approx([0.0] * _HOURS)
    assert _hourly(p.grid.grid_export) == pytest.approx([300.0] * _HOURS)
    assert _hourly(m.costing.opex.export_electrical) == pytest.approx(
        _hourly(p.grid.grid_export)
    )
    # 300 kW x 3 h x $0.04/kWh earned
    assert pyo.value(m.costing.opex.electricity_cost) == pytest.approx(-36.0)


@pytest.mark.unit
def test_a_connection_has_no_status_and_supplies_through_its_port():
    m = _model()
    p = _site(m, chp_kw=10.0)

    assert isinstance(p.grid, UtilityConnectionData)
    assert {r.resource for r in p.grid._io_registry.boundary} == {"electricity"}
    assert not hasattr(p.grid, "status")
    assert p.grid._io_registry.utility_draws["electricity"] == [p.grid.utility_draw]
    assert not p.grid._io_registry.power  # billed as a connection, not a draw


@pytest.mark.component
@pytest.mark.needs_highs
def test_gas_is_billed_at_its_connection():
    m = _model(natural_gas=0.25 * _USD / pyunits.m**3)
    p = m.plant
    p.boiler = GasBurner()
    p.natural_gas = Resource(property_package=utility_package(m, "natural_gas"))
    p.gas_main = GasConnection(max_import=50 * pyunits.m**3 / pyunits.hr)
    p.electricity = Resource(property_package=utility_package(m, "electricity"))
    p.grid = GridConnection()  # the model prices electricity, so it needs a meter
    connect_utilities(p)
    for t in m.time_block.time_index:
        p.boiler.fuel_usage_natural_gas[t].fix(10.0)

    _finish(m)

    assert _hourly(p.gas_main.gas_import) == pytest.approx([10.0] * _HOURS)
    # 10 m3/hr x 3 h x $0.25/m3
    assert pyo.value(m.costing.opex.fuel_cost_natural_gas) == pytest.approx(7.5)
    assert pyo.value(m.costing.opex.electricity_cost) == pytest.approx(0.0)


@pytest.mark.unit
def test_a_gas_connection_buys_natural_gas_and_takes_nothing_back_by_default():
    m = _model()
    m.plant.gas_main = GasConnection()

    assert m.plant.gas_main.utility_name == nm.UtilityCarrier.NATURAL_GAS
    assert m.plant.gas_main.find_component("utility_natural_gas") is not None
    assert m.plant.gas_main.gas_export_max[0].value == 0


@pytest.mark.unit
def test_a_gas_connection_refuses_a_fuel_flex_pse_does_not_meter():
    m = _model()

    with pytest.raises(FlexConfigError, match="material stream") as excinfo:
        m.plant.gas_main = GasConnection(fuel="biogas")

    assert excinfo.value.field == "fuel"


@pytest.mark.component
@pytest.mark.needs_highs
def test_biogas_made_on_site_is_a_stream_and_is_never_billed():
    """On-site fuel runs on the material path: no connection, no price, no warning."""
    m = _model()  # no biogas price: a billed fuel would raise
    p = m.plant
    m.biogas = SimpleResource(resource="biogas", units="m^3/hr")
    p.digester = Feed(property_package=m.biogas)
    p.biogas = Resource(property_package=m.biogas)
    p.boiler = Product(property_package=m.biogas)
    p.electricity = Resource(property_package=utility_package(m, "electricity"))
    p.grid = GridConnection()  # the model prices electricity, so it needs a meter
    connect_utilities(p)
    p.supply = Arc(source=p.digester.outlet_a, destination=p.biogas.inlet)
    p.burn = Arc(source=p.biogas.outlet, destination=p.boiler.inlet_a)
    for t in m.time_block.time_index:
        p.digester.withdrawal[t].fix(10.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _finish(m)

    assert m.costing._fuel_names == []
    assert _hourly(p.boiler.delivery) == pytest.approx([10.0] * _HOURS)


@pytest.mark.unit
def test_a_draw_left_unconnected_raises_at_costing():
    """An unconnected blower would be neither supplied nor billed."""
    m = _model()
    _site(m, chp_kw=350.0)
    m.plant.forgotten = Load(kw=50.0)
    pyo.TransformationFactory("network.expand_arcs").apply_to(m)

    with pytest.raises(FlexConfigError, match="forgotten") as excinfo:
        m.costing.cost_process()

    assert "neither supplied nor billed" in str(excinfo.value)
    assert excinfo.value.field == "port"


@pytest.mark.unit
def test_a_model_with_no_utility_resource_still_needs_its_draws_connected():
    m = _model()
    m.plant.blower = Load(kw=300.0)

    with pytest.raises(FlexConfigError, match="add a Resource"):
        m.costing.cost_process()


@pytest.mark.unit
def test_in_a_sub_block_only_the_units_that_draw_connect():
    """A tank in a sub-block draws no power, so only the blower connects."""
    m = _model()
    p = _site(m, chp_kw=350.0)
    p.aeration = pyo.Block()
    p.aeration.blower = Load(kw=100.0)
    p.aeration.basin = Tank(property_package=m.properties)
    connect_utilities(p)

    assert p.aeration.basin.find_component("utility_electricity") is None
    assert p.find_component("aeration_blower_utility_electricity_to_electricity")
    verify_resources(m)


@pytest.mark.unit
def test_a_sub_block_that_draws_nothing_needs_no_connection():
    m = _model()
    _site(m, chp_kw=350.0)
    m.plant.storage = pyo.Block()
    m.plant.storage.first = Tank(property_package=m.properties)
    m.plant.storage.second = Tank(property_package=m.properties)
    m.plant.storage.link = Arc(
        source=m.plant.storage.first.outlet, destination=m.plant.storage.second.inlet
    )

    verify_resources(m)


@pytest.mark.unit
def test_an_unconnected_unit_in_a_sub_block_still_raises():
    m = _model()
    _site(m, chp_kw=350.0)
    m.plant.aeration = pyo.Block()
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
def test_the_tariff_bills_connections_not_unit_draws():
    m = _model()
    _site(m, chp_kw=0.0)
    pyo.TransformationFactory("network.expand_arcs").apply_to(m)
    m.costing.cost_process()

    body = str(m.costing.eq_aggregate_power[0, "electrical"].body)
    assert "grid.net_import" in body or "grid.grid_import" in body
    assert "blower.power_electrical" not in body


@pytest.mark.component
@pytest.mark.needs_highs
def test_an_island_with_no_grid_connection_needs_no_electricity_price():
    """No GridConnection, so nothing is bought or billed."""
    m = pyo.ConcreteModel()
    m.time_block = TimeBlock(
        start_date="2025-07-08",
        end_date=f"2025-07-08T{_HOURS:02d}:00",
        time_step=1 * pyunits.hr,
    )
    # a gas price only: the plant buys gas, never grid power
    m.costing = FlexCosting(
        time_block=m.time_block,
        energy_prices={"natural_gas": 0.25 * _USD / pyunits.m**3},
    )
    m.plant = PlantBlock(time_block=m.time_block)
    _site(m, chp_kw=600.0, grid=False)
    _gas_main(m)

    _finish(m)

    assert pyo.value(m.costing.opex.electricity_cost) == pytest.approx(0.0)
    assert _hourly(m.plant.chp.power_electrical) == pytest.approx([-500.0] * _HOURS)


@pytest.mark.unit
def test_a_grid_connection_with_no_price_raises():
    m = pyo.ConcreteModel()
    m.time_block = TimeBlock(
        start_date="2025-07-08",
        end_date=f"2025-07-08T{_HOURS:02d}:00",
        time_step=1 * pyunits.hr,
    )
    m.costing = FlexCosting(
        time_block=m.time_block,
        energy_prices={"natural_gas": 0.25 * _USD / pyunits.m**3},
    )
    m.plant = PlantBlock(time_block=m.time_block)
    _site(m, chp_kw=350.0)
    _gas_main(m)
    pyo.TransformationFactory("network.expand_arcs").apply_to(m)

    with pytest.raises(FlexConfigError, match="Nothing prices the 'electrical'"):
        m.costing.cost_process()


@pytest.mark.unit
def test_a_lone_grid_connection_does_not_warn():
    """A plant with nothing drawing yet balances its grid connection at zero."""
    m = _model()
    m.plant.electricity = Resource(property_package=utility_package(m, "electricity"))
    m.plant.grid = GridConnection()
    connect_utilities(m.plant)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pyo.TransformationFactory("network.expand_arcs").apply_to(m)


@pytest.mark.unit
def test_a_grid_connection_supplies_a_lone_pump():
    """A connection can import, so a pump with only the grid beside it doesn't warn."""
    m = _model()
    m.plant.pumps = Load(kw=200.0)
    m.plant.electricity = Resource(property_package=utility_package(m, "electricity"))
    m.plant.grid = GridConnection()
    connect_utilities(m.plant)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pyo.TransformationFactory("network.expand_arcs").apply_to(m)


# --- boundary billing and several nodes ------------------------------------


@pytest.mark.component
@pytest.mark.needs_highs
def test_two_buses_each_balance_on_their_own_meter_and_the_bill_is_the_sum():
    """Two electricity nodes in one plant, one grid connection each, bill together."""
    m = _model()
    p = m.plant
    p.load_a = Load(kw=100.0)
    p.load_b = Load(kw=50.0)
    for bus, load in (("a", p.load_a), ("b", p.load_b)):
        node = Resource(property_package=utility_package(m, "electricity"))
        p.add_component(f"bus_{bus}", node)
        meter = GridConnection()
        p.add_component(f"grid_{bus}", meter)
        for unit in (load, meter):
            arc = Arc(source=node.connection, destination=unit.utility_electricity)
            p.add_component(f"{unit.local_name}_on_{bus}", arc)

    _finish(m)

    assert _hourly(p.grid_a.grid_import) == pytest.approx([100.0] * _HOURS)
    assert _hourly(p.grid_b.grid_import) == pytest.approx([50.0] * _HOURS)
    assert _hourly(m.costing.aggregate_electrical_power) == pytest.approx(
        [150.0] * _HOURS
    )
    # 150 kW x 3 h x $0.10/kWh
    assert pyo.value(m.costing.opex.electricity_cost) == pytest.approx(45.0)


@pytest.mark.unit
def test_a_carrier_is_in_total_electrical_power_and_not_in_total_feed():
    """A grid import is metered once: as the plant's power, not as a feed too."""
    m = _model()
    p = _site(m, chp_kw=0.0)
    p._build_aggregates()

    assert p.component("total_electrical_power") is not None
    feeds = p.component("total_feed")
    assert feeds is None or not any("electricity" in str(key) for key in feeds)


@pytest.mark.unit
def test_electricity_with_a_price_and_no_grid_connection_raises():
    """An islanded site with an electricity price would bill 0, so it is refused."""
    m = _model()
    _site(m, chp_kw=600.0, grid=False)
    pyo.TransformationFactory("network.expand_arcs").apply_to(m)

    with pytest.raises(FlexConfigError, match="nothing meters it"):
        m.costing.cost_process()


@pytest.mark.unit
def test_natural_gas_with_a_price_and_no_gas_connection_raises():
    m = _model(natural_gas=0.25 * _USD / pyunits.m**3)
    _site(m, chp_kw=0.0)
    pyo.TransformationFactory("network.expand_arcs").apply_to(m)

    with pytest.raises(FlexConfigError, match="natural_gas.*nothing meters it"):
        m.costing.cost_process()


# --- charging a holdup -----------------------------------------------------


@pytest.mark.unit
def test_nomenclature_names_the_electricity_carrier():
    assert nm.UtilityCarrier.ELECTRICITY == "electricity"
