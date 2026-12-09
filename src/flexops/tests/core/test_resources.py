"""Resource nodes: strictly balanced streams and utilities, reached by Arcs.

A feed is a ``Feed`` task plus a resource node, and a final product a resource node
plus a ``Product`` task. Units draw utilities through their ``utility_<name>`` ports,
connected from a utility resource's outlet.
"""

import copy
import warnings

import pyomo.environ as pyo
import pytest
from pyomo.environ import units as pyunits
from pyomo.network import Arc, Port
from pyomo.util.check_units import assert_units_consistent, assert_units_equivalent

from flexcore.config.schema import UnitCommitmentConfig
from flexcore.config.spec import SCHEMA_VERSION
from flexcore.exceptions import FlexConfigError, FlexResourceWarning
from flexcore.solvers import get_solver
from flexops import (
    PlantBlock,
    SimpleAqueousFlow,
    SimpleGasFlow,
    SimpleUtility,
    UtilityUnits,
    build_model,
    emit_model,
)
from flexops.core.resources import (
    ErrorType,
    Resource,
    ResourceKind,
    check_shared_ports,
    connect_utilities,
    resource_graph,
    verify_resources,
)
from flexops.testing import dummy_time_block
from flexops.tests.fixtures.utility_units import GasBurner
from flexops.unit_models import (
    BatteryModel,
    Feed,
    GasConnection,
    GenericRenewables,
    GridConnection,
    Product,
    Pump,
    Tank,
)

INTENSITY = 0.5 * pyunits.kWh / pyunits.m**3


def _expand(m):
    pyo.TransformationFactory("network.expand_arcs").apply_to(m)


def _quiet_expand(m):
    """Expand arcs, ignoring warnings about balances a test leaves one-sided."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FlexResourceWarning)
        _expand(m)


def _utility(m, resource):
    """Return a utility package on the model root, building it the first time."""
    name = f"{resource}_package"
    if m.component(name) is None:
        m.add_component(name, SimpleUtility(resource=resource))
    return m.component(name)


def _feeds(m, node, *tasks):
    """Connect each task's utility port to the outlet of a utility resource."""
    resource = node.utility_name
    for task in tasks:
        m.plant.add_component(
            f"{task.local_name}_{resource}",
            Arc(source=node.outlet, destination=task.component(f"utility_{resource}")),
        )


def _powered_pump(n: int = 3):
    """A Feed of water, a pump and a Product, the pump on the grid."""
    m = _water_plant(n, through=False)
    p = m.plant
    pump = _pump(m, "pump")
    p.into_pump = Arc(source=p.line.outlet, destination=pump.inlet)
    p.treated = Resource(property_package=m.properties)
    p.out_of_pump = Arc(source=pump.outlet, destination=p.treated.inlet)
    p.to_product = Arc(source=p.treated.outlet, destination=p.product.inlet_a)
    p.power = Resource(property_package=_utility(m, "electricity"))
    p.grid = GridConnection()
    _feeds(m, p.power, pump, p.grid)
    return m


def _solve(m):
    results = get_solver(model=m, prefer="highs").solve(m)
    pyo.assert_optimal_termination(results)


# --- strict balances and boundary tasks ------------------------------------


@pytest.mark.unit
def test_a_resource_has_no_balance_type():
    """What enters a resource always equals what leaves; boundaries are tasks."""
    m = dummy_time_block(2)

    with pytest.raises(ValueError, match="balance"):
        m.node = Resource(property_package=m.properties, balance="import")


@pytest.mark.unit
def test_a_resource_balance_is_an_equality_at_every_step():
    m = _water_plant(3)

    balance = m.plant.line.balance

    assert len(balance) == 3
    assert all(c.equality for c in balance.values())


@pytest.mark.unit
def test_building_a_resource_records_it_on_the_model():
    m = dummy_time_block(2)

    m.node = Resource(property_package=m.properties)

    (record,) = m.__dict__["_flex_logic"]
    assert (record.kind, record.fields) == (
        "resource",
        {"name": "node", "property_package": "properties"},
    )


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_feed_task_limits_what_its_resource_can_supply():
    """A feed is a Feed task (with its limit) plus a node (with its balance)."""
    m = dummy_time_block(3)
    p = m.plant = PlantBlock(time_block=m.time_block)
    p.well = Feed(
        property_package=m.properties, max_withdrawal=4 * pyunits.m**3 / pyunits.hr
    )
    p.raw = Resource(property_package=m.properties)
    p.customer = Product(property_package=m.properties)
    p.a1 = Arc(source=p.well.outlet_a, destination=p.raw.inlet)
    p.a2 = Arc(source=p.raw.outlet, destination=p.customer.inlet_a)
    _expand(m)
    steps = list(m.time_block.time_index)
    m.reward = pyo.Objective(
        expr=sum(p.customer.delivery[t] for t in steps), sense=pyo.maximize
    )

    _solve(m)

    assert [pyo.value(p.customer.delivery[t]) for t in steps] == pytest.approx(
        [4.0] * 3
    )


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_product_task_sets_what_its_resource_must_deliver():
    m = dummy_time_block(3)
    p = m.plant = PlantBlock(time_block=m.time_block)
    p.well = Feed(property_package=m.properties)
    p.clean = Resource(property_package=m.properties)
    p.customer = Product(
        property_package=m.properties, min_demand=6 * pyunits.m**3 / pyunits.hr
    )
    p.a1 = Arc(source=p.well.outlet_a, destination=p.clean.inlet)
    p.a2 = Arc(source=p.clean.outlet, destination=p.customer.inlet_a)
    _expand(m)
    steps = list(m.time_block.time_index)
    m.cost = pyo.Objective(expr=sum(p.well.withdrawal[t] for t in steps))

    _solve(m)

    assert [pyo.value(p.well.withdrawal[t]) for t in steps] == pytest.approx([6.0] * 3)


@pytest.mark.unit
def test_expanding_a_one_sided_balance_warns():
    """Arc expansion checks a resource, so a model built by hand is checked too."""
    m = _one_sided_stream("supply")

    with pytest.warns(FlexResourceWarning, match="nothing taking it"):
        _expand(m)


# --- utilities --------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("resource", "flow", "units"),
    [
        ("electricity", "power", pyunits.kW),
        ("natural_gas", "fuel_volume_flow", pyunits.m**3 / pyunits.hr),
    ],
)
def test_a_utility_holds_its_flow_in_fixed_units(resource, flow, units):
    m = dummy_time_block(2)

    m.node = Resource(property_package=_utility(m, resource))

    assert m.node.utility_name == resource
    member = m.node.inlet.vars[flow]
    assert_units_equivalent(member[next(iter(member))], units)


@pytest.mark.unit
def test_utility_units_are_importable_for_variables_that_connect():
    assert_units_equivalent(UtilityUnits.power, pyunits.kW)
    assert_units_equivalent(UtilityUnits.fuel_volume_flow, pyunits.m**3 / pyunits.hr)


@pytest.mark.unit
def test_a_utility_in_other_units_is_refused():
    m = dummy_time_block(2)

    with pytest.raises(FlexConfigError, match="kW") as excinfo:
        m.power = SimpleUtility(resource="electricity", units="MW")

    assert excinfo.value.field == "units"


@pytest.mark.unit
def test_a_unit_draws_power_through_its_utility_port_in_kw():
    m = dummy_time_block(2)
    m.plant = PlantBlock(time_block=m.time_block)
    pump = _pump(m, "pump")

    port = pump.utility_electricity
    draw = port.vars["power"]
    pump.power_electrical[0].set_value(3.0)

    assert list(port.vars) == ["power"]
    assert pyo.value(draw[None, 0, "Utility"]) == pytest.approx(3.0)
    assert_units_equivalent(draw[None, 0, "Utility"], pyunits.kW)


@pytest.mark.unit
def test_a_unit_draws_fuel_through_a_port_named_for_it():
    m = dummy_time_block(2)
    m.plant = PlantBlock(time_block=m.time_block)
    m.plant.burner = GasBurner()
    m.plant.burner.fuel_usage_natural_gas[1].set_value(2.0)

    draw = m.plant.burner.utility_natural_gas.vars["fuel_volume_flow"]

    assert pyo.value(draw[None, 1, "Utility"]) == pytest.approx(2.0)


@pytest.mark.unit
def test_two_power_variables_on_one_unit_sum_on_its_port():
    m = dummy_time_block(2)
    m.plant = PlantBlock(time_block=m.time_block)
    pump = _pump(m, "pump")
    pump.aux = pyo.Var(m.time_block.time_index, units=pyunits.W, initialize=500.0)
    pump.register_power(pump.aux)
    pump.power_electrical[0].set_value(2.0)

    draw = pump.utility_electricity.vars["power"][None, 0, "Utility"]

    assert pyo.value(draw) == pytest.approx(2.5)


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_pump_imports_what_it_uses_through_the_grid_connection():
    m = _powered_pump(3)
    _expand(m)
    p = m.plant
    steps = list(m.time_block.time_index)
    for t in steps:
        p.product.delivery[t].fix(10.0)
    m.cost = pyo.Objective(expr=sum(p.grid.grid_import[t] for t in steps))

    _solve(m)

    assert pyo.value(p.grid.grid_import[0]) == pytest.approx(0.5 * 10.0)
    assert_units_consistent(m)


@pytest.mark.component
@pytest.mark.needs_highs
def test_solar_and_a_battery_power_a_pump_with_no_grid():
    """Every unit draws from the outlet; a supplier draws a negative amount."""
    m = _water_plant(3, through=False)
    p = m.plant
    pump = _pump(m, "pump")
    p.into_pump = Arc(source=p.line.outlet, destination=pump.inlet)
    p.treated = Resource(property_package=m.properties)
    p.out_of_pump = Arc(source=pump.outlet, destination=p.treated.inlet)
    p.to_product = Arc(source=p.treated.outlet, destination=p.product.inlet_a)
    p.solar = GenericRenewables(capacity=10 * pyunits.kW, capacity_factor=[1, 0, 0])
    p.battery = BatteryModel(
        energy_capacity=20 * pyunits.kWh,
        power_charge_max=10 * pyunits.kW,
        power_discharge_max=10 * pyunits.kW,
        unit_commitment=UnitCommitmentConfig(status=False),
    )
    p.power = Resource(property_package=_utility(m, "electricity"))
    _feeds(m, p.power, pump, p.solar, p.battery)
    _expand(m)
    steps = list(m.time_block.time_index)
    for t in steps:
        p.product.delivery[t].fix(4.0)
    m.zero = pyo.Objective(expr=0)

    _solve(m)

    draws = [pyo.value(pump.power_electrical[t]) for t in steps]
    battery = [pyo.value(p.battery.power_electrical[t]) for t in steps]
    solar = [pyo.value(p.solar.power_electrical[t]) for t in steps]
    assert draws == pytest.approx([2.0] * 3)
    assert [d + b + s for d, b, s in zip(draws, battery, solar, strict=True)] == (
        pytest.approx([0.0] * 3)
    )
    assert battery[1] == pytest.approx(-2.0)


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_gas_connection_imports_exactly_what_a_burner_burns():
    burn = [float(5 + (t % 4)) for t in range(6)]
    m = dummy_time_block(6)
    p = m.plant = PlantBlock(time_block=m.time_block)
    p.burner = GasBurner()
    p.gas = Resource(property_package=_utility(m, "natural_gas"))
    p.gas_main = GasConnection()
    _feeds(m, p.gas, p.burner, p.gas_main)
    _expand(m)
    steps = list(m.time_block.time_index)
    for t in steps:
        p.burner.fuel_usage_natural_gas[t].fix(burn[t])
    m.cost = pyo.Objective(expr=sum(p.gas_main.gas_import[t] for t in steps))

    _solve(m)

    assert [pyo.value(p.gas_main.gas_import[t]) for t in steps] == pytest.approx(burn)


@pytest.mark.unit
def test_a_utility_port_into_a_resources_inlet_is_refused():
    """The port carries a draw, so into an inlet its sign would be lost."""
    m = _powered_pump(2)
    p = m.plant
    p.pump_electricity.deactivate()
    p.wrong = Arc(source=p.pump.utility_electricity, destination=p.power.inlet)

    with pytest.raises(FlexConfigError, match="outlet") as excinfo:
        _quiet_expand(m)

    assert excinfo.value.field == "port"


@pytest.mark.unit
def test_a_utility_port_straight_to_another_unit_is_refused():
    m = dummy_time_block(2)
    m.plant = PlantBlock(time_block=m.time_block)
    first, second = _pump(m, "a"), _pump(m, "b")
    m.plant.wrong = Arc(
        source=first.utility_electricity, destination=second.utility_electricity
    )

    with pytest.raises(FlexConfigError, match="utility port"):
        _expand(m)


@pytest.mark.unit
def test_a_utility_port_on_a_material_stream_is_refused():
    m = _water_plant(2)
    pump = _pump(m, "pump")
    m.plant.wrong = Arc(
        source=m.plant.line.outlet, destination=pump.utility_electricity
    )

    with pytest.raises(FlexConfigError, match="utility port"):
        verify_resources(m)


@pytest.mark.unit
def test_a_material_port_on_a_utility_is_refused():
    m = dummy_time_block(2)
    m.plant = PlantBlock(time_block=m.time_block)
    pump = _pump(m, "pump")
    m.plant.power = Resource(property_package=_utility(m, "electricity"))
    m.plant.wrong = Arc(source=pump.outlet, destination=m.plant.power.inlet)

    with pytest.raises(FlexConfigError, match="material port"):
        verify_resources(m)


@pytest.mark.unit
def test_a_port_for_another_utility_is_refused():
    m = dummy_time_block(2)
    m.plant = PlantBlock(time_block=m.time_block)
    m.plant.burner = GasBurner(fuel_name="diesel")
    m.plant.gas = Resource(property_package=_utility(m, "natural_gas"))
    m.plant.wrong = Arc(
        source=m.plant.gas.outlet, destination=m.plant.burner.utility_diesel
    )

    with pytest.raises(FlexConfigError, match="diesel"):
        verify_resources(m)


@pytest.mark.unit
@pytest.mark.parametrize("task", [Feed, Product])
def test_a_feed_or_product_on_a_utility_is_refused(task):
    """The grid and the gas main connect through a utility port, not a stream port."""
    m = dummy_time_block(2)
    m.plant = PlantBlock(time_block=m.time_block)
    m.plant.grid = task(property_package=_utility(m, "electricity"))
    m.plant.power = Resource(property_package=_utility(m, "electricity"))
    if task is Feed:
        m.plant.wrong = Arc(
            source=m.plant.grid.outlet_a, destination=m.plant.power.inlet
        )
    else:
        m.plant.wrong = Arc(
            source=m.plant.power.outlet, destination=m.plant.grid.inlet_a
        )

    with pytest.raises(FlexConfigError, match="GridConnection") as excinfo:
        verify_resources(m)

    assert excinfo.value.field == "port"


@pytest.mark.unit
def test_an_unconnected_draw_is_refused_and_named():
    m = dummy_time_block(2)
    m.plant = PlantBlock(time_block=m.time_block)
    _pump(m, "pump")

    with pytest.raises(FlexConfigError, match="utility_electricity") as excinfo:
        verify_resources(m)

    assert excinfo.value.value == ["plant.pump"]


@pytest.mark.unit
def test_a_draw_fixed_at_zero_needs_no_connection():
    m = dummy_time_block(2)
    m.plant = PlantBlock(time_block=m.time_block)
    _pump(m, "pump").power_electrical.fix(0.0)

    verify_resources(m, error_type="error")


@pytest.mark.unit
def test_connect_utilities_wires_each_unit_to_its_plants_resource():
    m = dummy_time_block(2)
    m.plant = PlantBlock(time_block=m.time_block)
    pump = _pump(m, "pump")
    m.plant.power = Resource(property_package=_utility(m, "electricity"))
    m.plant.grid = GridConnection()

    arcs = connect_utilities(m.plant)

    assert sorted(arc.local_name for arc in arcs) == [
        "grid_utility_electricity_to_power",
        "pump_utility_electricity_to_power",
    ]
    assert m.plant.pump_utility_electricity_to_power.destination is (
        pump.utility_electricity
    )
    assert connect_utilities(m.plant) == []  # already connected


@pytest.mark.unit
def test_connect_utilities_refuses_two_resources_for_one_utility():
    m = dummy_time_block(2)
    m.plant = PlantBlock(time_block=m.time_block)
    _pump(m, "pump")
    m.plant.east = Resource(property_package=_utility(m, "electricity"))
    m.plant.west = Resource(property_package=_utility(m, "electricity"))

    with pytest.raises(FlexConfigError, match="more than one"):
        connect_utilities(m.plant)


@pytest.mark.unit
def test_connect_utilities_leaves_other_plants_alone():
    m = dummy_time_block(2)
    m.a = PlantBlock(time_block=m.time_block)
    m.b = PlantBlock(time_block=m.time_block)
    m.a.pump = Pump(property_package=m.properties, energy_intensity=INTENSITY)
    m.b.pump = Pump(property_package=m.properties, energy_intensity=INTENSITY)
    m.a.power = Resource(property_package=_utility(m, "electricity"))

    connect_utilities(m.a)
    connect_utilities(m)

    assert m.a.pump.utility_electricity.arcs()
    assert not m.b.pump.utility_electricity.arcs()


@pytest.mark.unit
def test_a_lone_pump_on_an_electricity_resource_warns():
    m = dummy_time_block(2)
    m.plant = PlantBlock(time_block=m.time_block)
    pump = _pump(m, "pump")
    m.plant.power = Resource(property_package=_utility(m, "electricity"))
    _feeds(m, m.plant.power, pump)

    with pytest.warns(FlexResourceWarning, match="GridConnection"):
        verify_resources(m)


@pytest.mark.unit
def test_a_pump_beside_a_battery_needs_no_feed(recwarn):
    m = dummy_time_block(2)
    m.plant = PlantBlock(time_block=m.time_block)
    pump = _pump(m, "pump")
    m.plant.battery = BatteryModel(
        energy_capacity=10 * pyunits.kWh,
        unit_commitment=UnitCommitmentConfig(status=False),
    )
    m.plant.power = Resource(property_package=_utility(m, "electricity"))
    _feeds(m, m.plant.power, pump, m.plant.battery)

    verify_resources(m, error_type="error")


@pytest.mark.unit
def test_graph_shows_a_utilitys_edges_from_its_arcs():
    m = _powered_pump(2)

    graph = resource_graph(m.plant)

    power = graph.resources["plant.power"]
    assert power.kind is ResourceKind.UTILITY
    assert sorted((e.unit.name, e.coeff) for e in power.edges) == [
        ("plant.grid", -1.0),
        ("plant.pump", -1.0),
    ]
    assert "electricity" not in graph.resources
    assert graph.connections(m.plant.grid) == {("plant.power", True)}
    assert graph.connections(m.plant.pump) >= {("plant.power", False)}


# --- shared ports -----------------------------------------------------------


@pytest.mark.unit
def test_a_unit_port_may_take_several_arcs_when_its_flow_sums():
    m = dummy_time_block(2)
    m.plant = PlantBlock(time_block=m.time_block)
    first, second, third = _pump(m, "a"), _pump(m, "b"), _pump(m, "c")
    m.plant.one = Arc(source=first.outlet, destination=third.inlet)
    m.plant.two = Arc(source=second.outlet, destination=third.inlet)

    check_shared_ports(m)
    _expand(m)

    assert len(third.inlet.vars["flow_vol_phase"]) == 2


@pytest.mark.unit
def test_a_port_with_only_equalities_cannot_be_shared():
    m = dummy_time_block(2)
    m.plant = PlantBlock(time_block=m.time_block)
    m.plant.block = pyo.Block()
    m.plant.block.x = pyo.Var(m.time_block.time_index)
    m.plant.block.port = Port()
    m.plant.block.port.add(m.plant.block.x, "x")
    for name in ("p", "q"):
        m.plant.add_component(f"{name}_block", pyo.Block())
        other = m.plant.component(f"{name}_block")
        other.x = pyo.Var(m.time_block.time_index)
        other.port = Port()
        other.port.add(other.x, "x")
        m.plant.add_component(
            f"{name}_arc", Arc(source=m.plant.block.port, destination=other.port)
        )

    with pytest.raises(FlexConfigError, match="summed over arcs"):
        check_shared_ports(m)


# --- holdup -----------------------------------------------------------------

M3 = pyunits.m**3
M3_PER_HR = pyunits.m**3 / pyunits.hr


def _store(holdup, *, supply=4.0, demand=6.0, n=3):
    """A well, a ``pond`` node with a holdup and a customer; dt is 15 min."""
    m = dummy_time_block(n)
    p = m.plant = PlantBlock(time_block=m.time_block)
    p.well = Feed(property_package=m.properties, max_withdrawal=supply * M3_PER_HR)
    p.pond = Resource(property_package=m.properties, holdup=holdup)
    p.customer = Product(property_package=m.properties, min_demand=demand * M3_PER_HR)
    p.a1 = Arc(source=p.well.outlet_a, destination=p.pond.inlet)
    p.a2 = Arc(source=p.pond.outlet, destination=p.customer.inlet_a)
    _expand(m)
    return m, p, list(m.time_block.time_index)


@pytest.mark.unit
def test_a_holdup_replaces_the_strict_balance_with_a_level():
    m, p, steps = _store({"initial": 2 * M3, "upper": 5 * M3})

    assert len(p.pond.balance) == len(steps)
    assert_units_equivalent(p.pond.level[0], M3)
    assert p.pond.capacity.fixed and pyo.value(p.pond.capacity) == 5.0
    assert p.pond.level_init in m.time_block.initial_state_params
    assert p.pond.component("level_end") is None
    assert_units_consistent(p.pond)


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_holdup_covers_demand_the_feed_cannot():
    """2 m3 in store covers 6 m3/hr of demand from a 4 m3/hr well for 3 x 15 min."""
    m, p, steps = _store({"initial": 2 * M3})
    m.cost = pyo.Objective(expr=sum(p.well.withdrawal[t] for t in steps))

    _solve(m)

    # 3 steps x 0.25 hr x 6 m3/hr = 4.5 m3 delivered; 2 m3 from the store.
    assert sum(pyo.value(p.well.withdrawal[t]) for t in steps) == pytest.approx(10.0)
    assert pyo.value(p.pond.level[steps[-1]]) == pytest.approx(0.0)


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_strict_node_cannot_cover_that_demand():
    m, p, steps = _store(None)
    m.cost = pyo.Objective(expr=sum(p.well.withdrawal[t] for t in steps))

    results = get_solver(model=m, prefer="highs").solve(m)

    assert not pyo.check_optimal_termination(results)


@pytest.mark.component
@pytest.mark.needs_highs
@pytest.mark.parametrize("end, last", [("cyclic", 2.0), ("at_least_initial", 2.0)])
def test_a_holdup_end_condition_holds_the_last_level(end, last):
    m, p, steps = _store({"initial": 2 * M3, "end": end}, supply=8.0, demand=3.0)
    m.cost = pyo.Objective(expr=sum(p.well.withdrawal[t] for t in steps))

    _solve(m)

    assert pyo.value(p.pond.level[steps[-1]]) == pytest.approx(last)
    assert sum(pyo.value(p.well.withdrawal[t]) for t in steps) == pytest.approx(9.0)


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_holdup_level_stays_within_its_capacity():
    m, p, steps = _store({"upper": 1 * M3}, supply=8.0, demand=0.0)
    m.fill = pyo.Objective(expr=p.pond.level[steps[-1]], sense=pyo.maximize)

    _solve(m)

    assert max(pyo.value(p.pond.level[t]) for t in steps) == pytest.approx(1.0)


@pytest.mark.component
@pytest.mark.needs_highs
def test_an_unfixed_capacity_is_sized_by_the_solve():
    """With capacity free, the smallest store that meets the demand is chosen."""
    m, p, steps = _store({"initial": 1 * M3, "upper": 10 * M3}, supply=8.0, demand=0.0)
    p.pond.capacity.unfix()
    for t in steps:
        p.customer.delivery[t].fix(0.0)
    p.well.withdrawal[steps[0]].fix(8.0)  # 2 m3 in the first step
    m.size = pyo.Objective(expr=p.pond.capacity)

    _solve(m)

    assert pyo.value(p.pond.capacity) == pytest.approx(3.0)


@pytest.mark.unit
def test_a_plain_number_level_is_in_flow_units_times_hours():
    m, p, _ = _store({"initial": 0.5, "upper": 2.0})

    assert_units_equivalent(p.pond.level_units, M3)
    assert pyo.value(p.pond.level_init) == pytest.approx(0.5)
    assert pyo.value(p.pond.capacity) == pytest.approx(2.0)


@pytest.mark.unit
def test_a_level_in_litres_is_kept_in_litres():
    m, p, _ = _store({"initial": 500 * pyunits.L})

    assert_units_equivalent(p.pond.level[0], pyunits.L)
    assert pyo.value(p.pond.level_init) == pytest.approx(500.0)
    assert_units_consistent(p.pond)


@pytest.mark.unit
@pytest.mark.parametrize(
    "holdup, match",
    [
        ({"initial": 2 * pyunits.kW}, "times a time"),
        ({"size": 1.0}, "unknown keys"),
        ({"end": "periodic"}, "end must be one of"),
        ([1.0], "must be a dict"),
    ],
)
def test_a_bad_holdup_is_refused(holdup, match):
    m = dummy_time_block(2)

    with pytest.raises((FlexConfigError, ValueError), match=match):
        m.node = Resource(property_package=m.properties, holdup=holdup)


@pytest.mark.unit
def test_a_node_with_a_holdup_and_one_side_does_not_warn():
    """A store may fill with nothing taking from it."""
    m = dummy_time_block(2)
    p = m.plant = PlantBlock(time_block=m.time_block)
    p.well = Feed(property_package=m.properties)
    p.pond = Resource(property_package=m.properties, holdup={"upper": 3 * M3})
    p.a1 = Arc(source=p.well.outlet_a, destination=p.pond.inlet)

    with warnings.catch_warnings():
        warnings.simplefilter("error", FlexResourceWarning)
        _expand(m)


@pytest.mark.unit
def test_a_holdup_is_recorded_for_emit():
    m = dummy_time_block(2)

    m.node = Resource(
        property_package=m.properties,
        holdup={"initial": 2 * M3, "upper": 5 * M3, "end": "cyclic"},
    )

    (record,) = m.__dict__["_flex_logic"]
    assert record.fields["holdup"] == {
        "end": "cyclic",
        "initial": {"value": 2.0, "units": "m^3"},
        "lower": {"value": 0.0, "units": "m^3"},
        "upper": {"value": 5.0, "units": "m^3"},
    }


@pytest.mark.unit
def test_a_spec_holdup_builds_and_emits_back():
    holdup = {
        "initial": {"value": 2.0, "units": "m^3"},
        "lower": {"value": 0.5, "units": "m^3"},
        "upper": {"value": 5.0, "units": "m^3"},
        "end": "at_least_initial",
    }
    spec = _process()
    raw = next(e for e in spec["elements"] if e.get("name") == "site.raw")
    raw["holdup"] = holdup

    model = build_model(spec)

    assert model.site.raw.level[0].lb == pytest.approx(0.5)
    assert pyo.value(model.site.raw.capacity) == pytest.approx(5.0)
    emitted = {e.name: e for e in emit_model(model).elements if e.kind == "resource"}
    assert emitted["site.raw"].holdup.model_dump() == {
        **holdup,
        "holding_price": None,
        "throughput_price": None,
    }
    assert emitted["site.treated"].holdup is None


# --- spec path --------------------------------------------------------------

BASE = [
    {
        "kind": "time",
        "start_date": "2025-01-01",
        "end_date": "2025-01-01T05:00",
        "time_step": "1 hr",
    },
    {
        "kind": "property_package",
        "name": "properties",
        "property_class": "SimpleAqueousFlow",
    },
    {"kind": "plant", "name": "site"},
    {
        "kind": "unit",
        "name": "site.well",
        "unit_model_class": "Feed",
        "costing_package": None,
    },
]


def _spec(*elements):
    return {
        "schema_version": SCHEMA_VERSION,
        "name": "m",
        "elements": copy.deepcopy([*BASE, *elements]),
    }


POWER = {
    "kind": "property_package",
    "name": "power",
    "property_class": "SimpleUtility",
    "options": {"resource": "electricity"},
}


@pytest.mark.unit
def test_a_spec_connects_a_unit_to_a_utility_through_its_utility_port():
    spec = _process(
        POWER,
        {"kind": "resource", "name": "site.power", "property_package": "power"},
        {
            "kind": "unit",
            "name": "site.grid",
            "unit_model_class": "GridConnection",
            "property_package": None,
            "costing_package": None,
        },
    )
    pump = next(e for e in spec["elements"] if e.get("name") == "site.pump_a")
    pump["connections"].append({"port": "utility_electricity", "to": "site.power"})

    model = build_model(spec)

    edges = resource_graph(model.site).resources["site.power"].edges
    assert sorted((e.unit.name, e.coeff) for e in edges) == [
        ("site.grid", -1.0),
        ("site.pump_a", -1.0),
    ]
    assert model.site.pump_a_utility_electricity_to_power_expanded is not None
    # the grid named no connection: its plant's one electricity resource got it
    assert model.site.grid_utility_electricity_to_power_expanded is not None


@pytest.mark.unit
def test_a_spec_needs_a_connection_when_a_plant_has_two_resources_for_a_utility():
    spec = _process(
        POWER,
        {"kind": "resource", "name": "site.east", "property_package": "power"},
        {"kind": "resource", "name": "site.west", "property_package": "power"},
    )

    with pytest.raises(FlexConfigError, match="more than one"):
        build_model(spec)


@pytest.mark.unit
def test_a_spec_resource_with_a_balance_type_is_refused():
    with pytest.raises(FlexConfigError, match="balance"):
        build_model(
            _spec(
                {
                    "kind": "resource",
                    "name": "site.raw",
                    "property_package": "properties",
                    "balance": "import",
                }
            )
        )


# --- streams and arcs (kept) ------------------------------------------------


def _expand(m):
    pyo.TransformationFactory("network.expand_arcs").apply_to(m)


def _water_plant(n: int = 4, package=None, through=True):
    """Build a Feed and a Product joined by Arcs through a ``line`` stream node.

    With ``through=False`` the line's outlet is left open, for a unit to go between.
    """
    m = dummy_time_block(n)
    m.plant = PlantBlock(time_block=m.time_block)
    package = package or m.properties
    m.plant.feed = Feed(property_package=package)
    m.plant.product = Product(property_package=package)
    m.plant.line = Resource(property_package=package)
    m.plant.into_line = Arc(
        source=m.plant.feed.outlet_a, destination=m.plant.line.inlet
    )
    if through:
        m.plant.out_of_line = Arc(
            source=m.plant.line.outlet, destination=m.plant.product.inlet_a
        )
    return m


def _pump(m, name):
    """Add a Pump to the plant."""
    m.plant.add_component(
        name, Pump(property_package=m.properties, energy_intensity=INTENSITY)
    )
    return m.plant.find_component(name)


def _unpowered_pump(m, name):
    """Add a Pump whose draw is fixed at zero, so it needs no electricity."""
    pump = _pump(m, name)
    pump.power_electrical.fix(0.0)
    return pump


@pytest.mark.unit
def test_stream_node_conserves_flow_between_its_ports():
    m = _water_plant()
    _expand(m)

    node = m.plant.line
    assert len(node.balance) == 4
    node.inlet_state.flow_vol_phase[0, "Liq"].set_value(4.0)
    node.outlet_state.flow_vol_phase[0, "Liq"].set_value(4.0)
    assert pyo.value(node.balance[0, "Liq"].body) == pytest.approx(0.0)


@pytest.mark.unit
def test_a_port_flow_is_tagged_with_one_rule_on_units_and_nodes():
    m = _water_plant()

    assert m.plant.feed.outlet_a.rule_for(
        "flow_vol_phase"
    ) is m.plant.line.inlet.rule_for("flow_vol_phase")


@pytest.mark.unit
def test_fan_in_and_fan_out_write_no_split_fraction():
    """A split fraction would be bilinear and hold one ratio over the horizon."""
    m = dummy_time_block(3)
    m.plant = PlantBlock(time_block=m.time_block)
    m.plant.node = Resource(property_package=m.properties)
    first, second, third, fourth = (_pump(m, n) for n in ("a", "b", "c", "d"))
    m.plant.a1 = Arc(source=first.outlet, destination=m.plant.node.inlet)
    m.plant.a2 = Arc(source=second.outlet, destination=m.plant.node.inlet)
    m.plant.a3 = Arc(source=m.plant.node.outlet, destination=third.inlet)
    m.plant.a4 = Arc(source=m.plant.node.outlet, destination=fourth.inlet)

    _expand(m)

    names = [v.name for v in m.component_data_objects(pyo.Var)]
    assert not [name for name in names if "splitfrac" in name]
    arc_flows = m.plant.a1_expanded.flow_vol_phase.values()
    assert all(flow.domain is pyo.NonNegativeReals for flow in arc_flows)


@pytest.mark.unit
def test_fan_in_arc_flows_carry_units():
    m = dummy_time_block(3)
    m.plant = PlantBlock(time_block=m.time_block)
    m.plant.node = Resource(property_package=m.properties)
    first, second = _pump(m, "a"), _pump(m, "b")
    m.plant.a1 = Arc(source=first.outlet, destination=m.plant.node.inlet)
    m.plant.a2 = Arc(source=second.outlet, destination=m.plant.node.inlet)

    _expand(m)

    assert_units_consistent(m.plant)


@pytest.mark.unit
def test_a_directed_arc_between_units_writes_the_same_equality():
    m = dummy_time_block(3)
    m.plant = PlantBlock(time_block=m.time_block)
    first, second = _pump(m, "a"), _pump(m, "b")
    m.plant.link = Arc(source=first.outlet, destination=second.inlet)

    _expand(m)

    assert list(m.plant.link_expanded.component_map(pyo.Var)) == []
    assert len(m.plant.link_expanded.flow_vol_phase_equality) == 3


@pytest.mark.unit
def test_an_undirected_arc_between_units_keeps_its_equality():
    """Pyomo's extensive rule alone would write nothing for an undirected arc."""
    m = dummy_time_block(3)
    m.plant = PlantBlock(time_block=m.time_block)
    first, second = _pump(m, "a"), _pump(m, "b")
    m.plant.link = Arc(ports=(first.outlet, second.inlet))

    _expand(m)

    assert len(m.plant.link_expanded.flow_vol_phase_equality) == 3


@pytest.mark.unit
def test_an_undirected_arc_sharing_a_port_with_another_is_refused():
    m = dummy_time_block(3)
    m.plant = PlantBlock(time_block=m.time_block)
    first, second, third = _pump(m, "a"), _pump(m, "b"), _pump(m, "c")
    m.plant.one = Arc(ports=(first.outlet, second.inlet))
    m.plant.two = Arc(source=first.outlet, destination=third.inlet)

    with pytest.raises(FlexConfigError, match="undirected"):
        _expand(m)


@pytest.mark.unit
def test_an_undirected_arc_on_a_node_is_refused():
    m = dummy_time_block(3)
    m.plant = PlantBlock(time_block=m.time_block)
    m.plant.node = Resource(property_package=m.properties)
    first = _pump(m, "a")
    m.plant.one = Arc(ports=(m.plant.node.outlet, first.inlet))

    with pytest.raises(FlexConfigError, match="undirected"):
        _expand(m)


@pytest.mark.unit
def test_an_arc_running_backwards_through_a_node_port_is_refused():
    m = dummy_time_block(3)
    m.plant = PlantBlock(time_block=m.time_block)
    m.plant.node = Resource(property_package=m.properties)
    first = _pump(m, "a")
    m.plant.one = Arc(source=first.outlet, destination=m.plant.node.outlet)

    with pytest.raises(FlexConfigError, match="outlet"):
        _expand(m)


@pytest.mark.unit
def test_a_node_side_with_no_arcs_stays_fixed_at_zero():
    m = dummy_time_block(3)
    m.plant = PlantBlock(time_block=m.time_block)
    m.plant.feed = Feed(property_package=m.properties)
    m.plant.node = Resource(property_package=m.properties)
    m.plant.one = Arc(source=m.plant.feed.outlet_a, destination=m.plant.node.inlet)

    _expand(m)

    node = m.plant.node
    assert all(
        v.fixed and v.value == 0 for v in node.outlet_state.flow_vol_phase.values()
    )
    assert not any(v.fixed for v in node.inlet_state.flow_vol_phase.values())


@pytest.mark.unit
def test_stream_node_needs_a_property_package():
    m = dummy_time_block(3)

    with pytest.raises(FlexConfigError, match="property_package") as excinfo:
        m.node = Resource()

    assert excinfo.value.field == "property_package"


@pytest.mark.unit
def test_an_arc_whose_port_has_different_units_is_refused():
    m = dummy_time_block(3)
    m.pressurized = SimpleAqueousFlow(has_pressure=True)
    m.plant = PlantBlock(time_block=m.time_block)
    m.plant.node = Resource(property_package=m.pressurized)
    feed = Feed(property_package=m.pressurized)
    m.plant.feed = feed
    feed.pressure_kpa = pyo.Var(m.time_block.time_index, units=pyunits.kPa)
    feed.outlet_a.remove("pressure")
    feed.outlet_a.add(feed.pressure_kpa, "pressure")
    m.plant.one = Arc(source=feed.outlet_a, destination=m.plant.node.inlet)

    with pytest.raises(FlexConfigError, match="plant.feed") as excinfo:
        verify_resources(m)

    assert excinfo.value.field == "units"


@pytest.mark.unit
def test_an_arc_whose_port_lacks_a_resource_state_is_refused():
    m = dummy_time_block(3)
    m.pressurized = SimpleAqueousFlow(has_pressure=True)
    m.plant = PlantBlock(time_block=m.time_block)
    m.plant.node = Resource(property_package=m.pressurized)
    m.plant.feed = Feed(property_package=m.properties)
    m.plant.one = Arc(source=m.plant.feed.outlet_a, destination=m.plant.node.inlet)

    with pytest.raises(FlexConfigError, match="pressure") as excinfo:
        verify_resources(m)

    assert excinfo.value.field == "units"


@pytest.mark.unit
def test_an_arc_from_a_unit_on_an_incompatible_package_is_refused():
    m = dummy_time_block(3)
    m.gas = SimpleGasFlow()
    m.plant = PlantBlock(time_block=m.time_block)
    m.plant.node = Resource(property_package=m.properties)
    m.plant.feed = Feed(property_package=m.gas)
    m.plant.one = Arc(source=m.plant.feed.outlet_a, destination=m.plant.node.inlet)

    with pytest.raises(FlexConfigError, match="plant.feed") as excinfo:
        verify_resources(m)

    assert excinfo.value.field == "property_package"


@pytest.mark.unit
def test_a_spec_connecting_a_unit_on_an_incompatible_package_is_refused():
    spec = _process(
        {"kind": "property_package", "name": "gas", "property_class": "SimpleGasFlow"}
    )
    for element in spec["elements"]:
        if element["kind"] == "unit":
            element["property_package"] = "properties"
        if element["kind"] == "resource":
            element["property_package"] = "properties"
    next(e for e in spec["elements"] if e.get("name") == "site.well")[
        "property_package"
    ] = "gas"

    with pytest.raises(FlexConfigError, match="site.well") as excinfo:
        build_model(spec)

    assert excinfo.value.field == "property_package"


@pytest.mark.unit
def test_a_node_gives_its_ports_one_shared_intensive_state():
    m = dummy_time_block(3)
    m.pressurized = SimpleAqueousFlow(has_pressure=True)
    m.plant = PlantBlock(time_block=m.time_block)
    m.plant.node = Resource(property_package=m.pressurized)

    assert len(m.plant.node.pressure_equal) == 3


@pytest.mark.unit
def test_graph_does_not_also_report_a_connected_feeds_total_as_open():
    m = dummy_time_block(3)
    m.plant = PlantBlock(time_block=m.time_block)
    m.plant.feed = Feed(property_package=m.properties)
    m.plant.node = Resource(property_package=m.properties)
    m.plant.into = Arc(source=m.plant.feed.outlet_a, destination=m.plant.node.inlet)

    assert "water" not in resource_graph(m.plant).resources


@pytest.mark.unit
def test_graph_still_reports_arcs_after_expansion():
    m = _water_plant(3)
    first, second = _pump(m, "first"), _pump(m, "second")
    m.plant.link = Arc(source=first.outlet, destination=second.inlet)
    _expand(m)

    graph = resource_graph(m.plant)

    assert graph.resources["plant.link"].kind is ResourceKind.ARC
    assert len(graph.resources["plant.line"].edges) == 2


@pytest.mark.unit
def test_resource_element_on_a_unit_is_refused():
    """The parent can't be a unit."""
    with pytest.raises(FlexConfigError, match="parent"):
        build_model(
            _spec(
                {
                    "kind": "resource",
                    "name": "site.well.water",
                    "property_package": "properties",
                }
            )
        )


def _pump_element(name, intensity, *, into="site.raw", out_to="site.treated"):
    """Return a Pump element connected to two stream nodes."""
    return {
        "kind": "unit",
        "name": name,
        "unit_model_class": "Pump",
        "construction_options": {
            "energy_intensity": {"value": intensity, "units": "kWh/m^3"}
        },
        "costing_package": None,
        "connections": [
            {"port": "inlet", "to": into},
            {"port": "outlet", "to": out_to},
        ],
    }


def _process(*extra):
    """Return a well, one pump and a product joined through two stream nodes."""
    elements = copy.deepcopy(BASE)
    elements[-1]["connections"] = [{"port": "outlet_a", "to": "site.raw"}]
    return {
        "schema_version": SCHEMA_VERSION,
        "name": "m",
        "elements": [
            *elements,
            _pump_element("site.pump_a", 0.5),
            {
                "kind": "unit",
                "name": "site.supply",
                "unit_model_class": "Product",
                "costing_package": None,
                "connections": [{"port": "inlet_a", "to": "site.treated"}],
            },
            {"kind": "resource", "name": "site.raw", "property_package": "properties"},
            {
                "kind": "resource",
                "name": "site.treated",
                "property_package": "properties",
            },
            *extra,
        ],
    }


@pytest.mark.unit
def test_connections_to_a_node_build_arcs_in_the_direction_of_the_port():
    model = build_model(_process())

    graph = resource_graph(model.site)

    assert len(list(model.component_objects(Arc, descend_into=True))) == 4
    assert sorted(
        (e.unit.name, e.coeff) for e in graph.resources["site.raw"].edges
    ) == [
        ("site.pump_a", -1.0),
        ("site.well", 1.0),
    ]
    assert sorted(
        (e.unit.name, e.coeff) for e in graph.resources["site.treated"].edges
    ) == [
        ("site.pump_a", 1.0),
        ("site.supply", -1.0),
    ]


@pytest.mark.unit
def test_a_node_may_sit_at_the_model_root():
    spec = _process()
    for element in spec["elements"]:
        if element["kind"] == "resource":
            element["name"] = element["name"].removeprefix("site.")
        for connection in element.get("connections", []):
            connection["to"] = connection["to"].removeprefix("site.")

    model = build_model(spec)

    assert len(resource_graph(model).resources["raw"].edges) == 2


@pytest.mark.unit
def test_every_member_of_an_indexed_unit_connects_to_the_node():
    spec = _process({"kind": "set", "name": "site.trains", "values": [0, 1]})
    spec["elements"][4] = {
        **_pump_element("site.pump", 0.5),
        "index": "site.trains",
    }

    model = build_model(spec)

    edges = resource_graph(model.site).resources["site.raw"].edges
    assert sorted(e.unit.name for e in edges) == [
        "site.pump[0]",
        "site.pump[1]",
        "site.well",
    ]


@pytest.mark.unit
def test_arcs_to_a_node_emit_as_connections_to_the_node():
    m = _water_plant()

    units = {e.name: e for e in emit_model(m).elements if e.kind == "unit"}

    assert [(c.port, c.to) for c in units["plant.feed"].connections] == [
        ("outlet_a", "plant.line")
    ]
    assert [(c.port, c.to) for c in units["plant.product"].connections] == [
        ("inlet_a", "plant.line")
    ]


def _solve(m):
    results = get_solver(model=m, prefer="highs").solve(m)
    pyo.assert_optimal_termination(results)


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_node_with_supply_and_no_sink_forces_the_flow_to_zero():
    """A resource cannot vanish at a node: no sink means nothing can be supplied."""
    m = dummy_time_block(4)
    m.plant = PlantBlock(time_block=m.time_block)
    m.plant.feed = Feed(property_package=m.properties)
    m.plant.node = Resource(property_package=m.properties)
    m.plant.one = Arc(source=m.plant.feed.outlet_a, destination=m.plant.node.inlet)
    _expand(m)
    steps = list(m.time_block.time_index)
    for t in steps:
        m.plant.feed.withdrawal[t].setub(10.0)
    m.reward = pyo.Objective(
        expr=sum(m.plant.feed.withdrawal[t] for t in steps), sense=pyo.maximize
    )

    _solve(m)

    assert [pyo.value(m.plant.feed.withdrawal[t]) for t in steps] == pytest.approx(
        [0.0] * 4
    )


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_node_with_a_sink_and_no_supply_forces_the_flow_to_zero():
    """A resource cannot appear at a node: no supply means nothing can be drawn."""
    m = dummy_time_block(4)
    m.plant = PlantBlock(time_block=m.time_block)
    m.plant.product = Product(property_package=m.properties)
    m.plant.node = Resource(property_package=m.properties)
    m.plant.one = Arc(source=m.plant.node.outlet, destination=m.plant.product.inlet_a)
    _expand(m)
    steps = list(m.time_block.time_index)
    for t in steps:
        m.plant.product.delivery[t].setub(10.0)
    m.reward = pyo.Objective(
        expr=sum(m.plant.product.delivery[t] for t in steps), sense=pyo.maximize
    )

    _solve(m)

    assert [pyo.value(m.plant.product.delivery[t]) for t in steps] == pytest.approx(
        [0.0] * 4
    )


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_node_passes_its_intensive_state_between_ports():
    m = dummy_time_block(3)
    m.pressurized = SimpleAqueousFlow(has_pressure=True)
    m.plant = PlantBlock(time_block=m.time_block)
    m.plant.feed = Feed(property_package=m.pressurized)
    m.plant.product = Product(property_package=m.pressurized)
    m.plant.node = Resource(property_package=m.pressurized)
    m.plant.one = Arc(source=m.plant.feed.outlet_a, destination=m.plant.node.inlet)
    m.plant.two = Arc(source=m.plant.node.outlet, destination=m.plant.product.inlet_a)
    _expand(m)
    steps = list(m.time_block.time_index)
    for t in steps:
        m.plant.feed.outlet_a_state.pressure[t].fix(250000.0)
        m.plant.feed.withdrawal[t].setlb(0.0)
    m.zero = pyo.Objective(expr=sum(m.plant.feed.withdrawal[t] for t in steps))

    _solve(m)

    assert pyo.value(m.plant.product.inlet_a_state.pressure[1]) == pytest.approx(
        250000.0
    )


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_tank_process_solves_the_same_through_nodes_and_through_arcs():
    """An Arc is a 2-edge resource, so routing through nodes keeps the objective."""
    price = [1.0 + 0.5 * (t % 6) for t in range(24)]
    demand = [10.0 if t % 3 else 25.0 for t in range(24)]

    def solve(connect):
        m = dummy_time_block(24)
        m.plant = PlantBlock(time_block=m.time_block)
        m.plant.feed = Feed(property_package=m.properties)
        m.plant.tank = Tank(
            property_package=m.properties,
            max_volume=80.0 * pyunits.m**3,
            initial_volume=30.0 * pyunits.m**3,
        )
        m.plant.product = Product(property_package=m.properties)
        connect(m)
        _expand(m)
        steps = list(m.time_block.time_index)
        m.demand = pyo.Constraint(
            steps, rule=lambda m, t: m.plant.product.delivery[t] >= demand[t]
        )
        m.cost = pyo.Objective(
            expr=sum(price[t] * m.plant.feed.withdrawal[t] for t in steps)
        )
        _solve(m)
        return pyo.value(m.cost)

    def with_arcs(m):
        m.plant.into_tank = Arc(
            source=m.plant.feed.outlet_a, destination=m.plant.tank.inlet
        )
        m.plant.out_of_tank = Arc(
            source=m.plant.tank.outlet, destination=m.plant.product.inlet_a
        )

    def with_nodes(m):
        p = m.plant
        p.raw = Resource(property_package=m.properties)
        p.stored = Resource(property_package=m.properties)
        p.a1 = Arc(source=p.feed.outlet_a, destination=p.raw.inlet)
        p.a2 = Arc(source=p.raw.outlet, destination=p.tank.inlet)
        p.a3 = Arc(source=p.tank.outlet, destination=p.stored.inlet)
        p.a4 = Arc(source=p.stored.outlet, destination=p.product.inlet_a)

    assert solve(with_nodes) == pytest.approx(solve(with_arcs))


@pytest.mark.component
@pytest.mark.needs_highs
def test_parallel_pumps_between_nodes_can_change_their_split_every_step():
    """One split fraction over the horizon would make these limits infeasible."""
    m = dummy_time_block(4)
    p = m.plant = PlantBlock(time_block=m.time_block)
    p.feed = Feed(property_package=m.properties)
    p.product = Product(property_package=m.properties)
    p.raw = Resource(property_package=m.properties)
    p.treated = Resource(property_package=m.properties)
    first, second = _pump(m, "a"), _pump(m, "b")
    p.a1 = Arc(source=p.feed.outlet_a, destination=p.raw.inlet)
    p.a2 = Arc(source=p.raw.outlet, destination=first.inlet)
    p.a3 = Arc(source=p.raw.outlet, destination=second.inlet)
    p.a4 = Arc(source=first.outlet, destination=p.treated.inlet)
    p.a5 = Arc(source=second.outlet, destination=p.treated.inlet)
    p.a6 = Arc(source=p.treated.outlet, destination=p.product.inlet_a)
    _expand(m)
    steps = list(m.time_block.time_index)
    for t in steps:
        p.product.delivery[t].fix(12.0)
        first.flow_out[t].setub(10.0 if t % 2 else 2.0)
        second.flow_out[t].setub(2.0 if t % 2 else 10.0)
    m.zero = pyo.Objective(expr=sum(p.feed.withdrawal[t] for t in steps))

    _solve(m)

    assert [pyo.value(first.flow_out[t]) for t in steps] == pytest.approx(
        [2.0, 10.0, 2.0, 10.0]
    )


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_candidate_unit_joins_by_connecting_with_no_other_element_edited():
    """Adding a cheaper pump to the spec reroutes the flow through it alone."""

    def solve(*extra):
        model = build_model(_process(*extra))
        steps = list(model.time_block.time_index)
        pumps = [model.site.pump_a]
        if extra:
            pumps.append(model.site.pump_b)
        for t in steps:
            model.site.supply.delivery[t].fix(10.0)
            for pump in pumps:
                pump.flow_in[t].setlb(0.0)
                pump.flow_out[t].setlb(0.0)
        model.cost = pyo.Objective(
            expr=sum(p.power_electrical[t] for p in pumps for t in steps)
        )
        _solve(model)
        return model, pumps

    _, (only_a,) = solve()
    model, (pump_a, pump_b) = solve(_pump_element("site.pump_b", 0.3))

    assert pyo.value(only_a.flow_out[0]) == pytest.approx(10.0)
    assert pyo.value(pump_a.flow_out[0]) == pytest.approx(0.0)
    assert pyo.value(pump_b.flow_out[0]) == pytest.approx(10.0)
    assert pyo.value(model.cost) == pytest.approx(0.3 * 10.0 * 5)


@pytest.mark.component
@pytest.mark.needs_ipopt
def test_ipopt_on_a_closed_recycle_lands_where_its_start_takes_it():
    """Equal counts of rows and variables let IPOPT stop without minimizing."""

    def solve(start):
        m = dummy_time_block(4)
        p = m.plant = PlantBlock(time_block=m.time_block)
        first, second = _pump(m, "a"), _pump(m, "b")
        p.ab = Resource(property_package=m.properties)
        p.ba = Resource(property_package=m.properties)
        p.a1 = Arc(source=first.outlet, destination=p.ab.inlet)
        p.a2 = Arc(source=p.ab.outlet, destination=second.inlet)
        p.a3 = Arc(source=second.outlet, destination=p.ba.inlet)
        p.a4 = Arc(source=p.ba.outlet, destination=first.inlet)
        _expand(m)
        if start is not None:
            for var in m.component_data_objects(pyo.Var):
                if "flow" in var.name and not var.fixed:
                    var.set_value(start)
        target = 5 * pyunits.m**3 / pyunits.hr
        steps = list(m.time_block.time_index)
        m.fit = pyo.Objective(expr=sum((first.flow_in[t] - target) ** 2 for t in steps))
        pyo.assert_optimal_termination(get_solver(model=m, prefer="ipopt").solve(m))
        return pyo.value(second.flow_out[0])

    # IPOPT stops once its scaled error is 0 (here 4.977 at 5.8e-3 dual
    # infeasibility), so the default start lands near, not on, the optimum.
    assert solve(None) == pytest.approx(5.0, abs=0.1)
    assert solve(1000.0) != pytest.approx(5.0, abs=1.0)


@pytest.mark.unit
@pytest.mark.parametrize("side", ["supply", "consume"])
def test_verify_warns_when_a_stream_has_arcs_on_one_side(side):
    m = dummy_time_block(2)
    m.plant = PlantBlock(time_block=m.time_block)
    m.plant.node = Resource(property_package=m.properties)
    pump = _unpowered_pump(m, "pump")
    if side == "supply":
        m.plant.one = Arc(source=pump.outlet, destination=m.plant.node.inlet)
    else:
        m.plant.one = Arc(source=m.plant.node.outlet, destination=pump.inlet)

    with pytest.warns(FlexResourceWarning, match="plant.node"):
        verify_resources(m)


@pytest.mark.unit
def test_a_second_expansion_on_a_node_is_refused():
    """The first equality would survive beside the new arc's and force them equal."""
    m = _water_plant(2)
    _expand(m)
    m.plant.feed_2 = Feed(property_package=m.properties)
    m.plant.second = Arc(source=m.plant.feed_2.outlet_a, destination=m.plant.line.inlet)

    with pytest.raises(FlexConfigError, match="expanded"):
        _expand(m)


@pytest.mark.unit
def test_an_arc_to_a_deactivated_unit_is_refused():
    m = dummy_time_block(2)
    p = m.plant = PlantBlock(time_block=m.time_block)
    p.node = Resource(property_package=m.properties)
    first, second = _pump(m, "a"), _pump(m, "b")
    p.one = Arc(source=first.outlet, destination=p.node.inlet)
    p.two = Arc(source=second.outlet, destination=p.node.inlet)
    p.three = Arc(source=p.node.outlet, destination=_pump(m, "c").inlet)
    _expand(m)
    second.deactivate()

    with pytest.raises(FlexConfigError, match="plant.b") as excinfo:
        verify_resources(m)

    assert excinfo.value.field == "port"


@pytest.mark.component
@pytest.mark.needs_highs
def test_fixing_a_candidates_flow_to_zero_switches_it_off():
    m = dummy_time_block(2)
    p = m.plant = PlantBlock(time_block=m.time_block)
    p.feed = Feed(property_package=m.properties)
    p.product = Product(property_package=m.properties)
    p.raw = Resource(property_package=m.properties)
    p.treated = Resource(property_package=m.properties)
    first, second = _pump(m, "a"), _pump(m, "b")
    p.a1 = Arc(source=p.feed.outlet_a, destination=p.raw.inlet)
    p.a2 = Arc(source=p.raw.outlet, destination=first.inlet)
    p.a3 = Arc(source=p.raw.outlet, destination=second.inlet)
    p.a4 = Arc(source=first.outlet, destination=p.treated.inlet)
    p.a5 = Arc(source=second.outlet, destination=p.treated.inlet)
    p.a6 = Arc(source=p.treated.outlet, destination=p.product.inlet_a)
    _expand(m)
    steps = list(m.time_block.time_index)
    for t in steps:
        second.flow_in[t].fix(0.0)
        p.product.delivery[t].fix(10.0)
        p.feed.withdrawal[t].setlb(0.0)
    m.cost = pyo.Objective(expr=sum(p.feed.withdrawal[t] for t in steps))

    _solve(m)

    assert pyo.value(p.feed.withdrawal[0]) == pytest.approx(10.0)
    assert pyo.value(first.flow_out[0]) == pytest.approx(10.0)


@pytest.mark.unit
def test_verify_checks_the_package_a_port_actually_uses():
    """A unit with several packages has no single config.property_package."""
    m = dummy_time_block(2)
    m.plant = PlantBlock(time_block=m.time_block)
    m.plant.node = Resource(property_package=m.properties)
    m.plant.unit = Pump(property_package=m.properties, energy_intensity=INTENSITY)
    m.plant.unit.config.property_package = None
    m.plant.unit.power_electrical.fix(0.0)
    m.plant.one = Arc(source=m.plant.unit.outlet, destination=m.plant.node.inlet)
    m.plant.two = Arc(
        source=m.plant.node.outlet, destination=_unpowered_pump(m, "b").inlet
    )

    verify_resources(m)


@pytest.mark.unit
def test_an_arc_from_a_plain_block_is_refused_clearly():
    m = dummy_time_block(2)
    m.plant = PlantBlock(time_block=m.time_block)
    m.plant.node = Resource(property_package=m.properties)
    m.plant.raw_block = pyo.Block()
    m.plant.raw_block.flow = pyo.Var()
    m.plant.raw_block.out = Port()
    m.plant.raw_block.out.add(m.plant.raw_block.flow, "flow_vol_phase")
    m.plant.one = Arc(source=m.plant.raw_block.out, destination=m.plant.node.inlet)

    with pytest.raises(FlexConfigError, match="raw_block") as excinfo:
        verify_resources(m)

    assert excinfo.value.field == "property_package"


@pytest.mark.unit
def test_a_node_flow_fixed_before_expansion_is_refused():
    """Opening a side would otherwise quietly drop the fix."""
    m = _water_plant(2)
    m.plant.line.inlet_state.flow_vol_phase[0, "Liq"].fix(5.0)

    with pytest.raises(FlexConfigError, match="before") as excinfo:
        _expand(m)

    assert excinfo.value.field == "port"


@pytest.mark.unit
def test_an_indexed_resource_is_refused():
    m = dummy_time_block(2)
    m.s = pyo.Set(initialize=[0, 1])

    with pytest.raises(FlexConfigError, match="indexed") as excinfo:
        m.node = Resource(m.s, property_package=m.properties)

    assert excinfo.value.field == "property_package"


@pytest.mark.unit
def test_an_arc_to_a_node_over_its_own_index_cannot_be_emitted():
    m = _water_plant(2)
    m.s = pyo.Set(initialize=[0])
    m.plant.pump = Pump(property_package=m.properties, energy_intensity=INTENSITY)
    m.plant.indexed = Arc(
        m.s,
        rule=lambda b, i: {"source": b.line.outlet, "destination": b.pump.inlet},
    )

    with pytest.raises(FlexConfigError, match="plant.indexed"):
        emit_model(m, check=False)


@pytest.mark.unit
def test_graph_edges_on_a_shared_port_are_the_arc_flows():
    m = dummy_time_block(2)
    p = m.plant = PlantBlock(time_block=m.time_block)
    p.node = Resource(property_package=m.properties)
    first, second = _pump(m, "a"), _pump(m, "b")
    p.one = Arc(source=first.outlet, destination=p.node.inlet)
    p.two = Arc(source=second.outlet, destination=p.node.inlet)

    before = resource_graph(p).resources["plant.node"].edges
    _expand(m)
    after = resource_graph(p).resources["plant.node"].edges

    assert [edge.var for edge in before] == [None, None]
    assert after[0].var is p.one_expanded.flow_vol_phase
    assert after[1].var is p.two_expanded.flow_vol_phase


@pytest.mark.unit
def test_graph_of_a_plant_shows_a_node_outside_it_that_its_units_reach():
    m = dummy_time_block(2)
    m.plant = PlantBlock(time_block=m.time_block)
    m.raw = Resource(property_package=m.properties)
    pump = _pump(m, "pump")
    m.one = Arc(source=m.raw.outlet, destination=pump.inlet)

    graph = resource_graph(m.plant)

    assert graph.resources["raw"].kind is ResourceKind.STREAM
    assert [edge.unit for edge in graph.resources["raw"].edges] == [pump]


def _one_sided_stream(side):
    """Return a plant whose stream has arcs only on the given side."""
    m = dummy_time_block(2)
    m.plant = PlantBlock(time_block=m.time_block)
    m.plant.node = Resource(property_package=m.properties)
    pump = _unpowered_pump(m, "pump")
    if side == "supply":
        m.plant.one = Arc(source=pump.outlet, destination=m.plant.node.inlet)
    else:
        m.plant.one = Arc(source=m.plant.node.outlet, destination=pump.inlet)
    return m


ONE_SIDED = [
    pytest.param(
        lambda: _one_sided_stream("supply"), "nothing taking it", id="stream_in"
    ),
    pytest.param(
        lambda: _one_sided_stream("consume"), "nothing supplying it", id="stream_out"
    ),
]


@pytest.mark.unit
@pytest.mark.parametrize(("build", "missing"), ONE_SIDED)
def test_a_one_sided_balance_raises_on_error_and_names_what_is_missing(build, missing):
    with pytest.raises(FlexConfigError, match=missing):
        verify_resources(build(), error_type="error")


@pytest.mark.unit
@pytest.mark.parametrize(("build", "missing"), ONE_SIDED)
def test_a_one_sided_balance_warns_by_default(build, missing):
    with pytest.warns(FlexResourceWarning, match=missing):
        verify_resources(build())


@pytest.mark.unit
def test_error_type_accepts_its_enum():
    with pytest.raises(FlexConfigError, match="nothing supplying it"):
        verify_resources(_one_sided_stream("consume"), error_type=ErrorType.ERROR)


@pytest.mark.unit
def test_an_unknown_error_type_is_refused():
    with pytest.raises(FlexConfigError, match="error_type") as excinfo:
        verify_resources(_water_plant(2), error_type="ignore")

    assert excinfo.value.field == "error_type"


@pytest.mark.unit
def test_a_stream_with_no_arcs_neither_warns_nor_raises(recwarn):
    m = dummy_time_block(2)
    m.node = Resource(property_package=m.properties)

    verify_resources(m, error_type="error")

    assert not recwarn.list
