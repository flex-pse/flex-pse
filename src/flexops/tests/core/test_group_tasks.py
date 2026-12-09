"""direct_arcs and group_tasks: grouping directly connected units into tasks."""

import pyomo.environ as pyo
import pytest
from pyomo.environ import units as pyunits
from pyomo.network import Arc

from flexcore.exceptions import FlexConfigError
from flexcore.solvers import get_solver
from flexops import (
    FlexCosting,
    NetworkBlock,
    PlantBlock,
    Resource,
    SimpleUtility,
    Task,
    build_model,
    connect_utilities,
    direct_arcs,
    emit_model,
    group_tasks,
    validate_rtn,
)
from flexops.core.compare import assert_models_equivalent
from flexops.core.task_block import TaskData, task_of
from flexops.costing.opex import currency_units
from flexops.testing import dummy_time_block
from flexops.tests.core.test_assembler import network_spec
from flexops.tests.core.test_tasks import INTENSITY, _pump
from flexops.tests.fixtures.utility_units import add_grid
from flexops.unit_models import Feed, Product, Pump, Tank

DEMO = "src/flexops/tests/fixtures/plant_config_demo.json"


def _chain():
    """Return Feed -> pump -> tank -> Product on one plant, all joined directly."""
    m = dummy_time_block(2)
    p = m.plant = PlantBlock(time_block=m.time_block)
    p.feed = Feed(property_package=m.properties)
    pump = _pump(m, p, "pump")
    p.tank = Tank(property_package=m.properties)
    p.sink = Product(property_package=m.properties)
    p.a1 = Arc(source=p.feed.outlet_a, destination=pump.inlet)
    p.a2 = Arc(source=pump.outlet, destination=p.tank.inlet)
    p.a3 = Arc(source=p.tank.outlet, destination=p.sink.inlet_a)
    return m


def _pure_rtn():
    m = dummy_time_block(2)
    p = m.plant = PlantBlock(time_block=m.time_block)
    p.node = Resource(property_package=m.properties)
    p.feed = Feed(property_package=m.properties)
    p.sink = Product(property_package=m.properties)
    p.a1 = Arc(source=p.feed.outlet_a, destination=p.node.inlet)
    p.a2 = Arc(source=p.node.outlet, destination=p.sink.inlet_a)
    return m


def _tasks(model):
    """Return every Task under ``model``."""
    return [
        b
        for b in model.component_data_objects(pyo.Block, descend_into=True)
        if isinstance(b, TaskData)
    ]


def _names(groups):
    return [[a.name for a in group] for group in groups]


# --- direct_arcs ---------------------------------------------------------------


@pytest.mark.unit
def test_direct_arcs_is_empty_for_a_pure_rtn():
    assert direct_arcs(_pure_rtn()) == []


@pytest.mark.unit
def test_direct_arcs_groups_a_chain_into_one_group():
    assert _names(direct_arcs(_chain())) == [["plant.a1", "plant.a2", "plant.a3"]]


@pytest.mark.unit
def test_direct_arcs_gives_two_groups_for_two_separate_pairs():
    m = dummy_time_block(2)
    p = m.plant = PlantBlock(time_block=m.time_block)
    a, b, c, d = (_pump(m, p, name) for name in "abcd")
    p.ab = Arc(source=a.outlet, destination=b.inlet)
    p.cd = Arc(source=c.outlet, destination=d.inlet)

    assert _names(direct_arcs(m)) == [["plant.ab"], ["plant.cd"]]


@pytest.mark.unit
def test_direct_arcs_leaves_out_arcs_inside_one_task():
    m = _chain()
    p = m.plant
    p.train = Task(units=[p.pump, p.tank])

    assert _names(direct_arcs(m)) == [["plant.a1"], ["plant.a3"]]


@pytest.mark.unit
def test_direct_arcs_joins_a_fan_in_into_one_group():
    m = _chain()
    p = m.plant
    p.feed2 = Feed(property_package=m.properties)
    p.fan = Arc(source=p.feed2.outlet_a, destination=p.pump.inlet)

    groups = _names(direct_arcs(m))

    assert len(groups) == 1
    assert "plant.fan" in groups[0] and "plant.a1" in groups[0]


# --- group_tasks ---------------------------------------------------------------


@pytest.mark.unit
def test_group_tasks_names_the_task_after_the_sorted_units_and_changes_nothing():
    m = _chain()
    p = m.plant
    arcs = {a.name: (a.source, a.destination) for a in m.component_data_objects(Arc)}

    (task,) = group_tasks(m)

    assert task.name == "plant.feed_pump_sink_tank"
    assert [u.name for u in task.units] == [
        "plant.feed",
        "plant.pump",
        "plant.sink",
        "plant.tank",
    ]
    assert task.parent_block() is p
    assert arcs == {
        a.name: (a.source, a.destination) for a in m.component_data_objects(Arc)
    }
    assert m.rtn_validated is True
    validate_rtn(m)


@pytest.mark.unit
def test_a_unit_already_in_a_task_pulls_the_others_into_it():
    m = _chain()
    p = m.plant
    p.train = Task(units=[p.pump, p.tank])

    tasks = group_tasks(m)

    task = p.train
    assert tasks == [p.train]
    assert {u.name for u in task.units} == {
        "plant.pump",
        "plant.tank",
        "plant.feed",
        "plant.sink",
    }
    assert task_of(p.feed) is p.train
    assert list(_tasks(m)) == [p.train]


def _two_plants():
    """Two plants of a network, each a pump, joined by a network-level arc."""
    m = dummy_time_block(2)
    m.net = NetworkBlock(time_block=m.time_block)
    m.net.a = PlantBlock(time_block=m.time_block)
    m.net.b = PlantBlock(time_block=m.time_block)
    first, second = _pump(m, m.net.a, "pump"), _pump(m, m.net.b, "pump")
    m.net.link = Arc(source=first.outlet, destination=second.inlet)
    return m


@pytest.mark.unit
def test_group_tasks_refuses_a_group_across_two_plants_before_changing_anything():
    m = _two_plants()

    with pytest.raises(FlexConfigError, match="one plant") as excinfo:
        group_tasks(m)

    assert excinfo.value.field == "arc"
    assert not list(_tasks(m))


@pytest.mark.unit
def test_group_tasks_refuses_a_group_joining_two_existing_tasks_first():
    m = dummy_time_block(2)
    p = m.plant = PlantBlock(time_block=m.time_block)
    a, b = _pump(m, p, "a"), _pump(m, p, "b")
    c, d = _pump(m, p, "c"), _pump(m, p, "d")
    p.t1 = Task(units=[a, b])
    p.t2 = Task(units=[c, d])
    p.cross = Arc(source=b.outlet, destination=c.inlet)
    e, f = _pump(m, p, "e"), _pump(m, p, "f")
    p.fresh = Arc(source=e.outlet, destination=f.inlet)

    with pytest.raises(FlexConfigError, match="different tasks"):
        group_tasks(m)

    assert {t.name for t in _tasks(m)} == {
        "plant.t1",
        "plant.t2",
    }


@pytest.mark.unit
def test_group_tasks_adds_an_underscore_on_a_name_clash():
    m = dummy_time_block(2)
    p = m.plant = PlantBlock(time_block=m.time_block)
    a, b = _pump(m, p, "a"), _pump(m, p, "b")
    p.link = Arc(source=a.outlet, destination=b.inlet)
    p.a_b = Tank(property_package=m.properties)

    (task,) = group_tasks(m)

    assert task.local_name == "a_b_"


def _tank_pump_model():
    """Tank -> pump on one plant, powered by add_grid, priced by a plain objective."""
    m = dummy_time_block(3)
    m.power_price = [0.1, 0.3, 0.2]
    p = m.plant = PlantBlock(time_block=m.time_block)
    p.well = Feed(property_package=m.properties)
    p.tank = Tank(
        property_package=m.properties,
        max_volume=10 * pyunits.m**3,
        initial_volume=5 * pyunits.m**3,
    )
    p.pump = _pump(m, p, "pump")
    p.sink = Product(property_package=m.properties)
    p.in_tank = Arc(source=p.well.outlet_a, destination=p.tank.inlet)
    p.t_to_p = Arc(source=p.tank.outlet, destination=p.pump.inlet)
    p.out = Arc(source=p.pump.outlet, destination=p.sink.inlet_a)
    return m


def _solve(m):
    grid = add_grid(m.plant)
    steps = list(m.time_block.time_index)
    for t in steps:
        m.plant.sink.inlet_a_state.flow_vol_phase[t, "Liq"].fix(2.0)
    m.cost = pyo.Objective(
        expr=sum(m.power_price[t] * grid.net_import[t] for t in steps)
    )
    results = get_solver(model=m, prefer="highs").solve(m)
    pyo.assert_optimal_termination(results)
    return pyo.value(m.cost)


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_grouped_model_solves_to_the_same_objective():
    plain = _solve(_tank_pump_model())
    grouped_model = _tank_pump_model()
    group_tasks(grouped_model)

    assert _solve(grouped_model) == pytest.approx(plain, rel=1e-6)


# --- build_model and emit ----------------------------------------------------


@pytest.mark.unit
def test_build_model_with_rtn_and_no_task_element_raises():
    with pytest.raises(FlexConfigError, match="no task element") as excinfo:
        build_model(DEMO, rtn=True)

    assert excinfo.value.field == "rtn"


@pytest.mark.unit
def test_build_model_without_rtn_makes_no_task():
    m = build_model(DEMO)

    assert not list(_tasks(m))
    assert getattr(m, "rtn_validated", False) is False


@pytest.mark.unit
def test_an_emitted_grouped_model_rebuilds_the_same_task():
    m = build_model(DEMO)
    group_tasks(m)

    spec = emit_model(m)
    rebuilt = build_model(spec)

    assert [e.name for e in spec.elements if e.kind == "task"] == [
        "demo.surrogate_tank"
    ]
    assert [u.name for u in rebuilt.demo.surrogate_tank.units] == [
        "demo.surrogate",
        "demo.tank",
    ]
    assert_models_equivalent(m, rebuilt)


@pytest.mark.unit
def test_a_task_from_an_indexed_member_has_a_plain_name():
    m = dummy_time_block(2)
    p = m.plant = PlantBlock(time_block=m.time_block)
    p.pumps = Pump([1, 2], property_package=m.properties, energy_intensity=INTENSITY)
    p.tank = Tank(property_package=m.properties)
    p.link = Arc(source=p.pumps[1].outlet, destination=p.tank.inlet)

    (task,) = group_tasks(m)

    assert task.local_name == "pumps_1_tank"
    assert p.pumps_1_tank is task


@pytest.mark.unit
def test_a_task_refuses_a_resource():
    m = _pure_rtn()

    with pytest.raises(FlexConfigError, match="isn't a unit"):
        m.plant.group = Task(units=[m.plant.node, m.plant.feed])


@pytest.mark.unit
def test_connect_utilities_leaves_members_wired_by_hand_alone():
    m = dummy_time_block(2)
    p = m.plant = PlantBlock(time_block=m.time_block)
    p.pumps = Pump([1, 2], property_package=m.properties, energy_intensity=INTENSITY)
    m.power = SimpleUtility(resource="electricity")
    p.east = Resource(property_package=m.power)
    p.hand = Arc(source=p.east.outlet, destination=p.pumps[1].utility_electricity)

    connect_utilities(p)

    assert len(p.pumps[1].utility_electricity.arcs()) == 1
    assert len(p.pumps[2].utility_electricity.arcs()) == 1
    (arc,) = p.pumps[2].utility_electricity.arcs()
    assert arc.source is p.east.outlet


@pytest.mark.unit
def test_group_tasks_refuses_a_unit_on_no_plant_and_builds_no_task():
    m = _chain()
    stray = _pump(m, m, "stray")
    m.plant.link = Arc(source=stray.outlet, destination=m.plant.feed.outlet_a)

    with pytest.raises(FlexConfigError, match="one plant") as excinfo:
        group_tasks(m)

    assert excinfo.value.field == "arc"
    assert not _tasks(m)


@pytest.mark.unit
def test_group_tasks_validates_after_grouping_and_keeps_the_task():
    m = dummy_time_block(2)
    p = m.plant = PlantBlock(time_block=m.time_block)
    p.feed = Feed(property_package=m.properties, resource_name="water")
    pump = _pump(m, p, "pump")
    p.link = Arc(source=p.feed.outlet_a, destination=pump.inlet)

    with pytest.raises(FlexConfigError, match="resource_name") as excinfo:
        group_tasks(m)

    assert excinfo.value.field == "rtn"
    assert len(_tasks(m)) == 1


@pytest.mark.unit
def test_build_model_with_rtn_on_a_task_free_spec_raises(tmp_path):
    with pytest.raises(FlexConfigError, match="no task element"):
        build_model(network_spec(tmp_path), rtn=True)


@pytest.mark.unit
def test_cost_process_accepts_an_ungrouped_direct_arc():
    m = _tank_pump_model()
    m.costing = FlexCosting(
        time_block=m.time_block,
        energy_prices={"electrical": 0.1 * currency_units() / pyunits.kWh},
    )
    add_grid(m.plant)

    m.costing.cost_process()
