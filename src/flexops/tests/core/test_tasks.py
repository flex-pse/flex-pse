"""Tasks: units grouped behind their resource connections, and the pure RTN check."""

import pyomo.environ as pyo
import pytest
from pyomo.environ import units as pyunits
from pyomo.network import Arc

from flexcore.config.io import load_spec
from flexcore.config.spec import SCHEMA_VERSION
from flexcore.exceptions import FlexConfigError
from flexcore.solvers import get_solver
from flexops import (
    NetworkBlock,
    PlantBlock,
    Resource,
    Task,
    add_task_ports,
    build_model,
    emit_model,
    resource_graph,
    validate_rtn,
)
from flexops.core.compare import assert_models_equivalent
from flexops.core.task_block import task_of
from flexops.testing import dummy_time_block
from flexops.tests.fixtures.utility_units import add_grid
from flexops.unit_models import Feed, Product, Pump

INTENSITY = 0.5 * pyunits.kWh / pyunits.m**3


def graph_supplies(graph, task, resource):
    """Return whether ``task`` supplies ``resource``, or None if it isn't linked."""
    sides = {supplies for name, supplies in graph.connections(task) if name == resource}
    return next(iter(sides)) if len(sides) == 1 else None


def _pump(m, block, name):
    """Add a Pump to a block and return it."""
    block.add_component(
        name, Pump(property_package=m.properties, energy_intensity=INTENSITY)
    )
    return block.find_component(name)


def _plant(n: int = 2):
    """Return a plant with raw and treated water, a Feed task and a Product task.

    The resources balance strictly; the Feed supplies ``raw`` and the Product takes
    ``treated``, so a task between them has both sides.
    """
    m = dummy_time_block(n)
    p = m.plant = PlantBlock(time_block=m.time_block)
    p.raw = Resource(property_package=m.properties)
    p.treated = Resource(property_package=m.properties)
    p.well = Feed(property_package=m.properties)
    p.sink = Product(property_package=m.properties)
    p.from_well = Arc(source=p.well.outlet_a, destination=p.raw.inlet)
    p.to_sink = Arc(source=p.treated.outlet, destination=p.sink.inlet_a)
    return m


def _two_unit_task(m, name):
    """Add two pumps in series between ``raw`` and ``treated``, grouped in a Task."""
    p = m.plant
    first, second = _pump(m, p, f"{name}_first"), _pump(m, p, f"{name}_second")
    p.add_component(f"{name}_link", Arc(source=first.outlet, destination=second.inlet))
    p.add_component(f"{name}_in", Arc(source=p.raw.outlet, destination=first.inlet))
    p.add_component(
        f"{name}_out", Arc(source=second.outlet, destination=p.treated.inlet)
    )
    p.add_component(name, Task(units=[first, second]))
    return p.find_component(name)


def _one_unit_task(m, name):
    """Add one bare pump between ``raw`` and ``treated``, serving as a task."""
    p = m.plant
    pump = _pump(m, p, name)
    p.add_component(f"{name}_in", Arc(source=p.raw.outlet, destination=pump.inlet))
    p.add_component(f"{name}_out", Arc(source=pump.outlet, destination=p.treated.inlet))
    return pump


def _nested_task(m, name):
    """Add two pumps built on a Task in series between ``raw`` and ``treated``."""
    p = m.plant
    p.add_component(name, Task())
    task = p.find_component(name)
    for unit in ("first", "second"):
        _pump(m, task, unit)
    task.link = Arc(source=task.first.outlet, destination=task.second.inlet)
    p.add_component(
        f"{name}_in", Arc(source=p.raw.outlet, destination=task.first.inlet)
    )
    p.add_component(
        f"{name}_out", Arc(source=task.second.outlet, destination=p.treated.inlet)
    )
    return task


# --- the task block ---------------------------------------------------------


@pytest.mark.unit
def test_a_task_names_its_units_without_renaming_them():
    m = _plant()
    task = _two_unit_task(m, "task")

    assert [u.name for u in task.units] == ["plant.task_first", "plant.task_second"]
    assert task_of(m.plant.task_first) is task
    assert task_of(m.plant.task_second.inlet_state) is task
    assert task_of(m.plant.well) is m.plant.well


@pytest.mark.unit
@pytest.mark.parametrize("parent", ["root", "network", "task"])
def test_a_task_must_sit_directly_on_a_plant(parent):
    m = _plant()
    m.plant.task = Task()
    m.net = NetworkBlock(time_block=m.time_block)
    block = {"root": m, "network": m.net, "task": m.plant.task}[parent]

    with pytest.raises(FlexConfigError, match="PlantBlock") as excinfo:
        block.inner = Task()

    assert excinfo.value.field == "parent"


@pytest.mark.unit
def test_a_tasks_unit_must_be_on_its_plant():
    m = _plant()
    m.other = PlantBlock(time_block=m.time_block)
    stray = _pump(m, m.other, "stray")

    with pytest.raises(FlexConfigError, match="but its unit") as excinfo:
        m.plant.task = Task(units=[stray])

    assert excinfo.value.field == "units"


@pytest.mark.unit
def test_a_unit_cannot_be_in_two_tasks():
    m = _plant()
    task = _two_unit_task(m, "task")

    with pytest.raises(FlexConfigError, match="already in the task") as excinfo:
        m.plant.again = Task(units=[task.units[0]])

    assert excinfo.value.field == "units"


@pytest.mark.unit
def test_the_plant_still_wires_the_units_in_a_task_to_its_utilities():
    m = _plant()
    task = _two_unit_task(m, "task")

    add_grid(m.plant, expand=False)

    for unit in task.units:
        (arc,) = unit.utility_electricity.arcs()
        assert arc.source is m.plant.electricity.connection


@pytest.mark.unit
def test_the_plant_wires_a_unit_built_on_a_task_to_its_utilities():
    m = _plant()
    task = _nested_task(m, "task")

    add_grid(m.plant, expand=False)

    for unit in task.units:
        (arc,) = unit.utility_electricity.arcs()
        assert arc.source is m.plant.electricity.connection


@pytest.mark.unit
def test_units_in_a_task_draw_a_utility_through_their_own_ports():
    m = _plant()
    task = _two_unit_task(m, "task")
    p = m.plant
    add_grid(p, expand=False)

    edges = resource_graph(p).resources["plant.electricity"].edges

    assert {edge.unit for edge in edges} >= set(task.units)
    assert graph_supplies(resource_graph(p), task, "plant.electricity") is False


# --- the spec -----------------------------------------------------------------


def _spec_with_task(units):
    """Return a spec of a plant with two pumps joined directly and a task element."""
    return {
        "schema_version": SCHEMA_VERSION,
        "name": "t",
        "elements": [
            {
                "kind": "time",
                "start_date": "2025-01-01",
                "end_date": "2025-01-01T03:00",
                "time_step": "1 hr",
            },
            {
                "kind": "property_package",
                "name": "properties",
                "property_class": "SimpleAqueousFlow",
            },
            {"kind": "plant", "name": "p"},
            {
                "kind": "unit",
                "name": "p.a",
                "unit_model_class": "Pump",
                "costing_package": None,
                "construction_options": {
                    "energy_intensity": {"value": 0.5, "units": "kWh/m^3"}
                },
                "connections": [{"port": "outlet", "to": "p.b.inlet", "name": "ab"}],
            },
            {
                "kind": "unit",
                "name": "p.b",
                "unit_model_class": "Pump",
                "costing_package": None,
                "construction_options": {
                    "energy_intensity": {"value": 0.5, "units": "kWh/m^3"}
                },
            },
            *([{"kind": "task", "name": "p.train", "units": units}] if units else []),
        ],
    }


def _spec_with_nested_task():
    """Return the two-pump spec with both pumps built on the task, none listed."""
    cfg = _spec_with_task(["p.a", "p.b"])
    for el in cfg["elements"]:
        if el["kind"] == "unit":
            el["name"] = el["name"].replace("p.", "p.train.")
        for c in el.get("connections", []):
            c["to"] = c["to"].replace("p.", "p.train.")
    task = next(e for e in cfg["elements"] if e["kind"] == "task")
    del task["units"]
    return cfg


@pytest.mark.unit
def test_a_spec_task_element_builds_a_task_naming_its_units():
    m = build_model(_spec_with_task(["p.a", "p.b"]), expand_arcs=False)

    assert [u.name for u in m.p.train.units] == ["p.a", "p.b"]
    assert task_of(m.p.a) is m.p.train
    assert m.p.find_component("a") is not None


@pytest.mark.unit
def test_a_spec_unit_cannot_be_in_two_tasks():
    cfg = _spec_with_task(["p.a", "p.b"])
    cfg["elements"].append({"kind": "task", "name": "p.other", "units": ["p.a"]})

    with pytest.raises(FlexConfigError, match="at most one task"):
        load_spec(cfg)


@pytest.mark.unit
def test_a_spec_task_naming_an_unknown_unit_is_refused():
    with pytest.raises(FlexConfigError, match="p.nope"):
        load_spec(_spec_with_task(["p.a", "p.nope"]))


@pytest.mark.unit
def test_emit_writes_a_task_element_and_build_rebuilds_the_task():
    m = _plant()
    task = _two_unit_task(m, "task")

    spec = emit_model(m)

    (element,) = [e for e in spec.elements if e.kind == "task"]
    assert element.name == "plant.task"
    assert element.units == [u.name for u in task.units]
    rebuilt = build_model(spec, expand_arcs=False)
    assert [u.name for u in rebuilt.plant.task.units] == element.units
    assert_models_equivalent(m, rebuilt)


# --- units built on a task ----------------------------------------------------


@pytest.mark.unit
def test_a_unit_built_on_a_task_resolves_to_it_and_is_listed():
    m = _plant()
    task = _nested_task(m, "task")

    assert task_of(task.first) is task
    assert task_of(task.first.power_electrical) is task
    assert task_of(task) is task
    assert list(task.units) == [task.first, task.second]


@pytest.mark.unit
def test_a_task_mixes_listed_and_nested_units():
    m = _plant()
    listed = _pump(m, m.plant, "listed")
    m.plant.task = Task(units=[listed])
    nested = _pump(m, m.plant.task, "nested")

    assert task_of(listed) is m.plant.task
    assert task_of(nested) is m.plant.task
    assert list(m.plant.task.units) == [listed, nested]


@pytest.mark.unit
def test_a_nested_unit_another_task_lists_is_refused():
    m = _plant()
    task = _nested_task(m, "task")

    with pytest.raises(FlexConfigError, match="already in the task"):
        m.plant.other = Task(units=[task.first])


@pytest.mark.unit
def test_validate_rtn_counts_the_arc_between_two_nested_units_as_inside():
    m = _plant()
    _nested_task(m, "task")

    validate_rtn(m)

    assert m.rtn_validated is True


@pytest.mark.unit
def test_task_ports_on_a_nested_unit_are_named_relative_to_the_task():
    m = _plant()
    task = _nested_task(m, "task")

    add_task_ports(m)

    assert sorted(task.port_units) == ["first_inlet", "second_outlet"]


@pytest.mark.unit
def test_a_spec_unit_named_under_a_task_builds_on_the_task():
    m = build_model(_spec_with_nested_task(), expand_arcs=False)

    assert task_of(m.p.train.a) is m.p.train
    assert [u.name for u in m.p.train.units] == ["p.train.a", "p.train.b"]


@pytest.mark.unit
def test_a_spec_task_with_neither_listed_nor_nested_units_is_refused():
    cfg = _spec_with_nested_task()
    cfg["elements"] = [e for e in cfg["elements"] if e["kind"] != "unit"]

    with pytest.raises(FlexConfigError, match="at least one unit"):
        load_spec(cfg)


@pytest.mark.unit
def test_a_spec_nested_unit_another_task_lists_is_refused():
    cfg = _spec_with_nested_task()
    cfg["elements"].append({"kind": "task", "name": "p.other", "units": ["p.train.a"]})

    with pytest.raises(FlexConfigError, match="at most one task"):
        load_spec(cfg)


@pytest.mark.unit
def test_emit_and_build_round_trip_a_nested_unit():
    m = _plant()
    task = _nested_task(m, "task")

    spec = emit_model(m)

    (element,) = [e for e in spec.elements if e.kind == "task"]
    assert element.units == []
    assert {e.name for e in spec.elements if e.kind == "unit"} >= {
        "plant.task.first",
        "plant.task.second",
    }
    rebuilt = build_model(spec, expand_arcs=False)
    assert task_of(rebuilt.plant.task.first) is rebuilt.plant.task
    assert len(rebuilt.plant.task.units) == len(task.units)
    assert_models_equivalent(m, rebuilt)


# --- the graph ---------------------------------------------------------------


@pytest.mark.unit
def test_graph_counts_a_multi_unit_task_as_one_task():
    m = _plant()
    task = _two_unit_task(m, "task")

    graph = resource_graph(m.plant)

    assert task in graph.tasks
    assert task.units[0] not in graph.tasks
    assert task.units[1] not in graph.tasks


@pytest.mark.unit
def test_graph_counts_a_lone_unit_as_its_own_task():
    m = _plant()
    pump = _one_unit_task(m, "pump")

    assert pump in resource_graph(m.plant).tasks


@pytest.mark.unit
def test_graph_leaves_out_arcs_inside_a_task():
    m = _plant()
    _two_unit_task(m, "task")

    assert "plant.task.link" not in resource_graph(m.plant).resources


@pytest.mark.unit
def test_an_alternative_task_presents_the_same_connections_with_different_units():
    m = _plant()
    single = _one_unit_task(m, "single")
    double = _two_unit_task(m, "double")

    graph = resource_graph(m.plant)

    assert graph.connections(single) == graph.connections(double)
    assert ("plant.raw", False) in graph.connections(double)
    assert ("plant.treated", True) in graph.connections(double)


@pytest.mark.unit
def test_a_task_on_other_resources_presents_different_connections():
    m = _plant()
    m.plant.other = Resource(property_package=m.properties)
    single = _one_unit_task(m, "single")
    moved = _pump(m, m.plant, "moved")
    m.plant.moved_in = Arc(source=m.plant.other.outlet, destination=moved.inlet)
    m.plant.moved_out = Arc(source=moved.outlet, destination=m.plant.treated.inlet)

    graph = resource_graph(m.plant)

    assert graph.connections(single) != graph.connections(moved)


# --- the opt-in validator ----------------------------------------------------


@pytest.mark.unit
def test_a_pure_rtn_validates_and_records_it_on_the_model():
    m = _plant()
    _one_unit_task(m, "single")
    _two_unit_task(m, "double")

    validate_rtn(m)

    assert m.rtn_validated is True


@pytest.mark.unit
def test_a_mixed_flowsheet_builds_without_being_validated():
    m = _plant()
    _one_unit_task(m, "single")  # gives raw and treated both sides
    first, second = _pump(m, m.plant, "first"), _pump(m, m.plant, "second")
    m.plant.link = Arc(source=first.outlet, destination=second.inlet)
    m.plant.into_first = Arc(source=m.plant.raw.outlet, destination=first.inlet)
    m.plant.out_second = Arc(source=second.outlet, destination=m.plant.treated.inlet)
    pyo.TransformationFactory("network.expand_arcs").apply_to(m)

    assert getattr(m, "rtn_validated", False) is False


@pytest.mark.unit
def test_an_arc_between_resources_fails_and_names_a_task_as_the_fix():
    m = _plant()
    m.plant.bypass = Arc(source=m.plant.raw.outlet, destination=m.plant.treated.inlet)

    with pytest.raises(FlexConfigError, match=r"plant\.bypass.*task") as excinfo:
        validate_rtn(m)

    assert excinfo.value.field == "rtn"
    assert m.rtn_validated is False


@pytest.mark.unit
def test_an_arc_between_ungrouped_units_fails():
    m = _plant()
    first, second = _pump(m, m.plant, "first"), _pump(m, m.plant, "second")
    m.plant.link = Arc(source=first.outlet, destination=second.inlet)

    with pytest.raises(FlexConfigError, match=r"plant\.link.*group"):
        validate_rtn(m)


@pytest.mark.unit
def test_an_arc_between_tasks_fails():
    m = _plant()
    a, b = _two_unit_task(m, "a"), _two_unit_task(m, "b")
    m.plant.a_to_b = Arc(source=a.units[1].outlet, destination=b.units[0].inlet)

    with pytest.raises(FlexConfigError, match=r"directly through 'plant\.a_to_b'"):
        validate_rtn(m)


@pytest.mark.unit
def test_an_arc_from_a_task_to_a_bare_unit_fails():
    m = _plant()
    task = _two_unit_task(m, "task")
    bare = _pump(m, m.plant, "bare")
    m.plant.out = Arc(source=task.units[1].outlet, destination=bare.inlet)

    with pytest.raises(FlexConfigError, match=r"plant\.out"):
        validate_rtn(m)


@pytest.mark.unit
def test_every_violation_is_listed_at_once():
    m = _plant()
    first, second = _pump(m, m.plant, "first"), _pump(m, m.plant, "second")
    m.plant.link = Arc(source=first.outlet, destination=second.inlet)
    m.plant.bypass = Arc(source=m.plant.raw.outlet, destination=m.plant.treated.inlet)

    with pytest.raises(FlexConfigError) as excinfo:
        validate_rtn(m)

    assert "plant.link" in str(excinfo.value)
    assert "plant.bypass" in str(excinfo.value)


@pytest.mark.unit
def test_validation_still_sees_arcs_after_expansion():
    m = _plant()
    _one_unit_task(m, "single")  # gives raw and treated both sides
    first, second = _pump(m, m.plant, "first"), _pump(m, m.plant, "second")
    m.plant.link = Arc(source=first.outlet, destination=second.inlet)
    m.plant.into_first = Arc(source=m.plant.raw.outlet, destination=first.inlet)
    m.plant.out_second = Arc(source=second.outlet, destination=m.plant.treated.inlet)
    pyo.TransformationFactory("network.expand_arcs").apply_to(m)

    with pytest.raises(FlexConfigError, match=r"plant\.link"):
        validate_rtn(m)


@pytest.mark.unit
def test_feeds_and_products_are_tasks_of_the_network():
    """A Feed or Product is a task beside the resource it supplies or takes."""
    m = _plant()
    _one_unit_task(m, "single")

    graph = resource_graph(m.plant)

    assert m.plant.well in graph.tasks
    assert m.plant.sink in graph.tasks
    assert graph.connections(m.plant.well) == {("plant.raw", True)}
    assert graph.connections(m.plant.sink) == {("plant.treated", False)}
    validate_rtn(m)


@pytest.mark.unit
def test_a_feed_that_names_its_resource_is_flagged():
    """The resource it connects to names what a Feed supplies."""
    m = _plant()
    _one_unit_task(m, "single")
    m.plant.spare = Feed(property_package=m.properties, resource_name="water")
    m.plant.from_spare = Arc(
        source=m.plant.spare.outlet_a, destination=m.plant.raw.inlet
    )

    with pytest.raises(FlexConfigError, match=r"plant\.spare.*resource_name"):
        validate_rtn(m)


@pytest.mark.unit
def test_a_feed_straight_into_a_unit_is_not_a_task_of_the_network():
    m = _plant()
    pump = _pump(m, m.plant, "pump")
    m.plant.spare = Feed(property_package=m.properties)
    m.plant.direct = Arc(source=m.plant.spare.outlet_a, destination=pump.inlet)

    with pytest.raises(FlexConfigError, match=r"plant\.direct"):
        validate_rtn(m)


@pytest.mark.unit
def test_validation_checks_the_model_as_it_is_when_called():
    """Nothing re-checks at solve; validate again after changing the model."""
    m = _plant()
    _one_unit_task(m, "single")
    validate_rtn(m)
    first, second = _pump(m, m.plant, "first"), _pump(m, m.plant, "second")
    m.plant.link = Arc(source=first.outlet, destination=second.inlet)

    with pytest.raises(FlexConfigError, match=r"plant\.link"):
        validate_rtn(m)

    assert m.rtn_validated is False


# --- solved ------------------------------------------------------------------


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_task_can_be_swapped_for_its_alternative_with_no_other_change():
    """Both alternatives connect to the same resources; the cheaper one runs."""
    m = _plant(3)
    single = _one_unit_task(m, "single")
    double = _two_unit_task(m, "double")
    pyo.TransformationFactory("network.expand_arcs").apply_to(m)
    steps = list(m.time_block.time_index)
    for t in steps:
        single.inlet_state.flow_vol_phase[t, "Liq"].fix(0.0)
        double.units[0].inlet_state.flow_vol_phase[t, "Liq"].fix(2.0)
    m.cost = pyo.Objective(expr=sum(double.units[1].power_electrical[t] for t in steps))

    results = get_solver(model=m, prefer="highs").solve(m)

    pyo.assert_optimal_termination(results)
    assert pyo.value(double.units[1].outlet_state.flow_vol_phase[0, "Liq"]) == (
        pytest.approx(2.0)
    )
