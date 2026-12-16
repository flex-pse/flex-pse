"""add_task_ports: a task's resource boundary made explicit, in code and in specs."""

import warnings

import pyomo.environ as pyo
import pytest
from pyomo.environ import units as pyunits
from pyomo.network import Arc

from flexcore.config.io import load_spec
from flexcore.exceptions import FlexConfigError, FlexResourceWarning
from flexcore.solvers import get_solver
from flexops import (
    FlexCosting,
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
from flexops.core.resources import utility_of_port
from flexops.costing.opex import currency_units
from flexops.testing import dummy_time_block
from flexops.tests.core.test_assembler import pump, spec_dict, unit
from flexops.tests.fixtures.utility_units import add_grid, grid_elements
from flexops.unit_models import Feed, Product, Pump, Tank

INTENSITY = 0.5 * pyunits.kWh / pyunits.m**3
PORTS = ["pump_inlet", "pump_utility_electricity", "tank_outlet"]


def _plant(*, task=True, ports=False, costing=False):
    """Feed -> raw -> [pump, tank] -> clean -> Product on a grid; arcs unexpanded."""
    m = dummy_time_block(3)
    if costing:
        m.costing = FlexCosting(
            time_block=m.time_block,
            energy_prices={"electrical": 0.1 * currency_units() / pyunits.kWh},
        )
    p = m.p = PlantBlock(time_block=m.time_block)
    p.raw = Resource(property_package=m.properties)
    p.clean = Resource(property_package=m.properties)
    p.well = Feed(property_package=m.properties)
    p.sink = Product(property_package=m.properties)
    p.pump = Pump(
        property_package=m.properties,
        energy_intensity=INTENSITY,
        **({"costing_package": m.costing} if costing else {}),
    )
    p.tank = Tank(property_package=m.properties)
    p.a0 = Arc(source=p.well.outlet_a, destination=p.raw.inlet)
    p.a1 = Arc(source=p.raw.outlet, destination=p.pump.inlet)
    p.a2 = Arc(source=p.pump.outlet, destination=p.tank.inlet)  # inside the task
    p.a3 = Arc(source=p.tank.outlet, destination=p.clean.inlet)
    p.a4 = Arc(source=p.clean.outlet, destination=p.sink.inlet_a)
    if task:
        p.treatment = Task(units=[p.pump, p.tank])
    add_grid(p, expand=False)
    if ports:
        add_task_ports(m)
    return m


def _solve(m, *, costing=False):
    """Fix the feed, expand arcs, minimise grid import (or cost); return the result."""
    pyo.TransformationFactory("network.expand_arcs").apply_to(m)
    steps = list(m.time_block.time_index)
    for t in steps:
        m.p.well.outlet_a_state.flow_vol_phase[t, "Liq"].fix(10.0)
    if costing:
        m.costing.cost_process()
        m.obj = pyo.Objective(expr=m.costing.aggregate_operating_cost)
    else:
        m.obj = pyo.Objective(expr=sum(m.p.grid.grid_import[t] for t in steps))
    results = get_solver(model=m, prefer="highs").solve(m)
    pyo.assert_optimal_termination(results)
    return pyo.value(m.obj)


def _n_constraints(m):
    return sum(1 for _ in m.component_data_objects(pyo.Constraint, active=True))


# --- building the ports --------------------------------------------------------


@pytest.mark.unit
def test_task_ports_are_named_unit_port_one_per_port_reaching_a_resource():
    m = _plant()

    added = add_task_ports(m)

    assert sorted(port.local_name for port in added) == PORTS
    assert sorted(m.p.treatment.port_units) == PORTS
    # pump.outlet and tank.inlet only have the direct arc a2: no task port
    assert not hasattr(m.p.treatment, "pump_outlet")
    assert not hasattr(m.p.treatment, "tank_inlet")


@pytest.mark.unit
def test_port_units_maps_each_task_port_to_the_unit_port():
    m = _plant(ports=True)
    t = m.p.treatment

    assert t.port_units["pump_inlet"] is m.p.pump.inlet
    assert t.port_units["tank_outlet"] is m.p.tank.outlet
    assert t.port_units["pump_utility_electricity"] is m.p.pump.utility_electricity


@pytest.mark.unit
def test_resource_arcs_are_rehomed_through_the_task_port():
    m = _plant(ports=True)
    p, t = m.p, m.p.treatment

    ends = {
        (a.source.parent_block(), a.destination.parent_block(), a.name)
        for a in m.component_data_objects(Arc)
    }
    by_name = {name: (src, dst) for src, dst, name in ends}
    assert not hasattr(p, "a1") and not hasattr(p, "a3")  # old resource arcs are gone
    assert hasattr(p, "a2")  # the direct arc stays
    assert by_name["p.treatment.pump_inlet_link"][1] is p.pump
    assert by_name["p.treatment.tank_outlet_link"][0] is p.tank
    inbound = p.component("treatment_pump_inlet_to_raw")
    assert inbound.source is p.raw.outlet and inbound.destination is t.pump_inlet
    outbound = p.component("treatment_tank_outlet_to_clean")
    assert outbound.source is t.tank_outlet and outbound.destination is p.clean.inlet
    link = t.pump_inlet_link
    assert link.source is t.pump_inlet and link.destination is p.pump.inlet
    assert t.tank_outlet_link.source is p.tank.outlet


@pytest.mark.unit
def test_the_old_arc_is_gone_from_the_unit_ports_arcs():
    m = _plant(ports=True)
    p = m.p

    (inlet_arc,) = p.pump.inlet.arcs()
    assert inlet_arc is m.p.treatment.pump_inlet_link
    assert {a.name for a in p.tank.outlet.arcs()} == {"p.treatment.tank_outlet_link"}
    assert {a.name for a in p.raw.outlet.arcs()} == {"p.treatment_pump_inlet_to_raw"}


@pytest.mark.unit
def test_a_lone_unit_gets_no_task_ports():
    m = _plant(task=False)

    assert add_task_ports(m) == []
    assert hasattr(m.p, "a1")


@pytest.mark.unit
def test_an_expanded_arc_is_refused():
    m = _plant()
    pyo.TransformationFactory("network.expand_arcs").apply_to(m)

    with pytest.raises(FlexConfigError, match="already expanded") as excinfo:
        add_task_ports(m)

    assert excinfo.value.field == "arc"


@pytest.mark.unit
def test_fan_out_of_one_resource_to_two_tasks_gets_a_port_per_task():
    m = dummy_time_block(2)
    p = m.p = PlantBlock(time_block=m.time_block)
    p.raw = Resource(property_package=m.properties)
    p.well = Feed(property_package=m.properties)
    p.x = Pump(property_package=m.properties, energy_intensity=INTENSITY)
    p.y = Pump(property_package=m.properties, energy_intensity=INTENSITY)
    p.feed_in = Arc(source=p.well.outlet_a, destination=p.raw.inlet)
    p.to_x = Arc(source=p.raw.outlet, destination=p.x.inlet)
    p.to_y = Arc(source=p.raw.outlet, destination=p.y.inlet)
    p.tx, p.ty = Task(units=[p.x]), Task(units=[p.y])

    added = add_task_ports(m)

    assert sorted(port.local_name for port in added) == ["x_inlet", "y_inlet"]
    assert {a.name for a in p.raw.outlet.arcs()} == {
        "p.tx_x_inlet_to_raw",
        "p.ty_y_inlet_to_raw",
    }
    validate_rtn(m)


# --- utility ports and costing -------------------------------------------------


@pytest.mark.unit
def test_a_utility_task_port_passes_the_utility_checks():
    m = _plant(ports=True, costing=True)
    pyo.TransformationFactory("network.expand_arcs").apply_to(m)

    m.costing.cost_process()  # raises if a draw isn't connected
    task_port = m.p.treatment.pump_utility_electricity
    assert m.p.treatment.port_units["pump_utility_electricity"] is (
        m.p.pump.utility_electricity
    )
    assert utility_of_port(task_port) == utility_of_port(m.p.pump.utility_electricity)
    assert utility_of_port(task_port) == "electricity"


@pytest.mark.unit
def test_a_utility_port_straight_to_another_unit_is_refused_at_expansion():
    m = _plant()
    m.p.other = Pump(property_package=m.properties, energy_intensity=INTENSITY)
    m.p.bad = Arc(
        source=m.p.pump.utility_electricity,
        destination=m.p.other.utility_electricity,
    )

    with pytest.raises(FlexConfigError, match="A utility port") as excinfo:
        pyo.TransformationFactory("network.expand_arcs").apply_to(m)

    assert excinfo.value.field == "port"


@pytest.mark.component
@pytest.mark.needs_highs
def test_the_units_draw_is_still_billed_through_a_task_utility_port():
    plain, ported = _plant(costing=True), _plant(ports=True, costing=True)

    cost_plain = _solve(plain, costing=True)
    cost_ported = _solve(ported, costing=True)

    assert cost_ported > 0
    assert cost_ported == pytest.approx(cost_plain, rel=1e-6)
    assert pyo.value(ported.costing.opex.electricity_cost) == pytest.approx(
        pyo.value(plain.costing.opex.electricity_cost), rel=1e-6
    )


# --- naming --------------------------------------------------------------------


@pytest.mark.unit
def test_a_unit_in_a_sub_block_or_an_indexed_member_gets_a_word_char_port_name():
    m = dummy_time_block(2)
    p = m.p = PlantBlock(time_block=m.time_block)
    p.raw = Resource(property_package=m.properties)
    p.well = Feed(property_package=m.properties)
    p.sub = pyo.Block()
    p.sub.pump = Pump(property_package=m.properties, energy_intensity=INTENSITY)
    p.pumps = Pump([1], property_package=m.properties, energy_intensity=INTENSITY)
    p.feed_in = Arc(source=p.well.outlet_a, destination=p.raw.inlet)
    p.to_sub = Arc(source=p.raw.outlet, destination=p.sub.pump.inlet)
    p.to_idx = Arc(source=p.raw.outlet, destination=p.pumps[1].inlet)
    p.ts, p.ti = Task(units=[p.sub.pump]), Task(units=[p.pumps[1]])

    add_task_ports(m)

    assert list(p.ts.port_units) == ["sub_pump_inlet"]
    assert list(p.ti.port_units) == ["pumps_1_inlet"]


@pytest.mark.unit
def test_a_name_clash_on_the_plant_suffixes_the_moved_arc_with_an_underscore():
    m = _plant()
    m.p.treatment_pump_inlet_to_raw = pyo.Block()  # takes the moved arc's name

    add_task_ports(m)

    assert m.p.component("treatment_pump_inlet_to_raw_").source is m.p.raw.outlet


# --- solving -------------------------------------------------------------------


@pytest.mark.component
@pytest.mark.needs_highs
def test_solved_model_is_the_same_with_ports_x_time_more_constraints():
    plain, ported = _plant(), _plant(ports=True)

    objective_plain = _solve(plain)
    objective_ported = _solve(ported)

    assert objective_plain > 0
    assert objective_ported == pytest.approx(objective_plain, rel=1e-6)
    validate_rtn(plain)
    validate_rtn(ported)
    # measured: one extra constraint per task port per time point (3 steps)
    assert _n_constraints(ported) - _n_constraints(plain) == len(PORTS) * 3


# --- the resource graph and validate_rtn --------------------------------------


@pytest.mark.unit
def test_validate_rtn_passes_after_task_ports():
    m = _plant(ports=True)

    validate_rtn(m)

    assert m.rtn_validated is True


@pytest.mark.unit
def test_validate_rtn_fails_for_a_direct_arc_between_two_tasks():
    m = _plant(task=False)
    p = m.p
    p.t1, p.t2 = Task(units=[p.pump]), Task(units=[p.tank])
    add_task_ports(m)

    with pytest.raises(FlexConfigError, match="directly through 'p.a2'"):
        validate_rtn(m)

    assert m.rtn_validated is False


# --- specs ---------------------------------------------------------------------


def _spec(*, rtn, task=True, ports=False):
    """Feed -> raw -> [pump -> tank] -> clean -> Product, as a spec dict."""
    elements = [
        *grid_elements("p"),
        {"kind": "plant", "name": "p"},
        {"kind": "resource", "name": "p.raw", "property_package": "properties"},
        {"kind": "resource", "name": "p.clean", "property_package": "properties"},
        unit("p.well", "Feed", connections=[{"port": "outlet_a", "to": "p.raw"}]),
        pump(
            "p.pump",
            connections=[
                {"port": "inlet", "to": "p.raw"},
                {"port": "outlet", "to": "p.tank.inlet"},
            ],
        ),
        unit("p.tank", connections=[{"port": "outlet", "to": "p.clean"}]),
        unit(
            "p.sink",
            "Product",
            connections=[{"port": "inlet_a", "to": "p.clean"}],
        ),
        *(
            [
                {
                    "kind": "task",
                    "name": "p.treatment",
                    "units": ["p.pump", "p.tank"],
                    "ports": ports,
                }
            ]
            if task
            else []
        ),
    ]
    data = spec_dict(*elements, name="p", objective=False)
    data["rtn"] = rtn
    return data


@pytest.mark.unit
def test_a_spec_task_with_ports_builds_task_ports():
    m = build_model(_spec(rtn=False, ports=True), expand_arcs=False)

    assert sorted(m.p.treatment.port_units) == PORTS


@pytest.mark.unit
def test_a_spec_with_rtn_and_no_ports_validates_and_adds_no_ports():
    m = build_model(_spec(rtn=True), expand_arcs=False)

    assert not m.p.treatment.port_units
    assert m.rtn_validated is True


@pytest.mark.unit
def test_a_spec_with_ports_and_no_rtn_adds_ports_without_validating():
    m = build_model(_spec(rtn=False, ports=True), expand_arcs=False)

    assert sorted(m.p.treatment.port_units) == PORTS
    assert getattr(m, "rtn_validated", False) is False


@pytest.mark.unit
def test_a_spec_with_rtn_and_no_task_raises_at_load():
    with pytest.raises(FlexConfigError, match="no task element"):
        load_spec(_spec(rtn=True, task=False))


@pytest.mark.unit
def test_rtn_false_overrides_a_spec_with_rtn():
    m = build_model(_spec(rtn=True), expand_arcs=False, rtn=False)

    assert getattr(m, "rtn_validated", False) is False


@pytest.mark.unit
def test_rtn_true_overrides_a_spec_without_it():
    m = build_model(_spec(rtn=False), expand_arcs=False, rtn=True)

    assert m.rtn_validated is True


@pytest.mark.unit
def test_emit_model_of_a_task_port_model_writes_ports_rtn_and_the_connections():
    m = build_model(_spec(rtn=True, ports=True), expand_arcs=False)

    spec = emit_model(m)

    assert spec.rtn is True
    (task,) = [e for e in spec.elements if e.kind == "task"]
    assert task.ports is True
    by_name = {getattr(e, "name", None): e for e in spec.elements}
    assert {(c.port, c.to) for c in by_name["p.pump"].connections} >= {
        ("inlet", "p.raw"),
        ("outlet", "p.tank.inlet"),
    }
    assert [(c.port, c.to) for c in by_name["p.tank"].connections] == [
        ("outlet", "p.clean")
    ]
    rebuilt = build_model(spec, expand_arcs=False)
    assert sorted(rebuilt.p.treatment.port_units) == PORTS
    assert rebuilt.rtn_validated is True
    assert_models_equivalent(m, rebuilt)


@pytest.mark.unit
def test_emit_model_of_a_model_without_ports_or_validation_writes_neither():
    spec = emit_model(_plant())

    (task,) = [e for e in spec.elements if e.kind == "task"]
    assert task.ports is False
    assert spec.rtn is False


@pytest.mark.unit
def test_add_task_ports_only_handles_the_tasks_given():
    m = _plant(task=False)
    p = m.p
    p.pumping = Task(units=[p.pump])
    p.storing = Task(units=[p.tank])

    add_task_ports(m, tasks=[p.pumping])

    assert sorted(p.pumping.port_units) == ["pump_inlet", "pump_utility_electricity"]
    assert not p.storing.port_units
    assert p.a3.source is p.tank.outlet  # the unported task's arc stays on its unit


@pytest.mark.unit
def test_a_code_built_task_port_model_emits_and_rebuilds_equivalent():
    m = _plant(ports=True)

    rebuilt = build_model(emit_model(m), expand_arcs=False)

    assert_models_equivalent(m, rebuilt)
    assert sorted(rebuilt.p.treatment.port_units) == PORTS


@pytest.mark.unit
def test_resource_graph_gives_the_task_its_boundary():
    m = _plant(ports=True)

    graph = resource_graph(m.p)

    assert sorted(graph.connections(m.p.treatment)) == [
        ("p.clean", True),
        ("p.electricity", False),
        ("p.raw", False),
    ]
    unported = _plant()
    assert graph.connections(m.p.treatment) == resource_graph(unported.p).connections(
        unported.p.treatment
    )


@pytest.mark.unit
def test_a_grid_connection_in_a_task_with_ports_still_supplies():
    """The task port stands for the GridConnection behind it, which supplies."""
    m = _plant(task=False)
    p = m.p
    p.supply = Task(units=[p.grid])
    add_task_ports(m)

    graph = resource_graph(p)

    assert graph.connections(p.supply) == {("p.electricity", True)}
    with warnings.catch_warnings():
        warnings.simplefilter("error", FlexResourceWarning)
        pyo.TransformationFactory("network.expand_arcs").apply_to(m)
