"""connect() and port.connect_to(): arcs named and placed the way a spec does it."""

import copy
import pickle
import warnings

import pyomo.environ as pyo
import pytest
from pyomo.network import Arc, Port
from pyomo.network.port import PortData, ScalarPort

import flexops as fo
from flexcore.exceptions import FlexConfigError, FlexConnectionWarning
from flexops import (
    FlexPort,
    NetworkBlock,
    PlantBlock,
    Resource,
    Task,
    add_task_ports,
    build_model,
    connect,
    connect_utilities,
    emit_model,
    validate_rtn,
)
from flexops.core.connect import (
    as_flex_port,
    derive_arc_name,
    index_template,
    resource_ends,
    resource_supply,
)
from flexops.core.resources import utility_of_port
from flexops.properties.simple_resource import SimpleResource
from flexops.testing import dummy_time_block
from flexops.tests.core.test_assembler import pump, spec_dict, unit
from flexops.tests.core.test_task_ports import INTENSITY, _solve
from flexops.tests.core.test_task_ports import _plant as _arc_plant
from flexops.tests.fixtures.utility_units import (
    add_grid,
    grid_elements,
    utility_package,
)
from flexops.unit_models import Feed, GridConnection, Product, Pump, Tank


def _connected_plant(*, task=True, ports=False):
    """The plant of test_task_ports._plant, wired with connect_to, not Arc."""
    m = dummy_time_block(3)
    p = m.p = PlantBlock(time_block=m.time_block)
    p.raw = Resource(property_package=m.properties)
    p.clean = Resource(property_package=m.properties)
    p.well = Feed(property_package=m.properties)
    p.sink = Product(property_package=m.properties)
    p.pump = Pump(property_package=m.properties, energy_intensity=INTENSITY)
    p.tank = Tank(property_package=m.properties)
    p.well.outlet_a.connect_to(p.raw)
    p.pump.inlet.connect_to(p.raw)
    p.pump.outlet.connect_to(p.tank.inlet)
    p.tank.outlet.connect_to(p.clean)
    p.sink.inlet_a.connect_to(p.clean)
    if task:
        p.treatment = Task(units=[p.pump, p.tank])
    add_grid(p, expand=False)
    if ports:
        add_task_ports(m)
    return m


def _plain_plant():
    """A plant with a pump and a tank and nothing wired."""
    m = dummy_time_block(3)
    p = m.p = PlantBlock(time_block=m.time_block)
    p.pump = Pump(property_package=m.properties, energy_intensity=INTENSITY)
    p.tank = Tank(property_package=m.properties)
    return m


def _stream_arcs(model) -> set:
    """Each arc that isn't a utility's, as (block, name, source, destination)."""
    found = set()
    for arc in model.component_data_objects(Arc, descend_into=True):
        if "utility" in arc.local_name:
            continue
        found.add(
            (
                arc.parent_block().name,
                arc.local_name,
                arc.source.name,
                arc.destination.name,
            )
        )
    return found


def _without_connections(elements) -> list:
    elements = copy.deepcopy(elements)
    for element in elements:
        element.pop("connections", None)
    return elements


# --- every flex-pse port is a FlexPort ------------------------------------------


@pytest.mark.unit
def test_unit_resource_utility_and_task_ports_are_all_flex_ports():
    m = _connected_plant(ports=True)
    p = m.p

    ports = list(m.component_data_objects(Port, descend_into=True))
    assert ports
    assert all(type(port) is FlexPort for port in ports)
    assert all(isinstance(port, ScalarPort) for port in ports)
    for port in (
        p.pump.inlet,  # a stream port
        p.pump.utility_electricity,  # a utility port, not built by IDAES
        p.raw.outlet,  # a resource's port
        p.treatment.pump_inlet,  # a task's port
        p.grid.utility_electricity,
    ):
        assert isinstance(port, FlexPort), port.name


@pytest.mark.unit
def test_the_class_swap_keeps_what_flex_pse_stores_on_a_port():
    m = _connected_plant(ports=True)

    assert utility_of_port(m.p.pump.utility_electricity) == "electricity"
    assert utility_of_port(m.p.treatment.pump_utility_electricity) == "electricity"
    assert m.p.pump.inlet.vars


@pytest.mark.unit
def test_pyomo_ports_are_left_alone():
    """connect_to lives on FlexPort only; Pyomo's own Port is not patched."""
    assert not hasattr(PortData, "connect_to")
    assert not hasattr(Port, "connect_to")
    m = pyo.ConcreteModel()
    m.x = pyo.Var()
    m.port = Port(initialize={"x": m.x})
    assert type(m.port) is ScalarPort


@pytest.mark.unit
def test_a_flex_port_survives_clone_and_pickle():
    m = _plain_plant()

    clone = m.clone()
    arc = clone.p.pump.outlet.connect_to(clone.p.tank.inlet)
    assert type(clone.p.pump.outlet) is FlexPort
    assert arc.source is clone.p.pump.outlet
    assert arc.destination is clone.p.tank.inlet

    small = pyo.ConcreteModel()
    small.x = pyo.Var()
    small.port = as_flex_port(Port(initialize={"x": small.x}))
    small.port.construct()
    assert type(pickle.loads(pickle.dumps(small)).port) is FlexPort


# --- unit to unit ---------------------------------------------------------------


@pytest.mark.unit
def test_connect_to_names_and_places_the_arc_like_a_spec_in_one_plant():
    elements = [
        {"kind": "plant", "name": "p"},
        *grid_elements("p"),
        unit("p.tank", connections=[{"port": "outlet", "to": "p.pump.inlet"}]),
        pump("p.pump"),
    ]
    from_spec = build_model(spec_dict(*elements), expand_arcs=False)

    m = build_model(spec_dict(*_without_connections(elements)), expand_arcs=False)
    arc = m.p.tank.outlet.connect_to(m.p.pump.inlet)

    assert arc.parent_block() is m.p
    assert arc.local_name == "tank_outlet_to_pump_inlet"
    assert _stream_arcs(m) == _stream_arcs(from_spec)


@pytest.mark.unit
def test_connect_puts_a_cross_plant_arc_on_the_network_like_a_spec():
    elements = [
        {"kind": "network", "name": "net"},
        {"kind": "plant", "name": "net.a"},
        *grid_elements("net.a"),
        {"kind": "plant", "name": "net.b"},
        *grid_elements("net.b"),
        pump("net.a.pump", connections=[{"port": "outlet", "to": "net.b.tank.inlet"}]),
        unit("net.a.tank", connections=[{"port": "outlet", "to": "net.a.pump.inlet"}]),
        pump("net.b.pump"),
        unit("net.b.tank", connections=[{"port": "outlet", "to": "net.b.pump.inlet"}]),
    ]
    from_spec = build_model(spec_dict(*elements, name="net"), expand_arcs=False)

    m = build_model(
        spec_dict(*_without_connections(elements), name="net"), expand_arcs=False
    )
    cross = connect(m.net.a.pump.outlet, m.net.b.tank.inlet)
    m.net.a.tank.outlet.connect_to(m.net.a.pump.inlet)
    m.net.b.tank.outlet.connect_to(m.net.b.pump.inlet)

    assert cross.parent_block() is m.net
    assert cross.local_name == "a_pump_outlet_to_b_tank_inlet"
    assert _stream_arcs(m) == _stream_arcs(from_spec)


@pytest.mark.unit
def test_a_model_wired_with_connect_to_round_trips_through_a_spec():
    elements = [
        {"kind": "plant", "name": "p"},
        *grid_elements("p"),
        unit("p.tank"),
        pump("p.pump"),
    ]
    m = build_model(spec_dict(*elements), expand_arcs=False)
    m.p.tank.outlet.connect_to(m.p.pump.inlet, doc="Feed line.")

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        spec = emit_model(m)
    rebuilt = build_model(spec, expand_arcs=False)

    assert _stream_arcs(rebuilt) == _stream_arcs(m)
    assert rebuilt.p.tank_outlet_to_pump_inlet.doc == "Feed line."


@pytest.mark.unit
@pytest.mark.parametrize(
    ("first", "port", "second", "tail", "name"),
    [
        ("tank", "outlet", "ro", "_[{i}].inlet", "tank_outlet_to_ro_inlet"),
        ("split", "outlet_{i}", "tank", "_[{i}].inlet", "split_outlet_to_tank_inlet"),
        ("tank", "outlet", "mix", "_inlet_{i}_a", "tank_outlet_to_mix_inlet_a"),
        ("tank", "outlet", "mix", "_inlet_t{i}", "tank_outlet_to_mix_inlet_t"),
        ("a.pump", "outlet", "b.tank", "_inlet", "a_pump_outlet_to_b_tank_inlet"),
    ],
)
def test_a_spec_arc_name_drops_the_index_and_its_separator(
    first, port, second, tail, name
):
    assert derive_arc_name(first, port, second, tail) == name


@pytest.mark.unit
def test_connect_passes_its_name_and_arc_arguments_on():
    m = _plain_plant()

    named = m.p.pump.outlet.connect_to(m.p.tank.inlet, name="feed", doc="Feed line.")
    undirected = fo.connect(m.p.tank.outlet, m.p.pump.inlet, directed=False)

    assert m.p.feed is named
    assert named.doc == "Feed line."
    assert named.directed
    assert not undirected.directed
    assert set(undirected.ports) == {m.p.tank.outlet, m.p.pump.inlet}


@pytest.mark.unit
def test_members_of_an_indexed_unit_get_their_own_arcs():
    m = dummy_time_block(3)
    p = m.p = PlantBlock(time_block=m.time_block)
    p.pumps = Pump([1, 2], property_package=m.properties, energy_intensity=INTENSITY)
    p.tanks = Tank([1, 2], property_package=m.properties)

    first = p.pumps[1].outlet.connect_to(p.tanks[1].inlet)
    second = p.pumps[2].outlet.connect_to(p.tanks[2].inlet)

    assert first.local_name == "pumps_1_outlet_to_tanks_1_inlet"
    assert second.local_name == "pumps_2_outlet_to_tanks_2_inlet"
    assert second.destination is p.tanks[2].inlet


# --- indexed arcs ----------------------------------------------------------------


def _indexed_elements(*connections):
    """A plant with a set, an indexed tank and ro, a mixer and a resource."""
    return [
        {"kind": "plant", "name": "p"},
        *grid_elements("p"),
        {"kind": "set", "name": "p.s", "values": [0, 1]},
        unit("p.tank", index="p.s", connections=list(connections)),
        pump("p.ro", index="p.s"),
        unit(
            "p.mix",
            "Mixer",
            construction_options={"inlet_names": ["t0", "t1"]},
        ),
        {"kind": "resource", "name": "p.raw", "property_package": "properties"},
    ]


@pytest.mark.unit
def test_a_slice_builds_one_indexed_arc_named_like_a_spec():
    connection = {"port": "outlet", "to": "p.ro[{i}].inlet"}
    from_spec = build_model(
        spec_dict(*_indexed_elements(connection)), expand_arcs=False
    )

    m = build_model(spec_dict(*_indexed_elements()), expand_arcs=False)
    arc = connect(m.p.tank[:].outlet, m.p.ro[:].inlet)

    assert arc.parent_block() is m.p
    assert arc.local_name == "tank_outlet_to_ro_inlet"
    assert arc.index_set() is m.p.tank.index_set()
    assert arc[1].source is m.p.tank[1].outlet
    assert arc[1].destination is m.p.ro[1].inlet
    assert _stream_arcs(m) == _stream_arcs(from_spec)


@pytest.mark.unit
def test_a_rule_builds_an_indexed_arc_that_round_trips_through_a_spec():
    m = build_model(spec_dict(*_indexed_elements()), expand_arcs=False)
    arc = connect(
        index=m.p.s,
        rule=lambda i: (m.p.tank[i].outlet, m.p.mix.component(f"inlet_t{i}")),
        doc="Tanks to the mixer.",
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", FlexConnectionWarning)
        spec = emit_model(m)
    rebuilt = build_model(spec, expand_arcs=False)

    assert arc.local_name == "tank_outlet_to_mix_inlet_t"
    assert _stream_arcs(rebuilt) == _stream_arcs(m)
    assert rebuilt.p.find_component(arc.local_name).doc == "Tanks to the mixer."


@pytest.mark.unit
def test_a_slice_to_a_resource_takes_each_members_side_like_a_spec():
    connection = {"port": "inlet", "to": "p.raw"}
    elements = [
        (
            pump("p.ro", index="p.s", connections=[connection])
            if e.get("name") == "p.ro"
            else e
        )
        for e in _indexed_elements()
    ]
    from_spec = build_model(spec_dict(*elements), expand_arcs=False)

    m = build_model(spec_dict(*_indexed_elements()), expand_arcs=False)
    arc = connect(m.p.raw, m.p.ro[:].inlet)

    assert arc.local_name == "ro_inlet_to_raw"
    assert arc[0].source is m.p.raw.outlet
    assert arc[0].destination is m.p.ro[0].inlet
    assert _stream_arcs(m) == _stream_arcs(from_spec)


@pytest.mark.unit
def test_index_picks_some_members_of_a_slice():
    m = build_model(spec_dict(*_indexed_elements()), expand_arcs=False)
    m.p.tank[0].outlet.connect_to(m.p.ro[0].inlet, name="by_hand")

    arc = connect(m.p.tank[:].outlet, m.p.ro[:].inlet, index=[1])

    assert list(arc) == [1]
    assert arc[1].destination is m.p.ro[1].inlet


@pytest.mark.unit
def test_an_undirected_indexed_arc_holds_both_ports():
    m = build_model(spec_dict(*_indexed_elements()), expand_arcs=False)

    arc = connect(m.p.tank[:].outlet, m.p.ro[:].inlet, directed=False)

    assert not arc[0].directed
    assert set(arc[0].ports) == {m.p.tank[0].outlet, m.p.ro[0].inlet}


@pytest.mark.unit
def test_a_backwards_indexed_arc_warns_once():
    m = build_model(spec_dict(*_indexed_elements()), expand_arcs=False)

    with pytest.warns(FlexConnectionWarning, match="backwards") as caught:
        connect(m.p.ro[:].inlet, m.p.tank[:].outlet)

    assert len(caught) == 1
    assert caught[0].filename == __file__


@pytest.mark.unit
@pytest.mark.parametrize(
    ("paths", "template"),
    [
        # "y" is also in utility_electricity: only the bracketed one varies
        (
            {"x": "[x].utility_electricity", "y": "[y].utility_electricity"},
            "[{i}].utility_electricity",
        ),
        ({0: "inlet_t0", 1: "inlet_t1"}, "inlet_t{i}"),
        ({0: "inlet_10", 1: "inlet_11"}, "inlet_1{i}"),
        ({11: "inlet_111", 12: "inlet_112"}, "inlet_1{i}"),
        ({1: "outlet_1_2", 2: "outlet_1_2"}, "outlet_1_2"),  # one shared port
        ({"y": "[y].utility_electricity"}, "[{i}].utility_electricity"),
        ({None: "outlet"}, "outlet"),
        ({0: "inlet_a", 1: "inlet_b"}, None),
    ],
)
def test_index_template_finds_the_one_template_every_member_fits(paths, template):
    assert index_template(paths) == template


@pytest.mark.unit
def test_members_that_dont_fit_one_template_are_refused():
    m = build_model(spec_dict(*_indexed_elements()), expand_arcs=False)
    m.p.mix_ab = fo.Mixer(property_package=m.properties, inlet_names=("a", "b"))

    # inlet_a for member 0 and inlet_b for member 1: no {i} template gives both
    with pytest.raises(FlexConfigError, match=r"template") as excinfo:
        connect(
            index=m.p.s,
            rule=lambda i: (
                m.p.tank[i].outlet,
                m.p.mix_ab.component("inlet_" + "ab"[i]),
            ),
        )

    assert excinfo.value.field == "index"
    assert m.p.component("tank_outlet_to_mix_ab_inlet_") is None


@pytest.mark.unit
def test_an_index_inside_a_port_name_gets_the_template_that_fits():
    m = build_model(spec_dict(*_indexed_elements()), expand_arcs=False)
    m.p.mix10 = fo.Mixer(property_package=m.properties, inlet_names=("10", "11"))

    arc = connect(
        index=m.p.s,
        rule=lambda i: (m.p.tank[i].outlet, m.p.mix10.component(f"inlet_1{i}")),
    )

    assert arc.local_name == "tank_outlet_to_mix10_inlet_1"
    assert arc[1].destination is m.p.mix10.inlet_11


@pytest.mark.unit
def test_connect_utilities_wires_string_members_whose_names_are_in_the_port():
    m = _plain_plant()
    m.p.pumps = Pump(
        ["x", "y"], property_package=m.properties, energy_intensity=INTENSITY
    )
    add_grid(m.p, expand=False)

    arc = m.p.pumps_utility_electricity_to_electricity

    assert arc["y"].destination is m.p.pumps["y"].utility_electricity


@pytest.mark.unit
@pytest.mark.parametrize(
    ("arguments", "match"),
    [
        ({"index": [0]}, "a rule"),
        ({"rule": lambda i: None}, "index="),
        ({"index": [0], "rule": lambda i: None}, "pair"),
        ({"index": [5], "slices": True}, r"\[5\]"),
        ({"index": [0], "rule": lambda i: None, "ends": True}, "not both"),
    ],
)
def test_connect_refuses_mixed_or_incomplete_indexed_arguments(arguments, match):
    m = build_model(spec_dict(*_indexed_elements()), expand_arcs=False)
    arguments = dict(arguments)
    ends = ()
    if arguments.pop("slices", False):
        ends = (m.p.tank[:].outlet, m.p.ro[:].inlet)
    if arguments.pop("ends", False):
        ends = (m.p.tank[0].outlet, m.p.ro[0].inlet)

    with pytest.raises(FlexConfigError, match=match):
        connect(*ends, **arguments)


@pytest.mark.unit
def test_two_slices_need_the_same_members():
    m = build_model(spec_dict(*_indexed_elements()), expand_arcs=False)
    m.p.more = Tank([0, 1, 2], property_package=m.properties)

    with pytest.raises(FlexConfigError, match="different members"):
        connect(m.p.more[:].outlet, m.p.ro[:].inlet)

    arc = connect(m.p.more[:].outlet, m.p.ro[:].inlet, index=[0, 1])
    assert list(arc) == [0, 1]


# --- arcs the library builds stay where it puts them --------------------------


@pytest.mark.unit
def test_connect_utilities_puts_a_network_units_arc_on_the_model_as_before():
    m = dummy_time_block(2)
    m.net = NetworkBlock(time_block=m.time_block)
    m.net.power = Resource(property_package=utility_package(m, "electricity"))
    m.net.pump = Pump(property_package=m.properties, energy_intensity=INTENSITY)

    (arc,) = connect_utilities(m)

    # on the model it was given, not on the network that holds both ends
    assert arc.parent_block() is m
    assert arc.local_name == "net_pump_utility_electricity_to_power"


@pytest.mark.unit
def test_task_ports_keep_a_resource_arc_on_the_tasks_plant():
    m = dummy_time_block(2)
    m.net = NetworkBlock(time_block=m.time_block)
    p = m.net.p = PlantBlock(time_block=m.time_block)
    m.net.shared = Resource(property_package=m.properties)
    p.pump = Pump(property_package=m.properties, energy_intensity=INTENSITY)
    p.pump.inlet.connect_to(m.net.shared)
    p.t = Task(units=[p.pump])
    p.t_pump_inlet_to_shared = pyo.Block()  # the derived name is taken

    add_task_ports(m, tasks=[p.t])

    # on the plant whose name was checked, so a taken name gets a "_"
    arc = p.t_pump_inlet_to_shared_
    assert isinstance(arc, Arc)
    assert arc.source is m.net.shared.outlet
    assert m.net.component("t_pump_inlet_to_shared") is None


# --- unit to resource -----------------------------------------------------------


@pytest.mark.unit
def test_a_resource_end_takes_its_side_from_the_unit_port():
    m = _connected_plant(task=False)
    p = m.p

    # an inlet draws from the resource's outlet; an outlet feeds its inlet
    assert p.pump_inlet_to_raw.source is p.raw.outlet
    assert p.pump_inlet_to_raw.destination is p.pump.inlet
    assert p.tank_outlet_to_clean.source is p.tank.outlet
    assert p.tank_outlet_to_clean.destination is p.clean.inlet
    assert p.well_outlet_a_to_raw.destination is p.raw.inlet


@pytest.mark.unit
def test_the_resource_or_its_port_either_way_round_give_one_arc():
    ways = [
        lambda p: p.pump.inlet.connect_to(p.raw),
        lambda p: connect(p.raw, p.pump.inlet),
        lambda p: p.raw.outlet.connect_to(p.pump.inlet),
        lambda p: p.pump.inlet.connect_to(p.raw.outlet),
    ]
    arcs = set()
    for way in ways:
        m = _plain_plant()
        m.p.raw = Resource(property_package=m.properties)
        arc = way(m.p)
        arcs.add((arc.parent_block().name, arc.local_name, arc.source.name))

    assert arcs == {("p", "pump_inlet_to_raw", "p.raw.outlet")}


@pytest.mark.unit
def test_a_utility_port_connects_to_its_resource_like_connect_utilities():
    m = _plain_plant()
    p = m.p
    m.electricity_utility = SimpleResource(resource="electricity", units="kW")
    p.electricity = Resource(property_package=m.electricity_utility)
    p.grid = GridConnection()

    arc = p.pump.utility_electricity.connect_to(p.electricity)
    added = connect_utilities(p)

    assert arc.local_name == "pump_utility_electricity_to_electricity"
    assert arc.source is p.electricity.connection
    # connect_utilities leaves the hand-wired port alone and wires the rest
    assert [a.local_name for a in added] == ["grid_utility_electricity_to_electricity"]


@pytest.mark.unit
def test_resource_ends_is_the_one_rule_for_a_resource_arcs_direction():
    m = _plain_plant()
    p = m.p
    p.raw = Resource(property_package=m.properties)
    m.electricity_utility = SimpleResource(resource="electricity", units="kW")
    p.electricity = Resource(property_package=m.electricity_utility)

    assert resource_ends(p.pump.inlet, p.raw, draws=True) == (
        p.raw.outlet,
        p.pump.inlet,
    )
    assert resource_ends(p.pump.outlet, p.raw, draws=False) == (
        p.pump.outlet,
        p.raw.inlet,
    )
    # a utility resource supplies from its one port, its connection
    assert resource_supply(p.electricity) is p.electricity.connection
    assert resource_ends(p.pump.utility_electricity, p.electricity, draws=True) == (
        p.electricity.connection,
        p.pump.utility_electricity,
    )
    with pytest.raises(FlexConfigError, match="can't feed it"):
        resource_ends(p.pump.outlet, p.electricity, draws=False)


@pytest.mark.unit
def test_a_spec_feeding_a_utility_resource_names_the_problem():
    """The spec build shares resource_ends, so this is no longer an AttributeError."""
    elements = [
        {"kind": "plant", "name": "p"},
        *grid_elements("p"),
        pump("p.pump", connections=[{"port": "outlet", "to": "p.electricity"}]),
    ]

    with pytest.raises(FlexConfigError, match="utility resource.*can't feed it"):
        build_model(spec_dict(*elements))


# --- the RTN works on arcs built with connect_to --------------------------------


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_plant_wired_with_connect_to_solves_like_one_wired_by_hand():
    assert _solve(_connected_plant()) == pytest.approx(_solve(_arc_plant()))


@pytest.mark.component
@pytest.mark.needs_highs
def test_task_ports_move_arcs_built_with_connect_to():
    m = _connected_plant(ports=True)

    validate_rtn(m)
    assert m.p.treatment.port_units["pump_inlet"] is m.p.pump.inlet
    assert m.p.find_component("pump_inlet_to_raw") is None  # moved onto the task
    assert _solve(m) == pytest.approx(_solve(_arc_plant(ports=True)))


# --- mistakes -------------------------------------------------------------------


@pytest.mark.unit
def test_connecting_the_same_ports_twice_asks_for_a_name():
    m = _plain_plant()
    m.p.pump.outlet.connect_to(m.p.tank.inlet)

    with pytest.raises(FlexConfigError, match="name="):
        m.p.pump.outlet.connect_to(m.p.tank.inlet)
    m.p.pump.outlet.connect_to(m.p.tank.inlet, name="second_line")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("ends", "match"),
    [
        (lambda p: (p.pump.outlet, p.tank), "is neither|joins two ports"),
        (lambda p: (p.pump.outlet, p.pump.outlet), "both ends"),
        (lambda p: (p.raw, p.raw.inlet), "both resources"),
    ],
)
def test_connect_refuses_ends_it_cant_join(ends, match):
    m = _plain_plant()
    m.p.raw = Resource(property_package=m.properties)

    with pytest.raises(FlexConfigError, match=match):
        connect(*ends(m.p))


@pytest.mark.unit
def test_connect_refuses_ports_on_two_models_and_ends_in_its_arguments():
    first, second = _plain_plant(), _plain_plant()

    with pytest.raises(FlexConfigError, match="different models"):
        connect(first.p.pump.outlet, second.p.tank.inlet)
    with pytest.raises(FlexConfigError, match="sets the arc's ends"):
        connect(first.p.pump.outlet, first.p.tank.inlet, ports=())


@pytest.mark.unit
def test_a_resource_needs_a_side_when_the_port_has_no_direction():
    m = _connected_plant(ports=True)
    p = m.p
    p.spare = Resource(property_package=m.properties)

    # a task's port records no direction, so the resource's side must be named
    with pytest.raises(FlexConfigError, match="spare.outlet or"):
        p.treatment.pump_inlet.connect_to(p.spare)


# --- the direction warning ------------------------------------------------------


@pytest.mark.unit
def test_an_arc_out_of_an_inlet_warns():
    m = _plain_plant()

    with pytest.warns(FlexConnectionWarning, match="runs backwards") as caught:
        m.p.tank.inlet.connect_to(m.p.pump.outlet)

    assert "'p.tank.inlet' is an inlet and 'p.pump.outlet' is an outlet" in str(
        caught[0].message
    )
    assert caught[0].filename == __file__  # points at the caller's line


@pytest.mark.unit
def test_a_resource_side_against_the_unit_port_warns():
    m = _plain_plant()
    m.p.raw = Resource(property_package=m.properties)

    with pytest.warns(FlexConnectionWarning, match="is an inlet"):
        m.p.pump.inlet.connect_to(m.p.raw.inlet)


@pytest.mark.unit
@pytest.mark.parametrize("indexed", [False, True])
def test_a_backwards_spec_connection_warns_in_the_specs_terms(indexed):
    index = {"index": "p.s"} if indexed else {}
    to = "p.ro[{i}].outlet" if indexed else "p.ro.outlet"
    connection = {"port": "inlet", "to": to}
    elements = [
        {"kind": "plant", "name": "p"},
        *grid_elements("p"),
        {"kind": "set", "name": "p.s", "values": [0, 1]},
        unit("p.tank", connections=[connection], **index),
        pump("p.ro", **index),
    ]

    with pytest.warns(FlexConnectionWarning) as caught:
        build_model(spec_dict(*elements), expand_arcs=False)

    (warning,) = [w for w in caught if w.category is FlexConnectionWarning]
    message = str(warning.message)
    assert f"Spec connection on 'p.tank', port 'inlet' to '{to}'" in message
    assert "Swap 'port' and 'to'" in message
    assert '"directed": false' in message

    connection["directed"] = False
    with warnings.catch_warnings():
        warnings.simplefilter("error", FlexConnectionWarning)
        build_model(spec_dict(*elements), expand_arcs=False)


@pytest.mark.unit
def test_arcs_the_right_way_or_undirected_do_not_warn():
    m = _plain_plant()
    m.p.raw = Resource(property_package=m.properties)

    with warnings.catch_warnings():
        warnings.simplefilter("error", FlexConnectionWarning)
        m.p.pump.outlet.connect_to(m.p.tank.inlet)
        m.p.tank.outlet.connect_to(m.p.pump.inlet, directed=False)
        m.p.pump.inlet.connect_to(m.p.raw)
