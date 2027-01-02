"""Tests for the logic, ramp and extension element kinds of the flat spec."""

import pytest

from flexcore.config.io import load_spec
from flexcore.config.spec import KINDS, SCHEMA_VERSION, FlowsheetSpec
from flexcore.tests.config.test_spec import (
    PACKAGE,
    TIME,
    plant,
    rejects,
    spec_dict,
    unit,
)

KW = {"value": 0.0, "units": "kW"}
KW_MAX = {"value": 10.0, "units": "kW"}


def pump(name="p.a", **fields):
    """Return a pump unit element dict."""
    return unit(name, unit_model_class="Pump", **fields)


def status(unit_name="p.a", **fields):
    """Return a status element dict on ``unit_name``."""
    return {
        "kind": "status",
        "unit": unit_name,
        "variable": "power_electrical",
        "min_output": KW,
        "max_output": KW_MAX,
        **fields,
    }


def trains():
    """Return a set and an indexed pump over it, inside plant p."""
    return (
        {"kind": "set", "name": "p.trains", "values": [0, 1]},
        pump("p.ro", index="p.trains"),
    )


def accepts(*elements) -> FlowsheetSpec:
    """Validate a spec of plant p plus ``elements``."""
    return FlowsheetSpec.model_validate(spec_dict(plant(), *elements))


@pytest.mark.unit
def test_new_kinds_are_registered_immutable():
    new = {
        "status": "logic",
        "startup_shutdown": "logic",
        "dwell": "logic",
        "bypass": "logic",
        "ramp": "ramping",
        "startup_delay": "logic",
        "conditional": "logic",
        "parallel_group": "logic",
        "soft_limit": "soft_limits",
        "extension": "extensions",
    }

    assert {kind: KINDS[kind] for kind in new} == {
        kind: (stage, False) for kind, stage in new.items()
    }


@pytest.mark.unit
def test_every_logic_kind_validates():
    spec = accepts(
        pump(),
        pump("p.b"),
        status(),
        status("p.b"),
        {"kind": "startup_shutdown", "unit": "p.a", "min_up": 3, "min_down": 2},
        {"kind": "dwell", "unit": "p.a", "variable": "flow_in", "k": 2},
        {"kind": "bypass", "unit": "p.a", "variable": "flow_in", "max": KW},
        {
            "kind": "ramp",
            "unit": "p.a",
            "variable": "power_electrical",
            "ramp_up": 1.0,
            "units": "kW/h",
        },
        {"kind": "startup_delay", "unit": "p.b", "upstream": "p.a", "k": 1},
        {"kind": "conditional", "unit": "p.a", "implies": "p.b", "state": "off"},
        {"kind": "parallel_group", "units": ["p.a", "p.b"]},
        {"kind": "extension", "entry_point": "pkg.mod:fn", "name": "extra"},
    )

    assert len(spec.of_kind(*KINDS)) == len(spec.elements)


@pytest.mark.unit
def test_quantity_needs_exactly_value_and_units():
    rejects(
        spec_dict(plant(), pump(), status(min_output={"value": 0.0})),
        "value",
        "units",
    )


@pytest.mark.unit
def test_quantity_may_be_a_plain_number():
    accepts(pump(), status(min_output=0.0, max_output=10.0))


@pytest.mark.unit
@pytest.mark.parametrize(
    "element",
    [
        {"kind": "startup_shutdown", "unit": "p.a", "min_up": 0},
        {"kind": "dwell", "unit": "p.a", "variable": "flow_in", "k": 0},
        {
            "kind": "ramp",
            "unit": "p.a",
            "variable": "x",
            "ramp_up": 1,
            "units": "kW/h",
            "window": 0,
        },
    ],
    ids=["min_up", "dwell_k", "window"],
)
def test_counts_must_be_at_least_one(element):
    rejects(spec_dict(plant(), pump(), status(), element), "greater than or equal to 1")


@pytest.mark.unit
def test_unit_reference_must_name_a_unit_element():
    rejects(spec_dict(plant(), pump(), status("p.nope")), "p.nope", "no such unit")


@pytest.mark.unit
def test_unit_reference_may_name_a_member_of_an_indexed_unit():
    accepts(*trains(), status("p.ro[1]"))


@pytest.mark.unit
def test_member_reference_must_be_in_the_set():
    rejects(spec_dict(plant(), *trains(), status("p.ro[5]")), "p.ro[5]")


@pytest.mark.unit
def test_member_reference_needs_an_indexed_unit():
    rejects(spec_dict(plant(), pump(), status("p.a[0]")), "p.a[0]")


@pytest.mark.unit
@pytest.mark.parametrize("field", ["implies", "upstream"])
def test_cross_unit_references_must_resolve(field):
    kind = "conditional" if field == "implies" else "startup_delay"
    element = {"kind": kind, "unit": "p.a", field: "p.zz"}
    if kind == "startup_delay":
        element["k"] = 1
    rejects(spec_dict(plant(), pump(), status(), element), "p.zz")


@pytest.mark.unit
def test_parallel_group_units_must_resolve():
    group = {"kind": "parallel_group", "units": ["p.a", "p.zz"], "order_status": False}
    rejects(spec_dict(plant(), pump(), group), "p.zz")


@pytest.mark.unit
def test_ramp_needs_a_direction():
    ramp = {"kind": "ramp", "unit": "p.a", "variable": "x", "units": "kW/h"}
    rejects(spec_dict(plant(), pump(), ramp), "ramp_up", "ramp_down")


@pytest.mark.unit
@pytest.mark.parametrize(
    "element",
    [
        status(),
        {"kind": "startup_shutdown", "unit": "p.a"},
        {"kind": "bypass", "unit": "p.a", "variable": "flow_in", "max": KW},
        {"kind": "dwell", "unit": "p.a", "variable": "flow_in", "k": 2},
        {
            "kind": "ramp",
            "unit": "p.a",
            "variable": "flow_in",
            "ramp_up": 1.0,
            "units": "m^3/h^2",
        },
        {"kind": "conditional", "unit": "p.a", "implies": "p.b"},
    ],
    ids=["status", "startup_shutdown", "bypass", "dwell", "ramp", "conditional"],
)
def test_duplicate_logic_is_an_error(element):
    base = [pump(), pump("p.b"), status("p.b")]
    if element["kind"] != "status":
        base.append(status())
    rejects(spec_dict(plant(), *base, element, dict(element)), "twice")


@pytest.mark.unit
def test_logic_on_an_indexed_unit_and_its_member_is_a_duplicate():
    rejects(spec_dict(plant(), *trains(), status("p.ro"), status("p.ro[0]")), "twice")


@pytest.mark.unit
def test_ramps_with_different_component_names_are_not_duplicates():
    ramp = {
        "kind": "ramp",
        "unit": "p.a",
        "variable": "flow_in",
        "ramp_up": 1.0,
        "units": "m^3/h^2",
    }
    accepts(pump(), ramp, {**ramp, "component_name": "slow", "window": 2})


@pytest.mark.unit
def test_extension_names_are_unique():
    ext = {"kind": "extension", "entry_point": "pkg.mod:fn", "name": "extra"}
    rejects(spec_dict(plant(), ext, dict(ext)), "extra")


@pytest.mark.unit
def test_extension_objective_needs_no_costing_element():
    without_costing = spec_dict(
        {"kind": "objective", "expression": "extension"}, base=(TIME, PACKAGE)
    )
    FlowsheetSpec.model_validate(without_costing)


@pytest.mark.unit
def test_a_0_1_0_spec_migrates_to_the_current_version():
    data = spec_dict(plant())
    data["schema_version"] = "0.1.0"

    assert load_spec(data).schema_version == SCHEMA_VERSION


def resource(name="p.gas", **fields):
    """Return a resource element dict."""
    return {
        "kind": "resource",
        "name": name,
        "property_package": PACKAGE["name"],
        **fields,
    }


@pytest.mark.unit
def test_resource_kind_builds_with_the_topology():
    # utilities are reached by arcs like streams, so every resource builds with
    # the units it connects
    assert KINDS["resource"] == ("topology", False)


@pytest.mark.unit
def test_resource_must_name_a_property_package_element():
    rejects(spec_dict(plant(), resource(property_package="oil")), "oil")


@pytest.mark.unit
def test_a_utility_package_is_not_the_auto_package_of_a_unit():
    gas = {
        "kind": "property_package",
        "name": "gas_utility",
        "property_class": "SimpleResource",
        "options": {"resource": "natural_gas", "units": "m^3/hr"},
    }

    accepts(pump(), gas, resource(property_package="gas_utility"))


@pytest.mark.unit
def test_resource_has_no_carrier_field():
    rejects(spec_dict(plant(), resource(carrier="natural_gas")), "carrier")


@pytest.mark.unit
@pytest.mark.parametrize(
    "field", ["balance", "stock", "lower", "upper", "initial", "units", "contents"]
)
def test_resource_has_no_balance_type_bounds_level_or_units_fields(field):
    # a resource is always strictly balanced; feeds and products are tasks
    rejects(spec_dict(plant(), resource(**{field: 1.0})), field)


def attached(*connections):
    """Return a pump whose connections are the given (port, to) pairs."""
    return pump(connections=[{"port": p, "to": to} for p, to in connections])


@pytest.mark.unit
def test_connection_may_name_a_resource_node_shared_by_many_ports():
    FlowsheetSpec.model_validate(
        spec_dict(
            plant(),
            attached(("inlet", "p.gas"), ("outlet", "p.gas")),
            pump("p.b", connections=[{"port": "inlet", "to": "p.gas"}]),
            resource(),
        )
    )


@pytest.mark.unit
def test_a_port_may_take_several_arcs_and_the_build_checks_they_sum():
    # whether a port's flow sums over its arcs is a property of the built port,
    # so the spec leaves it to the build
    feeder = pump("p.b", connections=[{"port": "outlet", "to": "p.a.inlet"}])
    accepts(
        attached(("inlet", "p.gas"), ("inlet", "p.oil")), resource(), resource("p.oil")
    )
    accepts(attached(("inlet", "p.gas")), feeder, resource())


@pytest.mark.unit
def test_the_same_connection_twice_is_refused():
    rejects(
        spec_dict(
            plant(), attached(("inlet", "p.gas"), ("inlet", "p.gas")), resource()
        ),
        "twice",
    )


@pytest.mark.unit
def test_connection_to_a_node_must_be_directed_and_unindexed():
    undirected = pump(connections=[{"port": "inlet", "to": "p.gas", "directed": False}])
    rejects(spec_dict(plant(), undirected, resource()), "resource node")
    indexed = pump(connections=[{"port": "inlet", "to": "p.gas", "index": "s"}])
    rejects(
        spec_dict(
            plant(), indexed, resource(), {"kind": "set", "name": "s", "values": [0]}
        ),
        "resource node",
    )


@pytest.mark.unit
def test_a_resource_may_sit_at_the_model_root_or_under_another_plant():
    other = {"kind": "plant", "name": "q"}
    FlowsheetSpec.model_validate(
        spec_dict(plant(), other, attached(("inlet", "q.gas")), resource("q.gas"))
    )
    FlowsheetSpec.model_validate(
        spec_dict(plant(), attached(("inlet", "gas")), resource("gas"))
    )


@pytest.mark.unit
def test_resource_parent_must_be_a_plant_or_network():
    rejects(spec_dict(plant(), pump(), resource("p.a.gas")), "allowed parent kinds")


@pytest.mark.unit
def test_resource_may_sit_under_a_network():
    accepts_network = spec_dict({"kind": "network", "name": "n"}, resource("n.gas"))
    FlowsheetSpec.model_validate(accepts_network)


@pytest.mark.unit
def test_resource_names_are_unique():
    rejects(
        spec_dict(plant(), resource(), resource()),
        "already used by another element",
    )


SOFT = {"kind": "soft_limit", "target": "p.a.flow_in", "max_violation": 1, "cost": 2}


@pytest.mark.unit
def test_a_soft_limit_covers_both_sides_by_default():
    (element,) = accepts(pump(), SOFT).of_kind("soft_limit")
    assert element.side == "both"


@pytest.mark.unit
@pytest.mark.parametrize("field", ["max_violation", "cost"])
def test_a_soft_limit_needs_a_largest_violation_and_a_cost_above_zero(field):
    rejects(spec_dict(plant(), pump(), {**SOFT, field: 0}), "greater than 0")


@pytest.mark.unit
def test_a_limit_is_soft_only_once():
    rejects(spec_dict(plant(), pump(), SOFT, {**SOFT, "side": "upper"}), "twice")
