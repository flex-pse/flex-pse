"""SimpleUtility: the property block a utility takes its name and units from."""

import pyomo.environ as pyo
import pytest

from flexcore.exceptions import FlexConfigError
from flexops import Resource, SimpleUtility
from flexops.properties import PROPERTY_PACKAGES
from flexops.testing import dummy_time_block


@pytest.mark.unit
def test_a_utility_package_holds_its_resource_and_units():
    m = pyo.ConcreteModel()

    m.power = SimpleUtility(resource="electricity", units="kW")

    assert m.power.config.resource == "electricity"
    assert m.power.flow_name == "power"
    assert PROPERTY_PACKAGES["SimpleUtility"] is SimpleUtility


@pytest.mark.unit
@pytest.mark.parametrize("options", [{}, {"resource": ""}, {"units": "kW"}])
def test_a_utility_package_needs_a_resource(options):
    m = pyo.ConcreteModel()

    with pytest.raises(FlexConfigError, match="resource name"):
        m.power = SimpleUtility(**options)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("resource", "kind", "flow"),
    [("electricity", "power", "power"), ("natural_gas", "fuel", "fuel_volume_flow")],
)
def test_a_utility_takes_its_kind_and_flow_from_its_resource(resource, kind, flow):
    m = pyo.ConcreteModel()

    m.package = SimpleUtility(resource=resource)

    assert m.package.kind == kind
    assert m.package.get_flow_basis_var_name() == flow


@pytest.mark.unit
def test_a_utility_in_units_other_than_its_kinds_is_refused():
    """Units are global, so a unit's utility port never needs a conversion."""
    m = pyo.ConcreteModel()

    with pytest.raises(FlexConfigError, match="kW") as excinfo:
        m.power = SimpleUtility(resource="electricity", units="MW")

    assert excinfo.value.field == "units"


@pytest.mark.unit
def test_a_utility_resource_builds_ports_like_any_stream():
    m = dummy_time_block(2)
    m.power = SimpleUtility(resource="electricity")

    m.node = Resource(property_package=m.power)

    assert m.node.utility_name == "electricity"
    assert set(m.node.inlet.vars) == {"power"}
    assert set(m.node.outlet.vars) == {"power"}
