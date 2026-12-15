"""SimpleResource: a material stream with one flow, in units its config names."""

import pyomo.environ as pyo
import pytest
from pyomo.environ import units as pyunits
from pyomo.util.check_units import assert_units_equivalent

from flexcore.exceptions import FlexConfigError
from flexcore.nomenclature import UtilityCarrier
from flexops import Resource, SimpleResource, TimeBlock


def _time_block():
    m = pyo.ConcreteModel()
    m.time_block = TimeBlock(
        start_date="2025-07-08",
        end_date="2025-07-08T03:00",
        time_step=1 * pyunits.hr,
    )
    return m


@pytest.mark.unit
def test_the_flow_is_indexed_by_time_and_its_one_phase_in_the_configured_units():
    m = _time_block()
    m.biogas = SimpleResource(resource="biogas", units="m^3/hr")

    m.node = Resource(property_package=m.biogas)

    flow = m.node.inlet_state.flow
    assert list(flow) == [(t, "Stream") for t in m.time_block.time_index]
    assert_units_equivalent(flow[0, "Stream"], pyunits.m**3 / pyunits.hr)
    assert m.node.inlet.vars.keys() == {"flow"}


@pytest.mark.unit
@pytest.mark.parametrize("options", [{}, {"units": "m^3/hr"}, {"resource": "biogas"}])
def test_a_resource_needs_both_a_name_and_units(options):
    m = _time_block()

    with pytest.raises(FlexConfigError) as excinfo:
        m.biogas = SimpleResource(**options)

    assert excinfo.value.field in {"resource", "units"}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "units"), [("electricity", "kW"), ("natural_gas", "m^3/hr")]
)
def test_a_metered_utility_name_makes_a_utility_package(name, units):
    m = _time_block()

    m.utility = SimpleResource(resource=name, units=units)

    assert m.utility.utility == UtilityCarrier(name)


@pytest.mark.unit
def test_any_other_name_is_a_stream_with_no_utility():
    m = _time_block()

    m.biogas = SimpleResource(resource="biogas", units="m^3/hr")

    assert m.biogas.utility is None


@pytest.mark.unit
@pytest.mark.parametrize(
    ("name", "units"), [("electricity", "MW"), ("natural_gas", "kg/hr")]
)
def test_a_metered_utility_must_use_its_fixed_units(name, units):
    m = _time_block()

    with pytest.raises(FlexConfigError) as excinfo:
        m.utility = SimpleResource(resource=name, units=units)

    assert excinfo.value.field == "units"
