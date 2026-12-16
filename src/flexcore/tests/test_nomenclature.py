"""The metered carriers, their class and their units."""

import pytest

from flexcore import nomenclature as nm


@pytest.mark.unit
def test_every_carrier_has_a_class_and_units():
    assert set(nm.UTILITY_CARRIERS) == set(nm.UtilityCarrier)
    for kind, units in nm.UTILITY_CARRIERS.values():
        assert kind in nm.UtilityKind
        assert units


@pytest.mark.unit
def test_electricity_is_power_in_kw_and_natural_gas_is_fuel_in_cubic_metres():
    assert nm.UTILITY_CARRIERS[nm.UtilityCarrier.ELECTRICITY] == (
        nm.UtilityKind.POWER,
        "kW",
    )
    assert nm.UTILITY_CARRIERS[nm.UtilityCarrier.NATURAL_GAS] == (
        nm.UtilityKind.FUEL,
        "m^3/hr",
    )


@pytest.mark.unit
def test_natural_gas_is_the_only_fuel_carrier_for_now():
    assert nm.carriers_of_kind(nm.UtilityKind.FUEL) == (nm.UtilityCarrier.NATURAL_GAS,)
    assert nm.carriers_of_kind(nm.UtilityKind.POWER) == (nm.UtilityCarrier.ELECTRICITY,)


@pytest.mark.unit
def test_a_carrier_flex_pse_does_not_meter_is_refused():
    with pytest.raises(ValueError, match="steam"):
        nm.UtilityCarrier("steam")


@pytest.mark.unit
def test_a_carrier_compares_equal_to_its_name():
    assert nm.UtilityCarrier.ELECTRICITY == "electricity"
    assert {"electricity": 1}[nm.UtilityCarrier.ELECTRICITY] == 1
