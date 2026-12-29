"""Every flexops unit-model class round-trips through emit_model and build_model."""

import warnings

import pyomo.environ as pyo
import pytest
from pyomo.environ import units as pyunits

import flexops as fo
from flexcore.config.io import dump_spec
from flexcore.config.schema import UnitCommitmentConfig
from flexcore.exceptions import FlexEmitWarning
from flexops import build_model, emit_model, unit_models
from flexops.core.compare import assert_models_equivalent


def plant_model(gas: bool = False):
    """Return a 3-point model with one property package and an empty plant."""
    m = pyo.ConcreteModel(name="contract")
    m.time_block = fo.TimeBlock(
        start_date="2025-01-01", end_date="2025-01-01T00:45", time_step=15 * pyunits.min
    )
    m.properties = fo.SimpleGasFlow() if gas else fo.SimpleAqueousFlow()
    m.plant = fo.PlantBlock(time_block=m.time_block)
    return m


def simple(unit_class, **options):
    """Return a builder placing ``unit_class(property_package, **options)``."""

    def build():
        m = plant_model()
        m.plant.unit = unit_class(property_package=m.properties, **options)
        return m

    return build


def no_ports(unit_class, **options):
    """Return a builder placing a portless ``unit_class(**options)``."""

    def build():
        m = plant_model()
        m.plant.unit = unit_class(**options)
        return m

    return build


def build_battery():
    m = plant_model()
    m.plant.unit = fo.BatteryModel(
        energy_capacity=10 * pyunits.kWh,
        unit_commitment=UnitCommitmentConfig(status=False),
    )
    return m


def build_boiler():
    m = plant_model(gas=True)
    m.water = fo.SimpleAqueousFlow()
    m.plant.unit = fo.Boiler(
        feedwater_property_package=m.water,
        steam_property_package=m.properties,
        utility_fuel_source="natural_gas",
        heating_values={"natural_gas": 10.5 * pyunits.kWh / pyunits.m**3},
        unit_commitment=UnitCommitmentConfig(status=False),
    )
    return m


def build_combustor():
    m = plant_model(gas=True)
    m.plant.unit = fo.Combustor(property_package=m.properties, inlet_names=("fuel",))
    return m


def build_generic_renewables():
    m = plant_model()
    m.plant.unit = fo.GenericRenewables(
        capacity=10 * pyunits.kW, capacity_factor=[0.2, 0.5, 0.8]
    )
    return m


def build_grid_connection():
    m = plant_model()
    m.plant.unit = fo.GridConnection(
        max_import=5 * pyunits.kW,
        max_export=[1 * pyunits.kW, 2 * pyunits.kW, 0 * pyunits.kW],
    )
    return m


def build_gas_connection():
    m = plant_model()
    m.plant.unit = fo.GasConnection(
        fuel="natural_gas",
        max_import=[5 * pyunits.m**3 / pyunits.hr] * 3,
        max_export=0 * pyunits.m**3 / pyunits.hr,
    )
    return m


def build_digester():
    m = plant_model()
    m.biogas = fo.SimpleGasFlow()
    m.sludge = fo.SimpleAqueousFlow()
    m.plant.unit = fo.Digester(
        inlet_packages={"feed": m.properties},
        biogas_property_package=m.biogas,
        sludge_property_package=m.sludge,
    )
    return m


def build_server():
    m = plant_model()
    m.plant.unit = fo.Server(
        utilization=[0.2, 0.5, 0.8],
        idle_power=4 * pyunits.kW,
        peak_power=12 * pyunits.kW,
    )
    return m


def electrolyzer(unit_class, **options):
    """Return a builder placing ``unit_class`` with liquid and gas packages."""

    def build():
        m = plant_model()
        m.gas = fo.SimpleGasFlow()
        m.plant.unit = unit_class(
            liquid_property_package=m.properties,
            gas_property_package=m.gas,
            **options,
        )
        return m

    return build


CONTRACT_BUILDERS = {
    "AluminumSmelter": no_ports(
        fo.AluminumSmelter,
        n_cells=5,
        rated_current=450 * pyunits.kA,
        max_bath_temperature=1240 * pyunits.K,
    ),
    "CO2Electrolyzer": electrolyzer(fo.CO2Electrolyzer),
    "AncillaryLoad": no_ports(fo.AncillaryLoad, load=[5.0, 6.0, 7.0]),
    "BatteryModel": build_battery,
    "Boiler": build_boiler,
    "Combustor": build_combustor,
    "ConstantEnergyIntensityModel": simple(fo.ConstantEnergyIntensityModel),
    "DIDOBlock": simple(fo.DIDOBlock),
    "Digester": build_digester,
    "Electrolyzer": electrolyzer(fo.Electrolyzer),
    "Exchanger": simple(fo.Exchanger),
    "Feed": simple(fo.Feed, outlet_names=("a",)),
    "GasConnection": build_gas_connection,
    "GenericRenewables": build_generic_renewables,
    "GridConnection": build_grid_connection,
    "Mixer": simple(fo.Mixer, inlet_names=("a", "b")),
    "Product": simple(fo.Product, inlet_names=("a",)),
    "Pump": simple(fo.Pump),
    "ReverseOsmosis": simple(fo.ReverseOsmosis),
    "SIDOBlock": simple(fo.SIDOBlock),
    "SISOBlock": simple(fo.SISOBlock),
    "Server": build_server,
    "SpaceCooling": no_ports(fo.SpaceCooling),
    "Splitter": simple(fo.Splitter, outlet_names=("a", "b")),
    "Tank": simple(fo.Tank),
    "WaterElectrolyzer": electrolyzer(fo.WaterElectrolyzer),
}


@pytest.mark.unit
def test_every_unit_class_has_a_contract_builder():
    # UtilityConnectionData is the abstract base of Grid- and GasConnection.
    assert set(CONTRACT_BUILDERS) == set(unit_models.__all__) - {
        "UtilityConnectionData"
    }


@pytest.mark.unit
@pytest.mark.parametrize("class_name", sorted(CONTRACT_BUILDERS))
def test_unit_class_round_trips(class_name, tmp_path):
    model = CONTRACT_BUILDERS[class_name]()
    with warnings.catch_warnings():
        warnings.simplefilter("error", FlexEmitWarning)
        spec = emit_model(model)
    dump_spec(spec, tmp_path / "spec.json")

    assert_models_equivalent(model, build_model(tmp_path / "spec.json"))
