"""NetworkBlock: plant composition, no double-counting, product aggregation (§3.3)."""

import logging

import pyomo.environ as pyo
import pytest
from idaes.core import declare_process_block_class
from pyomo.common.config import ConfigValue
from pyomo.environ import units as pyunits
from pyomo.network import Arc
from pyomo.repn import generate_standard_repn
from pyomo.util.calc_var_value import calculate_variable_from_constraint

from flexcore import nomenclature as nm
from flexops import NetworkBlock, PlantBlock
from flexops.core.ops_block import OpsBlockData
from flexops.testing import dummy_time_block
from flexops.tests.fixtures.utility_units import add_grid
from flexops.unit_models import ConstantEnergyIntensityModel

_POWER_KW = {"plant_a": 3.0, "plant_b": 7.0}


@declare_process_block_class("DummyFuelUnit")
class DummyFuelUnitData(OpsBlockData):
    """A minimal unit that registers one named fuel-usage flow."""

    CONFIG = OpsBlockData.CONFIG()
    CONFIG.declare(
        "fuel_name",
        ConfigValue(default="natural_gas", domain=str, description="Fuel name."),
    )

    def build(self) -> None:
        super().build()
        tb = self._find_time_block()
        usage = pyo.Var(
            tb.time_index,
            initialize=0.0,
            units=pyunits.m**3 / pyunits.hr,
            doc="Fuel usage flow.",
        )
        self.add_component(f"{nm.FUEL_USAGE}_{self.config.fuel_name}", usage)
        self.register_fuel_usage(usage, fuel_name=self.config.fuel_name)


# ``declare_process_block_class`` injects the constructible ``DummyFuelUnit``
# wrapper into this module's namespace at runtime; bind the name explicitly so
# static tools (ruff) resolve it.
DummyFuelUnit = globals()["DummyFuelUnit"]


def _network(n: int = 3, gas: bool = False):
    """Build a two-plant network, each plant on the grid, with a gas main if ``gas``."""
    m = dummy_time_block(n)
    m.network = NetworkBlock(time_block=m.time_block)
    for name in _POWER_KW:
        m.network.add_component(name, PlantBlock(time_block=m.time_block))
        plant = m.network.find_component(name)
        plant.surrogate = ConstantEnergyIntensityModel(property_package=m.properties)
        if gas:
            plant.gen = DummyFuelUnit(fuel_name="natural_gas")
        add_grid(plant, fuels=("natural_gas",) if gas else (), expand=False)
    # An inter-plant connection between the two plants' unit ports.
    m.network.plant_a_to_b = Arc(
        source=m.network.plant_a.surrogate.outlet,
        destination=m.network.plant_b.surrogate.inlet,
    )
    m.network._build_aggregates()
    for name, kw in _POWER_KW.items():
        plant = m.network.find_component(name)
        for t in m.time_block.time_index:
            plant.surrogate.power_electrical[t].fix(kw)
            plant.grid.imported[t].fix(kw)
            if gas:
                plant.natural_gas_main.imported[t].fix(2.0)
    return m


@pytest.mark.unit
def test_network_aggregates_over_plants():
    """Network total == sum of plant totals == sum of the grids' imports."""
    m = _network()
    total = sum(_POWER_KW.values())
    for t in m.time_block.time_index:
        plant_totals = sum(
            pyo.value(m.network.find_component(name).total_electrical_power[t])
            for name in _POWER_KW
        )
        assert pyo.value(m.network.total_electrical_power[t]) == pytest.approx(
            total, rel=1e-6
        )
        assert plant_totals == pytest.approx(total, rel=1e-6)
        assert pyo.value(m.network.total_thermal_power[t]) == pytest.approx(
            0.0, abs=1e-9
        )


@pytest.mark.unit
def test_no_double_count_units():
    """Each grid's import and export appear exactly once, and no unit draw does."""
    m = _network()
    meters = [m.network.find_component(name).grid for name in _POWER_KW]
    expected = [(id(g.imported[0]), 1.0) for g in meters] + [
        (id(g.exported[0]), -1.0) for g in meters
    ]
    # A fixed Var folds into the linear repn's constant, so read with imports free.
    for g in meters:
        g.imported[0].unfix()
    repn = generate_standard_repn(
        m.network.total_electrical_power[0].expr, compute_values=True
    )
    found = sorted(zip(map(id, repn.linear_vars), repn.linear_coefs, strict=True))
    assert found == sorted((i, pytest.approx(c)) for i, c in expected)


@pytest.mark.unit
def test_network_aggregates_fuel_usage_over_plants():
    """Network total_fuel_usage == sum of each plant's own fuel total."""
    m = _network(gas=True)
    for t in m.time_block.time_index:
        plant_totals = sum(
            pyo.value(m.network.find_component(name).total_fuel_usage["natural_gas", t])
            for name in _POWER_KW
        )
        assert pyo.value(m.network.total_fuel_usage["natural_gas", t]) == pytest.approx(
            4.0, rel=1e-6
        )
        assert plant_totals == pytest.approx(4.0, rel=1e-6)


@pytest.mark.unit
def test_no_double_count_fuel_usage():
    """Each gas main's import and export appear once, with no unit's burn alongside."""
    m = _network(gas=True)
    mains = [m.network.find_component(name).natural_gas_main for name in _POWER_KW]
    for g in mains:
        g.imported[0].unfix()
    repn = generate_standard_repn(
        m.network.total_fuel_usage["natural_gas", 0].expr, compute_values=True
    )
    expected = [(id(g.imported[0]), 1.0) for g in mains] + [
        (id(g.exported[0]), -1.0) for g in mains
    ]
    found = sorted(zip(map(id, repn.linear_vars), repn.linear_coefs, strict=True))
    assert found == sorted((i, pytest.approx(c)) for i, c in expected)


@pytest.mark.unit
def test_network_aggregates_registered_products():
    """A product registered on each plant is summed across the network."""
    m = _network()
    for name in _POWER_KW:
        plant = m.network.find_component(name)
        plant.register_product(plant.surrogate.flow_in, name="permeate")
    m.network._build_aggregates()

    for name in _POWER_KW:
        plant = m.network.find_component(name)
        for t in m.time_block.time_index:
            plant.surrogate.flow_in[t].fix(2.0)

    for t in m.time_block.time_index:
        assert pyo.value(m.network.total_product["permeate", t]) == pytest.approx(
            4.0, rel=1e-6
        )


@pytest.mark.unit
def test_network_requires_like_quality_to_mix():
    """Registered product qualities are constrained equal across contributors."""
    m = _network()
    for name in _POWER_KW:
        plant = m.network.find_component(name)
        plant.quality = pyo.Var(
            m.time_block.time_index,
            initialize=100.0,
            units=pyunits.kg / pyunits.m**3,
            doc="Product total dissolved solids.",
        )
        plant.register_product(
            plant.surrogate.flow_in, name="permeate", quality=plant.quality
        )
    m.network._build_aggregates()

    quality_eq = m.network.find_component("eq_product_quality")
    assert quality_eq is not None
    m.network.plant_a.quality[0].fix(100.0)
    m.network.plant_b.quality[0].fix(150.0)
    assert pyo.value(quality_eq["permeate", "plant_b", 0].body) == pytest.approx(
        150.0 - 100.0, rel=1e-6
    )


@pytest.mark.unit
def test_add_link_constrains_two_plant_quantities():
    """add_link builds a network-level equality between two plant quantities."""
    m = _network()
    m.network.add_link(
        "product_to_feed",
        m.network.plant_a.surrogate.flow_out,
        m.network.plant_b.surrogate.flow_in,
    )
    m.network.plant_a.surrogate.flow_out[0].fix(5.0)
    m.network.plant_b.surrogate.flow_in[0].fix(4.0)
    assert pyo.value(m.network.product_to_feed[0].body) == pytest.approx(
        4.0 - 5.0, rel=1e-6
    )


def _propagate_aggregate(network, name: str) -> None:
    """Compute ``network.<name>`` from its ``eq_<name>`` constraint (no solve)."""
    var = network.find_component(name)
    constraint = network.find_component(f"eq_{name}")
    for t in var:
        calculate_variable_from_constraint(var[t], constraint[t])


@pytest.mark.unit
def test_add_subset_aggregate_sums_only_named_plants():
    """The aggregate sums the given plants' quantity, not every plant in the network."""
    m = _network()
    m.network.add_subset_aggregate([m.network.plant_a], "total_electrical_power")
    _propagate_aggregate(m.network, "aggregate_total_electrical_power")

    assert m.network.find_component("eq_aggregate_total_electrical_power") is not None
    for t in m.time_block.time_index:
        assert pyo.value(
            m.network.aggregate_total_electrical_power[t]
        ) == pytest.approx(_POWER_KW["plant_a"], rel=1e-6)


@pytest.mark.unit
def test_add_subset_aggregate_custom_name():
    """A caller-supplied name= is used for the Var/Constraint instead of the default."""
    m = _network()
    m.network.add_subset_aggregate(
        [m.network.plant_a], "total_electrical_power", name="plant_a_power"
    )

    assert m.network.find_component("plant_a_power") is not None
    assert m.network.find_component("eq_plant_a_power") is not None
    assert m.network.find_component("aggregate_total_electrical_power") is None


@pytest.mark.unit
def test_add_subset_aggregate_warns_on_missing_component(caplog):
    """A plant missing the named component is skipped, with a logged warning."""
    m = _network()
    del m.network.plant_b.total_electrical_power

    with caplog.at_level(logging.WARNING, logger="flexops.core.network_block"):
        m.network.add_subset_aggregate(
            [m.network.plant_a, m.network.plant_b], "total_electrical_power"
        )

    assert "plant_b" in caplog.text
    _propagate_aggregate(m.network, "aggregate_total_electrical_power")
    for t in m.time_block.time_index:
        assert pyo.value(
            m.network.aggregate_total_electrical_power[t]
        ) == pytest.approx(_POWER_KW["plant_a"], rel=1e-6)


@pytest.mark.unit
def test_add_subset_aggregate_replaces_in_place_by_default():
    """Reusing a name updates the existing Constraint's body rather than deleting it."""
    m = _network()
    m.network.add_subset_aggregate([m.network.plant_a], "total_electrical_power")
    var = m.network.find_component("aggregate_total_electrical_power")
    constraint = m.network.find_component("eq_aggregate_total_electrical_power")

    m.network.add_subset_aggregate(
        [m.network.plant_a, m.network.plant_b], "total_electrical_power"
    )

    assert m.network.find_component("aggregate_total_electrical_power") is var
    assert m.network.find_component("eq_aggregate_total_electrical_power") is constraint
    _propagate_aggregate(m.network, "aggregate_total_electrical_power")
    total = sum(_POWER_KW.values())
    for t in m.time_block.time_index:
        assert pyo.value(
            m.network.aggregate_total_electrical_power[t]
        ) == pytest.approx(total, rel=1e-6)


@pytest.mark.unit
def test_add_subset_aggregate_replace_false_warns_and_keeps_existing(caplog):
    """replace=False leaves the existing aggregate untouched and logs a warning."""
    m = _network()
    m.network.add_subset_aggregate([m.network.plant_a], "total_electrical_power")
    _propagate_aggregate(m.network, "aggregate_total_electrical_power")

    with caplog.at_level(logging.WARNING, logger="flexops.core.network_block"):
        m.network.add_subset_aggregate(
            [m.network.plant_a, m.network.plant_b],
            "total_electrical_power",
            replace=False,
        )

    assert "aggregate_total_electrical_power" in caplog.text
    for t in m.time_block.time_index:
        assert pyo.value(
            m.network.aggregate_total_electrical_power[t]
        ) == pytest.approx(_POWER_KW["plant_a"], rel=1e-6)


# -- boundary (feed/product) aggregation ------------------------------------


def _network_with_boundaries(n: int = 3):
    """Build a two-plant network, each plant bracketed by a Feed and a Product."""
    from flexops.unit_models import Feed, Product

    m = dummy_time_block(n)
    m.network = NetworkBlock(time_block=m.time_block)
    for name in _POWER_KW:
        m.network.add_component(name, PlantBlock(time_block=m.time_block))
        plant = m.network.find_component(name)
        plant.raw_water = Feed(property_package=m.properties, resource_name="raw_water")
        plant.potable = Product(
            property_package=m.properties, resource_name="potable_water"
        )
    m.network._build_aggregates()
    return m


@pytest.mark.unit
def test_network_sums_each_plant_boundary_total():
    """The network's total_feed/total_product are the sums of the plants' own."""
    m = _network_with_boundaries()
    for name in _POWER_KW:
        plant = m.network.find_component(name)
        for t in m.time_block.time_index:
            plant.raw_water.withdrawal[t].fix(3.0)
            plant.potable.delivery[t].fix(2.0)

    for t in m.time_block.time_index:
        assert pyo.value(m.network.total_feed["raw_water", t]) == pytest.approx(
            6.0, rel=1e-6
        )
        assert pyo.value(m.network.total_product["potable_water", t]) == pytest.approx(
            4.0, rel=1e-6
        )


@pytest.mark.unit
def test_network_feed_total_sums_plant_totals_not_units():
    """A network sums each plant's own total, never re-walking its units (R7)."""
    m = _network_with_boundaries()
    plant_totals = [
        m.network.find_component(name).total_feed["raw_water", 0] for name in _POWER_KW
    ]
    repn = generate_standard_repn(
        m.network.total_feed["raw_water", 0].expr, compute_values=True
    )
    contributors = sorted(id(v) for v in repn.linear_vars)
    unit_withdrawals = [
        m.network.find_component(name).raw_water.withdrawal[0] for name in _POWER_KW
    ]
    # The plant totals are Expressions, so the standard repn resolves them down
    # to each unit's withdrawal exactly once -- no double counting.
    assert contributors == sorted(id(v) for v in unit_withdrawals)
    assert list(repn.linear_coefs) == [pytest.approx(1.0)] * len(unit_withdrawals)
    assert all(total is not None for total in plant_totals)


@pytest.mark.unit
def test_add_link_ties_one_plants_product_to_another_plants_feed():
    """A cross-plant hook needs no new API: add_link takes the two totals."""
    m = _network_with_boundaries()
    m.network.add_link(
        "north_product_to_south_feed",
        pyo.Reference(m.network.plant_a.total_product["potable_water", :]),
        m.network.plant_b.raw_water.withdrawal,
    )
    for t in m.time_block.time_index:
        m.network.plant_a.potable.delivery[t].fix(5.0)
        m.network.plant_b.raw_water.withdrawal[t].fix(4.0)
    assert pyo.value(m.network.north_product_to_south_feed[0].body) == pytest.approx(
        4.0 - 5.0, rel=1e-6
    )
