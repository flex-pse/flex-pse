"""GridConnection and GasConnection: where a utility crosses the plant boundary."""

import pyomo.environ as pyo
import pytest
from pyomo.environ import units as pyunits

from flexcore.exceptions import FlexConfigError
from flexops import PlantBlock, SimpleAqueousFlow
from flexops.core.resources import Resource, connect_utilities
from flexops.properties.simple_utility import SimpleUtility
from flexops.testing import dummy_time_block
from flexops.tests.fixtures.utility_units import (
    GasBurner,
    Generator,
    add_grid,
)
from flexops.unit_models import GasConnection, GridConnection, Pump

_M3HR = pyunits.m**3 / pyunits.hr


def _plant(n: int = 3):
    m = dummy_time_block(n)
    m.plant = PlantBlock(time_block=m.time_block)
    return m


@pytest.mark.unit
@pytest.mark.parametrize(
    ("unit", "prefix", "units"),
    [
        (GridConnection, "grid", pyunits.kW),
        (GasConnection, "gas", _M3HR),
    ],
)
def test_import_and_export_are_nonnegative_vars_in_the_utility_units(
    unit, prefix, units
):
    m = _plant()
    m.plant.unit = unit()
    for var in (m.plant.unit.imported, m.plant.unit.exported):
        assert var.local_name in (f"{prefix}_import", f"{prefix}_export")
        assert set(var.index_set()) == set(m.time_block.time_index)
        assert str(pyunits.get_units(var)) == str(units)
        assert all(var[t].lb == 0.0 and var[t].ub is None for t in var)


@pytest.mark.unit
def test_limits_are_per_period_and_accept_series_and_convertible_units():
    m = _plant()
    m.plant.grid = GridConnection(
        max_import=5 * pyunits.MW,
        min_import=[i * pyunits.kW for i in (0, 1, 2)],
        max_export=[1 * pyunits.kW, 2 * pyunits.kW, 0 * pyunits.kW],
    )
    grid = m.plant.grid
    assert [pyo.value(grid.grid_import_max[t]) for t in range(3)] == [5000.0] * 3
    assert [pyo.value(grid.grid_import_min[t]) for t in range(3)] == [0, 1, 2]
    assert [pyo.value(grid.grid_export_max[t]) for t in range(3)] == [1, 2, 0]
    assert grid.component("grid_export_min") is None


@pytest.mark.unit
def test_a_limit_in_the_wrong_units_or_of_the_wrong_length_raises():
    m = _plant()
    with pytest.raises(FlexConfigError) as excinfo:
        m.plant.grid = GridConnection(max_import=5 * pyunits.m)
    assert excinfo.value.field == "max_import"
    with pytest.raises(FlexConfigError):
        m.plant.gas = GasConnection(max_import=5 * pyunits.kW)
    with pytest.raises(FlexConfigError):
        m.plant.other = GridConnection(max_export=[1 * pyunits.kW, 2 * pyunits.kW])


@pytest.mark.unit
def test_net_import_is_import_less_export():
    m = _plant()
    m.plant.grid = GridConnection()
    grid = m.plant.grid
    grid.grid_import[1].set_value(7.0)
    grid.grid_export[1].set_value(3.0)
    assert pyo.value(grid.net_import[1]) == pytest.approx(4.0)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("unit", "options", "name"),
    [
        (GridConnection, {}, "electricity"),
        (GasConnection, {"fuel": "biogas"}, "biogas"),
    ],
)
def test_the_utility_port_carries_minus_net_import(unit, options, name):
    m = _plant()
    m.plant.unit = unit(**options)
    unit = m.plant.unit
    unit.imported[0].set_value(6.0)
    unit.exported[0].set_value(2.0)
    assert unit.find_component(f"utility_{name}") is not None
    assert pyo.value(unit.utility_draw[0]) == pytest.approx(-4.0)
    assert list(unit._io_registry.utility_draws) == [name]


@pytest.mark.unit
def test_a_connection_registers_no_power_and_has_no_status():
    m = _plant()
    m.plant.grid = GridConnection()
    m.plant.gas = GasConnection()
    for unit in (m.plant.grid, m.plant.gas):
        assert unit._io_registry.power == []
        assert unit.find_component("status") is None
        assert unit.trades_utility


@pytest.mark.unit
def test_only_connections_trade_a_utility():
    from flexops import unit_models

    traders = set()
    for name in unit_models.__all__:
        if name == "UtilityConnectionData":
            continue
        data_class = getattr(unit_models, name)._ComponentDataClass
        if data_class.trades_utility:
            traders.add(name)
    assert traders == {"GridConnection", "GasConnection"}


@pytest.mark.unit
def test_top_level_exports_are_the_unit_model_classes():
    import flexops
    from flexops import unit_models

    assert flexops.GridConnection is unit_models.GridConnection
    assert flexops.GasConnection is unit_models.GasConnection


@pytest.mark.unit
def test_series_limit_from_indexed_param():
    m = dummy_time_block(3)
    m.cap = pyo.Param(
        m.time_block.time_index,
        initialize={0: 4.0, 1: 5.0, 2: 6.0},
        units=pyunits.kW,
    )
    m.plant = PlantBlock(time_block=m.time_block)
    m.plant.grid = GridConnection(min_import=m.cap)
    values = [
        pyo.value(m.plant.grid.grid_import_min[t]) for t in m.time_block.time_index
    ]
    assert values == pytest.approx([4.0, 5.0, 6.0])


@pytest.mark.unit
def test_gas_connection_defaults_to_natural_gas_and_takes_a_fuel_name():
    m = _plant()
    m.plant.gas = GasConnection()
    m.plant.biogas = GasConnection(fuel="biogas")
    assert m.plant.gas.find_component("utility_natural_gas") is not None
    assert m.plant.biogas.find_component("utility_biogas") is not None


@pytest.mark.unit
def test_connections_build_on_the_model_root_as_well_as_in_a_plant():
    m = dummy_time_block(3)
    m.grid = GridConnection(max_import=1 * pyunits.kW)
    m.gas = GasConnection()
    assert m.grid.grid_import_max[0].value == 1.0
    assert str(pyunits.get_units(m.gas.gas_import)) == str(_M3HR)


def _pump_on_grid(**limits):
    m = _plant()
    m.properties = SimpleAqueousFlow()
    m.plant.pump = Pump(
        property_package=m.properties,
        energy_intensity=1.0 * pyunits.kWh / pyunits.m**3,
    )
    flows = m.plant.pump.inlet_state.flow_vol_phase
    for t in m.time_block.time_index:
        flows[t, "Liq"].setlb(0.0)
    grid = add_grid(m.plant, **limits)
    return m, grid, flows


@pytest.mark.component
@pytest.mark.needs_highs
def test_grid_import_covers_the_pump_draw():
    from flexcore.solvers import get_solver

    m, grid, flows = _pump_on_grid()
    for t in m.time_block.time_index:
        flows[t, "Liq"].fix(3.0)
    m.obj = pyo.Objective(expr=sum(grid.grid_import[t] for t in range(3)))
    pyo.assert_optimal_termination(get_solver(model=m).solve(m))
    for t in m.time_block.time_index:
        assert pyo.value(grid.grid_import[t]) == pytest.approx(3.0)
        assert pyo.value(grid.grid_export[t]) == pytest.approx(0.0)


@pytest.mark.component
@pytest.mark.needs_highs
def test_max_import_binds_the_pump_draw():
    from flexcore.solvers import get_solver

    m, grid, flows = _pump_on_grid(max_import=[i * pyunits.kW for i in (2, 4, 6)])
    for t in m.time_block.time_index:
        flows[t, "Liq"].setub(100.0)
    m.obj = pyo.Objective(expr=-sum(flows[t, "Liq"] for t in range(3)))
    pyo.assert_optimal_termination(get_solver(model=m).solve(m))
    assert [pyo.value(flows[t, "Liq"]) for t in range(3)] == pytest.approx([2, 4, 6])
    assert [pyo.value(grid.grid_import[t]) for t in range(3)] == pytest.approx(
        [2, 4, 6]
    )


def _solve_min(m, expr):
    from flexcore.solvers import get_solver

    m.obj = pyo.Objective(expr=expr)
    return get_solver(model=m).solve(m)


def _generator_on_grid(supply, **limits):
    m = _plant()
    m.plant.gen = Generator(kw=10.0)
    m.plant.gen.power_electrical.fix(-supply)
    grid = add_grid(m.plant, **limits)
    return m, grid


@pytest.mark.component
@pytest.mark.needs_highs
def test_surplus_supply_is_exported():
    m, grid = _generator_on_grid(4.0)
    pyo.assert_optimal_termination(
        _solve_min(m, sum(grid.grid_import[t] for t in range(3)))
    )
    for t in range(3):
        assert pyo.value(grid.grid_export[t]) == pytest.approx(4.0)
        assert pyo.value(grid.grid_import[t]) == pytest.approx(0.0)


@pytest.mark.component
@pytest.mark.needs_highs
def test_max_export_below_the_surplus_is_infeasible():
    # A fixed supply cannot be curtailed, so a binding export cap has no solution.
    m, _ = _generator_on_grid(4.0, max_export=1 * pyunits.kW)
    result = _solve_min(m, 0)
    assert result.solver.termination_condition in (
        pyo.TerminationCondition.infeasible,
        pyo.TerminationCondition.infeasibleOrUnbounded,
    )


@pytest.mark.component
@pytest.mark.needs_highs
def test_max_export_curtails_a_free_supply():
    m, grid = _generator_on_grid(4.0, max_export=1 * pyunits.kW)
    for t in range(3):
        m.plant.gen.power_electrical[t].unfix()
    pyo.assert_optimal_termination(
        _solve_min(m, sum(m.plant.gen.power_electrical[t] for t in range(3)))
    )
    for t in range(3):
        assert pyo.value(grid.grid_export[t]) == pytest.approx(1.0)
        assert pyo.value(grid.grid_import[t]) == pytest.approx(0.0)


@pytest.mark.component
@pytest.mark.needs_highs
def test_gas_connection_exports_a_biogas_supply_up_to_its_cap():
    m = _plant()
    m.plant.digester = GasBurner(fuel_name="biogas")
    usage = m.plant.digester.fuel_usage_biogas
    usage.setlb(-5.0)
    usage.setub(0.0)
    m.biogas_utility = SimpleUtility(resource="biogas")
    m.plant.biogas = Resource(property_package=m.biogas_utility)
    m.plant.biogas_main = GasConnection(fuel="biogas", max_export=2 * _M3HR)
    connect_utilities(m.plant)
    pyo.TransformationFactory("network.expand_arcs").apply_to(m)
    gas = m.plant.biogas_main
    pyo.assert_optimal_termination(_solve_min(m, sum(usage[t] for t in range(3))))
    for t in range(3):
        assert pyo.value(usage[t]) == pytest.approx(-2.0)
        assert pyo.value(gas.gas_export[t]) == pytest.approx(2.0)
        assert pyo.value(gas.gas_import[t]) == pytest.approx(0.0)
