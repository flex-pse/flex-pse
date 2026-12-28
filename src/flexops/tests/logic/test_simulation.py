"""simulate: the same answer as a full solve, and the model left as it was."""

import datetime

import pyomo.environ as pyo
import pytest
from pyomo.environ import units as pyunits

import flexops as fo
from flexcore.config.io import dump_spec
from flexcore.solvers import get_solver
from flexops.costing import currency_units
from flexops.logic import (
    add_control,
    add_trigger,
    centre_triggers,
    fix_triggers,
    free_triggers,
    simulate,
    trigger_levels,
)
from flexops.logic.simulation import _time_position
from flexops.tests.fixtures.pump_and_tank import expand, pump_and_tank, statuses


def controlled(n=24, demand=10.0):
    m = pump_and_tank(n, demand=demand)
    add_trigger(m, name="tank", signal="plant.tank.level", start=0.313, stop=0.787)
    add_control(m, unit="plant.pump", when="tank", output="flow_in", set_point=40.0)
    return m


@pytest.mark.component
@pytest.mark.needs_highs
@pytest.mark.parametrize("sense", [pyo.minimize, pyo.maximize])
def test_no_decision_is_left_and_simulate_finds_the_only_answer(sense):
    """Pushing the pump as hard as possible either way gives what simulate gives."""
    m = expand(controlled())
    assert simulate(m).ok
    simulated = statuses(m)

    m.push = pyo.Objective(expr=sum(m.plant.pump.status.values()), sense=sense)
    get_solver(model=m).solve(m)

    assert statuses(m) == simulated


@pytest.mark.component
@pytest.mark.needs_highs
@pytest.mark.parametrize("window", [1, 7, 24])
def test_the_window_does_not_change_the_answer(window):
    reference, m = expand(controlled()), expand(controlled())
    simulate(reference)
    simulate(m, window=window)
    assert statuses(m) == statuses(reference)


@pytest.mark.component
@pytest.mark.needs_highs
def test_the_model_is_left_as_it_was():
    m = expand(controlled())
    m.goal = pyo.Objective(expr=sum(m.plant.pump.flow_in.values()))

    def state():
        return (
            {v.name for v in m.component_data_objects(pyo.Var) if v.fixed},
            {c.name for c in m.component_data_objects(pyo.Constraint, active=True)},
            {o.name for o in m.component_data_objects(pyo.Objective, active=True)},
        )

    before = state()
    simulate(m)
    assert state() == before


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_plant_that_leaves_its_limits_says_when():
    """44 m3/h out of a tank at 50 m3, refilled at 40 from hour 1: 6, 2, then dry."""
    m = expand(controlled(demand=44.0))

    result = simulate(m)

    assert not result.ok
    assert result.failed_step == 2
    assert result.failed_at == datetime.datetime(2025, 1, 1, 2)


def priced(n=24):
    """Return the controlled pump buying power that is dear in the afternoon."""
    m = controlled(n)
    p = m.plant
    price = [0.5 if 12 <= t % 24 < 20 else 0.1 for t in range(n)]
    m.costing = fo.FlexCosting(
        time_block=m.time_block,
        energy_prices={
            "electrical": [x * currency_units("USD") / pyunits.kWh for x in price]
        },
    )
    m.power = fo.SimpleResource(resource="electricity", units="kW")
    p.electricity = fo.Resource(property_package=m.power)
    p.grid = fo.GridConnection()
    fo.connect_utilities(p)
    p.refill = pyo.Constraint(expr=p.tank.volume[n - 1] >= 50)
    expand(m)
    m.costing.cost_process()
    m.objective = pyo.Objective(expr=m.costing.aggregate_operating_cost)
    return m


@pytest.mark.component
@pytest.mark.needs_highs
def test_free_triggers_are_solved_for_and_hold_when_simulated():
    m = priced()
    m.plant.refill.deactivate()
    assert simulate(m).ok
    m.plant.refill.activate()

    free_triggers(m)
    results = get_solver(model=m).solve(m)
    assert pyo.check_optimal_termination(results)
    solved, best = statuses(m), pyo.value(m.objective)
    levels = centre_triggers(m)

    fix_triggers(m, levels)
    assert simulate(m).ok

    assert trigger_levels(m) == levels
    assert statuses(m) == solved
    assert pyo.value(m.objective) == pytest.approx(best)


@pytest.mark.component
@pytest.mark.needs_highs
def test_simulate_works_out_totals_over_the_horizon():
    m = priced()
    m.plant.refill.deactivate()
    simulate(m)
    kwh = sum(pyo.value(x) for x in m.plant.pump.power_electrical.values())
    assert kwh > 0
    assert 0.1 * kwh <= pyo.value(m.costing.aggregate_operating_cost) <= 0.5 * kwh


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_saved_model_keeps_its_triggers_and_new_levels(tmp_path):
    m = controlled()
    fix_triggers(m, {"tank": {"start": 0.42}})
    expand(m)
    dump_spec(fo.emit_model(m), tmp_path / "plant.json")

    rebuilt = fo.build_model(tmp_path / "plant.json")

    assert trigger_levels(rebuilt) == {"tank": {"start": 0.42, "stop": 0.787}}
    simulate(m)
    simulate(rebuilt)
    assert statuses(rebuilt) == statuses(m)


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_var_indexed_by_something_else_is_not_mistaken_for_a_time_step():
    m = expand(controlled())
    m.total = pyo.Var(range(3), initialize=0.0)
    m.add_up = pyo.Constraint(expr=m.total[1] == sum(m.plant.pump.flow_in.values()))

    assert simulate(m).ok
    assert pyo.value(m.total[1]) == pytest.approx(40.0 * sum(statuses(m)))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("index", "position"),
    [
        (range(4), 0),
        ([1, 2, 3], 0),
        (range(3), None),
        ([(t, lag) for t in range(4) for lag in range(2)], 0),
        ([("a", t) for t in range(4)], 1),
    ],
    ids=["time", "from_1", "not_time", "time_lag", "name_time"],
)
def test_only_an_index_over_time_or_its_tail_is_a_time_step(index, position):
    m = pyo.ConcreteModel()
    m.x = pyo.Var(list(index))
    assert _time_position(m.x, range(4)) == position
