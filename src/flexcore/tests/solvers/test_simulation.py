"""SolverFacade.simulate on plain Pyomo models."""

from types import SimpleNamespace

import pandas as pd
import pyomo.environ as pyo
import pytest

from flexcore.solvers import get_solver
from flexcore.solvers.simulation import _time_position


def tank(n=6, drain=1.0):
    """Return a tank of 5 that loses ``drain`` a step, its total, and its time."""
    m = pyo.ConcreteModel()
    m.T = pyo.Set(initialize=range(n), ordered=True)
    m.level = pyo.Var(m.T, bounds=(0, 10))
    m.balance = pyo.Constraint(
        m.T, rule=lambda b, t: b.level[t] == (b.level[t - 1] if t else 5.0) - drain
    )
    m.total = pyo.Var()
    m.add_up = pyo.Constraint(expr=m.total == sum(m.level.values()))
    stamps = pd.date_range("2025-01-01", periods=n, freq="h")
    return m, SimpleNamespace(time_index=m.T, timestamp_of=lambda t: stamps[t])


@pytest.mark.component
@pytest.mark.needs_highs
@pytest.mark.parametrize("window", [1, 4, 16])
def test_simulate_solves_each_step_then_the_totals(window):
    m, time = tank(n=5)
    solver = get_solver(model=m)

    assert solver.simulate(m, time, window=window).ok

    assert [pyo.value(x) for x in m.level.values()] == pytest.approx([4, 3, 2, 1, 0])
    assert pyo.value(m.total) == pytest.approx(10)
    assert solver.last_report.strategy == "simulate"
    assert len(solver.last_report.steps) == -(-5 // window) + 1
    assert not any(v.fixed for v in m.component_data_objects(pyo.Var))


@pytest.mark.component
@pytest.mark.needs_highs
def test_simulate_names_the_step_that_leaves_the_limits():
    m, time = tank(n=8)
    result = get_solver(model=m).simulate(m, time)
    assert (result.ok, result.failed_step) == (False, 5)
    assert result.failed_at == pd.Timestamp("2025-01-01T05:00")


@pytest.mark.component
@pytest.mark.needs_highs
def test_simulate_is_not_ok_when_a_total_over_the_horizon_has_no_solution():
    m, time = tank(n=5)
    m.total.setub(9)
    result = get_solver(model=m).simulate(m, time)
    assert (result.ok, result.failed_step) == (False, None)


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
