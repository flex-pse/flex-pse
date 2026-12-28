"""Solve a model forward in time when nothing is left to decide.

The work behind :meth:`~flexcore.solvers.facade.SolverFacade.simulate`.
"""

from dataclasses import dataclass

import pandas as pd
import pyomo.environ as pyo
from pyomo.core.expr.visitor import identify_variables

from flexcore.logger import get_logger
from flexcore.solvers.strategies import SolveReport

_log = get_logger(__name__)


@dataclass(frozen=True)
class SimulationResult:
    """How a simulation ended.

    Attributes:
        ok: Whether every step was solved, and then the totals over the horizon.
        failed_step: The first time step with no solution. ``None`` if every step
            solved, even if a total over the horizon, such as a cap on energy, didn't.
        failed_at: That step's timestamp, or ``None``.
    """

    ok: bool = True
    failed_step: int | None = None
    failed_at: pd.Timestamp | None = None


def _time_position(component, time) -> int | None:
    """Return which entry of a component's index is the time step, or ``None``.

    That entry takes every time step, or a tail of them such as ``t >= 1``. Anything
    else indexed by integers, such as ARIMA's lags, is not time.
    """
    keys = [k if isinstance(k, tuple) else (k,) for k in component.index_set()]
    for position, values in enumerate(zip(*keys, strict=False)):
        found = set(values)
        if found and found == set(list(time)[-len(found) :]):
            return position
    return None


def run_simulation(facade, model, time_block, window: int) -> SimulationResult:
    """Do what :meth:`~flexcore.solvers.facade.SolverFacade.simulate` describes."""
    time, last = time_block.time_index, len(time_block.time_index)
    step_of, free, positions = {}, {t: [] for t in range(last)}, {}
    for var in model.component_data_objects(pyo.Var, descend_into=True):
        parent = var.parent_component()
        if not parent.is_indexed():
            continue
        if id(parent) not in positions:
            positions[id(parent)] = _time_position(parent, time)
        position = positions[id(parent)]
        if position is not None and id(var) not in step_of:
            index = var.index()
            step = index[position] if isinstance(index, tuple) else index
            step_of[id(var)] = step
            if not var.fixed:
                free[step].append(var)

    active = list(
        model.component_data_objects(pyo.Constraint, active=True, descend_into=True)
    )
    objectives = list(
        model.component_data_objects(pyo.Objective, active=True, descend_into=True)
    )
    equations, totals = {t: [] for t in range(last)}, []
    for con in active:
        variables = list(identify_variables(con.body, include_fixed=True))
        if any(not v.fixed and id(v) not in step_of for v in variables):
            totals.append(con)  # spans the horizon, like a bill: solved at the end
        elif steps := [step_of[id(v)] for v in variables if id(v) in step_of]:
            equations[max(steps)].append(con)

    steps_run = []

    def solves() -> bool:
        solved = pyo.check_optimal_termination(facade.solve(model))
        steps_run.extend(facade.last_report.steps)
        return solved

    held = []
    failed = None
    totals_ok = True
    try:
        for item in (*active, *objectives):
            item.deactivate()
        model._simulate_no_objective = pyo.Objective(expr=0.0)
        start = 0
        while start < last:
            steps = range(start, min(start + window, last))
            current = [con for t in steps for con in equations[t]]
            for con in current:
                con.activate()
            solved = solves()
            for con in current:
                con.deactivate()
            if solved:
                for var in (v for t in steps for v in free[t] if v.value is not None):
                    var.fix(_clean(var), skip_validation=True)
                    held.append(var)
                start += len(steps)
            elif window > 1:
                window = 1  # go on step by step, to find the one that fails
            else:
                failed = start
                break
        if failed is None and totals:
            for con in totals:
                con.activate()
            totals_ok = solves()
    finally:
        if model.component("_simulate_no_objective") is not None:
            model.del_component("_simulate_no_objective")
        for var in held:
            var.unfix()
        for item in (*active, *objectives):
            item.activate()
    if steps_run:
        facade.last_report = SolveReport(strategy="simulate", steps=steps_run)
    if failed is not None:
        at = time_block.timestamp_of(failed)
        _log.warning("The simulation has no solution at %s.", at)
        return SimulationResult(False, failed, at)
    if not totals_ok:
        _log.warning("Every step solved, but a total over the horizon did not.")
    return SimulationResult(totals_ok)


def _clean(var) -> float:
    """Return a solved value without the solver's noise: integral, and in bounds."""
    value = round(var.value) if var.is_integer() or var.is_binary() else var.value
    lower, upper = var.bounds
    if lower is not None:
        value = max(value, lower)
    return value if upper is None else min(value, upper)
