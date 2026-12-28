"""Simulate: solve a plant forward in time when nothing is left to decide."""

from dataclasses import dataclass

import pandas as pd
import pyomo.environ as pyo
from pyomo.core.expr.visitor import identify_variables

from flexcore.logger import get_logger
from flexcore.solvers import get_solver
from flexops.core.time_block import find_time_block

_log = get_logger(__name__)


@dataclass(frozen=True)
class SimulationResult:
    """How a simulation ended.

    Attributes:
        failed_step: The first time step with no solution, or ``None``.
        failed_at: That step's timestamp, or ``None``.
    """

    failed_step: int | None = None
    failed_at: pd.Timestamp | None = None

    @property
    def ok(self) -> bool:
        """Whether the whole horizon was simulated."""
        return self.failed_step is None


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


def simulate(model, window: int = 16) -> SimulationResult:
    """Solve the model a few steps at a time, each from the state the last one reached.

    Use it when the triggers are fixed, so every status, flow and level follows from
    the step before. The answer is then the same as solving the whole horizon at once,
    and is found much faster. A decision that *is* free, such as a unit with no
    control, is picked without looking ahead or at the objective.

    The solution is left on the model, with every Var and Constraint fixed, free,
    active or inactive as it was before.

    Args:
        model: A built model with its arcs expanded.
        window: Steps solved together. It trades speed, not answers, when nothing is
            free: one step at a time is several times slower on long horizons.

    Returns:
        The result; :attr:`SimulationResult.failed_at` says when the plant first left
        its limits, such as a tank running dry.
    """
    tb = find_time_block(model)
    time, last = tb.time_index, tb.n_points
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

    solver = get_solver(model=model)
    held = []
    failed = None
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
            solved = pyo.check_optimal_termination(solver.solve(model))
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
            solver.solve(model)
    finally:
        if model.component("_simulate_no_objective") is not None:
            model.del_component("_simulate_no_objective")
        for var in held:
            var.unfix()
        for item in (*active, *objectives):
            item.activate()
    if failed is None:
        return SimulationResult()
    _log.warning("The simulation has no solution at %s.", tb.timestamp_of(failed))
    return SimulationResult(failed, tb.timestamp_of(failed))


def _clean(var) -> float:
    """Return a solved value without the solver's noise: integral, and in bounds."""
    value = round(var.value) if var.is_integer() or var.is_binary() else var.value
    lower, upper = var.bounds
    if lower is not None:
        value = max(value, lower)
    return value if upper is None else min(value, upper)
