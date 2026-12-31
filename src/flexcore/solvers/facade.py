"""The ``get_solver`` facade and the thin :class:`SolverFacade` wrapper.

``get_solver`` picks the best available solver for a problem class and errors
loudly when none qualifies. MINLP routes to SCIP (the default open-source MINLP
solver) when installed. With no MINLP-capable solver but an NLP solver, it warns
and solves by ``RelaxAndFix(rounds=True)``, which returns an integer-feasible
schedule or a failure, never a relaxed one; with neither it is an error.

IPOPT is bound to idaes's HSL-built binary (``idaes.bin_directory/ipopt``, whose
linear solver is set to ``ma57``) when idaes is importable, rather than the
MUMPS-linked stock IPOPT — an order of magnitude faster and more robust on stiff
NLPs. It falls back to ``pyo.SolverFactory`` when idaes is unavailable, keeping
idaes an optional dependency (see :func:`_idaes_ipopt`).

How a facade solves is set by its strategy (:mod:`flexcore.solvers.strategies`),
and its options by settings plus solver-neutral keywords
(:mod:`flexcore.solvers.options`).
"""

import dataclasses
import os
import time
from typing import Any

import pandas as pd
import pyomo.environ as pyo
from pyomo.core.expr.visitor import identify_variables

from flexcore.exceptions import FlexSolverError
from flexcore.logger import get_logger
from flexcore.solvers.classify import ProblemClass, classify
from flexcore.solvers.options import SolverSettings, solver_options
from flexcore.solvers.registry import (
    WARMSTART_SOLVERS,
    _solver_runtime_env,
    available_solvers,
)
from flexcore.solvers.strategies import (
    RELAXED_CLASS,
    Direct,
    RelaxAndFix,
    SolveReport,
    SolveStrategy,
    StepResult,
    _is_infeasible,
    _is_solved,
)

_log = get_logger(__name__)

# Fixed fallback priority (implementer's choice): commercial first, then SCIP
# (benchmark-preferred over HiGHS for MILP, and the default open-source MINLP
# solver), then the open-source LP/MILP solvers, then the NLP solvers (pounce
# ahead of IPOPT when installed). SCIP is
# not LP-capable in the registry, so pure LP still resolves to HiGHS.
_PRIORITY = ["gurobi", "scip", "highs", "cbc", "pounce", "ipopt"]


def _idaes_ipopt():
    """Return idaes's HSL-linked IPOPT solver, or ``None`` if idaes is absent.

    ``idaes get-extensions`` installs an IPOPT built against HSL under
    ``idaes.bin_directory``; it is run with the ``ma57`` linear solver — an order of
    magnitude faster and more robust on stiff NLPs than the MUMPS-linked stock
    IPOPT. The binary is targeted **explicitly** rather than via
    :func:`idaes.core.solvers.get_solver`: in a conda env that also ships an
    IPOPT (``scip`` pulls one in), idaes's ``get_solver`` resolves to the conda
    binary on ``PATH`` while ``import idaes`` prepends idaes's libraries to the
    loader path — the mismatched ``libipopt`` then segfaults (the same clash
    :func:`~flexcore.solvers.registry._clean_idaes_from_libpath` handles for
    SCIP). idaes is optional, so a missing import or binary returns ``None`` and
    the caller falls back to the stock IPOPT.

    Returns:
        A Pyomo IPOPT solver bound to idaes's binary, or ``None`` when idaes or
        its IPOPT binary is unavailable.
    """
    try:
        import idaes
    except ImportError:
        _log.debug("idaes not importable; using stock IPOPT via SolverFactory.")
        return None
    executable = os.path.join(idaes.bin_directory, "ipopt")
    if not os.path.isfile(executable):
        _log.debug("no idaes IPOPT binary at %s; using stock IPOPT.", executable)
        return None
    solver = pyo.SolverFactory("ipopt", executable=executable)
    solver.options["linear_solver"] = "ma57"
    return solver


def _pyomo_solver(name: str, warmstart: bool = False):
    """Construct the Pyomo solver object for a solver name.

    IPOPT is routed through idaes (see :func:`_idaes_ipopt`) when available so
    the faster HSL ``ma57`` linear solver is used. A warm-started ``highs`` uses the
    ``appsi_highs`` interface, the one HiGHS interface that accepts a warm
    start. Every other solver is constructed with ``pyo.SolverFactory``.

    Args:
        name: The Pyomo solver name.
        warmstart: Whether the solve will pass ``warmstart=True``.

    Returns:
        The constructed Pyomo solver object.
    """
    if warmstart and name == "highs":
        return pyo.SolverFactory("appsi_highs")
    if name == "ipopt":
        solver = _idaes_ipopt()
        if solver is not None:
            return solver
    return pyo.SolverFactory(name)


@dataclasses.dataclass(frozen=True)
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


@dataclasses.dataclass
class SolverFacade:
    """A selected solver plus how to tune it and how to solve with it.

    Attributes:
        name: The Pyomo solver name (e.g. ``"highs"``).
        problem_class: The class this solver was selected for.
        settings: The tuning settings applied to every solver call.
        strategy: How one ``solve`` call is turned into solver calls.
        last_report: The :class:`SolveReport` of the most recent ``solve``.
    """

    name: str
    problem_class: ProblemClass
    settings: SolverSettings = SolverSettings.DEFAULT
    strategy: SolveStrategy = dataclasses.field(default_factory=Direct)
    last_report: SolveReport | None = dataclasses.field(default=None, init=False)

    def solve(
        self,
        model: pyo.ConcreteModel,
        *,
        tee: bool = False,
        warmstart: bool = False,
        mip_gap: float | None = None,
        time_limit: float | None = None,
        options: dict[str, Any] | None = None,
    ):
        """Solve ``model`` with the facade's strategy, solver and settings.

        The solution is loaded into the model only when the solver found one;
        an infeasible model returns its results without raising. The step-by-step
        record is kept on :attr:`last_report`.

        Args:
            model: The Pyomo model to solve.
            tee: Stream the solver's log to stdout.
            warmstart: Start from the model's current values. A solver that
                cannot warm start logs a warning and solves cold.
            mip_gap: Relative MIP gap at which to stop, applied to every step.
            time_limit: Time limit in seconds for the whole solve, across all steps.
            options: Native solver options; each must not also be set elsewhere.
                A step run on a different solver than the facade's drops them.

        Returns:
            The Pyomo results object of the step that produced the solution.
        """
        self.last_report = None
        deadline = None if time_limit is None else time.perf_counter() + time_limit

        def run_step(
            problem_class: ProblemClass, label: str, step_warmstart: bool
        ) -> tuple[Any, StepResult]:
            name = self.name
            if problem_class not in available_solvers().get(name, set()):
                name = _select(problem_class)
            step_options = options
            if options and name != self.name:
                _log.warning(
                    "Native options for %r are not passed to %r.", self.name, name
                )
                step_options = None
            warm_capable = name in WARMSTART_SOLVERS and (
                name != "highs"
                or pyo.SolverFactory("appsi_highs").available(exception_flag=False)
            )
            if step_warmstart and not warm_capable:
                _log.warning("Solver %r cannot warm start; solving cold.", name)
                step_warmstart = False
            remaining = (
                None if deadline is None else max(deadline - time.perf_counter(), 0.0)
            )
            native = solver_options(
                name, self.settings, mip_gap, remaining, step_options
            )
            # scip rejects the keyword; it always starts from the values in its .nl.
            extra = {"warmstart": True} if step_warmstart and name != "scip" else {}
            active = next(
                model.component_data_objects(
                    pyo.Objective, active=True, descend_into=True
                ),
                None,
            )
            start = time.perf_counter()
            with _solver_runtime_env(name):
                # HiGHS keeps no solution to load later when there is no objective.
                results = _pyomo_solver(name, step_warmstart).solve(
                    model,
                    tee=tee,
                    options=native,
                    load_solutions=active is None,
                    **extra,
                )
            wall_time = time.perf_counter() - start
            termination = results.solver.termination_condition
            objective = None
            if (
                active is not None
                and len(results.solution) > 0
                and not _is_infeasible(termination)
            ):
                model.solutions.load_from(results)
                objective = pyo.value(active)
            solver_time = getattr(results.solver, "wall_time", None)
            step = StepResult(
                label=label,
                solver=name,
                termination=termination,
                objective=objective,
                wall_time=wall_time,
                solver_time=None if solver_time is None else float(solver_time),
            )
            (_log.info if _is_solved(termination) else _log.warning)(
                "%s solve with %s: %s in %.2f s.", label, name, termination, wall_time
            )
            return results, step

        results, self.last_report = self.strategy.solve(
            model, self.problem_class, run_step, warmstart
        )
        return results

    def simulate(self, model, time_block, *, window: int = 16) -> SimulationResult:
        """Solve ``model`` a few steps at a time, each from where the last one ended.

        Use it when nothing is left to decide, as in a plant run on fixed triggers, so
        every status, flow and level follows from the step before. The answer is then
        the same as solving the whole horizon at once, usually sooner than a solver
        would find it. A decision that *is* free is made without looking ahead or at
        the objective.

        The solution is left on the model, with every Var and Constraint fixed, free,
        active or inactive as it was before. :attr:`last_report` holds every solver
        call.

        Args:
            model: A built model with its arcs expanded.
            time_block: The model's ``TimeBlock``: its ``time_index`` gives the steps
                and its ``timestamp_of`` names one that fails.
            window: Steps solved together. It trades speed, not answers, when nothing
                is free: one step at a time is several times slower on long horizons.

        Returns:
            The result; :attr:`SimulationResult.failed_at` says when the plant first
            left its limits, such as a tank running dry.
        """
        horizon, last = time_block.time_index, len(time_block.time_index)
        step_of, free, positions = {}, {t: [] for t in range(last)}, {}
        for var in model.component_data_objects(pyo.Var, descend_into=True):
            parent = var.parent_component()
            if not parent.is_indexed():
                continue
            if id(parent) not in positions:
                positions[id(parent)] = _time_position(parent, horizon)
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
            solved = pyo.check_optimal_termination(self.solve(model))
            steps_run.extend(self.last_report.steps)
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
                    for var in (
                        v for t in steps for v in free[t] if v.value is not None
                    ):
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
            self.last_report = SolveReport(strategy="simulate", steps=steps_run)
        if failed is not None:
            at = time_block.timestamp_of(failed)
            _log.warning("The simulation has no solution at %s.", at)
            return SimulationResult(False, failed, at)
        if not totals_ok:
            _log.warning("Every step solved, but a total over the horizon did not.")
        return SimulationResult(totals_ok)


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


def _clean(var) -> float:
    """Return a solved value without the solver's noise: integral, and in bounds."""
    value = round(var.value) if var.is_integer() or var.is_binary() else var.value
    lower, upper = var.bounds
    if lower is not None:
        value = max(value, lower)
    return value if upper is None else min(value, upper)


def _select(problem_class: ProblemClass, prefer: str | None = None) -> str:
    """Return the name of the best available solver for a problem class.

    Args:
        problem_class: The class to solve.
        prefer: A solver name to try first.

    Returns:
        The Pyomo solver name.

    Raises:
        FlexSolverError: If no available solver supports the class.
    """
    available = available_solvers()
    if prefer is not None:
        if problem_class in available.get(prefer, set()):
            return prefer
        _log.warning(
            "Preferred solver %r cannot solve %s (unavailable or incapable); "
            "falling back to the default priority list.",
            prefer,
            problem_class.value,
        )
    for name in _PRIORITY:
        if problem_class in available.get(name, set()):
            return name
    if problem_class is ProblemClass.MINLP:
        raise FlexSolverError(
            "this model is MINLP; install a MINLP-capable solver (SCIP: "
            "'conda install -c conda-forge scip'), or an NLP solver (IPOPT: "
            "'idaes get-extensions') to solve it by RelaxAndFix(rounds=True), or "
            "compose a `flexschedule.SolveSequence` (relax -> MIP -> fix -> NLP).",
            problem_class=ProblemClass.MINLP.value,
        )
    raise FlexSolverError(
        f"No available solver supports {problem_class.value}. Install a capable "
        "solver (HiGHS via the 'highspy' wheel, or IPOPT with "
        "'idaes get-extensions') or pass prefer=<installed solver>.",
        problem_class=problem_class.value,
    )


def get_solver(
    model: pyo.ConcreteModel | None = None,
    problem_class: ProblemClass | None = None,
    prefer: str | None = None,
    settings: SolverSettings = SolverSettings.DEFAULT,
    strategy: SolveStrategy | None = None,
) -> SolverFacade:
    """Select the best available solver for a problem class.

    Exactly one of ``model`` or ``problem_class`` may be given. If ``model`` is
    given it is classified via :func:`classify`; if neither is given the class
    defaults to ``ProblemClass.LP`` (smallest choice, implementer's).
    Candidate order is ``prefer`` (if named and capable) then the fixed
    priority list ``["gurobi", "scip", "highs", "cbc", "ipopt"]``. If ``prefer``
    is named but unavailable or incapable, a warning is logged and selection
    falls through to the priority list. SCIP is tried before HiGHS, so MILP
    routes to SCIP when installed (benchmark-preferred); pure LP still routes to
    HiGHS since SCIP is not LP-capable. In particular MINLP routes to SCIP (the
    default open-source MINLP solver) when it is installed. Without one, a MINLP
    whose strategy is unset or a :class:`RelaxAndFix` is solved by
    ``RelaxAndFix(rounds=True)`` on an NLP solver, with a warning.

    Args:
        model: A Pyomo model to classify; mutually exclusive with
            ``problem_class``.
        problem_class: The :class:`ProblemClass` to solve; mutually exclusive
            with ``model``.
        prefer: A solver name to try first.
        settings: The tuning settings applied to every solver call.
        strategy: How to solve, e.g. :class:`RelaxAndFix`; defaults to
            :class:`Direct`, which with no MINLP solver must be passed explicitly
            to make a MINLP raise rather than fall back.

    Returns:
        A :class:`SolverFacade` bound to the chosen solver.

    Raises:
        ValueError: If both ``model`` and ``problem_class`` are given.
        FlexSolverError: If no available solver supports the problem class.

    Example:
        >>> from flexcore.solvers import get_solver, ProblemClass
        >>> solver = get_solver(problem_class=ProblemClass.LP)  # doctest: +SKIP
        >>> results = solver.solve(model)  # doctest: +SKIP
    """
    if model is not None and problem_class is not None:
        raise ValueError(
            "Pass exactly one of `model` or `problem_class`, not both. "
            "Pass `model` to classify it automatically, or `problem_class` to "
            "select for a known class."
        )
    if model is not None:
        problem_class = classify(model)
    elif problem_class is None:
        problem_class = ProblemClass.LP

    strategy = _runnable_strategy(strategy, problem_class)
    # In rounds no step is mixed-integer, so the solver only needs the relaxation.
    in_rounds = isinstance(strategy, RelaxAndFix) and strategy.rounds
    solved_class = (
        RELAXED_CLASS.get(problem_class, problem_class) if in_rounds else problem_class
    )
    return SolverFacade(
        name=_select(solved_class, prefer),
        problem_class=problem_class,
        settings=settings,
        strategy=strategy,
    )


def _runnable_strategy(
    strategy: SolveStrategy | None, problem_class: ProblemClass
) -> SolveStrategy:
    """Return ``strategy``, or relax and fix in rounds for a MINLP no solver takes.

    Args:
        strategy: The caller's strategy, or None for the default.
        problem_class: The class to solve.

    Returns:
        The strategy to use. A caller's strategy other than
        :class:`RelaxAndFix` is always kept.
    """
    if problem_class is ProblemClass.MINLP and (
        strategy is None or (isinstance(strategy, RelaxAndFix) and not strategy.rounds)
    ):
        capable = set().union(*available_solvers().values())
        if ProblemClass.MINLP not in capable and ProblemClass.NLP in capable:
            _log.warning(
                "No MINLP solver is installed; solving by relax and fix in rounds "
                "on an NLP solver. The answer is integer-feasible but not proven "
                "optimal."
            )
            return dataclasses.replace(strategy or RelaxAndFix(), rounds=True)
    return Direct() if strategy is None else strategy
