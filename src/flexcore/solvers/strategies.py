"""Solve strategies: how one ``solve`` call becomes one or more solver calls.

A strategy receives a ``run_step`` callable from the facade that solves the
model once as a given problem class, so strategies never pick solvers or
options themselves. Add a strategy by writing a frozen dataclass with a
``solve`` method matching :class:`SolveStrategy`.
"""

import dataclasses
from collections.abc import Callable
from typing import Any, Protocol

import pyomo.environ as pyo

from flexcore.exceptions import FlexSolverError
from flexcore.logger import get_logger
from flexcore.solvers.classify import ProblemClass

_log = get_logger(__name__)


@dataclasses.dataclass
class StepResult:
    """The outcome of one solver call made by a strategy.

    Attributes:
        label: What the step was, e.g. ``"direct"`` or ``"relaxation"``.
        solver: The Pyomo solver name that ran it.
        termination: The solver's termination condition.
        objective: The active objective's value, or ``None`` if no solution loaded.
        wall_time: Seconds for the whole call, including model write and read.
        solver_time: Seconds the solver reported for itself, if it reports one.
        n_fixed: Number of variables the strategy fixed for this step.
    """

    label: str
    solver: str
    termination: pyo.TerminationCondition
    objective: float | None
    wall_time: float
    solver_time: float | None
    n_fixed: int = 0


@dataclasses.dataclass
class SolveReport:
    """Every step a strategy ran for one ``solve`` call, plus its bound.

    Attributes:
        strategy: The strategy's name.
        steps: The steps in the order they ran; the last produced the solution.
        bound: A bound on the optimal objective, if the strategy computed one.
        heuristic: Whether a heuristic produced the outcome, so a solution may not
            be optimal and an infeasible verdict may be wrong.
        message: What the outcome means, in words, e.g. that a heuristic solved
            the model. It is also logged.
    """

    strategy: str
    steps: list[StepResult]
    bound: float | None = None
    heuristic: bool = False
    message: str | None = None

    @property
    def objective(self) -> float | None:
        """The objective value of the final step."""
        return self.steps[-1].objective

    @property
    def gap(self) -> float | None:
        """Relative distance of the final objective from ``bound``, or ``None``."""
        if self.bound is None or self.objective is None:
            return None
        if not self.objective:
            return 0.0
        return abs(self.objective - self.bound) / abs(self.objective)

    @property
    def wall_time(self) -> float:
        """Total seconds across all steps."""
        return sum(step.wall_time for step in self.steps)


StepRunner = Callable[..., tuple[Any, StepResult]]
"""Solves the model once as ``(problem_class, label, warmstart)``. It also takes a
keyword ``time_limit`` in seconds, capping that one step within the solve's own
time limit."""


class SolveStrategy(Protocol):
    """The interface every solve strategy implements."""

    def solve(
        self,
        model: pyo.ConcreteModel,
        problem_class: ProblemClass,
        run_step: StepRunner,
        warmstart: bool,
    ) -> tuple[Any, SolveReport]:
        """Solve ``model`` using ``run_step`` for every solver call.

        Args:
            model: The Pyomo model to solve.
            problem_class: The model's class as classified by the facade.
            run_step: Solves the model once as ``(problem_class, label, warmstart)``.
            warmstart: Whether the caller asked to warm start from current values.

        Returns:
            The Pyomo results of the step that produced the solution, and the report.
        """
        ...


def _is_infeasible(termination: pyo.TerminationCondition) -> bool:
    """Report whether a termination condition proves no feasible point exists."""
    return termination in (
        pyo.TerminationCondition.infeasible,
        pyo.TerminationCondition.infeasibleOrUnbounded,
    )


def _is_solved(termination: pyo.TerminationCondition) -> bool:
    """Report whether a solver stopped at a solution it considers final."""
    return termination in (
        pyo.TerminationCondition.optimal,
        pyo.TerminationCondition.locallyOptimal,
        pyo.TerminationCondition.globallyOptimal,
        pyo.TerminationCondition.feasible,
    )


_OPTIMAL = (
    pyo.TerminationCondition.optimal,
    pyo.TerminationCondition.globallyOptimal,
    pyo.TerminationCondition.locallyOptimal,
)

HEURISTIC_SOLVED = (
    "Solved by the relax-and-fix heuristic, not by an exact solver. The result is "
    "feasible but may not be optimal."
)
"""str: the message for a solution the heuristic found."""

HEURISTIC_INFEASIBLE = (
    "The relax-and-fix heuristic says the model is infeasible, but it may be "
    "feasible: the heuristic fixes binaries from a relaxation and can fix them "
    "wrongly, so this is not a proof. Try modifying the model formulation (tighter "
    "variable bounds, fewer or better-scaled binaries, a reformulated nonlinear "
    "term), or give the exact solver more time."
)
"""str: the message when the heuristic finds no feasible point."""

PROVEN_INFEASIBLE = (
    "The model is infeasible: even its relaxation, with every binary free in "
    "[0, 1], has no feasible point."
)
"""str: the message when an LP relaxation is infeasible, which proves it."""


def _found(report: SolveReport) -> bool:
    """Report whether a strategy's final step left a solution in the model."""
    final = report.steps[-1]
    return final.objective is not None or _is_solved(final.termination)


def _label_heuristic(report: SolveReport, relaxed_class: ProblemClass) -> SolveReport:
    """Mark a relax-and-fix report as a heuristic's, say what it means, and log it.

    An infeasible LP relaxation (the first step) proves the model infeasible, so
    that outcome is not a heuristic's verdict. A local NLP solver proves nothing.

    Args:
        report: The report of a relax-and-fix solve.
        relaxed_class: The class the relaxation was solved as.

    Returns:
        The report, with ``heuristic`` and ``message`` set.
    """
    first = report.steps[0]
    if (
        relaxed_class is ProblemClass.LP
        and first.label == "relaxation"
        and _is_infeasible(first.termination)
    ):
        report.message = PROVEN_INFEASIBLE
    elif not _found(report):
        report.heuristic = True
        report.message = HEURISTIC_INFEASIBLE
    else:
        report.heuristic = True
        report.message = HEURISTIC_SOLVED
        if report.gap is not None:
            report.message += (
                f" Its objective is within {report.gap:.2%} of the relaxation's bound."
            )
    _log.warning(report.message)
    return report


RELAXED_CLASS = {
    ProblemClass.MILP: ProblemClass.LP,
    ProblemClass.MINLP: ProblemClass.NLP,
}
"""The class each mixed-integer class has once its binaries are relaxed."""

_ROUND_FRACTION = 0.05
"""Share of the free binaries a round fixes when none is within ``fix_tol``."""


@dataclasses.dataclass(frozen=True)
class Direct:
    """Solve the model once, exactly as built."""

    def solve(
        self,
        model: pyo.ConcreteModel,
        problem_class: ProblemClass,
        run_step: StepRunner,
        warmstart: bool,
    ) -> tuple[Any, SolveReport]:
        """Solve ``model`` in one step; see :meth:`SolveStrategy.solve`."""
        results, step = run_step(problem_class, "direct", warmstart)
        return results, SolveReport(strategy="direct", steps=[step])


@dataclasses.dataclass(frozen=True)
class RelaxAndFix:
    """Solve the binary relaxation, fix what it decided, then solve the rest.

    A heuristic: the returned schedule is integer-feasible but not proven
    optimal. ``SolveReport.gap`` measures it against the relaxation's bound.

    Attributes:
        fix_tol: A relaxed binary below ``fix_tol`` is fixed to 0 and one above
            ``1 - fix_tol`` to 1. Must be in ``[0, 0.5)``; ``0`` fixes nothing,
            except in rounds, where each round still fixes the most decided few.
        rounds: Fix the binaries in rounds, re-solving the relaxation after each,
            instead of solving the rest exactly. No mixed-integer solver is
            needed, so this solves a MINLP with an NLP solver alone, but it can
            end without a solution where one exists.

    Raises:
        ValueError: If ``fix_tol`` is outside ``[0, 0.5)``.
    """

    fix_tol: float = 0.1
    rounds: bool = False

    def __post_init__(self) -> None:
        """Validate ``fix_tol``."""
        if not 0 <= self.fix_tol < 0.5:
            raise ValueError(f"fix_tol must be in [0, 0.5), got {self.fix_tol}.")

    def solve(
        self,
        model: pyo.ConcreteModel,
        problem_class: ProblemClass,
        run_step: StepRunner,
        warmstart: bool,
    ) -> tuple[Any, SolveReport]:
        """Relax, fix and re-solve ``model``; see :meth:`SolveStrategy.solve`.

        The model is left with its original domains and nothing newly fixed,
        with the final solution loaded.

        Raises:
            FlexSolverError: If ``rounds`` is set and the model has integer
                variables that aren't binary, which it can't fix.
        """
        relaxed_class = RELAXED_CLASS.get(problem_class)
        if relaxed_class is None:
            results, step = run_step(problem_class, "direct", warmstart)
            return results, SolveReport(strategy="relax_and_fix", steps=[step])
        if warmstart:
            _log.warning("RelaxAndFix does not use warm starts; solving cold.")

        binaries = []
        for var in model.component_data_objects(pyo.Var, descend_into=True):
            if var.fixed or not var.is_integer():
                continue
            if var.is_binary():
                binaries.append(var)
            else:
                relaxed_class = problem_class  # general integers stay integer
        if self.rounds:
            if relaxed_class is problem_class:
                raise FlexSolverError(
                    "RelaxAndFix(rounds=True) fixes binaries only, and this model "
                    "has general integer variables. Install a solver for "
                    f"{problem_class.value} and use RelaxAndFix().",
                    problem_class=problem_class.value,
                )
            return self._solve_in_rounds(model, relaxed_class, run_step, binaries)
        domains = [(var, var.domain) for var in binaries]
        fixed: list = []
        steps: list[StepResult] = []
        try:
            for var in binaries:
                var.domain = pyo.UnitInterval
            results, relaxation = run_step(relaxed_class, "relaxation", False)
            steps.append(relaxation)
            for var, domain in domains:
                var.domain = domain
            if _is_infeasible(relaxation.termination):
                report = SolveReport(strategy="relax_and_fix", steps=steps)
                return results, _label_heuristic(report, relaxed_class)
            relaxed = [(var, var.value) for var in binaries]

            ladder = sorted({self.fix_tol, self.fix_tol / 2, self.fix_tol / 4, 0.0})
            for tol in reversed(ladder):
                for var in fixed:
                    var.unfix()
                fixed = []
                for var, value in relaxed:
                    if tol == 0 or value is None or tol <= value <= 1 - tol:
                        continue
                    var.fix(0 if value < tol else 1)
                    fixed.append(var)
                results, step = run_step(
                    problem_class, f"fixed (fix_tol={tol:g})", False
                )
                steps.append(dataclasses.replace(step, n_fixed=len(fixed)))
                if not _is_infeasible(step.termination):
                    break
        finally:
            for var, domain in domains:
                var.domain = domain
            for var in fixed:
                var.unfix()

        optimal = relaxation.termination == pyo.TerminationCondition.optimal
        bound = relaxation.objective if optimal else None
        report = SolveReport(strategy="relax_and_fix", steps=steps, bound=bound)
        return results, _label_heuristic(report, relaxed_class)

    def _solve_in_rounds(
        self,
        model: pyo.ConcreteModel,
        relaxed_class: ProblemClass,
        run_step: StepRunner,
        binaries: list,
    ) -> tuple[Any, SolveReport]:
        """Fix the binaries a few at a time, re-solving the relaxation after each.

        Rounding every binary at once is often infeasible. Each round fixes the
        ones already within ``fix_tol`` of 0 or 1 (or the most decided
        ``_ROUND_FRACTION`` if there are none), so the next relaxation can adapt.
        A round with no solution is undone and retried with half as many.

        Args:
            model: The Pyomo model to solve.
            relaxed_class: The model's class with ``binaries`` relaxed.
            run_step: Solves the model once as ``(problem_class, label, warmstart)``.
            binaries: The free binary variables.

        Returns:
            The results of the last step, and the report. If a single binary
            can't be fixed, or a limit stops a step, those results are a failure
            and the model keeps its starting values.
        """
        variables = [
            var
            for var in model.component_data_objects(pyo.Var, descend_into=True)
            if not var.fixed
        ]
        start = [(var, var.value) for var in variables]
        domains = [(var, var.domain) for var in binaries]
        steps: list[StepResult] = []
        bound = None

        def decided(var) -> float:
            """Return how far a relaxed binary is from the nearest of 0 and 1."""
            value = var.value or 0.0  # None if no active expression uses it
            return min(abs(value), abs(1 - value))

        def restore(values) -> None:
            for var, value in values:
                if not var.fixed:
                    var.set_value(value, skip_validation=True)

        solved = False
        try:
            for var in binaries:
                var.domain = pyo.UnitInterval
            results, step = run_step(relaxed_class, "relaxation", False)
            steps.append(step)
            solved = _is_solved(step.termination)
            # A local solver's optimum bounds nothing.
            if solved and relaxed_class is ProblemClass.LP:
                bound = step.objective
            free = list(binaries)
            while solved and free:
                ranked = sorted(free, key=decided)
                batch = [var for var in ranked if decided(var) <= self.fix_tol]
                batch = batch or ranked[: max(1, int(len(free) * _ROUND_FRACTION))]
                relaxed = [(var, var.value) for var in variables if not var.fixed]
                while True:
                    for var in batch:
                        var.fix(0 if (var.value or 0.0) < 0.5 else 1)
                    results, step = run_step(relaxed_class, "round", False)
                    n_fixed = len(binaries) - len(free) + len(batch)
                    steps.append(dataclasses.replace(step, n_fixed=n_fixed))
                    solved = _is_solved(step.termination)
                    if solved:
                        break
                    for var in batch:
                        var.unfix()
                    restore(relaxed)
                    stopped = pyo.TerminationCondition.maxTimeLimit
                    if len(batch) == 1 or step.termination == stopped:
                        break
                    batch = batch[: len(batch) // 2]
                free = [var for var in free if not var.fixed]
        finally:
            for var, domain in domains:
                var.unfix()
                var.domain = domain
            if not solved:
                restore(start)
        report = SolveReport(strategy="relax_and_fix", steps=steps, bound=bound)
        return results, _label_heuristic(report, relaxed_class)


@dataclasses.dataclass(frozen=True)
class ExactThenRelaxAndFix:
    """Solve a MINLP exactly first, and fall back to relax-and-fix past a time limit.

    ``get_solver``'s default for a MINLP when a MINLP solver is installed. The
    exact solver (SCIP, unless one ranks higher) gets the model as built for
    ``exact_time_limit`` seconds:

    * It proves an optimum: that is the answer, and nothing else runs.
    * It proves the model infeasible: that is the answer too, since a proof
      needs no second opinion.
    * It stops at the time limit, or otherwise without a proof: the model goes to
      :class:`RelaxAndFix`, and the report says so. A solution from the
      heuristic is feasible but may not be optimal, and an infeasible verdict
      from it may be wrong.

    If the exact solver found a feasible point before its time limit, that
    incumbent is kept whenever it beats the heuristic's solution or the heuristic
    finds none, and the report says it isn't proven optimal. Any other problem
    class solves once, as :class:`Direct` would.

    Attributes:
        exact_time_limit: Seconds the exact solver gets before the heuristic takes
            over; ``None`` lets it run to the solve's own time limit, if any.
        fix_tol: The heuristic's :attr:`RelaxAndFix.fix_tol`.

    Raises:
        ValueError: If ``exact_time_limit`` is not positive, or ``fix_tol`` is
            outside ``[0, 0.5)``.
    """

    exact_time_limit: float | None = 300.0
    fix_tol: float = 0.1

    def __post_init__(self) -> None:
        """Validate the time limit and the heuristic's tolerance."""
        if self.exact_time_limit is not None and self.exact_time_limit <= 0:
            raise ValueError(
                f"exact_time_limit must be positive or None, got "
                f"{self.exact_time_limit}."
            )
        RelaxAndFix(fix_tol=self.fix_tol)  # validates fix_tol

    def solve(
        self,
        model: pyo.ConcreteModel,
        problem_class: ProblemClass,
        run_step: StepRunner,
        warmstart: bool,
    ) -> tuple[Any, SolveReport]:
        """Solve exactly, then by the heuristic if needed; see ``SolveStrategy``."""
        name = "exact_then_relax_and_fix"
        if problem_class is not ProblemClass.MINLP:
            results, step = run_step(problem_class, "direct", warmstart)
            return results, SolveReport(strategy=name, steps=[step])

        results, exact = run_step(
            problem_class, "exact", warmstart, time_limit=self.exact_time_limit
        )
        if exact.termination in _OPTIMAL:
            report = SolveReport(
                strategy=name,
                steps=[exact],
                message=f"Solved to optimality by {exact.solver}.",
            )
            _log.info(report.message)
            return results, report
        if _is_infeasible(exact.termination):
            report = SolveReport(
                strategy=name,
                steps=[exact],
                message=f"{exact.solver} proved the model infeasible.",
            )
            _log.warning(report.message)
            return results, report

        reason = (
            f"{exact.solver} hit its time limit of {self.exact_time_limit:g} s"
            if exact.termination == pyo.TerminationCondition.maxTimeLimit
            and self.exact_time_limit is not None
            else f"{exact.solver} stopped without a proof ({exact.termination})"
        )
        incumbent = None if exact.objective is None else _snapshot(model)
        _log.warning("%s; passing the model to the relax-and-fix heuristic.", reason)
        heuristic = RelaxAndFix(fix_tol=self.fix_tol)
        rf_results, rf = heuristic.solve(model, problem_class, run_step, False)
        steps = [exact, *rf.steps]
        found = _found(rf)

        if incumbent is not None and (
            not found or _better(model, exact.objective, rf.objective)
        ):
            _restore(incumbent)
            message = (
                f"{reason}. Its best solution before the limit is kept, since the "
                "heuristic "
                + ("found none" if not found else "found a worse one")
                + ". It is feasible but not proven optimal."
            )
            report = SolveReport(
                strategy=name,
                steps=[*steps, dataclasses.replace(exact, label="exact incumbent")],
                bound=rf.bound,
                message=message,
            )
            _log.warning(message)
            return results, report

        report = SolveReport(
            strategy=name,
            steps=steps,
            bound=rf.bound,
            heuristic=rf.heuristic,
            message=f"{reason}. {rf.message}",
        )
        _log.warning(report.message)
        return rf_results, report


def _snapshot(model: pyo.ConcreteModel) -> list:
    """Return the value of every unfixed variable, to put back with :func:`_restore`."""
    return [
        (var, var.value)
        for var in model.component_data_objects(pyo.Var, descend_into=True)
        if not var.fixed
    ]


def _restore(values: list) -> None:
    """Put back the variable values a :func:`_snapshot` took."""
    for var, value in values:
        var.set_value(value, skip_validation=True)


def _better(model: pyo.ConcreteModel, first: float, second: float | None) -> bool:
    """Return whether objective ``first`` beats ``second`` for the active objective."""
    if second is None:
        return True
    active = next(
        model.component_data_objects(pyo.Objective, active=True, descend_into=True),
        None,
    )
    if active is not None and active.sense == pyo.maximize:
        return first > second
    return first < second
