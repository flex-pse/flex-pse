"""Apply a plan to a clone, solve it, and map the solution back.

The user's model is never transformed. :func:`reformulate` clones it and
applies the plan to the clone; :func:`solve` solves the clone, copies every
variable value back to the original, and checks the original's constraints at
that point with :func:`verify`.
"""

import dataclasses
from typing import Any

import pyomo.environ as pyo

from flexcore.logger import get_logger
from flexcore.solvers import SolveReport, get_solver
from flexops.reformulate._base import Preset
from flexops.reformulate.plan import Plan
from flexops.reformulate.plan import plan as build_plan
from flexops.reformulate.transformations import TRANSFORMATIONS

_log = get_logger(__name__)

BLOCK_NAME = "_flexops_reformulation"
"""Name of the block on the clone that holds every component a transformation adds."""

_SOLVED = (
    pyo.TerminationCondition.optimal,
    pyo.TerminationCondition.locallyOptimal,
    pyo.TerminationCondition.globallyOptimal,
    pyo.TerminationCondition.feasible,
)

_UNBOUNDED = (
    pyo.TerminationCondition.unbounded,
    pyo.TerminationCondition.infeasibleOrUnbounded,
)


def _variables(model):
    return list(model.component_data_objects(pyo.Var, descend_into=True))


class Reformulation:
    """A clone of a model with a plan applied, linked back to the original.

    Attributes:
        original: The user's model, never transformed.
        model: The clone the plan was applied to; solve this.
        plan: The applied plan.
    """

    def __init__(self, original, plan: Plan):
        """Clone ``original`` and apply every enabled action of ``plan``."""
        self.original = original
        self.plan = plan
        self.model = original.clone()
        # Pair variables before any transformation adds new ones; a clone
        # walks its components in the same order as the original.
        self._pairs = list(
            zip(_variables(original), _variables(self.model), strict=True)
        )
        block = pyo.Block()
        self.model.add_component(BLOCK_NAME, block)
        self._states: list[tuple[Any, Any]] = []
        for transformation in TRANSFORMATIONS:
            actions = [
                action
                for action in plan.enabled_actions
                if action.transformation == transformation.name
            ]
            if actions:
                state = transformation.apply(self.model, actions, block)
                self._states.append((transformation, state))

    def repair(self, tol: float) -> list[str]:
        """Repair every relaxation the current solution shows was not tight.

        Args:
            tol: How far off a relaxed point may be before it is repaired; a
                negative value repairs every relaxed point.

        Returns:
            The names of the constraints repaired.
        """
        repaired = []
        for transformation, state in self._states:
            repaired.extend(transformation.repair(self.model, state, tol))
        return repaired

    def push_solution(self) -> None:
        """Copy the clone's variable values onto the original's free variables."""
        for transformation, state in self._states:
            transformation.recover(self.model, state)
        for original, clone in self._pairs:
            if not original.fixed:
                original.set_value(clone.value, skip_validation=True)


def reformulate(model, preset: Preset | str = Preset.SAFE, *, plan=None):
    """Clone ``model`` and apply a plan to the clone.

    Args:
        model: The model to reformulate; it is not changed.
        preset: The preset to plan with, when ``plan`` is not given.
        plan: A plan from :func:`~flexops.reformulate.plan.plan`, possibly edited.

    Returns:
        The :class:`Reformulation`.
    """
    if plan is None:
        plan = build_plan(model, preset)
    return Reformulation(model, plan)


@dataclasses.dataclass
class Verification:
    """How well the original model's constraints hold at a solution.

    Attributes:
        tolerance: The violation above which a constraint counts as violated,
            scaled by ``max(1, |bound|)``.
        max_violation: The largest scaled violation over all active constraints.
        violated: ``(name, scaled violation)`` for each violated constraint,
            worst first.
    """

    tolerance: float
    max_violation: float
    violated: list[tuple[str, float]]

    @property
    def ok(self) -> bool:
        """Whether every active constraint holds within the tolerance."""
        return not self.violated


def verify(model, tol: float = 1e-6) -> Verification:
    """Check every active constraint of ``model`` at its current values.

    Args:
        model: The model to check.
        tol: Allowed violation, scaled by ``max(1, |bound|)``.

    Returns:
        The :class:`Verification`.
    """
    worst = 0.0
    violated = []
    for con in model.component_data_objects(
        pyo.Constraint, active=True, descend_into=True
    ):
        body = pyo.value(con.body, exception=False)
        if body is None:
            continue
        violation = 0.0
        for bound, sign in ((con.lower, 1.0), (con.upper, -1.0)):
            if bound is None:
                continue
            bound = pyo.value(bound)
            scaled = sign * (bound - body) / max(1.0, abs(bound))
            violation = max(violation, scaled)
        worst = max(worst, violation)
        if violation > tol:
            violated.append((con.name, violation))
    violated.sort(key=lambda item: -item[1])
    return Verification(tolerance=tol, max_violation=worst, violated=violated)


@dataclasses.dataclass
class ReformulationResult:
    """What :func:`solve` did and found.

    Attributes:
        plan: The plan that was applied.
        reformulation: The clone and its link to the original.
        results: The Pyomo results of the last solve.
        reports: The facade's :class:`~flexcore.solvers.SolveReport` for each
            solve, in order.
        solved: Whether the last solve found a solution.
        verification: The original model checked at the mapped solution, or
            ``None`` if no solution was found.
        repaired: For each repair round, the constraints restored to equality
            because their relaxation was not tight.
    """

    plan: Plan
    reformulation: Reformulation
    results: Any
    reports: list[SolveReport]
    solved: bool
    verification: Verification | None
    repaired: list[list[str]] = dataclasses.field(default_factory=list)


def solve(
    model,
    preset: Preset | str = Preset.SAFE,
    *,
    plan: Plan | None = None,
    prefer: str | None = None,
    tol: float = 1e-6,
    max_repair_rounds: int = 3,
    **solve_kwargs,
) -> ReformulationResult:
    """Reformulate ``model``, solve the clone, and load the solution into ``model``.

    The solver is chosen for the reformulated clone by
    :func:`~flexcore.solvers.get_solver`, so a reformulation that removes every
    nonlinear term lets a MILP solver run.

    When a relaxed relation is not tight at the solution (its target moved
    off the relation, as it may in a period with a negative price), the
    points that moved are restored to equalities and the clone is solved
    again, up to ``max_repair_rounds`` times. If points still move after that,
    every relaxed point is restored and the clone is solved once more, so the
    final solution satisfies the original relations. A relaxed clone that is
    unbounded is handled the same way: every relaxed point is restored first.

    Args:
        model: The model to solve. Its variables receive the solution; its
            constraints and objective are not changed.
        preset: The preset to plan with, when ``plan`` is not given.
        plan: A plan from :func:`~flexops.reformulate.plan.plan`, possibly edited.
        prefer: A solver name to try first.
        tol: Tolerance for :func:`verify` and for deciding a relaxation was tight.
        max_repair_rounds: How many times to repair only the loose points
            before restoring every relaxed point.
        **solve_kwargs: Passed to :meth:`~flexcore.solvers.SolverFacade.solve`.

    Returns:
        The :class:`ReformulationResult`.
    """
    reformulation = reformulate(model, preset, plan=plan)
    _log.info("%s", reformulation.plan)
    facade = get_solver(model=reformulation.model, prefer=prefer)
    results = facade.solve(reformulation.model, **solve_kwargs)
    reports = [facade.last_report]
    solved = results.solver.termination_condition in _SOLVED
    repaired: list[list[str]] = []
    if results.solver.termination_condition in _UNBOUNDED:
        # A relaxation can make a bounded model unbounded (a target pushed off
        # its relation without limit); restore every relaxed point and retry.
        loose = reformulation.repair(-1)
        if loose:
            _log.info("Relaxed model is unbounded; restoring every relaxed point.")
            repaired.append(loose)
            results = facade.solve(reformulation.model, **solve_kwargs)
            reports.append(facade.last_report)
            solved = results.solver.termination_condition in _SOLVED
    while solved:
        loose = reformulation.repair(tol if len(repaired) < max_repair_rounds else -1)
        if not loose:
            break
        _log.info("Restoring %d relaxed point(s) to equality.", len(loose))
        repaired.append(loose)
        results = facade.solve(reformulation.model, **solve_kwargs)
        reports.append(facade.last_report)
        solved = results.solver.termination_condition in _SOLVED
    verification = None
    if solved:
        reformulation.push_solution()
        verification = verify(model, tol)
        if not verification.ok:
            _log.warning(
                "The solution violates %d original constraint(s); worst %s by %.3g.",
                len(verification.violated),
                *verification.violated[0],
            )
    return ReformulationResult(
        plan=reformulation.plan,
        reformulation=reformulation,
        results=results,
        reports=reports,
        solved=solved,
        verification=verification,
        repaired=repaired,
    )
