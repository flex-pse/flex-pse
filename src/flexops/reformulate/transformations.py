"""The transformations the reformulator can plan and apply.

Each transformation acts only on eligible constraints (see
:mod:`flexops.reformulate.analysis`); protected constraints, which include
every conservation law, are never changed.
"""

from collections import defaultdict

import numpy as np
import pyomo.environ as pyo
from pyomo.common.collections import ComponentSet
from pyomo.contrib.fbbt.fbbt import compute_bounds_on_expr
from pyomo.core.base.componentuid import ComponentUID
from pyomo.core.base.transformation import TransformationFactory
from pyomo.core.expr import identify_variables
from pyomo.core.expr.calculus.derivatives import Modes, differentiate
from pyomo.repn import generate_standard_repn

from flexops.core.registration import RelaxDirection
from flexops.reformulate._base import (
    Action,
    Exactness,
    PlanningContext,
    Preset,
    Transformation,
)
from flexops.reformulate.analysis import TermKind


def _linear_part(repn):
    """Rebuild the constant plus linear terms of a standard representation."""
    return repn.constant + sum(
        coef * var
        for coef, var in zip(repn.linear_coefs, repn.linear_vars, strict=True)
    )


class EliminateDefinitionalProducts(Transformation):
    """Remove a variable that only a product defines, keeping its bounds.

    A relation such as a tank's ``volume[t] == level[t] * capacity`` is
    bilinear when ``capacity`` is free. If ``level`` appears in no other
    active constraint or objective, it only carries its own bounds, so the
    equality and ``level``'s bounds are together equivalent to the linear
    limits ``level_min * capacity <= volume[t] <= level_max * capacity``.

    That projection is exact when ``capacity`` is strictly positive, or when it
    is non-negative and ``level`` has both bounds (then ``capacity == 0``
    forces ``volume == 0``, as the original does). After the solve, ``level``
    is set to ``volume / capacity`` (or left at its current value when the
    capacity is zero, where any value in its bounds is feasible).

    Applies to equalities ``rest + q * x * y == rhs`` with a single
    continuous-by-continuous product and no other nonlinear term.
    """

    name = "eliminate_definitional_products"
    exactness = Exactness.EXACT
    presets = frozenset({Preset.EXACT, Preset.SAFE})

    def propose(self, context: PlanningContext) -> list[Action]:
        """Propose eliminating each defined variable that qualifies."""
        analysis = context.analysis
        grouped: dict[str, list] = defaultdict(list)
        reasons: dict[str, str] = {}
        for info in analysis.nonlinear:
            con = info.constraint
            if not info.eligible or con in context.claimed:
                continue
            if info.kinds != {TermKind.CONTINUOUS_CONTINUOUS}:
                continue
            repn = info.repn
            if not info.is_equality or len(repn.quadratic_vars) != 1:
                continue
            first, second = repn.quadratic_vars[0]
            choice = self._choose(analysis, repn, first, second)
            name = con.parent_component().name
            if choice is None:
                context.notes.append(
                    f"{con.name}: {first.name} * {second.name} is left as is; "
                    "neither factor appears only here with a non-negative partner."
                )
                continue
            defined, partner = choice
            grouped[name].append((con, defined, partner))
            reasons[name] = (
                f"{defined.parent_component().local_name} appears only here and "
                f"{partner.parent_component().local_name} >= 0, so it is "
                "replaced by linear limits from its bounds"
            )
        actions = []
        for name, items in grouped.items():
            for con, _, _ in items:
                context.claimed.add(con)
            actions.append(
                Action(
                    transformation=self.name,
                    target=name,
                    constraints=[ComponentUID(con) for con, _, _ in items],
                    exactness=self.exactness,
                    reason=reasons[name],
                    details=[
                        (ComponentUID(defined), ComponentUID(partner))
                        for _, defined, partner in items
                    ],
                )
            )
        return actions

    @staticmethod
    def _choose(analysis, repn, first, second):
        """Pick ``(defined, partner)`` from the product's factors, or ``None``."""
        linear = {id(v) for v in repn.linear_vars}
        for defined, partner in ((first, second), (second, first)):
            if defined.fixed or id(defined) in linear:
                continue
            if analysis.usage_count(defined) != 1:
                continue
            lower = partner.lb
            if lower is None or lower < 0:
                continue
            if lower == 0 and (defined.lb is None or defined.ub is None):
                continue
            return defined, partner
        return None

    def apply(self, model, actions: list[Action], block):
        """Deactivate each equality and add the linear limits in its place."""
        block.eliminated_limits = pyo.ConstraintList()
        recover = []
        for action in actions:
            for uid, (defined_uid, partner_uid) in zip(
                action.constraints, action.details, strict=True
            ):
                con = uid.find_component_on(model)
                defined = defined_uid.find_component_on(model)
                partner = partner_uid.find_component_on(model)
                repn = generate_standard_repn(
                    con.body, quadratic=True, compute_values=True
                )
                q = repn.quadratic_coefs[0]
                # q * defined * partner == rhs - rest, so defined * partner == ratio.
                ratio = (pyo.value(con.upper) - _linear_part(repn)) / q
                if defined.lb is not None:
                    block.eliminated_limits.add(defined.lb * partner <= ratio)
                if defined.ub is not None:
                    block.eliminated_limits.add(ratio <= defined.ub * partner)
                con.deactivate()
                recover.append((defined, partner, ratio))
        return recover

    def recover(self, model, state) -> None:
        """Set each eliminated variable to ``ratio / partner``."""
        for defined, partner, ratio in state:
            size = pyo.value(partner, exception=False)
            if size is None or abs(size) < 1e-12:
                continue
            defined.set_value(pyo.value(ratio) / size, skip_validation=True)


class Curvature:
    """Curvature a check can prove for a function."""

    CONVEX = "convex"
    CONCAVE = "concave"
    UNKNOWN = "unknown"


_CURVATURE_TOL = 1e-9


def curvature(expr) -> str:
    """Prove the curvature of ``expr`` over its variables' bounds, if possible.

    Two cases can be proved:

    * a quadratic (no other nonlinear term), from the eigenvalues of its
      Hessian;
    * a function whose nonlinear part has a single variable, from bounds on
      its second derivative over that variable's bounds (needs finite bounds).

    Anything else is ``Curvature.UNKNOWN``.

    Args:
        expr: A Pyomo expression; fixed variables count as constants.

    Returns:
        ``Curvature.CONVEX``, ``Curvature.CONCAVE`` or ``Curvature.UNKNOWN``.
        A linear expression is reported convex.
    """
    repn = generate_standard_repn(expr, quadratic=True, compute_values=True)
    if repn.nonlinear_expr is None:
        variables = ComponentSet()
        for pair in repn.quadratic_vars:
            variables.update(pair)
        order = {id(v): i for i, v in enumerate(variables)}
        hessian = np.zeros((len(order), len(order)))
        for coef, (a, b) in zip(repn.quadratic_coefs, repn.quadratic_vars, strict=True):
            i, j = order[id(a)], order[id(b)]
            hessian[i, j] += coef
            hessian[j, i] += coef
        if not len(order):
            return Curvature.CONVEX
        eigenvalues = np.linalg.eigvalsh(hessian)
        scale = max(1.0, float(np.abs(eigenvalues).max()))
        if eigenvalues.min() >= -_CURVATURE_TOL * scale:
            return Curvature.CONVEX
        if eigenvalues.max() <= _CURVATURE_TOL * scale:
            return Curvature.CONCAVE
        return Curvature.UNKNOWN
    nonlinear = ComponentSet(
        identify_variables(repn.nonlinear_expr, include_fixed=False)
    )
    for pair in repn.quadratic_vars:
        nonlinear.update(pair)
    if len(nonlinear) != 1:
        return Curvature.UNKNOWN
    (var,) = nonlinear
    if var.lb is None or var.ub is None:
        return Curvature.UNKNOWN
    first = differentiate(expr, wrt=var, mode=Modes.reverse_symbolic)
    second = differentiate(first, wrt=var, mode=Modes.reverse_symbolic)
    lower, upper = compute_bounds_on_expr(second)
    if lower is not None and lower >= -_CURVATURE_TOL:
        return Curvature.CONVEX
    if upper is not None and upper <= _CURVATURE_TOL:
        return Curvature.CONCAVE
    return Curvature.UNKNOWN


def _target_of(info, con):
    """Return the ``VarData`` a relation constraint determines, or ``None``."""
    record = info.relation
    if record is not None:
        target = record.target
        index = con.index()
        if target.is_indexed() and index in target:
            return target[index]
        if not target.is_indexed():
            return target
        return None
    nonlinear = ComponentSet()
    for pair in info.repn.quadratic_vars:
        nonlinear.update(pair)
    if info.repn.nonlinear_vars:
        nonlinear.update(info.repn.nonlinear_vars)
    linear_only = [v for v in info.repn.linear_vars if v not in nonlinear]
    return linear_only[0] if len(linear_only) == 1 else None


class RelaxEqualities(Transformation):
    """Relax a nonlinear relation ``target == f(x)`` to an inequality with slack.

    A relation qualifies when its unit declared a direction on
    :meth:`~flexops.core.ops_block.OpsBlockData.register_relation` (or the
    caller passed one to :func:`~flexops.reformulate.plan.plan`), ``target``
    appears only linearly, and ``f`` provably has the matching curvature:
    convex for ``target >= f(x)`` (``GE``), concave for ``target <= f(x)``
    (``LE``). The relaxed constraint is convex, so a local NLP solver finds its
    global optimum and SCIP needs no spatial branching on it.

    Pyomo's ``core.add_slack_variables`` adds a non-negative slack on each side
    of the equality; the slack on the side the direction forbids is fixed at
    zero. After the solve, a point whose remaining slack is not zero was not
    tight. ``repair`` fixes that slack at zero, restoring the equality
    there, and :func:`~flexops.reformulate.solve.solve` solves again.
    """

    name = "relax_equalities"
    exactness = Exactness.RELAXATION
    presets = frozenset({Preset.SAFE})

    def propose(self, context: PlanningContext) -> list[Action]:
        """Propose relaxing each relation with a declared, provable direction."""
        grouped: dict[str, list] = defaultdict(list)
        directions: dict[str, RelaxDirection] = {}
        for info in context.analysis.nonlinear:
            con = info.constraint
            if not info.eligible or con in context.claimed or not info.is_equality:
                continue
            direction = context.directions.get(con)
            if direction is None and info.relation is not None:
                direction = info.relation.relax
            if direction is None:
                continue
            direction = RelaxDirection(direction)
            target = _target_of(info, con)
            if target is None or target not in ComponentSet(info.repn.linear_vars):
                context.notes.append(
                    f"{con.name}: no single target appears only linearly, so it "
                    "is not relaxed."
                )
                continue
            if target in ComponentSet(v for p in info.repn.quadratic_vars for v in p):
                continue
            coef = dict(
                zip(
                    (id(v) for v in info.repn.linear_vars),
                    info.repn.linear_coefs,
                    strict=True,
                )
            )[id(target)]
            # body == c * target + rest == rhs, so target == (rhs - rest) / c.
            rest = con.body - coef * target
            needed = (
                Curvature.CONVEX
                if direction is RelaxDirection.GE
                else Curvature.CONCAVE
            )
            found = curvature(-rest / coef)
            if found != needed:
                context.notes.append(
                    f"{con.name}: declared {direction.value} needs a {needed} "
                    f"relation, but it is {found}; left as an equality."
                )
                continue
            # body + plus - minus == rhs; moving the target in the allowed
            # direction is absorbed by one slack, which is the one kept.
            grows = (direction is RelaxDirection.GE) == (coef > 0)
            keep = "minus" if grows else "plus"
            name = con.parent_component().name
            grouped[name].append((con, keep))
            directions[name] = direction
        actions = []
        for name, items in grouped.items():
            sign = ">=" if directions[name] is RelaxDirection.GE else "<="
            for con, _ in items:
                context.claimed.add(con)
            actions.append(
                Action(
                    transformation=self.name,
                    target=name,
                    constraints=[ComponentUID(con) for con, _ in items],
                    exactness=self.exactness,
                    reason=(
                        f"relaxed to target {sign} relation with a slack, "
                        "checked and repaired after the solve"
                    ),
                    details=[keep for _, keep in items],
                )
            )
        return actions

    def apply(self, model, actions: list[Action], block):
        """Add slacks with ``core.add_slack_variables`` and fix the forbidden ones."""
        items = [
            (uid.find_component_on(model), keep)
            for action in actions
            for uid, keep in zip(action.constraints, action.details, strict=True)
        ]
        slacks = TransformationFactory("core.add_slack_variables")
        slacks.apply_to(
            model, targets=[con for con, _ in items], add_slack_objective=False
        )
        state = []
        for con, keep in items:
            plus, minus = slacks.get_slack_variables(model, con)
            kept, dropped = (minus, plus) if keep == "minus" else (plus, minus)
            dropped.fix(0)
            state.append((con, kept))
        return state

    def repair(self, model, state, tol: float) -> list[str]:
        """Fix the kept slack at zero wherever it is not already zero."""
        repaired = []
        for con, slack in state:
            if slack.fixed:
                continue
            value = pyo.value(slack, exception=False) or 0.0
            scale = max(1.0, abs(pyo.value(con.upper)))
            if tol < 0 or value > tol * scale:
                slack.fix(0)
                repaired.append(con.name)
        return repaired


TRANSFORMATIONS: tuple[Transformation, ...] = (
    EliminateDefinitionalProducts(),
    RelaxEqualities(),
)
"""Every transformation, in the order the planner considers and applies them."""
