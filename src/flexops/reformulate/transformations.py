"""The transformations the reformulator can plan and apply.

Each transformation acts only on eligible constraints (see
:mod:`flexops.reformulate.analysis`); protected constraints, which include
every conservation law, are never changed.
"""

from collections import defaultdict

import numpy as np
import pyomo.environ as pyo
from pyomo.common.collections import ComponentMap, ComponentSet
from pyomo.contrib.fbbt.fbbt import compute_bounds_on_expr
from pyomo.core.base.componentuid import ComponentUID
from pyomo.core.base.transformation import TransformationFactory
from pyomo.core.expr import identify_variables
from pyomo.core.expr.calculus.derivatives import Modes, differentiate
from pyomo.repn import generate_standard_repn

from flexcore.exceptions import FlexConfigError
from flexops.core.registration import RelaxDirection
from flexops.reformulate._base import (
    Action,
    Exactness,
    PlanningContext,
    Preset,
    Transformation,
)
from flexops.reformulate.analysis import TermKind


def _local(var) -> str:
    """A variable's name on its block, without its index."""
    return var.parent_component().local_name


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
    presets = frozenset({Preset.EXACT, Preset.SAFE, Preset.APPROXIMATE})

    def propose(self, context: PlanningContext) -> list[Action]:
        """Propose eliminating each defined variable that qualifies."""
        analysis = context.analysis
        grouped: dict[str, list] = defaultdict(list)
        reasons: dict[str, str] = {}
        for info in self.candidates(context):
            con = info.constraint
            if info.kinds != {TermKind.CONTINUOUS_CONTINUOUS}:
                continue
            repn = info.repn
            if not info.is_equality or len(repn.quadratic_vars) != 1:
                continue
            first, second = repn.quadratic_vars[0]
            choice = self._choose(analysis, repn, first, second)
            name = con.parent_component().name
            if choice is None:
                context.note(
                    con,
                    f"{_local(first)} * {_local(second)} is not eliminated; "
                    "neither factor appears only here with a non-negative partner",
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

    def __init__(self, relax=None, targets=None):
        """Set the relaxation directions that override the declared ones.

        Args:
            relax: A mapping (or ``(constraint, direction)`` pairs) from a
                constraint (component or data) to the
                :class:`~flexops.core.registration.RelaxDirection` (or
                ``"ge"``/``"le"``) it may be relaxed in.
            targets: Constraints the step may act on; ``None`` means all.

        Raises:
            FlexConfigError: If a direction is not known.
        """
        super().__init__(targets)
        self.directions = ComponentMap()
        pairs = relax.items() if hasattr(relax, "items") else relax
        for component, direction in pairs or ():
            try:
                direction = RelaxDirection(direction)
            except ValueError as exc:
                allowed = ", ".join(repr(d.value) for d in RelaxDirection)
                raise FlexConfigError(
                    f"relax direction must be one of {allowed}, got {direction!r}.",
                    value=direction,
                ) from exc
            datas = component.values() if component.is_indexed() else (component,)
            for data in datas:
                self.directions[data] = direction

    def propose(self, context: PlanningContext) -> list[Action]:
        """Propose relaxing each relation with a declared, provable direction."""
        grouped: dict[str, list] = defaultdict(list)
        directions: dict[str, RelaxDirection] = {}
        for info in self.candidates(context):
            con = info.constraint
            if not info.is_equality:
                continue
            direction = self.directions.get(con)
            if direction is None and info.relation is not None:
                direction = info.relation.relax
            if direction is None:
                continue
            direction = RelaxDirection(direction)
            target = _target_of(info, con)
            if target is None or target not in ComponentSet(info.repn.linear_vars):
                context.note(
                    con, "no single target appears only linearly, so it is not relaxed"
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
                context.note(
                    con,
                    f"declared {direction.value} needs a {needed} relation, but it "
                    f"is {found}; left as an equality",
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


def _continuous_product_vars(repn):
    """Return the distinct continuous factors of a representation's products."""
    found = ComponentSet()
    for a, b in repn.quadratic_vars:
        for v in (a, b):
            if not (v.is_binary() or v.is_integer()):
                found.add(v)
    return found


def _finite_bounds(var) -> bool:
    return var.lb is not None and var.ub is not None


class DiscretizeFactor(Transformation):
    """Restrict one factor of each continuous product to a grid of levels.

    A product ``y * x`` of two continuous variables becomes linear once ``y``
    can only take levels ``y_1 .. y_K``: binaries ``z_k`` pick one level
    (``sum(z) == 1``, ``y == sum(y_k * z_k)``), ``x`` is split into one copy
    per level (``x == sum(x_k)``, ``x.lb * z_k <= x_k <= x.ub * z_k``), and
    ``y * x == sum(y_k * x_k)`` exactly. A square ``y * y`` becomes
    ``sum(y_k**2 * z_k)``. The clone is then exact on the grid, and the
    original model is polished afterwards with ``y`` free.

    The factor is the one given ``levels``, or else the factor that appears in
    the most eligible products (a size shared by every time step, typically),
    on ``n_levels`` evenly spaced levels between its bounds. The other factor
    needs finite bounds.
    """

    name = "discretize_factor"
    exactness = Exactness.APPROXIMATION
    presets = frozenset({Preset.APPROXIMATE})

    _ALLOWED = frozenset({TermKind.CONTINUOUS_CONTINUOUS, TermKind.SQUARE})

    def __init__(self, levels=None, n_levels: int = 8, targets=None):
        """Set the grid levels for chosen factors and the automatic grid size.

        Args:
            levels: ``(variable, levels)`` pairs (or a ``ComponentMap``) giving
                the levels a variable (component or data) may take.
            n_levels: Number of evenly spaced levels for a factor chosen
                automatically.
            targets: Constraints the step may act on; ``None`` means all.

        Raises:
            FlexConfigError: If a variable is given no levels.
        """
        super().__init__(targets)
        self.n_levels = n_levels
        self.levels = ComponentMap()
        pairs = levels.items() if hasattr(levels, "items") else levels
        for component, values in pairs or ():
            values = tuple(sorted(float(v) for v in values))
            if not values:
                raise FlexConfigError(
                    f"discretize needs at least one level for {component.name}.",
                    value=component.name,
                )
            datas = component.values() if component.is_indexed() else (component,)
            for data in datas:
                self.levels[data] = values

    def propose(self, context: PlanningContext) -> list[Action]:
        """Propose a grid for one factor of each eligible continuous product."""
        candidates = [
            info
            for info in self.candidates(context)
            if TermKind.CONTINUOUS_CONTINUOUS in info.kinds
            and info.kinds <= self._ALLOWED
        ]
        counts = ComponentMap()
        for info in candidates:
            for a, b in info.repn.quadratic_vars:
                if a is not b:
                    for v in (a, b):
                        counts[v] = counts.get(v, 0) + 1
        grouped: dict[str, list] = defaultdict(list)
        for info in candidates:
            con = info.constraint
            factors = self._factors(info.repn, counts)
            if factors is None:
                context.note(
                    con,
                    "a product has no factor with a grid and a bounded partner, so "
                    "it is not discretized",
                )
                continue
            grouped[con.parent_component().name].append((con, factors))
        actions = []
        for name, items in grouped.items():
            factor_names = sorted({f.name for _, factors in items for f, _ in factors})
            for con, _ in items:
                context.claimed.add(con)
            actions.append(
                Action(
                    transformation=self.name,
                    target=name,
                    constraints=[ComponentUID(con) for con, _ in items],
                    exactness=self.exactness,
                    reason=(
                        f"{', '.join(factor_names)} restricted to a grid, which "
                        "makes each product linear"
                    ),
                    details=[
                        [(ComponentUID(f), levels) for f, levels in factors]
                        for _, factors in items
                    ],
                )
            )
        return actions

    def _factors(self, repn, counts):
        """Choose a factor for every product, or ``None`` if one cannot be chosen."""
        chosen = ComponentMap()

        def levels_for(var):
            if var in self.levels:
                return self.levels[var]
            if not _finite_bounds(var):
                return None
            return tuple(np.linspace(var.lb, var.ub, self.n_levels))

        for a, b in repn.quadratic_vars:
            if a is b:
                continue
            if a in self.levels or b in self.levels:
                order = (a, b) if a in self.levels else (b, a)
            else:
                order = (a, b) if counts.get(a, 0) >= counts.get(b, 0) else (b, a)
            for factor, partner in (order, order[::-1]):
                if factor in chosen:
                    break
                levels = levels_for(factor)
                if levels is not None and _finite_bounds(partner):
                    chosen[factor] = levels
                    break
            else:
                return None
        for a, b in repn.quadratic_vars:
            if a is b:
                if a not in chosen:
                    return None
                continue
            if a not in chosen and b not in chosen:
                return None
            # apply() splits the factor that is not the grid (``b`` when both are).
            partner = b if a in chosen else a
            if not _finite_bounds(partner):
                return None
        return [(factor, tuple(levels)) for factor, levels in chosen.items()]

    def apply(self, model, actions: list[Action], block):
        """Add the grid binaries and split partners, and rewrite each constraint."""
        block.discretized = pyo.Block()
        grids = {}
        partners = {}
        block.discretized.rewritten = pyo.ConstraintList()

        def grid(factor, levels):
            key = id(factor)
            if key not in grids:
                sub = pyo.Block()
                block.discretized.add_component(f"grid_{len(grids)}", sub)
                sub.K = pyo.RangeSet(0, len(levels) - 1)
                sub.pick = pyo.Var(sub.K, domain=pyo.Binary)
                sub.one_level = pyo.Constraint(expr=sum(sub.pick.values()) == 1)
                sub.level = pyo.Constraint(
                    expr=factor == sum(lv * sub.pick[k] for k, lv in enumerate(levels))
                )
                grids[key] = (sub, levels)
            return grids[key]

        def split(factor, levels, partner):
            key = (id(factor), id(partner))
            if key not in partners:
                sub, _ = grid(factor, levels)
                name = f"split_{len([k for k in partners if k[0] == id(factor)])}"
                part = pyo.Block()
                sub.add_component(name, part)
                part.copy = pyo.Var(sub.K)
                part.total = pyo.Constraint(
                    expr=partner == sum(part.copy[k] for k in sub.K)
                )
                part.lower = pyo.Constraint(
                    sub.K, rule=lambda _b, k: partner.lb * sub.pick[k] <= part.copy[k]
                )
                part.upper = pyo.Constraint(
                    sub.K, rule=lambda _b, k: part.copy[k] <= partner.ub * sub.pick[k]
                )
                partners[key] = part
            return partners[key]

        for action in actions:
            for uid, factor_uids in zip(
                action.constraints, action.details, strict=True
            ):
                con = uid.find_component_on(model)
                factors = ComponentMap(
                    (f_uid.find_component_on(model), levels)
                    for f_uid, levels in factor_uids
                )
                repn = generate_standard_repn(
                    con.body, quadratic=True, compute_values=True
                )
                body = _linear_part(repn)
                for coef, (a, b) in zip(
                    repn.quadratic_coefs, repn.quadratic_vars, strict=True
                ):
                    if a is b:
                        sub, levels = grid(a, factors[a])
                        body += coef * sum(
                            lv**2 * sub.pick[k] for k, lv in enumerate(levels)
                        )
                        continue
                    factor, partner = (a, b) if a in factors else (b, a)
                    part = split(factor, factors[factor], partner)
                    body += coef * sum(
                        lv * part.copy[k] for k, lv in enumerate(factors[factor])
                    )
                lower = None if con.lower is None else pyo.value(con.lower)
                upper = None if con.upper is None else pyo.value(con.upper)
                if con.equality:
                    block.discretized.rewritten.add(body == upper)
                else:
                    block.discretized.rewritten.add((lower, body, upper))
                con.deactivate()
        return [(sub.name, levels) for sub, levels in grids.values()]


class PiecewiseLinearize(Transformation):
    """Replace a one-variable nonlinear relation with a piecewise-linear curve.

    Wraps Pyomo's ``contrib.piecewise.nonlinear_to_pwl`` (on ``points``
    evenly spaced breakpoints over the variable's bounds) followed by
    ``contrib.piecewise.incremental``, which turns each curve into binaries
    and linear constraints. The variable needs finite bounds. Between
    breakpoints the curve is an interpolation, so the original model is
    polished afterwards.

    Args:
        points: Breakpoints per curve.
        targets: Constraints the step may act on; ``None`` means all.
    """

    name = "piecewise_linearize"
    exactness = Exactness.APPROXIMATION
    presets = frozenset({Preset.APPROXIMATE})

    def __init__(self, points: int = 8, targets=None):
        """Set the number of breakpoints per curve."""
        super().__init__(targets)
        self.points = points

    def propose(self, context: PlanningContext) -> list[Action]:
        """Propose a curve for each eligible one-variable nonlinear constraint."""
        grouped: dict[str, list] = defaultdict(list)
        for info in self.candidates(context):
            con = info.constraint
            nonlinear = ComponentSet(v for p in info.repn.quadratic_vars for v in p)
            nonlinear.update(info.repn.nonlinear_vars or ())
            if len(nonlinear) != 1:
                context.note(
                    con,
                    f"its nonlinear part has {len(nonlinear)} variables, so it is "
                    "not made piecewise linear",
                )
                continue
            (var,) = nonlinear
            if not _finite_bounds(var) or var.is_binary() or var.is_integer():
                context.note(
                    con,
                    f"{_local(var)} needs finite bounds for a piecewise-linear curve",
                )
                continue
            grouped[con.parent_component().name].append((con, var))
        actions = []
        for name, items in grouped.items():
            for con, _ in items:
                context.claimed.add(con)
            var_name = items[0][1].parent_component().local_name
            actions.append(
                Action(
                    transformation=self.name,
                    target=name,
                    constraints=[ComponentUID(con) for con, _ in items],
                    exactness=self.exactness,
                    reason=(
                        f"replaced by a {self.points}-point "
                        f"piecewise-linear curve in {var_name}"
                    ),
                    details=[self.points] * len(items),
                )
            )
        return actions

    def apply(self, model, actions: list[Action], block):
        """Build the curves with ``nonlinear_to_pwl`` and linearize them."""
        import pyomo.contrib.piecewise  # noqa: F401  (registers the transformations)

        by_points: dict[int, list] = defaultdict(list)
        for action in actions:
            for uid, points in zip(action.constraints, action.details, strict=True):
                by_points[points].append(uid.find_component_on(model))
        for points, targets in by_points.items():
            TransformationFactory("contrib.piecewise.nonlinear_to_pwl").apply_to(
                model,
                targets=targets,
                num_points=points,
                approximate_quadratic_constraints=True,
            )
        TransformationFactory("contrib.piecewise.incremental").apply_to(model)
        return None


def steps(
    preset: Preset | str,
    *,
    relax=None,
    discretize=None,
    n_levels: int = 8,
    pwl_points: int = 8,
) -> list[Transformation]:
    """Build the default steps of ``preset``, in the order they are applied.

    Args:
        preset: The :class:`~flexops.reformulate._base.Preset`, or its value.
        relax: Passed to :class:`RelaxEqualities`.
        discretize: Passed to :class:`DiscretizeFactor` as ``levels``.
        n_levels: Passed to :class:`DiscretizeFactor`.
        pwl_points: Passed to :class:`PiecewiseLinearize` as ``points``.

    Returns:
        A new list of steps; edit it freely before passing it to ``plan``.

    Raises:
        FlexConfigError: If ``preset`` or a ``relax`` direction is not known.
    """
    try:
        preset = Preset(preset)
    except ValueError as exc:
        allowed = ", ".join(repr(p.value) for p in Preset)
        raise FlexConfigError(
            f"preset must be one of {allowed}, got {preset!r}.", value=preset
        ) from exc
    every = [
        EliminateDefinitionalProducts(),
        RelaxEqualities(relax=relax),
        DiscretizeFactor(levels=discretize, n_levels=n_levels),
        PiecewiseLinearize(points=pwl_points),
    ]
    return [step for step in every if preset in step.presets]
