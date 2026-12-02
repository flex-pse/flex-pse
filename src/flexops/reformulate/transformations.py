"""The transformations the reformulator can plan and apply.

Each transformation acts only on eligible constraints (see
:mod:`flexops.reformulate.analysis`); protected constraints, which include
every conservation law, are never changed.
"""

from collections import defaultdict

import pyomo.environ as pyo
from pyomo.core.base.componentuid import ComponentUID
from pyomo.repn import generate_standard_repn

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
    presets = frozenset({Preset.EXACT})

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


TRANSFORMATIONS: tuple[Transformation, ...] = (EliminateDefinitionalProducts(),)
"""Every transformation, in the order the planner considers and applies them."""
