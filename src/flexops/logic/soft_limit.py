"""Optional piece: a limit that can be broken, up to a point, at a price.

The price steers the objective. It is never part of a costing block's operating
cost or of the reported bill, because nobody pays it. See
``docs/explanation/soft_limits.md``.
"""

import math
from dataclasses import dataclass
from typing import Literal

import pyomo.environ as pyo
from pyomo.common.numeric_types import native_numeric_types
from pyomo.environ import units as pyunits

from flexcore.exceptions import FlexConfigError
from flexops.core.time_block import find_time_block
from flexops.logic._records import record

SOFT_LIMITS = "soft_limits"
"""Name of the model's block that holds every soft limit."""


@dataclass(frozen=True)
class SoftLimitUse:
    """How far a solved model breaks one soft limit.

    Attributes:
        target: The variable or constraint, by its path from the model root.
        largest: The largest break at any step, in the limit's own units.
        total: The sum of break times hours, in the limit's units times hours.
        hours: How long the limit is broken.
        price: What the breaks add to the objective.
        steps: The break at each time index where there is one.
    """

    target: str
    largest: float
    total: float
    hours: float
    price: float
    steps: dict[int, float]


def add_soft_limit(
    component,
    *,
    max_violation: float,
    cost: float,
    side: Literal["both", "lower", "upper"] = "both",
) -> None:
    """Let a variable's bounds or an inequality constraint be broken at a price.

    Call it after the model's objective is added. The price joins the objective
    only: ``aggregate_operating_cost`` and ``report_cost`` stay the real bill.

    Args:
        component: A Var, or a Constraint holding inequalities, indexed by time
            alone. A variable's lower bound of zero stays hard.
        max_violation: The furthest the limit may be broken, in its own units.
        cost: The price of breaking it by one unit for one hour, in the
            objective's currency.
        side: Which side of the limit is soft.

    Raises:
        FlexConfigError: If the component can't be soft or already is, a setting
            is out of range, or the model doesn't hold exactly one active
            objective.
    """
    model = component.model()
    _find_objective(model)
    relax_limit(component, max_violation=max_violation, cost=cost, side=side)
    price_soft_limits(model)


def relax_limit(component, *, max_violation: float, cost: float, side: str) -> None:
    """Make a limit soft without adding its price to the objective yet.

    ``build_model`` uses this, since a spec's objective is built last.

    Args:
        component: See :func:`add_soft_limit`.
        max_violation: See :func:`add_soft_limit`.
        cost: See :func:`add_soft_limit`.
        side: See :func:`add_soft_limit`.

    Raises:
        FlexConfigError: If the component can't be soft or already is, or a
            setting is out of range.
    """
    target = component.name
    for field, value in (("max_violation", max_violation), ("cost", cost)):
        if not (math.isfinite(value) and value > 0):
            raise FlexConfigError(
                f"Soft limit {target!r}: {field} must be a number above zero.",
                field=field,
                value=value,
            )
    if side not in ("both", "lower", "upper"):
        raise FlexConfigError(
            f"Soft limit {target!r}: side must be 'both', 'lower' or 'upper'.",
            field="side",
            value=side,
        )
    model = component.model()
    tb = find_time_block(model)
    block = model.component(SOFT_LIMITS)
    if block is not None and target in block.limit:
        raise _refusal(target, "is already soft; set it once.")
    found = _limits(component, tb.time_index, side)

    if block is None:
        block = pyo.Block(concrete=True, doc="Limits that can be broken at a price.")
        model.add_component(SOFT_LIMITS, block)
        block.limit = pyo.Block(pyo.Any)
        block.cost = pyo.Expression(expr=0.0, doc="Price of every break.")
    units = pyunits.get_units(next(iter(component.values())))
    if component.ctype is pyo.Constraint:
        units = pyunits.get_units(next(iter(component.values())).body)
    units = pyunits.dimensionless if units is None else units
    limit = block.limit[target]
    limit.cost = pyo.Param(
        initialize=cost,
        mutable=True,
        units=1 / (units * pyunits.hr),
        doc="Price of one unit for one hour.",
    )
    for which, rows in found.items():
        _add_side(limit, which, rows, max_violation, units)
    limit.price = pyo.Expression(
        expr=pyunits.convert(
            sum(limit.cost * s * tb.dt for s in _slacks(limit)),
            to_units=pyunits.dimensionless,
        )
    )
    block.cost.set_value(block.cost.expr + limit.price)
    if component.ctype is pyo.Constraint:
        for rows in found.values():
            for data, _ in rows.values():
                data.deactivate()
    record(
        model,
        "soft_limit",
        target=target,
        side=side,
        max_violation=max_violation,
        cost=cost,
    )


def price_soft_limits(model) -> None:
    """Add the price of the model's soft limits to its objective, once.

    Args:
        model: The model. Nothing happens if it has no soft limits.

    Raises:
        FlexConfigError: If it has soft limits but not exactly one active objective.
    """
    block = model.component(SOFT_LIMITS)
    if block is None or "_flex_unpriced" in block.__dict__:
        return
    objective = _find_objective(model)
    # The price is a plain number in the objective's currency, as for degradation.
    units = pyunits.get_units(objective.expr)
    price = block.cost * (pyunits.dimensionless if units is None else units)
    block._flex_unpriced = (objective, objective.expr)
    worse = 1 if objective.sense == pyo.minimize else -1
    objective.set_value(objective.expr + worse * price)


def unpriced_expression(objective):
    """Return an objective's expression without the price of soft limits.

    Args:
        objective: An Objective.

    Returns:
        The expression it had before :func:`price_soft_limits`, or the one it has.
    """
    block = objective.model().component(SOFT_LIMITS)
    priced, before = getattr(block, "_flex_unpriced", (None, None))
    return before if priced is objective else objective.expr


def report_soft_limits(model, tolerance: float = 1e-6) -> list[SoftLimitUse]:
    """Return how far a solved model breaks each of its soft limits.

    A break is measured against the original limit, from the values of the
    model's own variables. The solver's slack can be larger than the break.

    Args:
        model: The solved model.
        tolerance: The largest break that counts as none, in the limit's units.

    Returns:
        One entry per soft limit, in the order they were added.
    """
    block = model.component(SOFT_LIMITS)
    if block is None:
        return []
    hours = pyo.value(pyunits.convert(find_time_block(model).dt, pyunits.hr))
    uses = []
    for target, limit in block.limit.items():
        steps: dict[int, float] = {}
        for side, sign in (("lower", 1), ("upper", -1)):
            held = limit.component(f"{side}_limit")
            for t in held or ():
                bound = held[t].lower if side == "lower" else held[t].upper
                slack = limit.component(f"{side}_slack")[t]
                # The held body is the original one plus or minus the slack.
                original = pyo.value(held[t].body) - sign * pyo.value(slack)
                broken = sign * (pyo.value(bound) - original)
                if broken > tolerance:
                    steps[t] = steps.get(t, 0.0) + broken
        total = sum(steps.values()) * hours
        uses.append(
            SoftLimitUse(
                target=target,
                largest=max(steps.values(), default=0.0),
                total=total,
                hours=len(steps) * hours,
                price=pyo.value(limit.cost) * total,
                steps=dict(sorted(steps.items())),
            )
        )
    return uses


def _refusal(target: str, why: str) -> FlexConfigError:
    """Return the error for a component that can't be made soft."""
    return FlexConfigError(f"Soft limit {target!r} {why}", field="target", value=target)


def _find_objective(model):
    """Return the model's one active objective, or raise."""
    active = list(model.component_data_objects(pyo.Objective, active=True))
    if len(active) != 1:
        raise FlexConfigError(
            "Soft limits are priced in the objective, so the model needs exactly "
            f"one active objective; it has {len(active)}. Add the objective first.",
            field="objective",
            value=[objective.name for objective in active],
        )
    return active[0]


def _limits(component, time, side: str) -> dict[str, dict]:
    """Return ``{side: {t: (data, bound)}}`` for what can be softened, or raise."""
    target = component.name
    if component.parent_component() is not component:
        raise _refusal(target, "names one step; name the whole variable.")
    if component.ctype not in (pyo.Var, pyo.Constraint):
        raise _refusal(target, "must be a variable or an inequality constraint.")
    if not component.is_indexed() or any(t not in time for t in component):
        raise _refusal(target, "must be indexed by time alone.")
    variable = component.ctype is pyo.Var
    found: dict[str, dict] = {"lower": {}, "upper": {}}
    for t, data in component.items():
        if variable and not data.is_continuous():
            continue
        if not variable and not data.active:
            continue
        if not variable and data.equality:
            raise _refusal(target, "is a balance (an equality), which can't be soft.")
        for which, bound in (("lower", data.lower), ("upper", data.upper)):
            if bound is None or side not in ("both", which):
                continue
            # A negative flow isn't a broken limit but nonsense.
            if variable and which == "lower" and pyo.value(bound) == 0:
                continue
            found[which][t] = (data, bound)
    found = {which: rows for which, rows in found.items() if rows}
    if not found:
        raise _refusal(
            target,
            "has nothing to soften: it has no limit on that side, its only limit "
            "is a lower bound of zero, or it is a whole-number variable.",
        )
    return found


def _add_side(limit, which: str, rows: dict, max_violation: float, units) -> None:
    """Add one side's slack and the limit it loosens to a soft limit's block."""
    slack = pyo.Var(
        list(rows),
        bounds=(0, max_violation),
        initialize=0.0,
        units=units,
        doc=f"How far the {which} limit may be broken.",
    )
    limit.add_component(f"{which}_slack", slack)

    def rule(_b, t):
        data, bound = rows[t]
        body = data if data.ctype is pyo.Var else data.body
        if type(bound) in native_numeric_types:
            bound = bound * units
        if which == "lower":
            return body + slack[t] >= bound
        return body - slack[t] <= bound

    limit.add_component(
        f"{which}_limit",
        pyo.Constraint(list(rows), rule=rule, doc=f"The soft {which} limit."),
    )
    for data, bound in rows.values():
        if data.ctype is pyo.Var:
            numeric = type(bound) in native_numeric_types
            most = max_violation if numeric else max_violation * units
            if which == "lower":
                data.setlb(bound - most)
            else:
                data.setub(bound + most)


def _slacks(limit) -> list:
    """Return every slack on a soft limit's block."""
    return [s for var in limit.component_objects(pyo.Var) for s in var.values()]
