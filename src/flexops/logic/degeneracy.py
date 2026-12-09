"""Manual parallel-train degeneracy handling: hierarchy over a declared group.

Symmetry among identical parallel trains (RO skids, pumps, batteries, ...)
creates solver-time degeneracy: many equal-objective solutions differ only in
*which* interchangeable unit is on, or in how a shared duty is split between
them. A unit cannot see its siblings, so this is handled **outside the unit
level**, as a transform a caller applies explicitly to a group of units it has
declared -- never inside a unit's ``build()``.

:func:`register_parallel_group` is that transform. The caller lists the group
in priority order and it is ordered **descending** along that list::

    group[0].status[t] >= group[1].status[t] >= ... >= group[-1].status[t]

so a train may not run unless its predecessor runs, and the first-listed unit
is the first one on. The same ordering is applied to any continuous Vars the
caller names, which rules out the *permuted copies* of a split duty: three RO
trains free to trade recovery among themselves reach the same cost under any
relabelling, and the ordering admits exactly one of those labellings. What that
buys is a smaller search -- symmetric branches are cut -- not a unique split:
an equal-cost split that is not merely a relabelling of another still satisfies
the ordering.

Status ordering is the default and needs a ``status`` Var on every unit. A group
whose units carry none -- a tank, or any unit the caller never applied
:func:`~flexops.logic.status.add_status` to -- is registered with
``order_status=False``, which orders the named variables alone.

That per-step status order is valid only when a unit's status has no
constraint that follows the same unit across time steps.
:func:`~flexops.logic.unit_commitment.add_startup_shutdown` with both
minimums equal to 1 is the one startup/shutdown case that qualifies: each
window is a single step. A ``min_uptime`` or ``min_downtime`` greater than 1
does not, and :func:`register_parallel_group` raises ``FlexConfigError``
rather than cut off feasible schedules. Pass ``order_status=False`` and name
the continuous variables to order, or leave the units out of the group.
Adding the longer minimum after the group raises the same error.
"""

from collections.abc import Sequence
from typing import Any

import pyomo.environ as pyo

from flexcore.exceptions import FlexConfigError
from flexops.logic._records import record, suppress_logic_records
from flexops.logic.conditional import add_conditional


def _startup_shutdown_minimums(unit: Any) -> tuple[int, int] | None:
    """Return ``(min_up, min_down)`` recorded on ``unit``, if any."""
    for item in unit.__dict__.get("_flex_logic", []):
        if item.kind == "startup_shutdown":
            return item.fields["min_up"], item.fields["min_down"]
    return None


def _unit_in_status_ordered_group(unit: Any) -> bool:
    """Whether a recorded parallel group orders ``unit``'s status."""
    name = unit.getname(fully_qualified=True)
    for item in unit.model().__dict__.get("_flex_logic", []):
        if item.kind != "parallel_group" or not item.fields.get("order_status", True):
            continue
        if name in item.fields["units"]:
            return True
    return False


def _raise_if_status_order_conflicts(unit: Any, min_up: int, min_down: int) -> None:
    """Raise when a per-step status order would cut this unit's minimum run.

    Minimums of 1 add no requirement across steps, so the order stays valid.

    Args:
        unit: The grouped unit.
        min_up: Its recorded or requested minimum uptime, in steps.
        min_down: Its recorded or requested minimum downtime, in steps.

    Raises:
        FlexConfigError: If either minimum is greater than 1.
    """
    if min_up <= 1 and min_down <= 1:
        return
    name = unit.getname(fully_qualified=True)
    raise FlexConfigError(
        "A per-step status order cannot be combined with startup/shutdown "
        f"minimums min_up={min_up} and min_down={min_down} on unit {name!r}. "
        "Ordering status separately at every time step cuts off feasible "
        "schedules once either minimum is greater than 1. Pass "
        "order_status=False and name the continuous variables to order, or "
        "drop the group.",
        field="order_status",
        value=True,
    )


def _ordered_variable(unit: Any, name: str) -> Any:
    """Resolve ``name`` on ``unit`` as a Var to be ordered across a group.

    Args:
        unit: The unit to resolve the name on.
        name: Local component name of the Var, as that unit exposes it.

    Returns:
        The resolved Var component (possibly a ``pyo.Reference`` to one).

    Raises:
        FlexConfigError: If the name does not resolve on ``unit``, or resolves
            to something other than a Var.
    """
    var = unit.find_component(name)
    if var is None:
        raise FlexConfigError(
            f"register_parallel_group found no component named {name!r} on "
            f"unit {unit.name!r}; every ordered variable must exist on every "
            "unit in the group. A unit that renames its roles exposes the "
            "renamed name (ReverseOsmosis carries 'recovery', not "
            "'split_fraction').",
            field="variables",
            value=name,
        )
    if var.ctype is not pyo.Var:
        raise FlexConfigError(
            f"register_parallel_group orders Vars only, but {name!r} on unit "
            f"{unit.name!r} is a {var.ctype.__name__}; pass the name of a Var.",
            field="variables",
            value=name,
        )
    return var


def _attach_variable_ordering(
    name: str, upper_unit: Any, lower_unit: Any
) -> pyo.Constraint:
    """Order ``name`` across one consecutive pair of units.

    Attaches ``upper_unit.<name> >= lower_unit.<name>`` to ``lower_unit`` (the
    *later* unit of the pair, so it lands beside that pair's ``conditional``)
    as ``{name}_ordering``.

    Args:
        name: Local component name of the Var, as both units expose it.
        upper_unit: The predecessor unit (the >= side).
        lower_unit: The later unit (the <= side).

    Returns:
        The attached Constraint.
    """
    upper = _ordered_variable(upper_unit, name)
    lower = _ordered_variable(lower_unit, name)
    doc = (
        f"Canonical ordering among parallel units: the predecessor's {name} "
        f"is >= this unit's {name}."
    )
    if upper.is_indexed():
        con = pyo.Constraint(
            list(upper.index_set()),
            rule=lambda _b, i: upper[i] >= lower[i],
            doc=doc,
        )
    else:
        con = pyo.Constraint(expr=upper >= lower, doc=doc)
    lower_unit.add_component(f"{name}_ordering", con)
    return con


def register_parallel_group(
    units: list[Any], *, variables: Sequence[str] = (), order_status: bool = True
) -> list[pyo.Constraint]:
    """Declare units as a parallel/degenerate hierarchy group and order them.

    For units the caller knows to be interchangeable or otherwise
    hierarchically related — parallel skids, staged trains, a lead/lag pair.

    **Canonical direction.** ``units`` is given in priority order, lowest
    first, and the group is ordered *descending* along that list::

        units[0].status[t] >= units[1].status[t] >= ... >= units[-1].status[t]

    so a train may not run unless its predecessor runs and ``units[0]`` is the
    first one on. Pass ``order_status=False`` to skip this and order only the
    named ``variables`` -- the way to register a group whose units carry no
    ``status`` Var, and the way to register one whose status is tied across
    time steps. Implemented by chaining
    :func:`~flexops.logic.conditional.add_conditional` over every consecutive
    pair *back to front* (``add_conditional(units[i + 1], units[i])`` reads as
    "``units[i + 1]`` on implies ``units[i]`` on"), reusing its tested two-unit
    implication semantics rather than re-implementing them. Each pair's
    Constraint therefore lands on the **later** unit: ``units[0]`` carries no
    ``conditional``, ``units[-1]`` does.

    **Continuous variables.** Each name in ``variables`` is resolved on every
    unit and ordered the same way, ``units[i].<name> >= units[i + 1].<name>``,
    as a Constraint named ``{name}_ordering`` attached beside that pair's
    ``conditional``. Time-indexed Vars are ordered at every index; scalar Vars
    (a unit's regressable process parameters, e.g. ``ReverseOsmosis.energy_intensity``)
    get a single Constraint. Such parameters are *fixed* at construction, so an
    ordering over them only binds once a caller or FlexParameterize unfixes
    them — until then it is a trivially satisfied constant.

    Args:
        units: >= 2 units, in the intended canonical order (highest priority
            first).
        variables: Local component names of continuous Vars to order across the
            group, as each unit exposes them -- a renaming unit exposes the
            renamed name. One name is resolved on every unit and chained over
            the whole group, ``units[0].<name> >= units[1].<name> >= ...``.
            Empty by default.
        order_status: Whether to order the group's ``status`` Vars (default
            True). Pass False for a group whose units carry no ``status`` Var,
            or to leave the on/off order free and canonicalize only
            ``variables``. Status ordering is valid only when no grouped unit
            has a startup/shutdown minimum greater than 1. Both minimums at 1
            are allowed: each window is a single step.

    Returns:
        The ``len(units) - 1`` attached ``conditional`` Constraints, one per
        consecutive pair, in order -- empty when ``order_status`` is False. Any
        ``variables`` Constraints are reachable on the units as
        ``{name}_ordering``.

    Raises:
        FlexConfigError: If fewer than two units are given, if a unit repeats
            in the list, if ``order_status`` is False with no ``variables`` (the
            call would order nothing), if a variable name does not resolve to a
            Var on every unit or resolves to differently-indexed Vars across the
            group, if ``order_status`` is true and any grouped unit has a
            startup/shutdown record with ``min_up > 1`` or ``min_down > 1``,
            or -- on the default path only, raised by ``add_conditional`` --
            if a unit lacks a ``status`` Var.
    """
    if len(units) < 2:
        raise FlexConfigError(
            f"register_parallel_group requires >= 2 units, got {len(units)}.",
            field="units",
            value=len(units),
        )
    if len({id(u) for u in units}) != len(units):
        raise FlexConfigError(
            "register_parallel_group requires distinct units; a unit was "
            "repeated in the list.",
            field="units",
            value=[u.name for u in units],
        )
    if not order_status and not variables:
        raise FlexConfigError(
            "register_parallel_group with order_status=False and no variables "
            "would order nothing. Name the continuous variables to order, or "
            "leave order_status enabled.",
            field="order_status",
            value=order_status,
        )

    # Every named Var must resolve on every unit, and carry one shared index set.
    for name in variables:
        unit_vars = [_ordered_variable(unit, name) for unit in units]
        if len({tuple(var.index_set()) for var in unit_vars}) > 1:
            raise FlexConfigError(
                f"register_parallel_group requires {name!r} to carry the same "
                "index set on every unit in the group, but the units "
                f"{[u.name for u in units]} index it differently.",
                field="variables",
                value=name,
            )

    if order_status:
        for unit in units:
            minimums = _startup_shutdown_minimums(unit)
            if minimums is not None:
                _raise_if_status_order_conflicts(unit, *minimums)

    record(
        units[0].model(),
        "parallel_group",
        units=[unit.getname(fully_qualified=True) for unit in units],
        variables=list(variables),
        order_status=order_status,
    )
    for name in variables:
        for upper_unit, lower_unit in zip(units, units[1:], strict=False):
            _attach_variable_ordering(name, upper_unit, lower_unit)

    if not order_status:
        return []
    # The group is recorded above; its pairwise conditionals are not.
    with suppress_logic_records():
        return [
            add_conditional(units[i + 1], units[i], then="on")
            for i in range(len(units) - 1)
        ]
