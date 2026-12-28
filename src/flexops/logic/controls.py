"""Controls: make a unit's on/off status follow triggers."""

import pyomo.environ as pyo
from pyomo.environ import units as pyunits

from flexcore.exceptions import FlexConfigError
from flexops.core.extensions import extension
from flexops.core.time_block import find_time_block
from flexops.core.units import parse_quantity
from flexops.logic.triggers import control_block, find_unit
from flexops.logic.unit_commitment import add_startup_shutdown

STATES = ("on", "past_start", "past_stop")


def _names(node):
    """Return ``when`` as plain JSON data, with trigger components named."""
    if isinstance(node, dict):
        return {key: _names(value) for key, value in node.items()}
    if isinstance(node, list | tuple):
        return [_names(value) for value in node]
    if getattr(node, "ctype", None) is pyo.Var:
        return f"{node.parent_block().local_name}.{node.local_name}"
    return getattr(node, "local_name", node)


def _steps(duration, dt) -> int:
    """Return a duration as a whole number of steps, or raise if it isn't one."""
    if duration is None:
        return 1
    exact = pyo.value(pyunits.convert(parse_quantity(duration), pyunits.s)) / pyo.value(
        pyunits.convert(dt, pyunits.s)
    )
    steps = round(exact)
    if steps < 1 or abs(exact - steps) > 1e-6:
        raise FlexConfigError(
            f"min_run={duration!r} is {exact:g} time steps; it must be a whole number.",
            field="min_run",
            value=duration,
        )
    return steps


def add_control(
    model,
    *,
    unit: str,
    when,
    min_run=None,
    off_steps: list[int] | None = None,
    output: str | None = None,
    set_point: float | None = None,
):
    """Make a unit run exactly when its triggers say so.

    ``when`` is a condition, or a nesting of ``{"and": [...]}``, ``{"or": [...]}``
    and ``{"not": ...}`` over conditions. A condition is a trigger (what
    :func:`~flexops.logic.triggers.add_trigger` returns, or its name), meaning its
    latched state, or its ``past_start`` / ``past_stop`` for the level itself
    (``tank.past_start`` or ``"tank.past_start"``). For example, a pump that fills a
    tank when the battery allows it, fills it regardless once the tank is low, and
    never overfills it::

        add_control(
            m,
            unit="plant.pump",
            when={
                "and": [
                    {"or": [battery, tank.past_start]},
                    {"not": tank.past_stop},
                ]
            },
        )

    Built as ``model.trigger_logic.controls.<unit>``.

    Args:
        model: The model.
        unit: Name of a unit with a ``status`` (see
            :func:`~flexops.logic.status.add_status`).
        when: The condition under which the unit runs.
        min_run: Shortest run once started, such as ``"1 h"``; the unit finishes it
            even if its triggers let go. Must be a whole number of time steps.
        off_steps: Time steps the unit must be off, such as maintenance. It also won't
            start a run that one of them would cut short.
        output: Name of a time-indexed Var on the unit to hold at ``set_point`` while
            on and at 0 while off, for a unit whose rate would otherwise be free.
        set_point: The value of ``output`` while on, in its own units.

    Returns:
        The control's block.

    Raises:
        FlexConfigError: If the unit has no status or already has a control, a
            condition is unknown or malformed, or ``min_run`` doesn't fit the time step.
    """
    return build_control(
        model,
        # Rebuilt after the triggers, which it needs: see add_trigger.
        _name=f"trigger_logic_2_control_{unit}",
        unit=unit,
        when=_names(when),
        min_run=min_run,
        off_steps=off_steps,
        output=output,
        set_point=set_point,
    )


@extension
def build_control(
    model,
    *,
    unit,
    when,
    min_run,
    off_steps,
    output,
    set_point,
):
    """Build what :func:`add_control` describes; the step a spec records and re-runs."""
    holder = control_block(model)
    target = find_unit(model, unit, "unit")
    if target.component("status") is None:
        raise FlexConfigError(
            f"{unit!r} has no status to control; attach one with add_status first.",
            field="unit",
            value=unit,
        )
    name = unit.replace(".", "_").replace("[", "_").replace("]", "")
    if holder.controls.component(name) is not None:
        raise FlexConfigError(
            f"{unit!r} already has a control.", field="unit", value=unit
        )
    if (output is None) != (set_point is None):
        raise FlexConfigError(
            "output and set_point go together; give both or neither.",
            field="set_point",
        )
    rate = None if output is None else target.component(output)
    if output is not None and rate is None:
        raise FlexConfigError(
            f"{unit!r} has no {output!r} to hold.", field="output", value=output
        )

    def check(node):
        if isinstance(node, str):
            trigger, _, state = node.partition(".")
            if holder.triggers.component(trigger) and (state or "on") in STATES:
                return
        elif isinstance(node, dict) and len(node) == 1:
            ((op, args),) = node.items()
            if op == "not":
                return check(args)
            if op in ("and", "or") and isinstance(args, list) and args:
                for arg in args:
                    check(arg)
                return
        raise FlexConfigError(
            f"Unknown condition {node!r}; use a trigger's name (optionally followed "
            'by .past_start or .past_stop), {"and": [...]}, {"or": [...]} or '
            '{"not": ...}.',
            field="when",
            value=node,
        )

    check(when)

    tb = find_time_block(model)
    time, last = tb.time_index, tb.n_points
    hold = _steps(min_run, tb.dt)
    off = set(off_steps or ())
    status = target.status
    c = pyo.Block(concrete=True)
    holder.controls.add_component(name, c)

    def count(node):
        if isinstance(node, str):
            return 0
        ((op, args),) = node.items()
        if op == "not":
            return count(args)
        return 1 + sum(count(arg) for arg in args)

    # one 0-1 Var per and/or; its inputs are 0 or 1, so the rows force it to be too
    c.node = pyo.Var(range(count(when)), time, bounds=(0, 1))
    c.logic = pyo.ConstraintList(doc="Each and/or node takes its inputs' value.")
    nodes = iter(range(count(when)))

    def build(node):
        """Return ``{t: expression}`` for a node, adding its rows."""
        if isinstance(node, str):
            trigger, _, state = node.partition(".")
            return holder.triggers.component(trigger).component(state or "on")
        ((op, args),) = node.items()
        if op == "not":
            inner = build(args)
            return {t: 1 - inner[t] for t in time}
        i = next(nodes)
        inputs = [build(arg) for arg in args]
        for t in time:
            z, xs = c.node[i, t], [x[t] for x in inputs]
            if op == "and":
                for x in xs:
                    c.logic.add(z <= x)
                c.logic.add(z >= sum(xs) - (len(xs) - 1))
            else:
                for x in xs:
                    c.logic.add(z >= x)
                c.logic.add(z <= sum(xs))
        return {t: c.node[i, t] for t in time}

    root = build(when)
    c.wanted = pyo.Var(time, bounds=(0, 1), doc="1 when the triggers ask for the unit.")
    c.asked = pyo.Constraint(time, rule=lambda b, t: b.wanted[t] == root[t])

    if hold > 1 and target.component("startup") is None:
        add_startup_shutdown(target, status, min_uptime=hold)

    c.follow = pyo.ConstraintList(doc="The unit's status follows wanted.")
    for t in time:
        if t in off:
            c.follow.add(status[t] == 0)
            continue
        before = status[t - 1] if t > 0 else 0
        # 1 while a run that has already started must go on
        running_in = 0
        if hold > 1:
            running_in = sum(target.startup[i] for i in range(max(1, t - hold + 1), t))
            running_in += status[0] if 0 < t < hold else 0
            c.follow.add(status[t] >= running_in)
        c.follow.add(status[t] <= c.wanted[t] + running_in)
        if off.intersection(range(t + 1, min(t + hold, last))):
            # too close to an off step to start, but a run may carry on up to it
            c.follow.add(status[t] <= before)
            c.follow.add(status[t] >= c.wanted[t] + before - 1)
        else:
            c.follow.add(status[t] >= c.wanted[t])

    if output is not None:
        unit_of_rate = pyunits.get_units(rate[time.first()])
        c.output = pyo.Constraint(
            time, rule=lambda _, t: rate[t] == set_point * unit_of_rate * status[t]
        )
    return c
