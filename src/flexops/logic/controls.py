"""Controls: make a status or a set point follow triggers."""

import pyomo.environ as pyo
from pyomo.environ import units as pyunits

from flexcore.exceptions import FlexConfigError
from flexops.core.extensions import extension
from flexops.core.time_block import find_time_block
from flexops.core.units import parse_quantity
from flexops.logic.triggers import CONTROL_BLOCK, control_block, find_unit
from flexops.logic.unit_commitment import add_startup_shutdown

STATES = ("on", "past_start", "past_stop")


def _names(node):
    """Return ``when`` as plain JSON data, with components replaced by their names."""
    if isinstance(node, dict):
        return {key: _names(value) for key, value in node.items()}
    if isinstance(node, list | tuple):
        return [_names(value) for value in node]
    name = getattr(node, "name", node)
    if isinstance(name, str):
        return name.removeprefix(f"{CONTROL_BLOCK}.triggers.")
    return node


def _is_status(var) -> bool:
    """Whether a time-indexed Var is on/off (a relaxed status still counts)."""
    return var.local_name == "status" or next(iter(var.values())).is_binary()


def _time_var(model, path, field: str):
    """Return the time-indexed Var at ``path``, or raise naming the option."""
    found = find_unit(model, path, field)
    if getattr(found, "ctype", None) is not pyo.Var or set(found.keys()) != set(
        find_time_block(model).time_index
    ):
        raise FlexConfigError(
            f"{path!r} is not a time-indexed Var; name one, such as "
            "'plant.pump.status' or 'plant.pump.flow_in'.",
            field=field,
            value=path,
        )
    return found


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
    target: str,
    when,
    min_run=None,
    off_steps: list[int] | None = None,
    set_point: float | None = None,
    off_set_point: float = 0.0,
    permissive: bool = False,
):
    """Make a status, or a set point, follow triggers.

    A ``target`` that is a unit's ``status`` is on exactly while ``when`` holds. Any
    other ``target`` is held at ``set_point`` while it holds and at ``off_set_point``
    while it doesn't.

    ``when`` is a condition, or a nesting of ``{"and": [...]}``, ``{"or": [...]}``
    and ``{"not": ...}`` over conditions. A condition is a trigger (what
    :func:`~flexops.logic.triggers.add_trigger` returns, or its name), meaning its
    latched state, or its ``past_start`` / ``past_stop`` for the level itself
    (``tank.past_start`` or ``"tank.past_start"``). It can also be an on/off Var, such
    as ``"plant.pump.status"``, read in the same step. For example, a pump that fills a
    tank when the battery allows it, fills it regardless once the tank is low, and
    never overfills it, at a fixed rate::

        add_control(
            m,
            target="plant.pump.status",
            when={
                "and": [
                    {"or": [battery, tank.past_start]},
                    {"not": tank.past_stop},
                ]
            },
        )
        add_control(
            m, target="plant.pump.flow_in", when="plant.pump.status", set_point=40.0
        )

    With ``permissive=True`` the condition only allows a status to be on, and whether to
    run stays a decision. Use it for a protective cutoff in a plant that is otherwise
    scheduled freely, such as a pump that stops when the tank it draws from runs low and
    can't restart until the tank has refilled::

        dry = add_trigger(m, name="dry", signal="plant.tank.level", start=0.1, stop=0.9)
        add_control(
            m, target="plant.pump.status", when={"not": dry}, permissive=True
        )

    A level exactly on a trigger may count either way, and a solver that gains from it
    will hold the level there. Set ``start`` slightly inside the real cutoff.

    Built as ``model.trigger_logic.controls.<target, with underscores for dots>``. The
    set points are fixed Vars there, which
    :func:`~flexops.logic.triggers.free_levels` can free.

    Args:
        model: The model.
        target: The time-indexed Var to control, such as ``"plant.pump.status"`` (see
            :func:`~flexops.logic.status.add_status`) or ``"plant.pump.flow_in"``.
        when: The condition to follow.
        min_run: Shortest run once started, such as ``"1 h"``; the unit finishes it
            even if its triggers let go. Must be a whole number of time steps. Only
            for a status.
        off_steps: Time steps the unit must be off, such as maintenance. It also won't
            start a run that one of them would cut short. Only for a status.
        set_point: The target's value while ``when`` holds, in its own units. Required
            unless the target is a status, which takes none. When freed it moves
            within the target's bounds; where the target has none, no further than the
            two set points given here.
        off_set_point: The target's value while it doesn't.
        permissive: Whether the status may be off while ``when`` holds. Only for a
            status, and not with ``min_run``: give the unit that with
            :func:`~flexops.logic.unit_commitment.add_startup_shutdown`.

    Returns:
        The control's block.

    Raises:
        FlexConfigError: If the target can't be controlled, already has a control or
            is given options for the other kind, a condition is unknown or malformed,
            or ``min_run`` doesn't fit the time step.
    """
    return build_control(
        model,
        # Rebuilt after the triggers, which it needs: see add_trigger.
        _name=f"trigger_logic_2_control_{target}",
        target=target,
        when=_names(when),
        min_run=min_run,
        off_steps=off_steps,
        set_point=set_point,
        off_set_point=off_set_point,
        permissive=permissive,
    )


@extension
def build_control(
    model,
    *,
    target,
    when,
    min_run,
    off_steps,
    set_point,
    off_set_point,
    permissive,
):
    """Build what :func:`add_control` describes; the step a spec records and re-runs."""
    holder = control_block(model)
    var = _time_var(model, target, "target")
    is_status = _is_status(var)
    name = target.replace(".", "_").replace("[", "_").replace("]", "")
    if holder.controls.component(name) is not None:
        raise FlexConfigError(
            f"{target!r} already has a control.", field="target", value=target
        )
    if is_status != (set_point is None):
        raise FlexConfigError(
            (
                f"{target!r} is a status, so it takes no set_point."
                if is_status
                else f"{target!r} is not a status, so it needs a set_point."
            ),
            field="set_point",
            value=set_point,
        )
    for field, value in (
        ("min_run", min_run),
        ("off_steps", off_steps),
        ("permissive", permissive),
    ):
        if value and not is_status:
            raise FlexConfigError(
                f"{field} is for a status; {target!r} is a set point. Control the "
                "unit's status, and use that status as this control's when=.",
                field=field,
                value=value,
            )

    if permissive and min_run:
        raise FlexConfigError(
            "A permissive control doesn't start runs, so it takes no min_run; use "
            "add_startup_shutdown(min_uptime=...) on the unit.",
            field="min_run",
            value=min_run,
        )

    if not is_status:
        # the set points' range: the target's own limits, or as given where it has none
        given, members = (set_point, off_set_point), list(var.values())
        lows, highs = [x.lb for x in members], [x.ub for x in members]
        lower = min(given) if None in lows else min(lows)
        upper = max(given) if None in highs else max(highs)
        for field, value in zip(("set_point", "off_set_point"), given, strict=True):
            if not lower <= value <= upper:
                raise FlexConfigError(
                    f"{field}={value} is outside the range of {target!r} ({lower} to "
                    f"{upper}).",
                    field=field,
                    value=value,
                )

    def check(node):
        if isinstance(node, str):
            trigger, _, state = node.partition(".")
            if holder.triggers.component(trigger) and (state or "on") in STATES:
                return
            other = model.find_component(node)
            if (
                getattr(other, "ctype", None) is pyo.Var
                and other is not var
                and set(other.keys()) == set(find_time_block(model).time_index)
                and _is_status(other)
            ):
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
            "by .past_start or .past_stop), another on/off Var, "
            '{"and": [...]}, {"or": [...]} or '
            '{"not": ...}.',
            field="when",
            value=node,
        )

    check(when)

    tb = find_time_block(model)
    time, last = tb.time_index, tb.n_points
    hold = _steps(min_run, tb.dt)
    off = set(off_steps or ())
    c = pyo.Block(concrete=True)
    holder.controls.add_component(name, c)
    c.target, c.edges = target, ()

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
            found = holder.triggers.component(trigger)
            if found is None:
                return model.find_component(node)
            return found.component(state or "on")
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
    c.wanted = pyo.Var(time, bounds=(0, 1), doc="1 while the condition holds.")
    c.asked = pyo.Constraint(time, rule=lambda b, t: b.wanted[t] == root[t])

    if not is_status:
        c.set_point = pyo.Var(
            initialize=set_point, bounds=(lower, upper), doc="Value while wanted."
        )
        c.off_set_point = pyo.Var(
            initialize=off_set_point, bounds=(lower, upper), doc="Value while not."
        )
        c.set_point.fix()
        c.off_set_point.fix()
        c.edges = ("set_point", "off_set_point")
        c.follow = pyo.ConstraintList(
            doc="The target equals set_point while wanted, else off_set_point."
        )
        # big-M, not wanted * set_point, so it stays linear with the set points free
        rate_units, span = pyunits.get_units(var[time.first()]), upper - lower
        for t in time:
            value, on = var[t] / rate_units, c.wanted[t]
            c.follow.add(value - c.set_point <= span * (1 - on))
            c.follow.add(value - c.set_point >= -span * (1 - on))
            c.follow.add(value - c.off_set_point <= span * on)
            c.follow.add(value - c.off_set_point >= -span * on)
        return c

    if permissive:
        c.follow = pyo.Constraint(
            time,
            rule=lambda b, t: var[t] <= (0 if t in off else b.wanted[t]),
            doc="The unit may be on only while wanted.",
        )
        return c

    status, unit = var, var.parent_block()
    if hold > 1 and unit.component("startup") is None:
        add_startup_shutdown(unit, status, min_uptime=hold)

    c.follow = pyo.ConstraintList(doc="The unit's status follows wanted.")
    for t in time:
        if t in off:
            c.follow.add(status[t] == 0)
            continue
        before = status[t - 1] if t > 0 else 0
        # 1 while a run that has already started must go on
        running_in = 0
        if hold > 1:
            running_in = sum(unit.startup[i] for i in range(max(1, t - hold + 1), t))
            running_in += status[0] if 0 < t < hold else 0
            c.follow.add(status[t] >= running_in)
        c.follow.add(status[t] <= c.wanted[t] + running_in)
        if off.intersection(range(t + 1, min(t + hold, last))):
            # too close to an off step to start, but a run may carry on up to it
            c.follow.add(status[t] <= before)
            c.follow.add(status[t] >= c.wanted[t] + before - 1)
        else:
            c.follow.add(status[t] >= c.wanted[t])

    return c
