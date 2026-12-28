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
    any_of: list[str],
    all_of: list[str] | None = None,
    none_of: list[str] | None = None,
    min_run=None,
    off_steps: list[int] | None = None,
    output: str | None = None,
    set_point: float | None = None,
):
    """Make a unit run exactly when its triggers say so.

    A condition is a trigger's name, meaning its latched state, or
    ``"<trigger>.past_start"`` / ``"<trigger>.past_stop"`` for the level itself. The
    unit is wanted when at least one ``any_of`` holds, every ``all_of`` holds and no
    ``none_of`` holds. For example, a pump that fills a tank when the battery allows
    it, and fills it regardless once the tank is low::

        add_control(m, unit="plant.pump", any_of=["battery", "tank.past_start"],
                    none_of=["tank.past_stop"])

    Built as ``model.trigger_logic.controls.<unit>``.

    Args:
        model: The model.
        unit: Name of a unit with a ``status`` (see
            :func:`~flexops.logic.status.add_status`).
        any_of: Conditions that each ask for the unit.
        all_of: Conditions that must all hold as well.
        none_of: Conditions that each keep it off.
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
            condition is unknown, or ``min_run`` doesn't fit the time step.
    """
    return build_control(
        model,
        # Rebuilt after the triggers, which it needs: see add_trigger.
        _name=f"trigger_logic_2_control_{unit}",
        unit=unit,
        any_of=any_of,
        all_of=all_of,
        none_of=none_of,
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
    any_of,
    all_of,
    none_of,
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

    def states(conditions, field):
        found = []
        for condition in conditions or ():
            trigger, _, state = condition.partition(".")
            block = holder.triggers.component(trigger)
            if block is None or (state or "on") not in STATES:
                raise FlexConfigError(
                    f"Unknown condition {condition!r}; use a trigger's name, or its "
                    "name followed by .past_start or .past_stop.",
                    field=field,
                    value=condition,
                )
            found.append(block.component(state or "on"))
        return found

    asks = states(any_of, "any_of")
    needs = states(all_of, "all_of")
    blocks = states(none_of, "none_of")
    if not asks:
        raise FlexConfigError("any_of needs at least one condition.", field="any_of")

    tb = find_time_block(model)
    time, last = tb.time_index, tb.n_points
    hold = _steps(min_run, tb.dt)
    off = set(off_steps or ())
    status = target.status
    c = pyo.Block(concrete=True)
    holder.controls.add_component(name, c)

    c.wanted = pyo.Var(time, bounds=(0, 1), doc="1 when the triggers ask for the unit.")
    c.asked = pyo.Constraint(
        time, rule=lambda b, t: b.wanted[t] <= sum(x[t] for x in asks)
    )
    c.permitted = pyo.Constraint(
        time, range(len(needs)), rule=lambda b, t, i: b.wanted[t] <= needs[i][t]
    )
    c.prevented = pyo.Constraint(
        time, range(len(blocks)), rule=lambda b, t, i: b.wanted[t] <= 1 - blocks[i][t]
    )
    c.required = pyo.Constraint(
        time,
        range(len(asks)),
        rule=lambda b, t, i: b.wanted[t]
        >= asks[i][t] - sum(1 - x[t] for x in needs) - sum(x[t] for x in blocks),
    )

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
