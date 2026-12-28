"""Triggers: a level that latches on at one value and off at another."""

import pyomo.environ as pyo
from pyomo.environ import units as pyunits

from flexcore.exceptions import FlexConfigError
from flexops.core.extensions import extension
from flexops.core.time_block import find_time_block

CONTROL_BLOCK = "trigger_logic"
"""str: the block on the model that holds every trigger and control."""

EDGES = ("start", "stop")

SIGNS = {"less_than": -1, "greater_than": 1}

TIME_SIGNALS = ("hour_of_day", "elapsed_hours")

# Added to the clock, in hours, so a step that begins exactly on a level is past it.
# Without it a solver could count such a step either way.
_ON_THE_HOUR = 0.01

# attribute a unit carries: (its value before step 0, the Var that scales it)
_INITIAL = {
    "level": ("initial_volume", "capacity"),
    "volume": ("initial_volume", None),
    "soc": ("charge_init", "energy_capacity"),
    "charge": ("charge_init", None),
}


def control_block(model):
    """Return ``model.trigger_logic``, building it on first use."""
    block = model.component(CONTROL_BLOCK)
    if block is None:
        block = pyo.Block(concrete=True)
        model.add_component(CONTROL_BLOCK, block)
        block.margin = pyo.Param(
            initialize=0.0,
            mutable=True,
            doc="How far a level must clear a trigger to count as not past it. Zero "
            "unless the triggers are free (free_triggers).",
        )
        block.triggers = pyo.Block(concrete=True)
        block.controls = pyo.Block(concrete=True)
    return block


def find_unit(model, path: str, field: str):
    """Return the component at ``path``, or raise naming the option it came from."""
    found = model.find_component(path)
    if found is None:
        raise FlexConfigError(
            f"No component named {path!r} on the model.", field=field, value=path
        )
    return found


def _sensor(model, path: str, initial: float | None):
    """Return ``(level(t), lower, upper)`` for a trigger's signal.

    ``level(t)`` is what a sensor reads as step ``t`` begins, which is the value at
    the end of step ``t - 1``. Reading the end of step ``t`` itself would let a unit
    react to a level it has not produced yet. The clock is known, so a time signal is
    read at step ``t``.
    """
    if path in TIME_SIGNALS:
        if initial is not None:
            raise FlexConfigError(
                f"{path!r} needs no starting value; drop initial=.",
                field="initial",
                value=initial,
            )
        return _clock(find_time_block(model), path)
    found = find_unit(model, path, "signal")
    kind = getattr(found, "ctype", None)
    if kind not in (pyo.Var, pyo.Expression) or not found.is_indexed():
        raise FlexConfigError(
            f"{path!r} is not a time-indexed Var or Expression; name the value to "
            "watch, such as 'plant.tank.level'.",
            field="signal",
            value=path,
        )
    owner, attr = found.parent_block(), found.local_name
    if kind is pyo.Expression:
        # an Expression has no bounds; a state of charge is a fraction
        bounds = [(0.0, 1.0)] if attr == "soc" else [(None, None)]
    else:
        bounds = [(x.lb, x.ub) for x in found.values()]
    if any(lb is None or ub is None for lb, ub in bounds):
        raise FlexConfigError(
            f"A trigger needs both bounds on {path!r}, to size its big-M rows.",
            field="signal",
            value=path,
        )
    lower, upper = min(b[0] for b in bounds), max(b[1] for b in bounds)

    start, scale = _INITIAL.get(attr, (None, None))
    known = start is not None and owner.component(start) is not None
    if known and initial is not None:
        raise FlexConfigError(
            f"{path!r} already has its own starting value; drop initial=.",
            field="initial",
            value=initial,
        )
    if not known and initial is None:
        raise FlexConfigError(
            f"A trigger on {path!r} needs its value before step 0; pass initial=.",
            field="initial",
        )
    unit = pyunits.get_units(next(iter(found.values())))
    if not known:
        first = float(initial)
    elif scale is None:
        first = owner.component(start) / unit
    else:
        first = owner.component(start) / owner.component(scale)
    return (lambda t: found[t - 1] / unit if t > 0 else first), lower, upper


def _clock(tb, signal: str):
    """Return ``(hours(t), lower, upper)`` for a time signal."""
    stamps = tb.datetime_index
    if signal == "hour_of_day":
        since, upper = stamps.normalize(), 24.0
    else:
        since = stamps[0]
        upper = pyo.value(pyunits.convert(tb.horizon, pyunits.hr))
    hours = (stamps - since).total_seconds() / 3600
    return (lambda t: float(hours[t]) + _ON_THE_HOUR), 0.0, upper + _ON_THE_HOUR


def add_trigger(
    model,
    *,
    name: str,
    signal: str,
    start: float,
    stop: float | None = None,
    start_direction: str = "less_than",
    stop_direction: str = "greater_than",
    deadband: float = 0.05,
    initially_on: bool = False,
    initial: float | None = None,
):
    r"""Add a trigger that latches on at ``start`` and off at ``stop``.

    It turns on when the signal is ``start_direction`` ``start``, off when it is
    ``stop_direction`` ``stop``, and otherwise holds its last state. When both hold
    at once, stop wins. The defaults fill a tank: on below ``start``, off above
    ``stop``. To allow a load once a battery is charged, use
    ``start_direction="greater_than"`` and ``stop_direction="less_than"``. Without
    ``stop`` there is no latch: it is on exactly while the start condition holds.

    ``signal`` can also be the clock, in hours: ``"hour_of_day"`` (0 to 24) or
    ``"elapsed_hours"`` since the horizon began. A step that begins exactly on a level
    is past it, so this is on from 16:00 to 21:00::

        add_trigger(m, name="peak", signal="hour_of_day", start=16, stop=21,
                    start_direction="greater_than")

    For a window over midnight, trigger on the day and use ``{"not": day}``.

    Built as ``model.trigger_logic.triggers.<name>``, with ``start`` and ``stop`` (fixed
    Vars), the Binaries ``past_start[t]`` and ``past_stop[t]``, and ``on[t]``:

    .. math::

        on_t \ge past\_start_t - past\_stop_t, \quad on_t \le 1 - past\_stop_t,
        \quad on_{t-1} - past\_stop_t \le on_t \le on_{t-1} + past\_start_t

    ``on`` is continuous but takes only 0 or 1, because the flags are Binary. A value
    exactly on a level may count either way.

    Args:
        model: The model; it carries one ``TimeBlock``.
        name: The trigger's name, a valid attribute name.
        signal: The time-indexed Var or Expression to watch, such as
            ``"plant.tank.level"`` or ``"plant.battery.soc"``, or the clock:
            ``"hour_of_day"`` or ``"elapsed_hours"``. A Var needs both bounds.
        start: Level that turns it on, in the signal's own units.
        stop: Level that turns it off. If omitted, it is off whenever the start
            condition doesn't hold.
        start_direction: ``"less_than"`` or ``"greater_than"``.
        stop_direction: ``"less_than"`` or ``"greater_than"``; ignored without
            ``stop``.
        deadband: Smallest allowed gap between the two levels, in the signal's units.
            Used only when there is a ``stop`` and the two directions differ.
        initially_on: State before step 0.
        initial: The signal's value before step 0. A tank's ``level`` and ``volume``
            and a battery's ``soc`` and ``charge`` know their own.

    Returns:
        The trigger's block, which :func:`~flexops.logic.controls.add_control` accepts.

    Raises:
        FlexConfigError: If the name is taken, the signal can't be watched, a level is
            outside the signal's range, a direction is unknown, or levels with
            opposite directions overlap or are closer than ``deadband``.
    """
    return build_trigger(
        model,
        # Extensions are rebuilt in name order, and controls need their triggers first.
        _name=f"trigger_logic_1_trigger_{name}",
        name=name,
        signal=signal,
        start=start,
        stop=stop,
        start_direction=start_direction,
        stop_direction=stop_direction,
        deadband=deadband,
        initially_on=initially_on,
        initial=initial,
    )


@extension
def build_trigger(
    model,
    *,
    name,
    signal,
    start,
    stop,
    start_direction,
    stop_direction,
    deadband,
    initially_on,
    initial,
):
    """Build what :func:`add_trigger` describes; the step a spec records and re-runs."""
    holder = control_block(model).triggers
    margin = control_block(model).margin
    if holder.component(name) is not None:
        raise FlexConfigError(
            f"There is already a trigger named {name!r}.", field="name", value=name
        )
    level, lower, upper = _sensor(model, signal, initial)
    single = stop is None
    directions = {"start": start_direction, "stop": stop_direction}
    for edge, direction in directions.items():
        if direction not in SIGNS:
            raise FlexConfigError(
                f"{edge}_direction must be 'less_than' or 'greater_than', got "
                f"{direction!r}.",
                field=f"{edge}_direction",
                value=direction,
            )
    if single:
        stop = start
        directions["stop"] = next(d for d in SIGNS if d != start_direction)
    # +1 or -1 when the levels bound a hysteresis band that must stay open, else 0
    order = 0 if single else (SIGNS[stop_direction] - SIGNS[start_direction]) // 2
    if order and (deadband < 0 or order * (stop - start) < max(deadband, 1e-9)):
        raise FlexConfigError(
            f"Trigger {name!r} starts {start_direction} {start} and stops "
            f"{stop_direction} {stop}; stop must be at least {deadband} "
            f"{'above' if order > 0 else 'below'} start.",
            field="stop",
            value=stop,
        )
    for edge, value in (("start", start), ("stop", stop)):
        if not lower <= value <= upper:
            raise FlexConfigError(
                f"Trigger {name!r} has {edge}={value}, outside the range of "
                f"{signal!r} ({lower} to {upper}).",
                field=edge,
                value=value,
            )

    time = find_time_block(model).time_index
    block = pyo.Block(concrete=True)
    holder.add_component(name, block)
    block.start = pyo.Var(
        initialize=start, bounds=(lower, upper), doc="Level that turns it on."
    )
    block.stop = pyo.Var(
        initialize=stop, bounds=(lower, upper), doc="Level that turns it off."
    )
    block.start.fix()
    block.stop.fix()
    # These only bite when the levels are free.
    if single:
        block.one_level = pyo.Constraint(expr=block.stop == block.start)
    elif order:
        block.deadband = pyo.Constraint(
            expr=order * (block.stop - block.start) >= deadband
        )

    block.signal = pyo.Expression(
        time, rule=lambda _, t: level(t), doc="The level as step t begins."
    )
    span = upper - lower
    for edge in EDGES:
        limit, sign = block.component(edge), SIGNS[directions[edge]]
        past = pyo.Var(time, domain=pyo.Binary, doc=f"1 when past {edge}.")
        block.add_component(f"past_{edge}", past)

        def reached(b, t, past=past, limit=limit, sign=sign):
            return sign * (b.signal[t] - limit) >= -span * (1 - past[t])

        def not_reached(b, t, past=past, limit=limit, sign=sign):
            return sign * (b.signal[t] - limit) <= -margin + (span + margin) * past[t]

        block.add_component(f"past_{edge}_reached", pyo.Constraint(time, rule=reached))
        block.add_component(
            f"past_{edge}_not_reached", pyo.Constraint(time, rule=not_reached)
        )

    block.on = pyo.Var(time, bounds=(0, 1), doc="The latched state, 0 or 1.")

    def before(b, t):
        return b.on[t - 1] if t > 0 else int(initially_on)

    block.latch_on = pyo.Constraint(
        time, rule=lambda b, t: b.on[t] >= b.past_start[t] - b.past_stop[t]
    )
    block.latch_off = pyo.Constraint(
        time, rule=lambda b, t: b.on[t] <= 1 - b.past_stop[t]
    )
    block.latch_hold = pyo.Constraint(
        time, rule=lambda b, t: b.on[t] >= before(b, t) - b.past_stop[t]
    )
    block.latch_wait = pyo.Constraint(
        time, rule=lambda b, t: b.on[t] <= before(b, t) + b.past_start[t]
    )
    return block


def _triggers(model) -> dict:
    """Return ``{name: block}`` for every trigger on the model."""
    block = model.component(CONTROL_BLOCK)
    if block is None:
        return {}
    return {
        b.local_name: b
        for b in block.triggers.component_objects(pyo.Block, descend_into=False)
    }


def trigger_levels(model) -> dict[str, dict[str, float]]:
    """Return ``{trigger: {"start": level, "stop": level}}`` at the current values."""
    return {
        name: {edge: pyo.value(block.component(edge)) for edge in EDGES}
        for name, block in _triggers(model).items()
    }


def free_triggers(model, *, names=None, margin: float = 0.002) -> None:
    """Make trigger levels decisions, for a solve that finds the best ones.

    Args:
        model: The model.
        names: The triggers to free; every one if omitted.
        margin: How far a level must clear a trigger to count as not past it. Without
            it the solver can park a level exactly on a trigger and pick its state.

    Raises:
        FlexConfigError: If a name is not a trigger, or the model has none.
    """
    triggers = _triggers(model)
    if not triggers:
        raise FlexConfigError("The model has no triggers to free.", field="names")
    for name in triggers if names is None else names:
        if name not in triggers:
            raise FlexConfigError(
                f"No trigger named {name!r}; the model has {sorted(triggers)}.",
                field="names",
                value=name,
            )
        for edge in EDGES:
            triggers[name].component(edge).unfix()
    control_block(model).margin.set_value(margin)


def fix_triggers(model, levels: dict[str, dict[str, float]] | None = None) -> None:
    """Fix every trigger, at new levels where given and at its current ones elsewhere.

    New levels are also written to the model's record of :func:`add_trigger`, so
    ``emit_model`` saves them.

    Args:
        model: The model.
        levels: ``{trigger: {"start": level, "stop": level}}``, as
            :func:`trigger_levels` returns.

    Raises:
        FlexConfigError: If a name is not a trigger, or new levels would close or
            reverse the band between opposite directions.
    """
    triggers, levels = _triggers(model), levels or {}
    if unknown := set(levels) - set(triggers):
        raise FlexConfigError(
            f"No trigger named {sorted(unknown)}; the model has {sorted(triggers)}.",
            field="levels",
        )
    records = {
        r["options"]["name"]: r["options"]
        for r in getattr(model, "_flex_extensions", [])
        if r["entry_point"] == f"{__name__}:build_trigger"
    }
    for name, block in triggers.items():
        new = {e: pyo.value(block.component(e)) for e in EDGES} | levels.get(name, {})
        options = records.get(name)
        if options is not None:
            single = options["stop"] is None
            if single:
                new["stop"] = new["start"]
            order = SIGNS[options["stop_direction"]] - SIGNS[options["start_direction"]]
            if not single and order and order * (new["stop"] - new["start"]) <= 0:
                raise FlexConfigError(
                    f"Trigger {name!r} can't take start={new['start']} and stop="
                    f"{new['stop']}: its directions need them the other way round.",
                    field="levels",
                    value=name,
                )
            options.update({"start": new["start"]} if single else new)
        for edge in EDGES:
            block.component(edge).fix(new[edge])
    if triggers:
        control_block(model).margin.set_value(0.0)


def centre_triggers(model, digits: int = 3) -> dict[str, dict[str, float]]:
    """Return a solved model's trigger levels, moved off the levels they separate.

    A solver leaves a trigger anywhere between the last level that did not trip it and
    the first that did, often right at an edge. The middle of that gap gives the same
    schedule and is far less sensitive to a small change in the plant or the time step.
    A trigger that nothing reached is returned as solved.

    Args:
        model: A model solved with its triggers free.
        digits: Decimal places to round to.

    Returns:
        Levels to pass to :func:`fix_triggers`.
    """
    out = {}
    for name, block in _triggers(model).items():
        solved = {edge: pyo.value(block.component(edge)) for edge in EDGES}
        moved = {}
        for edge, limit in solved.items():
            # split by the solver's own flags: a level can sit exactly on a trigger
            past, short = [], []
            for t, flag in block.component(f"past_{edge}").items():
                side = past if pyo.value(flag) > 0.5 else short
                side.append(pyo.value(block.signal[t]))
            lower, upper = (
                sorted((past, short), key=lambda side: sum(side) / len(side))
                if past and short
                else (None, None)
            )
            moved[edge] = (max(lower) + min(upper)) / 2 if lower else limit
        band = block.component("deadband")
        if band is not None:
            for edge, level in moved.items():
                block.component(edge).set_value(level)
            keeps_gap = pyo.value(band.body) >= pyo.value(band.lower)
            for edge, level in solved.items():
                block.component(edge).set_value(level)
        best = moved if band is None or keeps_gap else solved
        out[name] = {edge: round(level, digits) for edge, level in best.items()}
    return out
