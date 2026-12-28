"""Triggers: a level that latches on at one value and off at another."""

import pyomo.environ as pyo
from pyomo.environ import units as pyunits

from flexcore.exceptions import FlexConfigError
from flexops.core.extensions import extension
from flexops.core.time_block import find_time_block

CONTROL_BLOCK = "trigger_logic"
"""str: the block on the model that holds every trigger and control."""

EDGES = ("start", "stop")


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


def _has(block, *names) -> bool:
    """Whether a block carries every named component."""
    return all(block.component(name) is not None for name in names)


def _sensor(model, path: str, initial: float | None):
    """Return ``(level(t), lower, upper)`` for a trigger's signal.

    ``level(t)`` is what a sensor reads as step ``t`` begins, which is the value at
    the end of step ``t - 1``. Reading the end of step ``t`` itself would let a unit
    react to a level it has not produced yet.
    """
    found = find_unit(model, path, "signal")
    is_block = getattr(found, "ctype", None) is pyo.Block
    if is_block and _has(found, "level", "initial_volume"):
        series, first = found.level, found.initial_volume / found.capacity
        lower, upper = 0.0, 1.0
    elif is_block and _has(found, "soc", "charge_init"):
        series, first = found.soc, found.charge_init / found.energy_capacity
        lower, upper = 0.0, 1.0
    elif getattr(found, "ctype", None) is pyo.Var and found.is_indexed():
        if initial is None:
            raise FlexConfigError(
                f"A trigger on the variable {path!r} needs its value before step 0; "
                "pass initial=.",
                field="initial",
            )
        members = list(found.values())
        if any(x.lb is None or x.ub is None for x in members):
            raise FlexConfigError(
                f"A trigger needs both bounds on {path!r}, to size its big-M rows.",
                field="signal",
                value=path,
            )
        unit = pyunits.get_units(members[0])
        series = {t: found[t] / unit for t in found.index_set()}
        first = float(initial)
        lower, upper = min(x.lb for x in members), max(x.ub for x in members)
        return (lambda t: series[t - 1] if t > 0 else first), lower, upper
    else:
        raise FlexConfigError(
            f"{path!r} is not a tank, a battery or a time-indexed Var, so a trigger "
            "can't watch it.",
            field="signal",
            value=path,
        )
    if initial is not None:
        raise FlexConfigError(
            f"{path!r} already has its own starting level; drop initial=.",
            field="initial",
            value=initial,
        )
    return (lambda t: series[t - 1] if t > 0 else first), lower, upper


def add_trigger(
    model,
    *,
    name: str,
    signal: str,
    start: float,
    stop: float,
    deadband: float = 0.05,
    initially_on: bool = False,
    initial: float | None = None,
):
    r"""Add a trigger that latches on at ``start`` and off at ``stop``.

    The order of the two levels sets the direction. With ``start < stop`` it turns on
    when the level falls to ``start`` (filling a tank). With ``start > stop`` it turns
    on when the level rises to ``start`` (allowing a load once a battery is charged).
    Between the two it holds its last state.

    Built as ``model.trigger_logic.triggers.<name>``, with ``start`` and ``stop`` (fixed
    Vars), the Binaries ``past_start[t]`` and ``past_stop[t]``, and ``on[t]``:

    .. math::

        on_t \ge past\_start_t, \quad on_t \le 1 - past\_stop_t, \quad
        on_{t-1} - past\_stop_t \le on_t \le on_{t-1} + past\_start_t

    ``on`` is continuous but takes only 0 or 1, because the flags are Binary. A level
    exactly on a trigger may count either way.

    Args:
        model: The model; it carries one ``TimeBlock``.
        name: The trigger's name, a valid attribute name.
        signal: What it watches: the name of a tank (its fill fraction), a battery
            (its state of charge) or any bounded, time-indexed Var.
        start: Level that turns it on, in the signal's own units.
        stop: Level that turns it off.
        deadband: Smallest allowed gap between the two levels, in the same units.
        initially_on: State before step 0.
        initial: The signal's value before step 0; only for a plain Var.

    Returns:
        The trigger's block.

    Raises:
        FlexConfigError: If the name is taken, the signal can't be watched, a level is
            outside the signal's range, or the levels are closer than ``deadband``.
    """
    return build_trigger(
        model,
        # Extensions are rebuilt in name order, and controls need their triggers first.
        _name=f"trigger_logic_1_trigger_{name}",
        name=name,
        signal=signal,
        start=start,
        stop=stop,
        deadband=deadband,
        initially_on=initially_on,
        initial=initial,
    )


@extension
def build_trigger(model, *, name, signal, start, stop, deadband, initially_on, initial):
    """Build what :func:`add_trigger` describes; the step a spec records and re-runs."""
    holder = control_block(model).triggers
    margin = control_block(model).margin
    if holder.component(name) is not None:
        raise FlexConfigError(
            f"There is already a trigger named {name!r}.", field="name", value=name
        )
    level, lower, upper = _sensor(model, signal, initial)
    if deadband < 0 or abs(stop - start) < deadband or start == stop:
        raise FlexConfigError(
            f"Trigger {name!r} needs start and stop at least {deadband} apart, got "
            f"{start} and {stop}.",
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
    rising = start > stop
    # Only bites when the levels are free.
    high, low = (block.start, block.stop) if rising else (block.stop, block.start)
    block.deadband = pyo.Constraint(expr=high - low >= deadband)

    block.signal = pyo.Expression(
        time, rule=lambda _, t: level(t), doc="The level as step t begins."
    )
    span = upper - lower
    for edge, limit, above in (
        ("past_start", block.start, rising),
        ("past_stop", block.stop, not rising),
    ):
        past = pyo.Var(time, domain=pyo.Binary, doc=f"1 when the level is {edge}.")
        block.add_component(edge, past)
        sign = 1 if above else -1

        def reached(b, t, past=past, limit=limit, sign=sign):
            return sign * (b.signal[t] - limit) >= -span * (1 - past[t])

        def not_reached(b, t, past=past, limit=limit, sign=sign):
            return sign * (b.signal[t] - limit) <= -margin + (span + margin) * past[t]

        block.add_component(f"{edge}_reached", pyo.Constraint(time, rule=reached))
        block.add_component(
            f"{edge}_not_reached", pyo.Constraint(time, rule=not_reached)
        )

    block.on = pyo.Var(time, bounds=(0, 1), doc="The latched state, 0 or 1.")

    def before(b, t):
        return b.on[t - 1] if t > 0 else int(initially_on)

    block.latch_on = pyo.Constraint(time, rule=lambda b, t: b.on[t] >= b.past_start[t])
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
        FlexConfigError: If a name is not a trigger, or new levels would reverse its
            direction, which is built into its equations.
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
            if (options["start"] > options["stop"]) != (new["start"] > new["stop"]):
                raise FlexConfigError(
                    f"Trigger {name!r} can't change direction, to start={new['start']} "
                    f"and stop={new['stop']}; build a new one.",
                    field="levels",
                    value=name,
                )
            options.update(new)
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
        gap = pyo.value(block.deadband.lower)
        same_way = (moved["start"] > moved["stop"]) == (
            solved["start"] > solved["stop"]
        )
        keeps_gap = abs(moved["start"] - moved["stop"]) >= gap
        best = moved if same_way and keeps_gap else solved
        out[name] = {edge: round(level, digits) for edge, level in best.items()}
    return out
