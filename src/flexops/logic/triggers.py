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

    The flags are tied to the signal by the band it is in: below, between or above the
    levels. Free a level with :func:`free_levels`, not ``unfix``: it swaps those rows
    for big-M ones, which stay linear.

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
    block.margin = pyo.Param(
        EDGES,
        initialize=0.0,
        mutable=True,
        doc="How far the signal must clear a level. Zero while the level is fixed.",
    )
    block.signs = {edge: SIGNS[direction] for edge, direction in directions.items()}
    block.edges = EDGES[:1] if single else EDGES
    span = upper - lower
    for edge in EDGES:
        limit, sign = block.component(edge), SIGNS[directions[edge]]
        past = pyo.Var(time, domain=pyo.Binary, doc=f"1 when past {edge}.")
        block.add_component(f"past_{edge}", past)

        # past = 1 forces the signal past the level, and past = 0 forces it short
        margin = block.margin["start" if single else edge]

        def reached(b, t, past=past, limit=limit, sign=sign, margin=margin):
            gap = sign * (b.signal[t] - limit)
            return gap >= margin - (span + margin) * (1 - past[t])

        def not_reached(b, t, past=past, limit=limit, sign=sign, margin=margin):
            gap = sign * (b.signal[t] - limit)
            return gap <= -margin + (span + margin) * past[t]

        block.add_component(f"past_{edge}_reached", pyo.Constraint(time, rule=reached))
        block.add_component(
            f"past_{edge}_not_reached", pyo.Constraint(time, rule=not_reached)
        )

    banded = single or order != 0
    if banded:
        _add_bands(block, time, lower, upper)
    _use_bands(block, True)

    block.on = pyo.Var(time, bounds=(0, 1), doc="The latched state, 0 or 1.")

    def before(b, t):
        return b.on[t - 1] if t > 0 else int(initially_on)

    block.latch_on = pyo.Constraint(
        time,
        rule=lambda b, t: (
            b.on[t] >= b.past_start[t] - (0 if banded else b.past_stop[t])
        ),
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


def _add_bands(block, time, lower, upper) -> None:
    """Say which of three bands the signal is in: below, between or above the levels.

    With the levels fixed, these rows are the convex hull of one step, so they bound a
    relaxed flag more tightly than the big-M rows they stand in for.
    """
    below, above = sorted(EDGES, key=lambda edge: block.signs[edge])
    low, high = block.component(below), block.component(above)
    is_low, is_high = (block.component(f"past_{edge}") for edge in (below, above))
    exactly_one = len(block.edges) == 1  # one level leaves no band between

    @block.Constraint(time, doc="The signal is in one band.")
    def one_band(_, t):
        total = is_low[t] + is_high[t]
        return total == 1 if exactly_one else total <= 1

    @block.Constraint(time, doc="The signal is at most the top of its band.")
    def band_top(b, t):
        between = 1 - is_low[t] - is_high[t]
        return b.signal[t] <= low * is_low[t] + high * between + upper * is_high[t]

    @block.Constraint(time, doc="The signal is at least the bottom of its band.")
    def band_bottom(b, t):
        between = 1 - is_low[t] - is_high[t]
        return b.signal[t] >= lower * is_low[t] + low * between + high * is_high[t]


def _use_bands(block, fixed: bool) -> None:
    """Link the flags by the band rows, or by big-M rows if a level is free.

    The band rows multiply a level by a flag, which is linear only while it is fixed.
    """
    bands = [block.component(name) for name in ("band_top", "band_bottom")]
    if None in bands:  # both levels face the same way, so there are no bands
        return
    big_m = [
        block.component(f"past_{edge}_{side}")
        for edge in EDGES
        for side in ("reached", "not_reached")
    ]
    for row in bands:
        row.activate() if fixed else row.deactivate()
    for row in big_m:
        row.deactivate() if fixed else row.activate()


def _levels(model) -> dict:
    """Return ``{(owner, level): (Var, block)}``: a trigger's or a control's levels."""
    holder = model.component(CONTROL_BLOCK)
    if holder is None:
        return {}
    found = {}
    for kind in (holder.triggers, holder.controls):
        for block in kind.component_objects(pyo.Block, descend_into=False):
            owner = block.local_name if kind is holder.triggers else block.target
            for edge in block.edges:
                found[owner, edge] = (block.component(edge), block)
    return found


def _match(levels: dict, path: str, field: str) -> list:
    """Return the keys of the levels a path names, or raise listing the paths."""
    keys = [key for key in levels if path in (key[0], ".".join(key))]
    if not keys:
        raise FlexConfigError(
            f"No level named {path!r}; the model has "
            f"{sorted('.'.join(key) for key in levels)}.",
            field=field,
            value=path,
        )
    return keys


def control_levels(model) -> dict[str, float]:
    """Return every level that can be freed, by path, at its current value.

    A trigger ``tank`` has ``"tank.start"`` and, if given one, ``"tank.stop"``. A
    control on ``plant.pump.flow_in`` has ``"plant.pump.flow_in.set_point"`` and
    ``"plant.pump.flow_in.off_set_point"``.
    """
    return {".".join(key): pyo.value(var) for key, (var, _) in _levels(model).items()}


def free_levels(
    model, paths: list[str], *, margin: float = 0.002, penalty: float = 1e-3
) -> None:
    """Make the named levels decisions, for a solve that finds the best ones.

    Every other level stays fixed. Many trigger levels give the same schedule, so each
    freed one adds a small penalty to the objective that picks one of them: a
    ``greater_than`` level goes as high, and a ``less_than`` level as low, as the
    schedule allows. :func:`fix_levels` takes the penalty off again.

    Args:
        model: The model, with its one objective.
        paths: What to free, as :func:`control_levels` names it: ``"tank.start"`` for
            one level, or ``"tank"`` or ``"plant.pump.flow_in"`` for all its levels.
        margin: How far the signal must clear a freed trigger level, either way.
            Without it the solver can park the signal exactly on a level and pick its
            state.
        penalty: Cost, in the objective's units, of moving a trigger level across its
            signal's whole range. Keep it well below any saving that matters.

    Raises:
        FlexConfigError: If a path names no level, or the model doesn't have exactly
            one active objective.
    """
    levels = _levels(model)
    if isinstance(paths, str):
        paths = [paths]
    keys = [key for path in paths for key in _match(levels, path, "paths")]
    _drop_penalty(model)
    objectives = list(model.component_data_objects(pyo.Objective, active=True))
    if len(objectives) != 1:
        raise FlexConfigError(
            f"Freeing levels needs one active objective, to add its penalty to; the "
            f"model has {len(objectives)}.",
            field="paths",
        )
    for key in keys:
        var, block = levels[key]
        var.unfix()
        if key[1] in EDGES:
            block.margin[key[1]].set_value(margin)
            _use_bands(block, False)
            if len(block.edges) == 1:
                block.stop.unfix()  # tied to start

    objective = objectives[0]
    distance = sum(
        (var.ub - var if block.signs[edge] > 0 else var - var.lb) / (var.ub - var.lb)
        for (_, edge), (var, block) in levels.items()
        if edge in EDGES and not var.fixed
    )
    sign = 1 if objective.sense == pyo.minimize else -1
    model.component(CONTROL_BLOCK).penalized = (objective, objective.expr)
    objective.expr = objective.expr + sign * penalty * distance


def _drop_penalty(model) -> None:
    """Give the objective back the expression it had before :func:`free_levels`."""
    holder = model.component(CONTROL_BLOCK)
    if getattr(holder, "penalized", None) is not None:
        objective, original = holder.penalized
        objective.expr = original
        holder.penalized = None


def fix_levels(model, levels: dict[str, float] | None = None) -> None:
    """Fix every level, at new values where given and at its current ones elsewhere.

    New values are also written to the model's record of :func:`add_trigger` and
    :func:`~flexops.logic.controls.add_control`, so ``emit_model`` saves them.

    Args:
        model: The model.
        levels: ``{path: value}``, as :func:`control_levels` returns.

    Raises:
        FlexConfigError: If a path names no level, a value is outside its range, or new
            levels would close or reverse a trigger's band between opposite directions.
    """
    known = _levels(model)
    new = {key: pyo.value(var) for key, (var, _) in known.items()}
    for path, value in (levels or {}).items():
        for key in _match(known, path, "levels"):
            var = known[key][0]
            if not var.lb <= value <= var.ub:
                raise FlexConfigError(
                    f"{'.'.join(key)}={value} is outside its range ({var.lb} to "
                    f"{var.ub}).",
                    field="levels",
                    value=value,
                )
            new[key] = value
    for (owner, edge), (_, block) in known.items():
        if edge == "stop":
            order = block.signs["stop"] - block.signs["start"]
            start, stop = new[owner, "start"], new[owner, "stop"]
            if order and order * (stop - start) <= 0:
                raise FlexConfigError(
                    f"Trigger {owner!r} can't take start={start} and stop={stop}: its "
                    "directions need them the other way round.",
                    field="levels",
                    value=owner,
                )

    records = {
        r["options"].get("name") or r["options"].get("target"): r["options"]
        for r in getattr(model, "_flex_extensions", [])
        if r["entry_point"].endswith((":build_trigger", ":build_control"))
    }
    for (owner, edge), (var, block) in known.items():
        var.fix(new[owner, edge])
        if edge in EDGES:
            block.margin[edge].set_value(0.0)
            _use_bands(block, True)
            if len(block.edges) == 1:
                block.stop.fix(new[owner, edge])
        if owner in records:
            records[owner][edge] = new[owner, edge]
    _drop_penalty(model)
