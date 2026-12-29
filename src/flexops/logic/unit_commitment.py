"""Optional UC piece: transition + minimum uptime/downtime logic.

Ties a ``startup[t]``/``shutdown[t]`` binary pair to the rising/falling edges of
a unit's ``status[t]`` binary, and (optionally) enforces a minimum number of
steps the unit must stay up/down once it transitions -- the Rajan-Takriti
rolling-sum formulation. A unit's ``unit_commitment`` config enables this only
when transition bookkeeping (e.g. startup cost, startup-delay chains) or
minimum dwell-time enforcement is needed.

Note: this "minimum uptime/downtime" is a UC-modeling concept (how long a
status must hold once it changes) and is unrelated to the continuous-variable
:func:`~flexops.logic.dwell.add_dwell` (holding a process variable like flow or
temperature steady) -- the two share no code and are conceptually orthogonal.
"""

from typing import Any

import pyomo.environ as pyo

from flexcore.exceptions import FlexConfigError
from flexops.logic._records import record
from flexops.logic.status import RollingStateKind, _register_rolling_state


def add_startup_shutdown(
    unit: Any,
    status_var: pyo.Var,
    min_uptime: int = 1,
    min_downtime: int = 1,
    track_history: bool = False,
) -> tuple[pyo.Var, pyo.Var]:
    """Attach ``startup[t]``/``shutdown[t]`` binaries and transition logic.

    For each ``t >= 1``, adds:

    * ``transition[t]``: ``status_var[t] - status_var[t-1] == startup[t] -
      shutdown[t]``.
    * ``min_uptime[t]``: ``sum(startup[i] for i in window) <= status_var[t]``,
      window ``= range(max(1, t - min_uptime + 1), t + 1)``. A startup within
      the trailing ``min_uptime`` steps forces the unit on at ``t``.
    * ``min_downtime[t]``: the mirror, ``sum(shutdown[i] for i in window) <=
      1 - status_var[t]``, window sized by ``min_downtime``.

    At the defaults (``min_uptime=1, min_downtime=1``) each window is the
    single point ``{t}``, so these reduce exactly to the tightening bounds
    ``startup[t] <= status_var[t]`` and ``shutdown[t] <= 1 - status_var[t]``.
    Summing those two implies ``startup[t] + shutdown[t] <= 1`` directly (even
    under a continuous relaxation of ``startup``/``shutdown``), so no separate
    exclusivity constraint is needed.

    No horizon-end truncation is needed -- each window's upper bound is always
    ``t``, which is always in range; only the lower bound is clamped to 1.

    By default ``t = 0`` is left unconstrained: the model knows nothing of the
    time before it, so a unit may start at the first point and stop at the next.

    ``track_history=True`` adds what happened before the horizon as initial
    states: ``initial_status`` (the status just before ``t = 0``), and
    ``startup_history[i]`` and ``shutdown_history[i]`` (1 if the unit started or
    stopped ``i`` points before ``t = 0``). ``startup``, ``shutdown`` and the three
    constraints then cover ``t = 0`` too, and a window that reaches back before the
    horizon counts the history, so time still owed on a minimum is kept. All three
    are fixed Vars, 0 unless set, and registered with
    :meth:`~flexops.core.time_block.TimeBlockData.register_initial_state`, so a
    scheduler updates them between horizons without a rebuild. The values must
    describe one possible past; ones that contradict each other can make the model
    infeasible.

    ``startup``/``shutdown`` are continuous on ``[0, 1]``, not Binary: once
    ``status_var`` is integral, ``transition[t]`` together with the
    ``min_uptime[t]``/``min_downtime[t]`` rows (whose windows always contain
    ``t``) admit exactly one solution, ``startup[t] = max(0, delta)`` and
    ``shutdown[t] = max(0, -delta)`` for ``delta = status_var[t] -
    status_var[t-1]``. Declaring them Binary would only add branching
    candidates. They are therefore not tracked for ``relax``/``unrelax``.

    Args:
        unit: The unit block to attach the transition structure to.
        status_var: The unit's time-indexed on/off ``status`` Binary (from
            :func:`~flexops.logic.status.add_status`).
        min_uptime: Minimum number of steps the unit must stay on after a
            startup. Must be ``>= 1``; ``1`` means no additional requirement
            beyond the instant the unit turns on.
        min_downtime: Minimum number of steps the unit must stay off after a
            shutdown. Must be ``>= 1``, with the same "no-op at 1" meaning.
        track_history: Whether to carry the unit's on/off history into the horizon.

    Returns:
        The attached ``(startup, shutdown)`` Vars (continuous on ``[0, 1]``,
        integral whenever ``status_var`` is), each indexed over ``t >= 1``, or
        every ``t`` with ``track_history``.

    Raises:
        FlexConfigError: If ``min_uptime`` or ``min_downtime`` is ``< 1``.
    """
    if min_uptime < 1:
        raise FlexConfigError(
            f"add_startup_shutdown requires min_uptime >= 1, got {min_uptime}.",
            field="min_uptime",
            value=min_uptime,
        )
    if min_downtime < 1:
        raise FlexConfigError(
            f"add_startup_shutdown requires min_downtime >= 1, got {min_downtime}.",
            field="min_downtime",
            value=min_downtime,
        )
    record(
        unit,
        "startup_shutdown",
        min_up=min_uptime,
        min_down=min_downtime,
        track_history=track_history,
    )

    tb = unit._find_time_block()
    first = 0 if track_history else 1
    active_index = [t for t in tb.time_index if t >= first]
    if track_history:
        _add_history(unit, tb, steps=max(min_uptime, min_downtime) - 1)

    unit.startup = pyo.Var(
        active_index,
        domain=pyo.UnitInterval,
        doc="Startup indicator: 1 at a 0->1 edge (integral when status is).",
    )
    unit.shutdown = pyo.Var(
        active_index,
        domain=pyo.UnitInterval,
        doc="Shutdown indicator: 1 at a 1->0 edge (integral when status is).",
    )
    startup, shutdown = unit.startup, unit.shutdown

    @unit.Constraint(
        active_index,
        doc="status[t]-status[t-1] == startup[t]-shutdown[t]; t=0 is covered "
        "only when the on/off history is tracked.",
    )
    def transition(_b, t):
        before = status_var[t - 1] if t >= 1 else unit.initial_status
        return status_var[t] - before == startup[t] - shutdown[t]

    # Captured under different names than the constraints below -- the
    # `@unit.Constraint` idiom binds the rule function's own name (e.g.
    # `min_uptime`) as the attribute on `unit`, which would otherwise shadow
    # the `min_uptime`/`min_downtime` parameters inside their own rule bodies.
    uptime_window_size = min_uptime
    downtime_window_size = min_downtime

    @unit.Constraint(
        active_index,
        doc=f"Minimum uptime ({min_uptime} steps): a startup within the "
        "trailing window forces status[t]==1.",
    )
    def min_uptime(_b, t):
        starts = _in_window(unit, "startup", t, uptime_window_size, first)
        return starts <= status_var[t]

    @unit.Constraint(
        active_index,
        doc=f"Minimum downtime ({min_downtime} steps): a shutdown within the "
        "trailing window forces status[t]==0.",
    )
    def min_downtime(_b, t):
        stops = _in_window(unit, "shutdown", t, downtime_window_size, first)
        return stops <= 1 - status_var[t]

    if uptime_window_size > 1:
        _register_rolling_state(
            unit, startup, uptime_window_size, RollingStateKind.MIN_UPTIME
        )
    if downtime_window_size > 1:
        _register_rolling_state(
            unit, shutdown, downtime_window_size, RollingStateKind.MIN_DOWNTIME
        )

    return startup, shutdown


def _add_history(unit: Any, tb: Any, steps: int) -> None:
    """Add the unit's on/off history before the horizon as fixed initial states.

    Args:
        unit: The unit block.
        tb: Its TimeBlock.
        steps: How many points back a minimum up or down time can reach.
    """
    unit.initial_status = pyo.Var(
        initialize=0,
        bounds=(0, 1),
        doc="Initial state: on/off status just before the horizon (1 = on).",
    )
    states = [unit.initial_status]
    if steps:
        for event in ("startup", "shutdown"):
            history = pyo.Var(
                pyo.RangeSet(steps),
                initialize=0,
                bounds=(0, 1),
                doc=f"Initial state: 1 at i if a {event} happened i points before "
                "the horizon.",
            )
            unit.add_component(f"{event}_history", history)
            states.append(history)
    for state in states:
        state.fix()
        tb.register_initial_state(state)


def _in_window(unit: Any, event: str, t: int, size: int, first: int) -> Any:
    """Return the number of events in the ``size`` points up to and including ``t``.

    Args:
        unit: The unit block.
        event: ``"startup"`` or ``"shutdown"``.
        t: The window's last point.
        size: The window's length in points.
        first: The first point the event variable covers. With 0, the part of the
            window before the horizon is read from the unit's history.
    """
    var = unit.find_component(event)
    inside = sum(var[i] for i in range(max(first, t - size + 1), t + 1))
    reach = size - 1 - t
    if first > 0 or reach < 1:
        return inside
    history = unit.find_component(f"{event}_history")
    return inside + sum(history[i] for i in range(1, reach + 1))
