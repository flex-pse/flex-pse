# Run a plant on triggers

Many plants aren't scheduled. A pump starts when its tank is low and stops when it's
full, and a load may run only while the battery is charged. `flexops.logic` puts those
rules in the model as equations, so one model answers three questions:

| Question | What to do |
| --- | --- |
| How does the plant run on its triggers? | Leave them fixed and call `simulate` |
| Which trigger levels are best? | `free_levels`, then solve |
| What could it do with no triggers? | `m.trigger_logic.deactivate()`, then solve |

## Add triggers and controls

A **trigger** watches one value, named by its path: `plant.tank.level`,
`plant.battery.soc`, or any other time-indexed Var with both bounds. It latches on when
the value is `start_direction` `start`, off when it is `stop_direction` `stop`, and holds
its last state in between. The directions are `"less_than"` (the default for `start`) and
`"greater_than"` (the default for `stop`). If both hold at once, stop wins. A Var other
than a tank's `level` or `volume` or a battery's `soc` or `charge` also needs `initial`.
Leave out `stop` for a plain condition with no latch.

The signal can also be the clock, in hours: `"hour_of_day"` or `"elapsed_hours"` since
the horizon began. A step that begins exactly on a level is past it.

A **control** makes a unit's `status`, or a set point, follow triggers, nested in
`{"and": [...]}`, `{"or": [...]}` and `{"not": ...}`. Here the pump runs while the
battery allows it, runs regardless once the tank is low, and never runs when it's full or
from 16:00 to 21:00:

```python
from flexops.logic import add_control, add_trigger

tank = add_trigger(
    m,
    name="tank",
    signal="plant.tank.level",
    start=0.35,
    start_direction="less_than",
    stop=0.85,
    stop_direction="greater_than",
)
battery = add_trigger(
    m,
    name="battery",
    signal="plant.battery.soc",
    start=0.6,
    start_direction="greater_than",
    stop=0.3,
    stop_direction="less_than",
)
peak = add_trigger(
    m,
    name="peak",
    signal="hour_of_day",
    start=16,
    start_direction="greater_than",
    stop=21,
    stop_direction="greater_than",
)
add_control(
    m,
    target="plant.pump.status",
    when={
        "and": [
            {"or": [battery, tank.past_start]},
            {"not": {"or": [tank.past_stop, peak]}},
        ]
    },
    min_run="1 h",
)
add_control(m, target="plant.pump.flow_in", when="plant.pump.status", set_point=40.0)
```

A trigger in `when` means its latched state. `.past_start` and `.past_stop` mean the
condition itself, right now. A `status` target needs `add_status` on its unit. Any other
target is held at `set_point` while `when` holds and at `off_set_point` (0 unless given)
while it doesn't, so a rate can switch between two speeds with no status. `when` can name
a status too, as the second control does: the rate then also follows `min_run`.

For a window over midnight, make the trigger for the day and use `{"not": day}`.

Triggers on a level read it as each step begins, so a unit reacts one step after a level is
crossed. A short time step follows a real controller more closely.

## Simulate

```python
from flexcore.solvers import get_solver

pyo.TransformationFactory("network.expand_arcs").apply_to(m)
solver = get_solver(model=m)
result = solver.simulate(m, m.time_block)
if not result.ok:
    print("The plant leaves its limits at", result.failed_at)
```

With the levels fixed there is nothing to decide, so `simulate` solves a few steps at
a time, each from where the last ended. It gives the answer a full solve would and is
much faster. A decision you leave free, such as a unit with no control or a battery that
no rule dispatches, is made without looking ahead or at the objective. A level that lands
exactly on a trigger may count either way.

## Solve for the best levels

```python
from flexops.logic import control_levels, fix_levels, free_levels

free_levels(m, ["tank.start", "battery", "plant.pump.flow_in.set_point"])
get_solver(model=m).solve(m, time_limit=600)

fix_levels(m)
print(control_levels(m))
solver.simulate(m, m.time_block)
```

Name only what the solver may move: one level (`tank.start`), all of a trigger's
(`battery`), or a control's set point. Everything else stays fixed. `control_levels` lists
every path. A set point moves within its target's bounds, or between the two set points
you gave where the target has none.

Many trigger levels give the same schedule. A small penalty, added to the objective while
levels are free, picks one: a `greater_than` level goes as high, and a `less_than` level as
low, as the schedule allows. That leaves each level only `margin` away from changing the
schedule, so always simulate the levels you get. `fix_levels` takes the penalty off.

Anything still undecided, such as this battery's charging, is chosen afresh by `simulate`
and can lead to a different schedule. Fix it at its solved values first to check the levels
alone.

:::{warning}
Freeing trigger levels makes a hard MILP: every step's flags depend on the same few
levels. Expect a day or two of hourly steps to be practical, not a month of 15 minute
ones. Set a time limit, check the gap, and compare against the levels you started from.
Levels solved on one period are only good for conditions like it.
:::

## Cut a scheduled unit off

A control normally decides when its unit runs. With `permissive=True` it only says when
the unit *may* run, and the solver schedules the rest. That is how to keep a protective
cutoff in a plant you optimize. Say a second pump, `booster`, draws from this tank. It must
stop when the tank runs low and stay off until the tank has refilled:

```python
dry = add_trigger(m, name="dry", signal="plant.tank.level", start=0.1, stop=0.9)
add_control(m, target="plant.booster.status", when={"not": dry}, permissive=True)
```

A level exactly on a trigger may count either way, and here the solver can gain by
holding the level right there. Set `start` slightly inside the real cutoff, and check
that the tank's `min_volume` leaves room to reach it. `m.trigger_logic.deactivate()`
turns cutoffs off too.

## Save it

`emit_model` writes each trigger and control as an `extension` element, with levels set
by `fix_levels`, and `build_model` rebuilds them. A spec that uses them needs only
flex-pse installed.
