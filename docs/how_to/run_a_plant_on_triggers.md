# Run a plant on triggers

Many plants aren't scheduled. A pump starts when its tank is low and stops when it's
full, and a load may run only while the battery is charged. `flexops.logic` puts those
rules in the model as equations, so one model answers three questions:

| Question | What to do |
| --- | --- |
| How does the plant run on its triggers? | Leave them fixed and call `simulate` |
| Which trigger levels are best? | `free_triggers`, then solve |
| What could it do with no triggers? | `m.trigger_logic.deactivate()`, then solve |

## Add triggers and controls

A **trigger** watches a level. It latches on at `start` and off at `stop`, and holds its
last state in between. The order of the two sets the direction: `start` below `stop`
fills a tank, and `start` above `stop` allows a load once a battery is charged. A tank
is watched by its fill fraction and a battery by its state of charge. Any other
time-indexed Var works if it has both bounds and you pass `initial`.

A **control** makes a unit's `status` follow triggers. Here the pump runs while the
battery allows it, runs regardless once the tank is low, and never runs when it's full:

```python
from flexops.logic import add_control, add_trigger

add_trigger(m, name="tank", signal="plant.tank", start=0.35, stop=0.85)
add_trigger(m, name="battery", signal="plant.battery", start=0.6, stop=0.3)
add_control(
    m,
    unit="plant.pump",
    any_of=["battery", "tank.past_start"],
    none_of=["tank.past_stop"],
    min_run="1 h",
    output="flow_in",
    set_point=40.0,
)
```

A trigger's name means its latched state. `.past_start` and `.past_stop` mean the level
itself, right now. The unit needs a `status` from `add_status`. Give `output` and
`set_point` when the unit's rate would otherwise be free between its limits.

Triggers read the level as each step begins, so a unit reacts one step after a level is
crossed. A short time step follows a real controller more closely.

## Simulate

```python
from flexops.logic import simulate

pyo.TransformationFactory("network.expand_arcs").apply_to(m)
result = simulate(m)
if not result.ok:
    print("The plant leaves its limits at", result.failed_at)
```

With the triggers fixed there is nothing to decide, so `simulate` solves a few steps at
a time, each from where the last ended. It gives the answer a full solve would and is
much faster. A decision you leave free, such as a unit with no control or a battery that
no rule dispatches, is made without looking ahead or at the objective. A level that lands
exactly on a trigger may count either way.

## Solve for the best levels

```python
from flexops.logic import centre_triggers, fix_triggers, free_triggers

free_triggers(m)
get_solver(model=m).solve(m, time_limit=600)

fix_triggers(m, centre_triggers(m))
simulate(m)
```

The solver leaves a level at the edge of the range that gives its schedule.
`centre_triggers` returns the middle of that range, so a small change in the plant
doesn't undo the result. Always simulate the levels you get.

:::{warning}
Freeing the triggers makes a hard MILP: every step's flags depend on the same few
levels. Expect a day or two of hourly steps to be practical, not a month of 15 minute
ones. Set a time limit, check the gap, and compare against the levels you started from.
Levels solved on one period are only good for conditions like it.
:::

## Save it

`emit_model` writes each trigger and control as an `extension` element, with levels set
by `fix_triggers`, and `build_model` rebuilds them. A spec that uses them needs only
flex-pse installed.
