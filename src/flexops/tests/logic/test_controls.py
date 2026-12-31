"""add_control: which conditions run a unit, and its checks."""

import pyomo.environ as pyo
import pytest

from flexcore.exceptions import FlexConfigError
from flexcore.solvers import get_solver
from flexops.logic import add_control, add_trigger
from flexops.tests.fixtures.pump_and_tank import (
    expand,
    pump_and_tank,
    replay,
    run_pump,
    simulate,
    statuses,
)

PUMP = {"target": "plant.pump.status", "when": "tank"}
FLOW = {"target": "plant.pump.flow_in", "when": "tank", "set_point": 40.0}


def controlled(n=24, step_min=60, start=0.3, stop=0.8, **options):
    """Return the pump and tank with a trigger on the level driving the pump."""
    m = pump_and_tank(n, step_min)
    add_trigger(m, name="tank", signal="plant.tank.level", start=start, stop=stop)
    run_pump(m, **options)
    return expand(m)


@pytest.mark.component
@pytest.mark.needs_highs
@pytest.mark.parametrize("step_min", [15, 60])
def test_the_pump_follows_its_trigger_like_a_real_controller(step_min):
    # levels no step lands on exactly, where either state would be right
    n = 24 * 60 // step_min
    m = controlled(n, step_min, start=0.313, stop=0.787)

    assert simulate(m).ok

    assert statuses(m) == replay(n, step_min / 60, 0.5, 0.313, 0.787)


@pytest.mark.component
@pytest.mark.needs_highs
def test_min_run_finishes_a_run_the_trigger_would_end():
    short = controlled(start=0.313, stop=0.487)
    held = controlled(start=0.313, stop=0.487, min_run="2 h")
    simulate(short)
    simulate(held)

    def runs(m):
        text = "".join(map(str, statuses(m))).rstrip(
            "1"
        )  # drop a run cut off at the end
        return [len(run) for run in text.split("0") if run]

    assert 1 in runs(short)
    assert min(runs(held)) == 2


@pytest.mark.component
@pytest.mark.needs_highs
def test_off_steps_stop_the_unit_and_delay_a_run_they_would_cut():
    free = controlled(start=0.313, stop=0.787)
    simulate(free)
    first = statuses(free).index(1)

    m = controlled(start=0.313, stop=0.787, min_run="2 h", off_steps=[first + 1])
    simulate(m)

    assert statuses(m)[first : first + 4] == [0, 0, 1, 1]


@pytest.mark.component
@pytest.mark.needs_highs
@pytest.mark.parametrize(
    ("when", "expected"),
    [
        ("yes", 1),
        ("no", 0),
        ({"or": ["no", "yes"]}, 1),
        ({"and": ["no", "yes"]}, 0),
        ({"not": "no"}, 1),
        ({"and": ["yes", {"not": "yes"}]}, 0),
        ({"or": ["no", {"and": ["yes", {"not": "no"}]}]}, 1),
        ({"and": ["yes", {"or": ["no", {"not": "yes"}]}]}, 0),
        ({"not": {"or": ["no", "yes"]}}, 0),
        ({"and": ["yes.past_start", {"not": "yes.past_stop"}]}, 1),
    ],
)
def test_conditions_combine_as_nested_and_or_not(when, expected):
    m = pump_and_tank(1)  # at 0.5: past "yes"'s start, past "no"'s stop
    add_trigger(m, name="yes", signal="plant.tank.level", start=0.6, stop=0.9)
    add_trigger(m, name="no", signal="plant.tank.level", start=0.1, stop=0.4)
    run_pump(m, when=when)

    simulate(expand(m))

    assert statuses(m) == [expected]


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_set_point_follows_triggers_without_a_status_control():
    """The pump runs slower once the tank is up to 0.45, and never stops."""
    m = pump_and_tank(6)
    add_trigger(m, name="low", signal="plant.tank.level", start=0.45)
    add_control(
        m,
        target="plant.pump.flow_in",
        when="low",
        set_point=20.0,
        off_set_point=5.0,
    )

    assert simulate(expand(m)).ok

    # from 0.5, less 0.05 an hour at 5 m3/h or plus 0.1 at 20; 0.45 ties either way
    flows = [pyo.value(x) for x in m.plant.pump.flow_in.values()]
    level = 0.5
    for flow in flows:
        if abs(level - 0.45) > 1e-6:
            assert flow == pytest.approx(20.0 if level < 0.45 else 5.0)
        level += (flow - 10.0) / 100
    assert {round(f) for f in flows} == {5, 20}


@pytest.mark.component
@pytest.mark.needs_highs
@pytest.mark.parametrize(
    ("trigger", "when", "expected"),
    [
        ({"start": 16, "stop": 21}, "clock", {16, 17, 18, 19, 20}),
        ({"start": 6, "stop": 22}, {"not": "clock"}, {22, 23, 0, 1, 2, 3, 4, 5}),
        ({"start": 20}, "clock", {20, 21, 22, 23}),
        (
            {"start": 22, "stop": 3, "stop_direction": "less_than"},
            {"or": ["clock.past_start", "clock.past_stop"]},
            {22, 23, 0, 1, 2},
        ),
    ],
    ids=["peak", "overnight", "after", "after_or_before"],
)
def test_a_status_follows_the_clock(trigger, when, expected):
    m = pump_and_tank(24, demand=0.0)
    trigger = {"start_direction": "greater_than", "stop_direction": "greater_than"} | (
        trigger
    )
    add_trigger(m, name="clock", signal="hour_of_day", **trigger)
    add_control(m, target="plant.pump.status", when=when)
    add_control(m, target="plant.pump.flow_in", when="plant.pump.status", set_point=1.0)

    assert simulate(expand(m)).ok

    assert {t for t, on in enumerate(statuses(m)) if on} == expected


def cut_off_when_full(n, **options):
    """Return a pump that must stop once its tank is at 0.8, until it is at 0.3."""
    m = pump_and_tank(n)
    full = add_trigger(
        m,
        name="full",
        signal="plant.tank.level",
        start=0.8,
        start_direction="greater_than",
        stop=0.3,
        stop_direction="less_than",
    )
    add_control(
        m,
        target="plant.pump.status",
        when={"not": full},
        permissive=True,
        **options,
    )
    return expand(m)


@pytest.mark.component
@pytest.mark.needs_highs
@pytest.mark.parametrize("latched", [True, False])
def test_a_permissive_control_locks_a_scheduled_unit_out_until_released(latched):
    m = cut_off_when_full(14)
    level = m.plant.tank.level
    m.trip = pyo.Constraint(expr=level[1] >= 0.85)
    m.most = pyo.Objective(expr=sum(m.plant.pump.flow_in.values()), sense=pyo.maximize)
    if not latched:
        m.trigger_logic.deactivate()

    assert pyo.check_optimal_termination(get_solver(model=m).solve(m))

    # replay the cutoff in plain Python on the schedule the solver chose
    before = [0.5] + [pyo.value(x) for x in level.values()]
    locked, ran_locked, ran_after = False, 0, 0
    for t, on in enumerate(statuses(m)):
        released = locked and before[t] <= 0.3 + 1e-6
        locked = not released and (locked or before[t] >= 0.8 + 1e-6)
        ran_locked += locked and on
        ran_after += on and t > 2 and not locked
    if latched:
        assert ran_locked == 0 and ran_after > 0
    else:
        assert ran_locked > 0


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_permissive_control_leaves_running_a_decision():
    def solved(sense, **options):
        m = cut_off_when_full(3, **options)
        m.runs = pyo.Objective(expr=sum(m.plant.pump.status.values()), sense=sense)
        assert pyo.check_optimal_termination(get_solver(model=m).solve(m))
        return statuses(m)

    assert solved(pyo.minimize) == [0, 0, 0]
    assert solved(pyo.maximize) == [1, 1, 1]
    assert solved(pyo.maximize, off_steps=[1]) == [1, 0, 1]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("options", "field"),
    [
        ({**PUMP, "target": "plant.nowhere"}, "target"),
        ({**PUMP, "target": "plant.pump"}, "target"),
        ({**PUMP, "target": "plant.tank.capacity"}, "target"),
        ({**PUMP, "when": []}, "when"),
        ({**PUMP, "when": "tnak"}, "when"),
        ({**PUMP, "when": "tank.full"}, "when"),
        ({**PUMP, "when": "plant.pump.flow_in"}, "when"),
        ({**PUMP, "when": "plant.pump.status"}, "when"),
        ({**PUMP, "when": {"or": []}}, "when"),
        ({**PUMP, "when": {"xor": ["tank"]}}, "when"),
        ({**PUMP, "when": {"and": ["tank", {"not": "tnak"}]}}, "when"),
        ({**PUMP, "min_run": "90 min"}, "min_run"),
        ({**PUMP, "set_point": 40.0}, "set_point"),
        ({**FLOW, "set_point": None}, "set_point"),
        ({**FLOW, "off_set_point": -1.0}, "off_set_point"),
        ({**FLOW, "min_run": "2 h"}, "min_run"),
        ({**FLOW, "off_steps": [1]}, "off_steps"),
        ({**FLOW, "permissive": True}, "permissive"),
        ({**PUMP, "min_run": "2 h", "permissive": True}, "min_run"),
    ],
)
def test_bad_options_raise_naming_the_field(options, field):
    m = pump_and_tank(3)
    add_trigger(m, name="tank", signal="plant.tank.level", start=0.3, stop=0.8)
    with pytest.raises(FlexConfigError) as excinfo:
        add_control(m, **options)
    assert excinfo.value.field == field
    run_pump(m)  # nothing half-built is left in the way


@pytest.mark.unit
def test_a_control_takes_the_triggers_themselves():
    m = pump_and_tank(3)
    tank = add_trigger(m, name="tank", signal="plant.tank.level", start=0.3, stop=0.8)
    add_control(m, **{**PUMP, "when": {"or": [tank, {"not": tank.past_stop}]}})

    assert m._flex_extensions[-1]["options"]["when"] == {
        "or": ["tank", {"not": "tank.past_stop"}]
    }


@pytest.mark.unit
def test_a_target_has_one_control():
    m = controlled(3)
    with pytest.raises(FlexConfigError, match="already has a control"):
        add_control(m, **PUMP)
    assert isinstance(m.trigger_logic.controls.plant_pump_status.wanted, pyo.Var)
