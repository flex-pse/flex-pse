"""add_control: which conditions run a unit, and its checks."""

import pyomo.environ as pyo
import pytest

from flexcore.exceptions import FlexConfigError
from flexops.logic import add_control, add_trigger, simulate
from flexops.tests.fixtures.pump_and_tank import expand, pump_and_tank, replay, statuses

PUMP = {
    "unit": "plant.pump",
    "when": "tank",
    "output": "flow_in",
    "set_point": 40.0,
}


def controlled(n=24, step_min=60, start=0.3, stop=0.8, **options):
    """Return the pump and tank with a trigger on the level driving the pump."""
    m = pump_and_tank(n, step_min)
    add_trigger(m, name="tank", signal="plant.tank.level", start=start, stop=stop)
    add_control(m, **{**PUMP, **options})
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
    add_control(m, **{**PUMP, "when": when})

    simulate(expand(m))

    assert statuses(m) == [expected]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"unit": "plant.nowhere"}, "unit"),
        ({"unit": "plant.tank"}, "unit"),
        ({"when": []}, "when"),
        ({"when": "tnak"}, "when"),
        ({"when": "tank.full"}, "when"),
        ({"when": {"or": []}}, "when"),
        ({"when": {"xor": ["tank"]}}, "when"),
        ({"when": {"and": ["tank", {"not": "tnak"}]}}, "when"),
        ({"min_run": "90 min"}, "min_run"),
        ({"set_point": None}, "set_point"),
        ({"output": "speed"}, "output"),
    ],
)
def test_bad_options_raise_naming_the_field(change, field):
    m = pump_and_tank(3)
    add_trigger(m, name="tank", signal="plant.tank.level", start=0.3, stop=0.8)
    with pytest.raises(FlexConfigError) as excinfo:
        add_control(m, **{**PUMP, **change})
    assert excinfo.value.field == field
    add_control(m, **PUMP)  # nothing half-built is left in the way


@pytest.mark.unit
def test_a_control_takes_the_triggers_themselves():
    m = pump_and_tank(3)
    tank = add_trigger(m, name="tank", signal="plant.tank.level", start=0.3, stop=0.8)
    add_control(m, **{**PUMP, "when": {"or": [tank, {"not": tank.past_stop}]}})

    assert m._flex_extensions[-1]["options"]["when"] == {
        "or": ["tank", {"not": "tank.past_stop"}]
    }


@pytest.mark.unit
def test_a_unit_has_one_control():
    m = controlled(3)
    with pytest.raises(FlexConfigError, match="already has a control"):
        add_control(m, **PUMP)
    assert isinstance(m.trigger_logic.controls.plant_pump.wanted, pyo.Var)
