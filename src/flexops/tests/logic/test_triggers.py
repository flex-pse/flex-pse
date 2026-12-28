"""add_trigger: its equations, its checks, and changing its levels."""

import pyomo.environ as pyo
import pytest

from flexcore.exceptions import FlexConfigError
from flexops.logic import (
    add_trigger,
    centre_triggers,
    fix_triggers,
    free_triggers,
    trigger_levels,
)
from flexops.tests.fixtures.pump_and_tank import pump_and_tank

TANK = {"name": "tank", "signal": "plant.tank", "start": 0.3, "stop": 0.8}


def feasible(block, t, *, level, start, stop, on, before) -> bool:
    """Whether a trigger's rows at step ``t`` allow these values."""
    model = block.model()
    model.plant.tank.level[t - 1].set_value(level, skip_validation=True)
    block.past_start[t].set_value(start)
    block.past_stop[t].set_value(stop)
    block.on[t].set_value(on)
    block.on[t - 1].set_value(before)
    for con in block.component_objects(pyo.Constraint, descend_into=False):
        if not con.is_indexed():
            continue
        body = pyo.value(con[t].body)
        lower, upper = pyo.value(con[t].lower), pyo.value(con[t].upper)
        if lower is not None and body < lower - 1e-9:
            return False
        if upper is not None and body > upper + 1e-9:
            return False
    return True


@pytest.mark.unit
@pytest.mark.parametrize("before", [0, 1])
@pytest.mark.parametrize(
    ("level", "expected"), [(0.2, 1), (0.5, None), (0.9, 0)], ids=["low", "mid", "high"]
)
def test_only_the_controllers_answer_is_feasible(level, expected, before):
    """Of every flag and state, the equations allow just the one a latch gives."""
    m = pump_and_tank(3)
    block = add_trigger(m, **TANK)

    allowed = [
        (start, stop, on)
        for start in (0, 1)
        for stop in (0, 1)
        for on in (0, 1)
        if feasible(block, 1, level=level, start=start, stop=stop, on=on, before=before)
    ]

    on = before if expected is None else expected
    assert allowed == [(int(level < 0.3), int(level > 0.8), on)]


@pytest.mark.unit
@pytest.mark.parametrize(("level", "expected"), [(0.2, 0), (0.9, 1)])
def test_start_above_stop_turns_on_when_the_level_rises(level, expected):
    m = pump_and_tank(3)
    block = add_trigger(m, **{**TANK, "start": 0.8, "stop": 0.3})
    flags = {"start": int(level > 0.8), "stop": int(level < 0.3)}

    for on in (0, 1):
        ok = feasible(block, 1, level=level, on=on, before=1 - expected, **flags)
        assert ok == (on == expected)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"signal": "plant.nowhere"}, "signal"),
        ({"signal": "plant.pump"}, "signal"),
        ({"stop": 0.31}, "stop"),
        ({"stop": 1.2}, "stop"),
        ({"start": -0.1}, "start"),
        ({"initial": 0.5}, "initial"),
    ],
)
def test_bad_options_raise_naming_the_field(change, field):
    with pytest.raises(FlexConfigError) as excinfo:
        add_trigger(pump_and_tank(3), **{**TANK, **change})
    assert excinfo.value.field == field


@pytest.mark.unit
def test_a_name_is_used_once():
    m = pump_and_tank(3)
    add_trigger(m, **TANK)
    with pytest.raises(FlexConfigError, match="already"):
        add_trigger(m, **TANK)


@pytest.mark.unit
def test_a_plain_var_needs_an_initial_value_and_bounds():
    m = pump_and_tank(3)
    volume = {**TANK, "signal": "plant.tank.volume", "start": 30.0, "stop": 80.0}

    with pytest.raises(FlexConfigError, match="initial="):
        add_trigger(m, **volume)
    block = add_trigger(m, **volume, initial=50.0)
    assert pyo.value(block.signal[0]) == 50.0

    unbounded = {**volume, "name": "flow", "signal": "plant.source.withdrawal"}
    with pytest.raises(FlexConfigError, match="both bounds"):
        add_trigger(m, **unbounded, initial=0.0)


@pytest.mark.unit
def test_levels_are_fixed_until_freed_and_can_be_moved():
    m = pump_and_tank(3)
    block = add_trigger(m, **TANK)
    assert block.start.fixed and block.stop.fixed

    free_triggers(m)
    assert not block.start.fixed and not block.stop.fixed
    assert pyo.value(m.trigger_logic.margin) > 0

    fix_triggers(m, {"tank": {"start": 0.4}})
    assert block.start.fixed and block.stop.fixed
    assert pyo.value(m.trigger_logic.margin) == 0
    assert trigger_levels(m) == {"tank": {"start": 0.4, "stop": 0.8}}


@pytest.mark.unit
def test_unknown_names_and_a_reversed_direction_raise():
    m = pump_and_tank(3)
    with pytest.raises(FlexConfigError, match="no triggers"):
        free_triggers(m)
    add_trigger(m, **TANK)
    with pytest.raises(FlexConfigError, match="No trigger named"):
        free_triggers(m, names=["tnak"])
    with pytest.raises(FlexConfigError, match="No trigger named"):
        fix_triggers(m, {"tnak": {"start": 0.4}})
    with pytest.raises(FlexConfigError, match="direction"):
        fix_triggers(m, {"tank": {"start": 0.9}})


@pytest.mark.unit
def test_centring_moves_a_level_to_the_middle_of_its_gap():
    m = pump_and_tank(4)  # the tank starts at 0.5
    block = add_trigger(m, **TANK)
    for t, level in enumerate([0.2, 0.6, 0.9]):
        m.plant.tank.level[t].set_value(level)
    for t, (start, stop) in enumerate([(0, 0), (1, 0), (0, 0), (0, 1)]):
        block.past_start[t].set_value(start)
        block.past_stop[t].set_value(stop)
    fix_triggers(m, {"tank": {"start": 0.2, "stop": 0.9}})  # both exactly on a level

    assert centre_triggers(m) == {"tank": {"start": 0.35, "stop": 0.75}}
    assert pyo.value(block.start) == 0.2  # it only suggests
