"""add_trigger: its equations, its checks, and changing its levels."""

import pyomo.environ as pyo
import pytest
from pyomo.environ import units as pyunits

import flexops as fo
from flexcore.exceptions import FlexConfigError
from flexops.logic import (
    add_trigger,
    centre_triggers,
    fix_triggers,
    free_triggers,
    trigger_levels,
)
from flexops.tests.fixtures.pump_and_tank import pump_and_tank

TANK = {"name": "tank", "signal": "plant.tank.level", "start": 0.3, "stop": 0.8}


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
def test_reversed_directions_turn_on_when_the_level_rises(level, expected):
    m = pump_and_tank(3)
    block = add_trigger(
        m,
        **{**TANK, "start": 0.8, "stop": 0.3},
        start_direction="greater_than",
        stop_direction="less_than",
    )
    flags = {"start": int(level > 0.8), "stop": int(level < 0.3)}

    for on in (0, 1):
        ok = feasible(block, 1, level=level, on=on, before=1 - expected, **flags)
        assert ok == (on == expected)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("level", "on"), [(0.1, 0), (0.3, 1), (0.7, None)], ids=["both", "start", "none"]
)
def test_the_same_direction_twice_gives_a_window_where_stop_wins(level, on):
    m = pump_and_tank(3)
    block = add_trigger(
        m, **{**TANK, "start": 0.5, "stop": 0.2}, stop_direction="less_than"
    )
    flags = {"start": int(level < 0.5), "stop": int(level < 0.2)}

    for before in (0, 1):
        allowed = [
            x
            for x in (0, 1)
            if feasible(block, 1, level=level, on=x, before=before, **flags)
        ]
        assert allowed == [before if on is None else on]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"signal": "plant.nowhere"}, "signal"),
        ({"signal": "plant.tank"}, "signal"),
        ({"signal": "plant.tank.capacity"}, "signal"),
        ({"start_direction": "below"}, "start_direction"),
        ({"stop_direction": "above"}, "stop_direction"),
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
def test_a_tank_knows_its_start_and_any_other_var_needs_one():
    m = pump_and_tank(3)
    volume = {**TANK, "signal": "plant.tank.volume", "start": 30.0, "stop": 80.0}
    block = add_trigger(m, **volume)
    assert pyo.value(block.signal[0]) == 50.0

    flow = {**volume, "name": "flow", "signal": "plant.pump.flow_in"}
    m.plant.pump.flow_in[0].parent_component().setub(100.0)
    with pytest.raises(FlexConfigError, match="initial="):
        add_trigger(m, **flow)
    block = add_trigger(m, **flow, initial=40.0)
    assert pyo.value(block.signal[0]) == 40.0

    unbounded = {**volume, "name": "draw", "signal": "plant.source.withdrawal"}
    with pytest.raises(FlexConfigError, match="both bounds"):
        add_trigger(m, **unbounded, initial=0.0)


@pytest.mark.unit
def test_a_battery_is_watched_by_its_state_of_charge():
    m = pump_and_tank(3)
    m.plant.battery = fo.BatteryModel(energy_capacity=10 * pyunits.kWh, initial_soc=0.6)
    block = add_trigger(m, **{**TANK, "signal": "plant.battery.soc"})
    assert pyo.value(block.signal[0]) == pytest.approx(0.6)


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
    with pytest.raises(FlexConfigError, match="other way round"):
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


@pytest.mark.unit
@pytest.mark.parametrize(
    ("signal", "hours"), [("hour_of_day", [22, 23, 0, 1]), ("elapsed_hours", range(4))]
)
def test_a_time_signal_reads_the_clock_at_its_own_step(signal, hours):
    m = pyo.ConcreteModel()
    m.time_block = fo.TimeBlock(
        start_date="2025-01-01T22:00",
        end_date="2025-01-02T02:00",
        time_step=1 * pyunits.hr,
    )
    block = add_trigger(m, name="clock", signal=signal, start=2)
    read = [pyo.value(x) for x in block.signal.values()]
    assert read == pytest.approx(list(hours), abs=0.02)

    with pytest.raises(FlexConfigError, match="initial="):
        add_trigger(m, name="other", signal=signal, start=2, initial=0.0)


@pytest.mark.unit
def test_without_a_stop_it_is_on_only_while_the_start_condition_holds():
    m = pump_and_tank(3)
    block = add_trigger(m, name="low", signal="plant.tank.level", start=0.3)

    for level, expected in ((0.2, 1), (0.4, 0)):
        for before in (0, 1):
            allowed = [
                on
                for on in (0, 1)
                for start in (0, 1)
                for stop in (0, 1)
                if feasible(
                    block, 1, level=level, start=start, stop=stop, on=on, before=before
                )
            ]
            assert allowed == [expected]

    fix_triggers(m, {"low": {"start": 0.35}})
    assert trigger_levels(m) == {"low": {"start": 0.35, "stop": 0.35}}
    options = m._flex_extensions[-1]["options"]
    assert (options["start"], options["stop"]) == (0.35, None)
