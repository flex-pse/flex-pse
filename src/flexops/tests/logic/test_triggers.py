"""add_trigger: its equations, its checks, and changing its levels."""

import pyomo.environ as pyo
import pytest
from pyomo.environ import units as pyunits

import flexops as fo
from flexcore.exceptions import FlexConfigError
from flexcore.solvers import ProblemClass, classify
from flexops.logic import (
    add_control,
    add_trigger,
    control_levels,
    fix_levels,
    free_levels,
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
    for con in block.component_objects(pyo.Constraint, active=True, descend_into=False):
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
@pytest.mark.parametrize("direction", ["less_than", "greater_than"])
@pytest.mark.parametrize("level", [0.0, 0.2, 0.299, 0.3, 0.301, 0.5, 1.0])
def test_with_a_free_level_exactly_one_flag_value_is_feasible(level, direction):
    """The disjunction holds for any level the solver picks, and never in a tie."""
    m = pump_and_tank(3)
    m.goal = pyo.Objective(expr=0.0)
    block = add_trigger(
        m, name="t", signal="plant.tank.level", start=0.5, start_direction=direction
    )
    free_levels(m, ["t"])
    block.start.set_value(0.3)
    block.stop.set_value(0.3)

    allowed = [
        (start, stop)
        for start in (0, 1)
        for stop in (0, 1)
        if any(
            feasible(block, 1, level=level, start=start, stop=stop, on=on, before=0)
            for on in (0, 1)
        )
    ]

    if abs(level - 0.3) < 0.002:
        assert allowed == []
    else:
        past = int(level < 0.3) if direction == "less_than" else int(level > 0.3)
        assert allowed == [(past, 1 - past)]


@pytest.mark.unit
def test_bands_are_used_while_fixed_and_big_m_while_free():
    """The model stays linear, and freeing one trigger leaves the other's rows."""
    m = pump_and_tank(3)
    m.goal = pyo.Objective(expr=0.0)
    tank = add_trigger(m, **TANK)
    low = add_trigger(m, name="low", signal="plant.tank.level", start=0.2)

    def rows(block):
        return block.band_top.active, block.past_start_reached.active

    assert rows(tank) == rows(low) == (True, False)
    free_levels(m, ["tank.start"])
    assert (rows(tank), rows(low)) == ((False, True), (True, False))
    assert classify(m) is ProblemClass.MILP
    fix_levels(m, {"tank.start": 0.4})
    assert rows(tank) == (True, False)
    assert classify(m) is ProblemClass.MILP


@pytest.mark.unit
def test_bands_bound_a_relaxed_flag_more_tightly_than_big_m():
    """At 0.5, between 0.3 and 0.8, big-M lets past_start reach 0.8; the bands, 0.6."""
    m = pump_and_tank(3)
    block = add_trigger(m, **TANK)
    m.plant.tank.level[0].set_value(0.5)
    block.past_start[1].set_value(0.7)
    block.past_stop[1].set_value(0.0)

    assert pyo.value(block.past_start_reached[1].expr)
    assert not pyo.value(block.band_top[1].expr)


def two_triggers_and_a_set_point():
    """Return a model with levels of each kind, and an objective."""
    m = pump_and_tank(3)
    add_trigger(m, **TANK)
    add_trigger(m, name="late", signal="hour_of_day", start=16)
    add_control(m, target="plant.pump.flow_in", when="tank", set_point=40.0)
    m.goal = pyo.Objective(expr=sum(m.plant.pump.flow_in.values()))
    return m


@pytest.mark.unit
@pytest.mark.parametrize(
    ("paths", "freed"),
    [
        (["tank.start"], {"tank.start"}),
        ("tank.stop", {"tank.stop"}),
        (["tank"], {"tank.start", "tank.stop"}),
        (["late"], {"late.start"}),
        (
            ["plant.pump.flow_in.set_point", "tank.start"],
            {"plant.pump.flow_in.set_point", "tank.start"},
        ),
    ],
)
def test_only_the_named_levels_are_freed(paths, freed):
    m = two_triggers_and_a_set_point()
    logic = m.trigger_logic
    flow = logic.controls.plant_pump_flow_in
    levels = {
        "tank.start": logic.triggers.tank.start,
        "tank.stop": logic.triggers.tank.stop,
        "late.start": logic.triggers.late.start,
        "plant.pump.flow_in.set_point": flow.set_point,
        "plant.pump.flow_in.off_set_point": flow.off_set_point,
    }
    assert set(control_levels(m)) == set(levels)
    assert all(var.fixed for var in levels.values())
    original = m.goal.expr

    free_levels(m, paths)
    assert {path for path, var in levels.items() if not var.fixed} == freed
    margins = logic.triggers.tank.margin
    assert (pyo.value(margins["start"]) > 0) == ("tank.start" in freed)
    assert (pyo.value(margins["stop"]) > 0) == ("tank.stop" in freed)

    fix_levels(m)
    assert all(var.fixed for var in levels.values())
    assert pyo.value(margins["start"]) == pyo.value(margins["stop"]) == 0
    assert m.goal.expr is original


@pytest.mark.unit
@pytest.mark.parametrize("sense", [pyo.minimize, pyo.maximize])
def test_the_penalty_pulls_greater_levels_up_and_less_levels_down(sense):
    m = pump_and_tank(3)
    block = add_trigger(m, **TANK)
    m.goal = pyo.Objective(expr=0.0, sense=sense)
    free_levels(m, ["tank.start"], penalty=1.0)
    free_levels(m, ["tank.stop"], penalty=1.0)

    assert pyo.value(m.goal) * sense == pytest.approx(0.3 + (1 - 0.8))
    block.start.set_value(0.0)
    block.stop.set_value(1.0)
    assert pyo.value(m.goal) == pytest.approx(0.0)


@pytest.mark.unit
def test_new_levels_are_set_by_path_and_checked():
    m = two_triggers_and_a_set_point()
    fix_levels(m, {"tank.start": 0.4, "plant.pump.flow_in.set_point": 30.0})
    levels = control_levels(m)
    assert levels["tank.start"] == 0.4 and levels["tank.stop"] == 0.8
    assert levels["plant.pump.flow_in.set_point"] == 30.0

    with pytest.raises(FlexConfigError, match="No level named"):
        fix_levels(m, {"tnak.start": 0.4})
    with pytest.raises(FlexConfigError, match="other way round"):
        fix_levels(m, {"tank.start": 0.9})
    with pytest.raises(FlexConfigError, match="outside its range"):
        fix_levels(m, {"tank.start": -1.0})
    assert control_levels(m) == levels


@pytest.mark.unit
def test_freeing_needs_a_known_level_and_one_objective():
    m = pump_and_tank(3)
    with pytest.raises(FlexConfigError, match="No level named"):
        free_levels(m, ["tank"])
    add_trigger(m, **TANK)
    with pytest.raises(FlexConfigError, match="one active objective"):
        free_levels(m, ["tank"])
    assert m.trigger_logic.triggers.tank.start.fixed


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

    fix_levels(m, {"low": 0.35})
    assert control_levels(m) == {"low.start": 0.35}
    assert pyo.value(block.stop) == 0.35
    options = m._flex_extensions[-1]["options"]
    assert (options["start"], options["stop"]) == (0.35, None)
