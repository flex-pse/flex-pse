"""The peak already set this billing period, in the objective and in the bill."""

import json

import numpy as np
import pandas as pd
import pyomo.environ as pyo
import pytest
from pyomo.environ import units as pyunits

import flexops as fo
from flexcore.exceptions import FlexConfigError, FlexDataError
from flexops.core.emit import model_differences
from flexops.costing import currency_units
from flexops.tests.fixtures.utility_units import add_grid

START = pd.Timestamp("2026-07-08")
NEEDED = 1000.0  # kWh to buy over the day, at most 100 kW


def charge(name, kind, rate, hours=(0, 24), assessed="monthly", limit=0):
    """Return one EECO rate row."""
    return {
        "utility": "electric",
        "type": kind,
        "name": name,
        "assessed": assessed,
        "month_start": 1,
        "month_end": 12,
        "weekday_start": 0,
        "weekday_end": 6,
        "hour_start": hours[0],
        "hour_end": hours[1],
        "basic_charge_limit (metric)": limit,
        "charge (metric)": rate,
        "units": "$/kW" if kind == "demand" else "$/kWh",
    }


ENERGY = [
    charge("off", "energy", 0.10, (0, 16), ""),
    charge("peak", "energy", 0.45, (16, 21), ""),
    charge("night", "energy", 0.10, (21, 24), ""),
]
ALL_HOURS = charge("all", "demand", 20.0)


def plant(*demand, start=START, days=1, track=True, **costing):
    """Return a model that must buy ``NEEDED`` kWh and may choose when."""
    costing.setdefault("tariff", None)
    if costing["tariff"] is None and "energy_prices" not in costing:
        rows = pd.DataFrame([*ENERGY, *(demand or [ALL_HOURS])])
        rows = rows.rename(columns=lambda c: c.replace(" (metric)", ""))
        costing["tariff"] = rows
    m = pyo.ConcreteModel()
    m.time_block = fo.TimeBlock(
        start_date=start.isoformat(),
        end_date=(start + pd.Timedelta(days=days)).isoformat(),
        time_step=1 * pyunits.hr,
    )
    m.properties = fo.SimpleAqueousFlow()
    costing.setdefault("prorate_monthly_charges", False)
    m.costing = fo.FlexCosting(
        time_block=m.time_block, track_previous_demand=track, **costing
    )
    m.site = fo.PlantBlock(time_block=m.time_block)
    m.site.pump = fo.Pump(property_package=m.properties)
    add_grid(m.site)
    m.costing.cost_process()
    power = m.site.pump.power_electrical
    m.cap = pyo.Constraint(
        m.time_block.time_index, rule=lambda _, t: power[t] <= 100 * pyunits.kW
    )
    m.need = pyo.Constraint(expr=sum(power.values()) == NEEDED * pyunits.kW)
    m.objective = pyo.Objective(expr=m.costing.aggregate_operating_cost)
    return m


def solve(m):
    """Solve and return the objective and the highest power bought."""
    from flexcore.solvers import get_solver

    get_solver(model=m, prefer="highs").solve(m)
    bought = [pyo.value(p) for p in m.costing.aggregate_electrical_power.values()]
    return pyo.value(m.objective), max(bought)


def hourly(kw, start="2026-07-01", days=7, hours=range(24)):
    """Return hourly power: ``kw`` in the given hours, 0 in the others."""
    index = pd.date_range(start, periods=24 * days, freq="h")
    return pd.Series(np.where(index.hour.isin(list(hours)), float(kw), 0.0), index)


@pytest.mark.component
@pytest.mark.needs_highs
def test_only_power_above_the_earlier_peak_is_charged():
    """The same model, updated in place, plans up to each earlier peak for free."""
    m = plant()
    for earlier, cost, peak in [
        (None, 1006.25, 1000 / 24),  # flat: 41.7 kW x $20, plus energy
        (50.0, 117.50, 50.0),
        (80.0, 100.00, 80.0),  # all of it off-peak: no demand charge
        (None, 1006.25, 1000 / 24),  # a new billing period
    ]:
        m.costing.set_previous_demand(None if earlier is None else hourly(earlier))
        found, bought = solve(m)
        assert found == pytest.approx(cost, abs=0.01)
        assert bought == pytest.approx(peak, abs=0.01)


@pytest.mark.component
@pytest.mark.needs_highs
@pytest.mark.parametrize("prorate", [False, True])
@pytest.mark.parametrize("earlier", [0.0, 30.0, 80.0])
def test_the_bill_agrees_with_the_objective(prorate, earlier):
    """report_cost uses the same earlier peak the objective did."""
    m = plant(prorate_monthly_charges=prorate)
    m.costing.set_previous_demand(hourly(earlier))
    cost, _ = solve(m)
    assert m.costing.report_cost(m).total == pytest.approx(cost, abs=1e-4)


@pytest.mark.component
@pytest.mark.needs_highs
def test_the_extra_cost_is_the_difference_between_two_whole_bills():
    """Earlier peak plus this horizon costs what the longer period costs whole."""
    from flexops.costing import evaluate_cost

    m = plant()
    m.costing.set_previous_demand(hourly(30.0))
    cost, _ = solve(m)
    planned = [pyo.value(p) for p in m.costing.aggregate_electrical_power.values()]
    past = hourly(30.0)
    whole = pd.concat([past, pd.Series(planned, m.time_block.datetime_index)])

    def bill(power):
        return evaluate_cost(
            power.to_numpy(),
            m.costing._tariff,
            1.0,
            time_index=power.index,
            prorate=False,
        )

    assert bill(whole) - bill(past) == pytest.approx(cost, abs=1e-4)


@pytest.mark.unit
def test_a_peak_counts_only_in_the_hours_of_its_charge():
    """A night peak says nothing about an evening demand charge."""
    m = plant(ALL_HOURS, charge("evening", "demand", 5.0, (16, 21)))
    m.costing.set_previous_demand(hourly(80.0, hours=[3]))
    peaks = {
        key.split("_")[2]: pyo.value(var)
        for key, var in m.costing.opex.previous_demand.items()
    }
    assert peaks == {"all": 80.0, "evening": 0.0}


@pytest.mark.unit
def test_a_daily_charge_starts_each_day_from_zero():
    """Earlier days are billed already, so their peaks give nothing away."""
    m = plant(charge("day", "demand", 1.0, assessed="daily"), ALL_HOURS, days=2)
    m.costing.set_previous_demand(hourly(80.0))
    peaks = {key: pyo.value(var) for key, var in m.costing.opex.previous_demand.items()}
    assert [v for k, v in peaks.items() if "daily" in k] == [0.0, 0.0]
    assert [v for k, v in peaks.items() if "monthly" in k] == [80.0]


@pytest.mark.unit
def test_a_daily_charge_needs_a_horizon_from_midnight():
    """EECO 0.5.0 counts days from the first timestep, not from midnight."""
    daily = charge("day", "demand", 1.0, assessed="daily")
    with pytest.raises(FlexConfigError, match="from midnight"):
        plant(daily, start=START + pd.Timedelta(hours=12))


@pytest.mark.unit
def test_it_is_an_initial_state_and_off_by_default():
    """A scheduler finds it with the other initial states; nothing is added unasked."""
    m = plant()
    assert m.costing.opex.previous_demand in m.time_block.initial_state_params
    assert all(
        v.fixed and v.value == 0 for v in m.costing.opex.previous_demand.values()
    )
    off = plant(track=False)
    assert off.costing.find_component("opex.previous_demand") is None
    assert off.time_block.initial_state_params == ()


@pytest.mark.unit
def test_exported_power_is_not_an_earlier_peak():
    """Net power below zero counts as a peak of zero."""
    m = plant()
    m.costing.set_previous_demand(hourly(-40.0))
    assert [pyo.value(v) for v in m.costing.opex.previous_demand.values()] == [0.0]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("measured", "words"),
    [
        (hourly(80.0, days=8), "before the horizon"),
        (hourly(80.0).drop(pd.Timestamp("2026-07-03 05:00")), "even time step"),
        (hourly(80.0).where(lambda s: s.index.hour != 5), "missing values"),
        (hourly(80.0).iloc[::-1], "even time step"),
        (hourly(80.0).tz_localize("UTC"), "tz-aware|timezone"),
    ],
)
def test_measurements_that_could_hide_a_peak_are_refused(measured, words):
    """A gap, a wrong order or an overlap would give a wrong peak."""
    m = plant()
    with pytest.raises(FlexDataError, match=words):
        m.costing.set_previous_demand(measured)


@pytest.mark.unit
def test_a_tiered_demand_charge_is_refused():
    """EECO 0.5.0 bills it too low above an earlier peak."""
    with pytest.raises(FlexConfigError, match="tiered demand charge"):
        plant(ALL_HOURS, charge("all", "demand", 30.0, limit=50))


@pytest.mark.unit
def test_electricity_without_a_demand_charge_is_refused():
    """The option would do nothing, so say so."""
    price = {"electrical": 0.1 * currency_units("USD") / pyunits.kWh}
    with pytest.raises(FlexConfigError, match="no tariff bills"):
        plant(energy_prices=price)


@pytest.mark.unit
def test_a_tariff_without_a_demand_charge_is_refused():
    """An energy-only tariff has no peak to track."""
    with pytest.raises(FlexConfigError, match="no electric demand"):
        plant(charge("extra", "energy", 0.01, assessed=""))


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_carry_passed_to_the_report_wins_over_the_tracked_peak():
    """An explicit prev_demand_dict replaces the peaks the model holds."""
    m = plant()
    m.costing.set_previous_demand(hourly(80.0))
    solve(m)
    tracked = m.costing.report_cost(m).total
    zero = {key: {"demand": 0.0, "cost": 0.0} for key in m.costing._carried_demand()}
    alone = m.costing.report_cost(m, prev_demand_dict=zero).total
    assert alone - tracked == pytest.approx(80.0 * 20.0, abs=0.01)


@pytest.mark.unit
def test_setting_it_needs_the_option():
    """The error names the option to turn on."""
    m = plant(track=False)
    with pytest.raises(FlexConfigError, match="track_previous_demand=True"):
        m.costing.set_previous_demand(None)


@pytest.mark.unit
def test_the_option_and_the_peak_survive_a_spec(tmp_path):
    """emit_model writes both, and a rebuild has the same peak."""
    path = tmp_path / "tariff.json"
    path.write_text(json.dumps({"tariff_data": [*ENERGY, ALL_HOURS]}))
    m = pyo.ConcreteModel(name="spec")
    m.time_block = fo.TimeBlock(
        start_date="2026-07-08", end_date="2026-07-09", time_step=1 * pyunits.hr
    )
    m.properties = fo.SimpleAqueousFlow()
    m.costing = fo.FlexCosting(
        time_block=m.time_block, tariff_file=str(path), track_previous_demand=True
    )
    m.site = fo.PlantBlock(time_block=m.time_block)
    m.site.pump = fo.Pump(property_package=m.properties)
    add_grid(m.site)
    m.costing.cost_process()
    m.objective = pyo.Objective(expr=m.costing.aggregate_operating_cost)
    m.costing.set_previous_demand(hourly(80.0))
    rebuilt = fo.build_model(fo.emit_model(m))
    assert not model_differences(m, rebuilt)
    peaks = [pyo.value(v) for v in rebuilt.costing.opex.previous_demand.values()]
    assert peaks == [80.0]
