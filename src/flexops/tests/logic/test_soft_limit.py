"""Soft-limit tests: what may be softened, what it costs, and what is reported."""

import pyomo.environ as pyo
import pytest
from pyomo.environ import units as pyunits
from pyomo.opt import assert_optimal_termination
from pyomo.util.check_units import assert_units_consistent

from flexcore.exceptions import FlexConfigError
from flexcore.solvers import get_solver
from flexops.costing import currency_units
from flexops.logic import add_soft_limit, report_soft_limits
from flexops.testing import dummy_time_block

KW = pyunits.kW
PRICES = [1.0, 1.0, 5.0, 5.0]


def small_model(sense=pyo.minimize):
    """Four 15-minute steps: ``x`` is at least 4 kW, and dear in the last two."""
    m = dummy_time_block(4)
    time = m.time_block.time_index
    usd = currency_units("USD")
    m.x = pyo.Var(time, bounds=(4, 10), initialize=4, units=KW)
    m.y = pyo.Var(time, domain=pyo.NonNegativeReals, initialize=0, units=KW)
    m.on = pyo.Var(time, domain=pyo.Binary, initialize=0)
    m.cap = pyo.Constraint(time, rule=lambda b, t: b.x[t] + b.y[t] <= 9 * KW)
    m.balance = pyo.Constraint(time, rule=lambda b, t: b.y[t] == 0 * KW)
    sign = 1 if sense == pyo.minimize else -1
    m.bill = pyo.Expression(
        expr=sum(
            PRICES[t] * usd / pyunits.kWh * m.x[t] * 0.25 * pyunits.hr for t in time
        )
    )
    m.objective = pyo.Objective(expr=sign * m.bill, sense=sense)
    return m


def set_x(m, *values):
    """Set ``x`` at each step, whatever its bounds."""
    for t, value in enumerate(values):
        m.x[t].set_value(value, skip_validation=True)


@pytest.mark.unit
def test_the_limit_moves_by_the_largest_violation_and_no_further():
    m = small_model()
    add_soft_limit(m.x, max_violation=1.5, cost=3, side="lower")

    assert [m.x[t].bounds for t in m.x] == [(2.5, 10)] * 4
    slack = m.soft_limits.limit["x"].lower_slack
    assert [slack[t].bounds for t in slack] == [(0, 1.5)] * 4


@pytest.mark.unit
def test_both_sides_are_soft_by_default():
    m = small_model()
    add_soft_limit(m.x, max_violation=1, cost=3)

    assert m.x[0].bounds == (3, 11)


@pytest.mark.unit
def test_a_lower_bound_of_zero_stays_hard():
    m = small_model()
    m.y.setub(5)
    add_soft_limit(m.y, max_violation=1, cost=3)

    assert m.y[0].bounds == (0, 6)


@pytest.mark.unit
def test_a_bound_that_is_a_mutable_param_stays_live():
    m = small_model()
    m.floor = pyo.Param(initialize=4, mutable=True, units=KW)
    m.x.setlb(m.floor)
    add_soft_limit(m.x, max_violation=1, cost=3, side="lower")
    m.floor.set_value(6)
    set_x(m, 6, 6, 6, 5.5)

    assert m.x[0].lb == 5
    assert report_soft_limits(m)[0].steps == pytest.approx({3: 0.5})


@pytest.mark.unit
def test_a_softened_constraint_is_replaced_and_kept_on_the_model():
    m = small_model()
    add_soft_limit(m.cap, max_violation=2, cost=3)
    set_x(m, 9, 10, 9, 9)

    assert not any(m.cap[t].active for t in m.cap)
    assert report_soft_limits(m)[0].steps == pytest.approx({1: 1.0})


@pytest.mark.unit
def test_units_are_consistent():
    m = small_model()
    add_soft_limit(m.x, max_violation=1, cost=3)
    add_soft_limit(m.cap, max_violation=1, cost=3)

    assert_units_consistent(m.soft_limits)
    assert_units_consistent(m.objective)


@pytest.mark.unit
@pytest.mark.parametrize("sense", [pyo.minimize, pyo.maximize])
def test_breaking_a_limit_always_makes_the_objective_worse(sense):
    m = small_model(sense)
    before = pyo.value(m.objective)
    add_soft_limit(m.x, max_violation=1, cost=3, side="lower")
    add_soft_limit(m.cap, max_violation=1, cost=8)
    m.soft_limits.limit["x"].lower_slack[2].set_value(1)
    m.soft_limits.limit["cap"].upper_slack[0].set_value(0.5)

    worse = 3 * 1 * 0.25 + 8 * 0.5 * 0.25
    sign = 1 if sense == pyo.minimize else -1
    assert pyo.value(m.objective) == pytest.approx(before + sign * worse)


@pytest.mark.unit
def test_the_report_measures_against_the_original_limit_not_the_slack():
    m = small_model()
    add_soft_limit(m.x, max_violation=2, cost=3, side="lower")
    set_x(m, 4, 5, 3, 2.5)
    # A solver may stop with a slack larger than the break.
    m.soft_limits.limit["x"].lower_slack[1].set_value(2)

    (use,) = report_soft_limits(m)
    assert use.target == "x"
    assert use.steps == pytest.approx({2: 1.0, 3: 1.5})
    assert use.largest == pytest.approx(1.5)
    assert use.total == pytest.approx(2.5 * 0.25)
    assert use.hours == pytest.approx(0.5)
    assert use.price == pytest.approx(3 * 2.5 * 0.25)


@pytest.mark.unit
def test_a_kept_limit_is_reported_as_unbroken_and_no_limits_as_nothing():
    m = small_model()
    assert report_soft_limits(m) == []
    add_soft_limit(m.x, max_violation=2, cost=3)

    (use,) = report_soft_limits(m)
    assert (use.largest, use.total, use.hours, use.price, use.steps) == (0, 0, 0, 0, {})


@pytest.mark.unit
def test_a_clone_reports_its_own_values():
    m = small_model()
    add_soft_limit(m.x, max_violation=2, cost=3, side="lower")
    other = m.clone()
    set_x(other, 3, 4, 4, 4)

    assert report_soft_limits(other)[0].steps == pytest.approx({0: 1.0})
    assert report_soft_limits(m)[0].steps == {}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("pick", "message"),
    [
        (lambda m: m.balance, "equality"),
        (lambda m: m.on, "nothing to soften"),
        (lambda m: m.y, "nothing to soften"),
        (lambda m: m.x[2], "one step"),
        (lambda m: m.bill, "variable or an inequality"),
        (lambda m: m.scalar, "time"),
    ],
    ids=["equality", "binary", "zero bound", "one step", "expression", "no time"],
)
def test_what_cannot_be_soft_is_refused_and_changes_nothing(pick, message):
    m = small_model()
    m.scalar = pyo.Var(bounds=(1, 2), units=KW)

    with pytest.raises(FlexConfigError, match=message):
        add_soft_limit(pick(m), max_violation=1, cost=3)
    assert report_soft_limits(m) == []
    assert "_flex_logic" not in m.__dict__


@pytest.mark.unit
@pytest.mark.parametrize(
    "fields",
    [
        {"max_violation": 0, "cost": 3},
        {"max_violation": 1, "cost": 0},
        {"max_violation": float("inf"), "cost": 3},
        {"max_violation": 1, "cost": 3, "side": "left"},
    ],
)
def test_a_bad_setting_is_refused(fields):
    with pytest.raises(FlexConfigError):
        add_soft_limit(small_model().x, **fields)


@pytest.mark.unit
def test_the_same_limit_cannot_be_softened_twice():
    m = small_model()
    add_soft_limit(m.x, max_violation=1, cost=3)

    with pytest.raises(FlexConfigError, match="already soft"):
        add_soft_limit(m.x, max_violation=1, cost=3)


@pytest.mark.unit
def test_a_model_with_no_objective_is_refused_before_anything_changes():
    m = small_model()
    m.objective.deactivate()

    with pytest.raises(FlexConfigError, match="one active objective"):
        add_soft_limit(m.x, max_violation=1, cost=3)
    assert m.x[0].bounds == (4, 10)


@pytest.mark.component
@pytest.mark.needs_highs
@pytest.mark.parametrize(
    ("cost", "expected", "objective"),
    [(3, [4, 4, 3, 3], 11.0), (6, [4, 4, 4, 4], 12.0)],
    ids=["cheaper to break", "dearer to break"],
)
def test_the_optimizer_breaks_a_limit_only_when_it_pays(cost, expected, objective):
    """x costs 5 in the last two steps, so a price of 3 is worth paying."""
    m = small_model()
    add_soft_limit(m.x, max_violation=1, cost=cost, side="lower")

    assert_optimal_termination(get_solver(m, prefer="highs").solve(m))

    assert [pyo.value(m.x[t]) for t in m.x] == pytest.approx(expected)
    assert pyo.value(m.objective) == pytest.approx(objective)
    bill = sum(p * x * 0.25 for p, x in zip(PRICES, expected, strict=True))
    assert pyo.value(m.bill) == pytest.approx(bill)
