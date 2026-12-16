"""Tests for AluminumSmelter: a potline with bounds on its bath temperature."""

import pyomo.environ as pyo
import pytest
from pyomo.environ import units as pyunits
from pyomo.opt import assert_optimal_termination

from flexcore import nomenclature as nm
from flexcore.exceptions import FlexConfigError
from flexcore.solvers import ProblemClass, classify, get_solver
from flexops import BoundaryKind, FlexCosting, PlantBlock, TimeBlock
from flexops.core.registration import iter_io_registry
from flexops.costing import currency_units
from flexops.surrogates import MultilinearSurrogate, surrogate_from_spec
from flexops.testing import UnitModelTestHarness, dummy_time_block
from flexops.tests.fixtures.utility_units import add_grid
from flexops.unit_models import AluminumSmelter
from flexops.unit_models.metals import aluminum_smelter as corr

_C = 273.15  # K at 0 degC

# One cell at 475 kA, 5 % below rated: hand calculation of the worked example in
# docs/explanation/aluminum_smelter_model.md.
_POWER_475_KW = 1831.5  # 2.16 * 475 + 2 * 3.58e-3 * 500 * 475 - 3.58e-3 * 500**2
_ALUMINUM_475_KG_PER_H = 148.2308003274


def _solve(model):
    """Solve with HiGHS, as the other unit tests do, whatever else is installed."""
    return get_solver(model=model, prefer="highs").solve(model)


def _time_model(hours: float, step_minutes: float) -> pyo.ConcreteModel:
    """A model with only a TimeBlock of ``hours`` at ``step_minutes``."""
    m = pyo.ConcreteModel()
    end = pyo.value(hours) * 60
    m.time_block = TimeBlock(
        start_date="2025-01-01",
        end_date=(
            f"2025-01-01T{int(end // 60):02d}:{int(end % 60):02d}"
            if end < 24 * 60
            else "2025-01-02"
        ),
        time_step=step_minutes * pyunits.min,
    )
    return m


def _smelter(fidelity="etp", n=3, **options):
    """A smelter on a ``n``-point, 15-minute model."""
    m = dummy_time_block(n)
    m.unit = AluminumSmelter(fidelity=fidelity, **options)
    return m, m.unit


def _fix_current(unit, value):
    """Fix the current in every step; ``value`` is a number or a per-step list."""
    for t in unit.current:
        unit.current[t].fix(value[t] if isinstance(value, (list, tuple)) else value)


class TestAluminumSmelterLinear(UnitModelTestHarness):
    """475 kA in every cell, 15-minute steps: power and metal at hand-calculated values.

    The power drop of 143.5 kW below the rated 1975 kW cools the bath by
    gain * 143.5 = 9.27 K and holds it there, because the Linear model has no
    heat loss.
    """

    expected_dof = 0
    expected_solution = {
        **{f"power_electrical[{t}]": _POWER_475_KW for t in range(3)},
        **{f"production_aluminum[{t}]": _ALUMINUM_475_KG_PER_H for t in range(3)},
        **{f"bath_temperature[{t}]": 966 + _C - 9.2718892686 for t in range(3)},
    }
    solution_rtol = 1e-6

    def configure(self):
        m, _ = _smelter("linear")
        _fix_current(m.unit, 475.0)
        return m, m.unit


class TestAluminumSmelterEtp(UnitModelTestHarness):
    """475 kA, ETP: the bath cools toward a lower equilibrium under backward Euler.

    The expected temperatures come from the closed-form recurrence, in degC, with
    k = dt / C = 900 s / 55.7168 MJ/K = 0.0161531 K/kW, G = 1.0219369 kW/K, power
    1831.5 kW, process heat 978.3 kW and sum g_i T_ref = 42.0 kW:
    ``T[t] = (T[t-1] + k * (1831.5 - 978.3 + 42.0)) / (1 + k * G)`` from 966 degC.
    With these rounded constants it gives 964.5382, 963.1001 and 961.6854 degC,
    within 3e-4 K of the values below.
    """

    expected_dof = 0
    expected_solution = {
        **{f"power_electrical[{t}]": _POWER_475_KW for t in range(3)},
        "bath_temperature[0]": 964.5379013855226 + _C,
        "bath_temperature[1]": 963.0995463678343 + _C,
        "bath_temperature[2]": 961.6845493652905 + _C,
    }
    solution_rtol = 1e-6

    def configure(self):
        m, _ = _smelter("etp")
        _fix_current(m.unit, 475.0)
        return m, m.unit


# -- structure ---------------------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize("fidelity", ["linear", "etp"])
def test_the_unit_is_a_linear_program(fidelity):
    """Both fidelities classify as LP: no binaries and no nonlinear terms."""
    m, _ = _smelter(fidelity)
    m.objective = pyo.Objective(expr=sum(m.unit.power_electrical[t] for t in range(3)))
    assert classify(m) is ProblemClass.LP


@pytest.mark.unit
def test_default_fidelity_is_etp():
    """ETP is the default: LINEAR freezes the cell out when replayed (model page)."""
    m = dummy_time_block(3)
    m.unit = AluminumSmelter()
    assert m.unit.config.fidelity == "etp"
    assert hasattr(m.unit, "bath_gas_resistance")
    assert not hasattr(m.unit, "linear_response_time")


@pytest.mark.unit
def test_unit_has_no_status_and_no_ports():
    """The cell is modulated, never switched off, and carries no fluid streams."""
    m, unit = _smelter("etp")
    assert unit.allows_status_element is False
    assert not hasattr(unit, "status")
    assert list(unit.component_objects(pyo.Block, descend_into=False)) == []
    assert not hasattr(m.unit, "inlet")


@pytest.mark.unit
@pytest.mark.parametrize("fidelity", ["linear", "etp"])
def test_power_alumina_and_aluminum_are_registered(fidelity):
    """Power, the two boundary flows and the swappable relations are registered."""
    _, unit = _smelter(fidelity)
    registry = unit._io_registry
    assert [(r.name, r.kind) for r in registry.power] == [
        (nm.POWER_ELECTRICAL, nm.PowerKind.ELECTRICAL)
    ]
    assert {(r.name, r.resource, r.kind) for r in registry.boundary} == {
        ("alumina_feed", "alumina", BoundaryKind.FEED),
        ("production_aluminum", "aluminum", BoundaryKind.PRODUCT),
    }
    # LINEAR takes its pre-horizon power from the power law itself, so only ETP
    # may swap it.
    swappable = {"faradaic_relation_aluminum"}
    if fidelity == "etp":
        swappable.add("power_electrical_relation")
    assert {r.name for r in registry.relations} == swappable
    # Unlike Electrolyzer, no relation may be relaxed: the bath balance reads both
    # power_electrical and production_aluminum, so a relaxed relation would be useful
    # to the solver and unphysical.
    assert all(record.relax is None for record in registry.relations)
    # The alumina balance is stoichiometry, not a closure: it is never swappable.
    assert not hasattr(unit, "alumina_feed_relation")
    assert hasattr(unit, "alumina_feed_balance")
    inputs = [r.name for r in registry.io_variables if r.role == "input"]
    outputs = {r.name for r in registry.io_variables if r.role == "output"}
    assert inputs == ["current"]
    assert outputs == {
        "power_electrical",
        "bath_temperature",
        "production_aluminum",
        "alumina_feed",
    }


@pytest.mark.unit
def test_boundary_flows_reach_the_plant_totals():
    """A plant sums the smelter's alumina feed and aluminum into its totals."""
    m = dummy_time_block(3)
    m.plant = PlantBlock(time_block=m.time_block)
    m.plant.smelter = AluminumSmelter(n_cells=10)
    m.plant._build_aggregates()
    assert ("alumina", 0) in m.plant.total_feed
    assert ("aluminum", 0) in m.plant.total_product


@pytest.mark.unit
@pytest.mark.parametrize("fidelity", ["linear", "etp"])
def test_initial_states_are_fixed_vars_registered_for_rolling_horizon(fidelity):
    """The initial bath temperature (and, for Linear, current) are fixed scalar Vars."""
    m, unit = _smelter(fidelity)
    states = [id(state) for state in m.time_block._initial_state_params]
    assert id(unit.initial_bath_temperature) in states
    assert unit.initial_bath_temperature.fixed
    assert pyo.value(unit.initial_bath_temperature) == pytest.approx(966 + _C)
    assert hasattr(unit, "initial_current") == (fidelity == "linear")
    if fidelity == "linear":
        assert id(unit.initial_current) in states
        assert unit.initial_current.fixed
        assert pyo.value(unit.initial_current) == pytest.approx(500.0)


@pytest.mark.unit
def test_regressable_parameters_are_the_identifiable_ones():
    """One regressable parameter per combination that the balance can identify.

    ETP depends on the resistances only through the top conductance and the sum of
    the side and bottom conductances, and on the masses only through C = m_E c_E +
    m_M c_M, so the other resistances and the split of C are not regressable.
    """
    _, unit = _smelter("etp")
    records = {r.name: r for r in unit._io_registry.parameters}
    regressable = {name for name, r in records.items() if r.regressable}
    assert regressable == {
        "cell_emf",
        "cell_voltage_slope",
        "faradaic_efficiency_aluminum",
        "bath_gas_resistance",
        "ledge_resistance_intercept",
        "metal_heat_capacity",
    }
    for name in records:
        assert getattr(unit, name).fixed

    _, linear = _smelter("linear")
    linear_regressable = {
        r.name for r in linear._io_registry.parameters if r.regressable
    }
    # Linear depends only on linear_response_time / C: one of the two is fitted.
    assert linear_regressable == {
        "cell_emf",
        "cell_voltage_slope",
        "faradaic_efficiency_aluminum",
        "linear_response_time",
    }


@pytest.mark.unit
def test_temperature_and_current_ranges_are_variable_bounds():
    """The unit owns its limits as Var bounds, not as constraints."""
    _, unit = _smelter("linear")
    assert unit.current[0].bounds == pytest.approx((350.0, 550.0))
    assert unit.bath_temperature[0].bounds == pytest.approx((950 + _C, 970 + _C))


@pytest.mark.unit
def test_options_move_the_bounds_and_the_power_law():
    """A different rating changes the current bounds and the Taylor expansion."""
    _, unit = _smelter(
        "linear",
        rated_current=400 * pyunits.kA,
        min_current_fraction=0.5,
        max_current_fraction=1.2,
        min_bath_temperature=(955 + _C) * pyunits.K,
        max_bath_temperature=(965 + _C) * pyunits.K,
        initial_bath_temperature=(960 + _C) * pyunits.K,
        n_cells=2,
    )
    assert unit.current[0].bounds == pytest.approx((200.0, 480.0))
    assert unit.bath_temperature[0].bounds == pytest.approx((955 + _C, 965 + _C))
    unit.current[0].set_value(400.0)
    # Two cells at 400 kA: (2.16 + 3.58e-3 * 400) * 400 kW each.
    unit.power_electrical[0].set_value(2 * (2.16 + 3.58e-3 * 400) * 400)
    assert pyo.value(unit.power_electrical_relation[0].body) == pytest.approx(0.0)


@pytest.mark.unit
def test_power_relation_is_exact_at_the_rated_current():
    """The Taylor expansion touches the exact cell power at the rated current."""
    _, unit = _smelter("linear")
    unit.current[0].set_value(500.0)
    rated_kw = (2.16 + 3.58e-3 * 500) * 500
    unit.power_electrical[0].set_value(rated_kw)
    assert pyo.value(unit.power_electrical_relation[0].body) == pytest.approx(0.0)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("current_ka", "relative_error"), [(350.0, 0.0674), (550.0, 0.0039)]
)
def test_taylor_power_error_at_the_ends_of_the_current_range(
    current_ka, relative_error
):
    """The expansion under-estimates the exact power by the documented amount."""
    _, unit = _smelter("linear")
    unit.current[0].set_value(current_ka)
    exact_kw = (2.16 + 3.58e-3 * current_ka) * current_ka
    unit.power_electrical[0].set_value(exact_kw)
    # The residual of the relation, P_exact - P_taylor, as a share of the exact power.
    residual = pyo.value(unit.power_electrical_relation[0].body)
    assert residual / exact_kw == pytest.approx(relative_error, abs=5e-5)


@pytest.mark.unit
def test_reference_resistances_make_the_initial_state_a_steady_state():
    """At the rated current the default ETP cell holds its initial bath temperature."""
    m, unit = _smelter("etp", n=2)
    unit.current[0].set_value(500.0)
    unit.power_electrical[0].set_value((2.16 + 3.58e-3 * 500) * 500)
    unit.production_aluminum[0].set_value(156.03242139723488)  # Faraday at 500 kA
    unit.bath_temperature[0].set_value(966 + _C)
    residual = pyo.value(unit.bath_temperature_balance[0].body)
    assert residual == pytest.approx(0.0, abs=1e-3)


@pytest.mark.unit
def test_reference_heat_loss_splits_55_30_15():
    """Top, side and bottom carry the heat loss in the tuned shares."""
    heat_loss = corr.cell_heat_loss(
        current_ka=500.0,
        emf_v=2.16,
        voltage_slope_v_per_ka=3.58e-3,
        faradaic_efficiency=0.93,
        reaction_heat_kwh_per_kg=6.6,
    )
    assert heat_loss == pytest.approx(1975e3 - 1029.8140e3, abs=1.0)
    resistances = corr.steady_state_resistances(
        heat_loss_w=heat_loss,
        bath_temperature=966 + _C,
        gas_temperature=50 + _C,
        ambient_temperature=30 + _C,
        lining_temperature=680 + _C,
        liquidus_temperature=corr.reference_liquidus_temperature(),
        ledge_thickness=0.09,
        ledge_slope=1 / (1.5 * 20.16),
    )
    top = (966 - 50) / resistances.bath_gas
    assert top / heat_loss == pytest.approx(0.55)
    # Paper Table II quotes these to four digits (Setup_base.m lines 249 to 258 at
    # v1.1.0 compute them from the 55/30/15 split).
    assert resistances.bath_gas == pytest.approx(1.762e-3, rel=1e-3)
    assert resistances.bath_ledge == pytest.approx(4.350e-5, rel=1e-3)
    assert resistances.metal_lining == pytest.approx(2.017e-3, rel=1e-3)
    assert resistances.lining_ambient == pytest.approx(4.585e-3, rel=1e-3)
    assert resistances.ledge_intercept == pytest.approx(2.813e-4, rel=1e-3)


@pytest.mark.unit
def test_built_unit_splits_the_rated_heat_loss_55_30_15():
    """At the rated steady state the unit's own paths carry 55, 30 and 15 % of the
    loss, and together they carry all of it."""
    _, unit = _smelter("etp", n=2)
    bath = 966 + _C
    value = pyo.value
    top = (bath - value(unit.gas_temperature)) / value(unit.bath_gas_resistance)
    side_resistance = (
        value(unit.bath_ledge_resistance)
        + value(unit.ledge_resistance_slope) * value(unit.initial_ledge_thickness)
        + value(unit.ledge_resistance_intercept)
    )
    side = (bath - value(unit.ambient_temperature)) / side_resistance
    bottom = (bath - value(unit.ambient_temperature)) / (
        value(unit.metal_lining_resistance) + value(unit.lining_ambient_resistance)
    )
    total = top + side + bottom
    assert total / 1e3 == pytest.approx(1975.0 - 6.6 * 156.03242139723488, abs=1e-3)
    assert (top / total, side / total, bottom / total) == pytest.approx(
        (0.55, 0.30, 0.15), abs=1e-9
    )


@pytest.mark.unit
def test_liquidus_of_the_reference_bath():
    """The reference bath freezes near 953.67 degC (the paper's Table II value)."""
    assert corr.reference_liquidus_temperature() - _C == pytest.approx(953.67, abs=0.01)


@pytest.mark.unit
def test_linear_gain_follows_the_response_time():
    """Halving linear_response_time halves the temperature response."""
    m, unit = _smelter("linear", n=2, linear_response_time=0.5 * pyunits.hr)
    unit.current[0].set_value(475.0)
    unit.power_electrical[0].set_value(_POWER_475_KW)
    unit.bath_temperature[0].set_value(966 + _C - 9.2718892686 / 2)
    assert pyo.value(unit.bath_temperature_balance[0].body) == pytest.approx(
        0.0, abs=1e-8
    )


# -- configuration errors ----------------------------------------------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("options", "field"),
    [
        ({"fidelity": "tmc"}, "fidelity"),
        ({"n_cells": 0}, "n_cells"),
        ({"n_cells": 2.5}, "n_cells"),
        ({"n_cells": True}, "n_cells"),
        ({"rated_current": -1 * pyunits.kA}, "rated_current"),
        ({"rated_current": 500.0}, "rated_current"),
        ({"rated_current": "500 kA"}, "rated_current"),
        ({"rated_current": 500 * pyunits.V}, "rated_current"),
        ({"min_current_fraction": 0}, "min_current_fraction"),
        ({"max_current_fraction": "high"}, "max_current_fraction"),
        ({"faradaic_efficiency": 1.2}, "faradaic_efficiency"),
        ({"faradaic_efficiency": 0.0}, "faradaic_efficiency"),
        ({"bath_mass": 0 * pyunits.kg}, "bath_mass"),
        ({"cell_voltage_slope": float("nan") * pyunits.V / pyunits.kA}, "slope"),
        ({"linear_response_time": -1 * pyunits.hr}, "linear_response_time"),
        ({"bath_gas_resistance": -1 * pyunits.K / pyunits.W}, "bath_gas_resistance"),
    ],
)
def test_bad_option_is_rejected_by_name(options, field):
    """An invalid option raises through the config domain, naming the field.

    Pyomo wraps the FlexConfigError of a ConfigValue domain in a ValueError, so the
    test also checks the cause.
    """
    m = dummy_time_block(3)
    with pytest.raises(ValueError, match=field) as error:
        m.unit = AluminumSmelter(**options)
    cause = error.value.__cause__ or error.value.__context__
    while cause is not None and not isinstance(cause, FlexConfigError):
        cause = cause.__cause__ or cause.__context__
    assert isinstance(cause, FlexConfigError)
    assert field in str(cause)


@pytest.mark.unit
@pytest.mark.parametrize("fraction", [0, 0.0, -0.1])
def test_current_is_bounded_away_from_zero(fraction):
    """min_current_fraction must be positive: the Taylor law has a non-zero
    intercept and the unit has no status, so zero current is never admissible."""
    m = dummy_time_block(3)
    with pytest.raises(ValueError, match="min_current_fraction"):
        m.unit = AluminumSmelter(min_current_fraction=fraction)


@pytest.mark.unit
def test_current_lower_bound_is_positive_by_default():
    """With no status, the default current floor keeps the power law valid."""
    _, unit = _smelter()
    assert unit.current[0].lb > 0


@pytest.mark.unit
def test_current_range_must_keep_the_power_law_positive():
    """At 0.1 of the rated current the Taylor law is negative (-608 kW at 50 kA)."""
    m = dummy_time_block(3)
    with pytest.raises(FlexConfigError, match="min_current_fraction") as error:
        m.unit = AluminumSmelter(min_current_fraction=0.1)
    assert error.value.field == "min_current_fraction"
    assert error.value.value == 0.1
    assert "155.9" in str(error.value)


@pytest.mark.unit
def test_positivity_threshold_follows_the_cell_voltage_law():
    """The threshold r I_N^2 / (E + 2 r I_N) moves with the configured cell.

    With E = 1 V, r = 0.01 V/kA and I_N = 300 kA it is 900 / 7 = 128.6 kA, so 0.42 of
    the rated current is rejected and 0.43 is accepted.
    """
    cell = {
        "cell_emf": 1.0 * pyunits.V,
        "cell_voltage_slope": 0.01 * pyunits.V / pyunits.kA,
        "rated_current": 300 * pyunits.kA,
    }
    m = dummy_time_block(3)
    with pytest.raises(FlexConfigError, match="min_current_fraction"):
        m.unit = AluminumSmelter(min_current_fraction=0.42, **cell)
    m.unit = AluminumSmelter(min_current_fraction=0.43, **cell)
    assert m.unit.current[0].lb == pytest.approx(129.0)
    m.unit.current[0].set_value(m.unit.current[0].lb)
    m.unit.power_electrical[0].set_value(0.0)
    assert pyo.value(m.unit.power_electrical_relation[0].body) < 0  # P_taylor > 0


@pytest.mark.unit
def test_inverted_current_range_raises():
    """min_current_fraction must be below max_current_fraction."""
    m = dummy_time_block(3)
    with pytest.raises(FlexConfigError, match="min_current_fraction"):
        m.unit = AluminumSmelter(min_current_fraction=1.2, max_current_fraction=1.1)


@pytest.mark.unit
def test_inverted_bath_window_raises():
    """min_bath_temperature must be below max_bath_temperature."""
    m = dummy_time_block(3)
    with pytest.raises(FlexConfigError, match="min_bath_temperature"):
        m.unit = AluminumSmelter(
            min_bath_temperature=(970 + _C) * pyunits.K,
            max_bath_temperature=(950 + _C) * pyunits.K,
        )


@pytest.mark.unit
def test_free_start_outside_the_window_raises():
    """A free start is chosen by the solve, so it has to lie inside the bounds."""
    m = dummy_time_block(3)
    with pytest.raises(FlexConfigError, match="initial_bath_temperature"):
        m.unit = AluminumSmelter(
            initial_bath_temperature=(980 + _C) * pyunits.K, fix_initial_state=False
        )


# -- solves ------------------------------------------------------------------

_HOURLY_PROFILE_KA = [500, 500, 485, 480, 480, 495, 505, 500]


def _cross_step_run(fidelity, step_minutes):
    """Solve the 8 h profile held within each hour at one time step."""
    m = _time_model(8, step_minutes)
    m.unit = AluminumSmelter(fidelity=fidelity)
    dt_hours = step_minutes / 60
    for t in m.time_block.time_index:
        m.unit.current[t].fix(_HOURLY_PROFILE_KA[int(t * dt_hours)])
    assert_optimal_termination(_solve(m))
    n = m.time_block.n_points
    return {
        "energy_kwh": sum(pyo.value(m.unit.power_electrical[t]) for t in range(n))
        * dt_hours,
        "aluminum_kg": sum(pyo.value(m.unit.production_aluminum[t]) for t in range(n))
        * dt_hours,
        "alumina_kg": sum(pyo.value(m.unit.alumina_feed[t]) for t in range(n))
        * dt_hours,
        "final_temperature_k": pyo.value(m.unit.bath_temperature[n - 1]),
    }


@pytest.mark.component
@pytest.mark.needs_highs
@pytest.mark.parametrize("fidelity", ["linear", "etp"])
def test_same_profile_gives_the_same_totals_at_every_time_step(fidelity):
    """5 min, 15 min and 1 h agree on energy, metal and alumina; states agree to a
    discretization error that shrinks with the step."""
    runs = {step: _cross_step_run(fidelity, step) for step in (60, 15, 5)}
    for key in ("energy_kwh", "aluminum_kg", "alumina_kg"):
        reference = runs[60][key]
        assert runs[15][key] == pytest.approx(reference, rel=1e-9)
        assert runs[5][key] == pytest.approx(reference, rel=1e-9)

    final = {step: runs[step]["final_temperature_k"] for step in runs}
    if fidelity == "linear":
        # No time integration: the map from power to temperature is static.
        assert final[15] == pytest.approx(final[60], abs=1e-6)
        assert final[5] == pytest.approx(final[60], abs=1e-6)
    else:
        assert abs(final[5] - final[60]) < 0.5
        assert abs(final[5] - final[15]) < abs(final[15] - final[60])
        # The values printed on the model page.
        assert final[60] - _C == pytest.approx(956.497, abs=1e-3)
        assert final[15] - _C == pytest.approx(956.334, abs=1e-3)
        assert final[5] - _C == pytest.approx(956.297, abs=1e-3)


@pytest.mark.component
@pytest.mark.needs_highs
def test_one_hour_at_475_ka_matches_the_hand_calculation():
    """The worked example of the model page, ETP at a 1 h step: 960.42 degC."""
    m = _time_model(2, 60)
    m.unit = AluminumSmelter(fidelity="etp")
    _fix_current(m.unit, 475.0)
    assert_optimal_termination(_solve(m))
    assert pyo.value(m.unit.power_electrical[0]) == pytest.approx(_POWER_475_KW)
    assert pyo.value(m.unit.bath_temperature[0]) - _C == pytest.approx(
        960.423, abs=1e-3
    )


def _swap_aluminum_to_155_kg_per_h_at_500_ka(unit):
    """Replace Faraday's law with a fitted line giving 155 kg/h at 500 kA."""
    unit.swap_relation(
        "faradaic_relation_aluminum",
        surrogate_from_spec(
            MultilinearSurrogate.make_spec(
                input_variables={"current": "kA"},
                output_variables={"production_aluminum": "kg/hr"},
                coefficients={"current": 0.31, "intercept": 0.0},
            )
        ),
    )


@pytest.mark.unit
def test_swapping_the_aluminum_relation_deactivates_only_that_relation():
    """The swap API replaces Faraday's law; the balances are never registered."""
    _, unit = _smelter("etp")
    _swap_aluminum_to_155_kg_per_h_at_500_ka(unit)
    assert unit.faradaic_relation_aluminum[0].active is False
    assert unit.alumina_feed_balance[0].active is True
    assert unit.bath_temperature_balance[0].active is True
    with pytest.raises(FlexConfigError):
        unit.swap_relation("alumina_feed_balance", None)


@pytest.mark.component
@pytest.mark.needs_highs
def test_heat_balance_and_alumina_feed_follow_a_swapped_aluminum_relation():
    """With a fitted aluminum output the process heat and the feed change with it.

    At 500 kA the fitted line gives 155 kg/h instead of 156.032 kg/h, so the cell
    absorbs 6.6 kWh/kg * 1.033 kg/h = 6.82 kW less process heat and the bath ends
    up warmer by dt/C * 6.82 / (1 + dt/C * G) (C = 55.7168 MJ/K, G = 1.02194 kW/K).
    """
    temperatures = {}
    for swapped in (False, True):
        m = _time_model(2, 60)
        m.unit = AluminumSmelter(fidelity="etp")
        if swapped:
            _swap_aluminum_to_155_kg_per_h_at_500_ka(m.unit)
        _fix_current(m.unit, 500.0)
        assert_optimal_termination(_solve(m))
        temperatures[swapped] = pyo.value(m.unit.bath_temperature[0])
        if swapped:
            assert pyo.value(m.unit.production_aluminum[0]) == pytest.approx(155.0)
            # Stoichiometry: 101.96 / (2 * 26.98) kg of alumina per kg of aluminum.
            assert pyo.value(m.unit.alumina_feed[0]) == pytest.approx(
                155.0 * 101.96 / (2 * 26.98)
            )
        else:
            assert pyo.value(m.unit.production_aluminum[0]) == pytest.approx(156.032421)
    step_over_capacity = 3600 / 55716800 * 1000  # K per kW over one hour
    expected = (
        step_over_capacity
        * 6.6
        * (156.032421 - 155.0)
        / (1 + step_over_capacity * 1.0219369)
    )
    assert temperatures[True] - temperatures[False] == pytest.approx(expected, abs=1e-5)


def _run_window(fidelity, profile_ka, step_minutes, initial=None):
    """Solve one window of a held-per-step current profile and return its end state."""
    m = _time_model(len(profile_ka) * step_minutes / 60, step_minutes)
    m.unit = AluminumSmelter(fidelity=fidelity)
    if initial is not None:
        m.unit.initial_bath_temperature.fix(initial["temperature"])
        if fidelity == "linear":
            m.unit.initial_current.fix(initial["current"])
    for t, current in enumerate(profile_ka):
        m.unit.current[t].fix(current)
    assert_optimal_termination(_solve(m))
    n = len(profile_ka)
    return {
        "temperature": pyo.value(m.unit.bath_temperature[n - 1]),
        "temperatures": [pyo.value(m.unit.bath_temperature[t]) for t in range(n)],
        "current": profile_ka[-1],
        "energy_kwh": sum(pyo.value(m.unit.power_electrical[t]) for t in range(n))
        * step_minutes
        / 60,
    }


@pytest.mark.component
@pytest.mark.needs_highs
@pytest.mark.parametrize("fidelity", ["linear", "etp"])
def test_two_windows_with_handed_over_states_equal_one_solve(fidelity):
    """Rolling horizon: window 2 started from window 1's final registered states.

    The final bath temperature (and, for Linear, the final current, from which the
    next window's first power difference is taken) are carried into the
    initial-state Vars. The result matches one solve over the combined 8 h horizon.
    """
    step = 15
    profile = [_HOURLY_PROFILE_KA[t * step // 60] for t in range(8 * 60 // step)]
    half = len(profile) // 2
    whole = _run_window(fidelity, profile, step)
    first = _run_window(fidelity, profile[:half], step)
    second = _run_window(fidelity, profile[half:], step, initial=first)
    joined = first["temperatures"] + second["temperatures"]
    assert joined == pytest.approx(whole["temperatures"], abs=1e-9)
    assert first["energy_kwh"] + second["energy_kwh"] == pytest.approx(
        whole["energy_kwh"], rel=1e-9
    )
    # Negative control: Linear is a static map of power, so a cold start of both
    # states agrees; handing over the temperature but not the current must not.
    # ETP forgets nothing without its temperature, so it starts cold.
    partial = None if fidelity == "etp" else {"temperature": first["temperature"]}
    if partial is not None:
        partial["current"] = 500.0
    control = _run_window(fidelity, profile[half:], step, initial=partial)
    assert (
        max(
            abs(a - b)
            for a, b in zip(
                control["temperatures"], second["temperatures"], strict=True
            )
        )
        > 1e-3
    )


# Hourly price shape of a generic time-of-use tariff: cheap night, a midday
# shoulder, an evening peak.
_TOU_PRICE = [0.3] * 8 + [0.7] * 9 + [1.2] * 5 + [0.7] * 2


def _day_ahead_model(fidelity, step_minutes):
    """Minimize the energy bill of one cell over 24 h at the rated daily output."""
    m = _time_model(24, step_minutes)
    steps_per_hour = 60 // step_minutes
    prices = [p for p in _TOU_PRICE for _ in range(steps_per_hour)]
    m.costing = FlexCosting(
        time_block=m.time_block,
        energy_prices={"electrical": prices},
    )
    m.unit = AluminumSmelter(fidelity=fidelity, costing_package=m.costing)
    add_grid(m)
    m.costing.cost_process()
    rated_daily_kg = 156.032421 * 24
    n = m.time_block.n_points
    dt_hours = step_minutes / 60

    @m.Constraint(doc="Daily aluminum at least the rated output.")
    def daily_output(b):
        return (
            sum(b.unit.production_aluminum[t] for t in range(n))
            * (dt_hours * pyunits.hr)
            >= rated_daily_kg * pyunits.kg
        )

    m.objective = pyo.Objective(expr=m.costing.aggregate_operating_cost)
    return m


@pytest.mark.component
@pytest.mark.needs_highs
@pytest.mark.parametrize("fidelity", ["linear", "etp"])
@pytest.mark.parametrize("step_minutes", [60, 15])
def test_day_ahead_tou_schedule_shifts_load_inside_the_temperature_bounds(
    fidelity, step_minutes
):
    """Cheaper than holding the rated current, same metal, bath inside its window."""
    m = _day_ahead_model(fidelity, step_minutes)
    assert classify(m) is ProblemClass.LP
    assert_optimal_termination(_solve(m))

    n = m.time_block.n_points
    dt_hours = step_minutes / 60
    steps_per_hour = 60 // step_minutes
    rated_power_kw = (2.16 + 3.58e-3 * 500) * 500
    baseline = sum(
        _TOU_PRICE[t // steps_per_hour] * rated_power_kw * dt_hours for t in range(n)
    )
    cost = pyo.value(m.objective)
    assert cost < baseline - 1.0

    aluminum = (
        sum(pyo.value(m.unit.production_aluminum[t]) for t in range(n)) * dt_hours
    )
    assert aluminum >= 156.032421 * 24 - 1e-3
    for t in range(n):
        assert (
            950 + _C - 1e-6 <= pyo.value(m.unit.bath_temperature[t]) <= 970 + _C + 1e-6
        )
        assert 350 - 1e-6 <= pyo.value(m.unit.current[t]) <= 550 + 1e-6
    # It runs harder in the cheap night hours than in the evening peak.
    night = pyo.value(m.unit.current[0])
    peak = pyo.value(m.unit.current[19 * steps_per_hour])
    assert night > peak


@pytest.mark.component
@pytest.mark.needs_highs
def test_costing_prices_the_smelter_power():
    """The costed bill is the price times the potline power times dt."""
    m = _day_ahead_model("linear", 60)
    for t in range(24):
        m.unit.current[t].fix(500.0)
    m.daily_output.deactivate()
    assert_optimal_termination(_solve(m))
    expected = sum(price * 1975.0 for price in _TOU_PRICE)
    assert pyo.value(m.objective) == pytest.approx(expected, rel=1e-9)


@pytest.mark.unit
def test_registry_lists_the_unit_for_costing():
    """iter_io_registry finds the power Var that FlexCosting aggregates."""
    m = dummy_time_block(3)
    m.costing = FlexCosting(
        time_block=m.time_block,
        energy_prices={"electrical": 0.1 * currency_units("USD") / pyunits.kWh},
    )
    m.unit = AluminumSmelter(costing_package=m.costing)
    names = [
        record.name for _, registry in iter_io_registry(m) for record in registry.power
    ]
    assert nm.POWER_ELECTRICAL in names


# -- the unit's initial states and rolling-horizon options ---------------------


@pytest.mark.component
@pytest.mark.needs_highs
def test_linear_step_zero_follows_the_live_cell_voltage_law():
    """Changing cell_emf after the build gives the same bath as building with it.

    The power before step 0 is the Taylor law at initial_current with the live
    coefficients, so at the rated current the step-0 power change stays zero and
    the bath holds 966 degC. A frozen initial power would shift every temperature
    by +1.29 K here.
    """
    temperatures = {}
    for changed_after_build in (True, False):
        m = _time_model(3, 60)
        if changed_after_build:
            m.unit = AluminumSmelter(fidelity="linear")
            m.unit.cell_emf.fix(2.20)
        else:
            m.unit = AluminumSmelter(fidelity="linear", cell_emf=2.20 * pyunits.V)
        _fix_current(m.unit, 500.0)
        assert_optimal_termination(_solve(m))
        temperatures[changed_after_build] = [
            pyo.value(m.unit.bath_temperature[t]) for t in range(3)
        ]
    assert temperatures[True] == pytest.approx(temperatures[False], abs=1e-9)
    assert temperatures[True] == pytest.approx([966 + _C] * 3, abs=1e-9)


@pytest.mark.unit
def test_linear_initial_current_option_sets_the_step_zero_power_change():
    """initial_current moves the power that step 0 is measured from."""
    _, unit = _smelter("linear", n=2, initial_current=480 * pyunits.kA)
    assert pyo.value(unit.initial_current) == pytest.approx(480.0)
    # Taylor power at 480 kA for one cell: 2.16 * 480 + 2 * 3.58e-3 * 500 * 480
    # - 3.58e-3 * 500**2 = 1860.9 kW.
    assert pyo.value(unit.initial_power_electrical) == pytest.approx(
        2.16 * 480 + 2 * 3.58e-3 * 500 * 480 - 3.58e-3 * 500**2
    )


@pytest.mark.unit
@pytest.mark.parametrize("fidelity", ["linear", "etp"])
def test_free_initial_state_is_not_registered_and_stays_inside_the_bounds(fidelity):
    """fix_initial_state=False leaves the start free, as Tank and BatteryModel do."""
    m, unit = _smelter(fidelity, fix_initial_state=False)
    assert m.time_block.initial_state_params == ()
    assert not unit.initial_bath_temperature.fixed
    # The window is on the Var as bounds, which hold once it is free.
    assert unit.initial_bath_temperature.bounds == pytest.approx((950 + _C, 970 + _C))
    if fidelity == "linear":
        assert unit.initial_current.bounds == pytest.approx((350.0, 550.0))
    rows = {c.local_name for c in unit.component_objects(pyo.Constraint)}
    assert "cyclic_bath_temperature" not in rows


@pytest.mark.unit
def test_cyclic_requires_the_final_temperature_not_to_fall():
    """cyclic=True adds final bath temperature >= initial_bath_temperature."""
    _, unit = _smelter("etp", cyclic=True)
    assert unit.cyclic_bath_temperature.active
    row = unit.cyclic_bath_temperature
    unit.bath_temperature[2].set_value(966 + _C + 1.0)
    assert pyo.value(row.body) <= pyo.value(row.upper)
    unit.bath_temperature[2].set_value(966 + _C - 1.0)
    assert pyo.value(row.body) > pyo.value(row.upper)


@pytest.mark.component
@pytest.mark.needs_highs
@pytest.mark.parametrize("fidelity", ["linear", "etp"])
def test_free_cyclic_start_is_solved_for_and_returned(fidelity):
    """With a free, cyclic start the solve picks one inside the bounds and ends no
    colder than it started."""
    m = _time_model(24, 60)
    m.unit = AluminumSmelter(fidelity=fidelity, fix_initial_state=False, cyclic=True)
    price = [0.3] * 8 + [0.7] * 9 + [1.2] * 5 + [0.7] * 2
    m.objective = pyo.Objective(
        expr=sum(price[t] * m.unit.power_electrical[t] for t in range(24))
    )

    @m.Constraint()
    def output(b):
        return sum(b.unit.production_aluminum[t] for t in range(24)) >= (
            156.032421 * 24 * pyunits.kg / pyunits.hr
        )

    assert_optimal_termination(_solve(m))
    start = pyo.value(m.unit.initial_bath_temperature)
    assert 950 + _C - 1e-6 <= start <= 970 + _C + 1e-6
    assert pyo.value(m.unit.bath_temperature[23]) >= start - 1e-6


@pytest.mark.unit
def test_start_measured_outside_the_window_can_still_be_fixed():
    """A solver ignores the bounds of a fixed Var, so a measured start outside the
    window can be fixed; the bounds are the window once it is unfixed."""
    _, unit = _smelter("etp")
    assert unit.initial_bath_temperature.bounds == pytest.approx((950 + _C, 970 + _C))
    unit.initial_bath_temperature.fix(945 + _C)  # a measured start below 950 degC
    assert unit.initial_bath_temperature.fixed
    assert pyo.value(unit.initial_bath_temperature) == pytest.approx(945 + _C)


# -- options for the other fidelity, plausibility and the ledge ----------------


@pytest.mark.unit
@pytest.mark.parametrize(
    ("fidelity", "options"),
    [
        ("linear", {"bath_gas_resistance": 2e-3 * pyunits.K / pyunits.W}),
        ("linear", {"reaction_heat": 7 * pyunits.kWh / pyunits.kg}),
        ("linear", {"ambient_temperature": 300 * pyunits.K}),
        ("etp", {"linear_response_time": 3 * pyunits.hr}),
        ("etp", {"initial_current": 480 * pyunits.kA}),
    ],
)
def test_options_of_the_other_fidelity_are_rejected(fidelity, options):
    """An option that the fidelity does not use raises, as for Boiler and Combustor."""
    (field,) = options
    m = dummy_time_block(3)
    with pytest.raises(FlexConfigError, match=field) as error:
        m.unit = AluminumSmelter(fidelity=fidelity, **options)
    assert error.value.field == field


@pytest.mark.unit
def test_the_options_of_the_chosen_fidelity_are_accepted():
    """Each fidelity accepts its own options, and the default fidelity accepts ETP's."""
    m = dummy_time_block(3)
    m.etp = AluminumSmelter(bath_gas_resistance=2e-3 * pyunits.K / pyunits.W)
    m.linear = AluminumSmelter(
        fidelity="linear",
        linear_response_time=2 * pyunits.hr,
        initial_current=480 * pyunits.kA,
    )
    m.rated = AluminumSmelter(fidelity="linear", initial_current=None)
    assert pyo.value(m.rated.initial_current) == pytest.approx(500.0)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("options", "field"),
    [
        # delta_degC converts to kelvin without the 273.15 offset.
        (
            {
                "min_bath_temperature": 950 * pyunits.delta_degC,
                "max_bath_temperature": 970 * pyunits.delta_degC,
                "initial_bath_temperature": 960 * pyunits.delta_degC,
            },
            "min_bath_temperature",
        ),
        ({"max_bath_temperature": 1500 * pyunits.K}, "max_bath_temperature"),
        ({"initial_bath_temperature": 900 * pyunits.K}, "initial_bath_temperature"),
        ({"ambient_temperature": 1230 * pyunits.K}, "ambient_temperature"),
        ({"gas_temperature": 1223.15 * pyunits.K}, "gas_temperature"),
    ],
)
def test_implausible_temperatures_are_rejected(options, field):
    """A bath outside 900 to 1100 degC, or surroundings hotter than the bath's lower
    bound, is a units slip and is rejected at build."""
    m = dummy_time_block(3)
    with pytest.raises(FlexConfigError, match=field) as error:
        m.unit = AluminumSmelter(**options)
    assert error.value.field == field


@pytest.mark.unit
def test_a_wrong_maximum_fraction_blames_the_maximum():
    """If only max_current_fraction is set, the error names it, not the minimum."""
    m = dummy_time_block(3)
    with pytest.raises(FlexConfigError) as error:
        m.unit = AluminumSmelter(max_current_fraction=0.6)
    assert error.value.field == "max_current_fraction"


@pytest.mark.unit
@pytest.mark.parametrize("ledge_thickness_m", [0.09, 0.10, 0.12])
def test_retuned_resistances_for_a_thicker_ledge_are_accepted(ledge_thickness_m):
    """steady_state_resistances re-tunes the cell for another ledge; its intercept is
    negative above about 0.0985 m and the unit must accept it."""
    heat_loss = corr.cell_heat_loss(
        current_ka=500.0,
        emf_v=2.16,
        voltage_slope_v_per_ka=3.58e-3,
        faradaic_efficiency=0.93,
        reaction_heat_kwh_per_kg=6.6,
    )
    slope = 1 / (1.5 * 20.16)
    tuned = corr.steady_state_resistances(
        heat_loss_w=heat_loss,
        bath_temperature=966 + _C,
        gas_temperature=50 + _C,
        ambient_temperature=30 + _C,
        lining_temperature=680 + _C,
        liquidus_temperature=corr.reference_liquidus_temperature(),
        ledge_thickness=ledge_thickness_m,
        ledge_slope=slope,
    )
    if ledge_thickness_m > 0.0985:
        assert tuned.ledge_intercept < 0
    k_per_w = pyunits.K / pyunits.W
    m, unit = _smelter(
        "etp",
        n=2,
        initial_ledge_thickness=ledge_thickness_m * pyunits.m,
        bath_gas_resistance=tuned.bath_gas * k_per_w,
        bath_ledge_resistance=tuned.bath_ledge * k_per_w,
        metal_lining_resistance=tuned.metal_lining * k_per_w,
        lining_ambient_resistance=tuned.lining_ambient * k_per_w,
        ledge_resistance_intercept=tuned.ledge_intercept * k_per_w,
    )
    unit.current[0].set_value(500.0)
    unit.power_electrical[0].set_value(1975.0)
    unit.production_aluminum[0].set_value(156.03242139723488)
    unit.bath_temperature[0].set_value(966 + _C)
    assert pyo.value(unit.bath_temperature_balance[0].body) == pytest.approx(
        0.0, abs=1e-3
    )


@pytest.mark.unit
def test_a_ledge_resistance_that_is_not_positive_is_rejected():
    """Only k * L + b has to be positive; a total at or below zero is an error."""
    m = dummy_time_block(3)
    with pytest.raises(FlexConfigError, match="ledge_resistance_intercept"):
        m.unit = AluminumSmelter(
            ledge_resistance_intercept=-1.0 * pyunits.K / pyunits.W
        )


# -- units, scale ---------------------------------------------------------------


@pytest.mark.unit
def test_options_given_in_other_units_convert():
    """MA, minutes, mV/kA and MJ/kg convert to the unit's own units."""
    _, unit = _smelter(
        "linear",
        rated_current=0.45 * pyunits.MA,
        cell_voltage_slope=3.58 * pyunits.mV / pyunits.kA,
        linear_response_time=90 * pyunits.min,
    )
    assert pyo.value(unit.rated_current) == pytest.approx(450.0)
    assert pyo.value(unit.cell_voltage_slope) == pytest.approx(3.58e-3)
    assert pyo.value(unit.linear_response_time) == pytest.approx(1.5)
    _, etp = _smelter("etp", reaction_heat=23.76 * pyunits.MJ / pyunits.kg)
    assert pyo.value(etp.reaction_heat) == pytest.approx(6.6)


@pytest.mark.component
@pytest.mark.needs_highs
@pytest.mark.parametrize("fidelity", ["linear", "etp"])
def test_cells_scale_the_potline_and_leave_the_states_per_cell(fidelity):
    """Seven cells draw seven times the power and make seven times the metal, and
    each cell's bath temperature is the single cell's."""
    runs = {}
    for n_cells in (1, 7):
        m = _time_model(8, 60)
        m.unit = AluminumSmelter(fidelity=fidelity, n_cells=n_cells)
        for t, current in enumerate(_HOURLY_PROFILE_KA):
            m.unit.current[t].fix(current)
        assert_optimal_termination(_solve(m))
        runs[n_cells] = {
            "power": [pyo.value(m.unit.power_electrical[t]) for t in range(8)],
            "aluminum": [pyo.value(m.unit.production_aluminum[t]) for t in range(8)],
            "temperature": [pyo.value(m.unit.bath_temperature[t]) for t in range(8)],
        }
    assert runs[7]["power"] == pytest.approx([7 * p for p in runs[1]["power"]])
    assert runs[7]["aluminum"] == pytest.approx([7 * a for a in runs[1]["aluminum"]])
    assert runs[7]["temperature"] == pytest.approx(runs[1]["temperature"], abs=1e-9)


# -- the sign of the power draw, measured starts and swaps ------------------------


@pytest.mark.component
@pytest.mark.needs_highs
@pytest.mark.parametrize("fidelity", ["linear", "etp"])
def test_a_parameter_update_cannot_turn_the_smelter_into_a_generator(fidelity):
    """Lowering cell_emf after the build would need negative power at 160 kA, which
    the lower bound on power_electrical makes infeasible instead of -162 kW.

    With emf 1 V the Taylor law is 1 * 160 + 2 * 3.58e-3 * 500 * 160 - 895 =
    -162.8 kW per cell.
    """
    m = _time_model(2, 60)
    m.unit = AluminumSmelter(fidelity=fidelity, min_current_fraction=0.32)
    assert m.unit.power_electrical[0].lb == 0.0
    m.unit.cell_emf.fix(1.0)
    for t in range(2):
        m.unit.current[t].fix(160.0)
    if fidelity == "linear":
        m.unit.initial_current.fix(160.0)
    m.objective = pyo.Objective(expr=m.unit.power_electrical[0])
    results = _solve(m)
    assert results.solver.termination_condition == pyo.TerminationCondition.infeasible


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_swapped_power_relation_cannot_draw_negative_power():
    """An ETP power curve that goes below zero at the chosen current is infeasible."""
    m = _time_model(2, 60)
    m.unit = AluminumSmelter()
    m.unit.swap_relation(
        "power_electrical_relation",
        surrogate_from_spec(
            MultilinearSurrogate.make_spec(
                input_variables={"current": "kA"},
                output_variables={"power_electrical": "kW"},
                coefficients={"current": 5.74, "intercept": -3000.0},
            )
        ),
    )
    _fix_current(m.unit, 500.0)  # the fitted curve gives 5.74 * 500 - 3000 = -130 kW
    m.objective = pyo.Objective(expr=m.unit.power_electrical[0])
    results = _solve(m)
    assert results.solver.termination_condition == pyo.TerminationCondition.infeasible


@pytest.mark.component
@pytest.mark.needs_highs
def test_an_etp_power_swap_still_works():
    """A fitted power curve above zero replaces the Taylor law in ETP."""
    m = _time_model(2, 60)
    m.unit = AluminumSmelter()
    m.unit.swap_relation(
        "power_electrical_relation",
        surrogate_from_spec(
            MultilinearSurrogate.make_spec(
                input_variables={"current": "kA"},
                output_variables={"power_electrical": "kW"},
                coefficients={"current": 5.74, "intercept": -890.0},
            )
        ),
    )
    _fix_current(m.unit, 500.0)
    assert_optimal_termination(_solve(m))
    assert pyo.value(m.unit.power_electrical[0]) == pytest.approx(5.74 * 500 - 890)


@pytest.mark.unit
def test_a_linear_power_swap_is_refused():
    """LINEAR needs the pre-horizon power from the same closure, so the relation is
    not registered and swap_relation raises."""
    _, unit = _smelter("linear")
    with pytest.raises(FlexConfigError, match="power_electrical_relation"):
        unit.swap_relation(
            "power_electrical_relation",
            surrogate_from_spec(
                MultilinearSurrogate.make_spec(
                    input_variables={"current": "kA"},
                    output_variables={"power_electrical": "kW"},
                    coefficients={"current": 5.74, "intercept": -845.0},
                )
            ),
        )


@pytest.mark.unit
def test_linear_initial_current_must_give_a_positive_power():
    """100 kA would give -321 kW per cell; the initial current may leave the range
    but not the positive part of the law."""
    m = dummy_time_block(3)
    with pytest.raises(FlexConfigError, match="initial_current") as error:
        m.unit = AluminumSmelter(fidelity="linear", initial_current=100 * pyunits.kA)
    assert error.value.field == "initial_current"
    # Outside the 350 to 550 kA range, yet positive: accepted.
    m.unit = AluminumSmelter(fidelity="linear", initial_current=300 * pyunits.kA)
    assert pyo.value(m.unit.initial_current) == pytest.approx(300.0)


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_fixed_start_outside_a_tightened_window_builds_and_solves():
    """956 to 964 degC bounds with the default 966 degC measured start: the unit
    builds, starts its states inside the bounds, and the solve brings the bath in."""
    m = _time_model(4, 60)
    m.unit = AluminumSmelter(
        min_bath_temperature=(956 + _C) * pyunits.K,
        max_bath_temperature=(964 + _C) * pyunits.K,
    )
    assert pyo.value(m.unit.initial_bath_temperature) == pytest.approx(966 + _C)
    assert all(
        956 + _C <= pyo.value(m.unit.bath_temperature[t]) <= 964 + _C for t in range(4)
    )
    m.objective = pyo.Objective(expr=sum(m.unit.power_electrical[t] for t in range(4)))
    assert_optimal_termination(_solve(m))
    assert pyo.value(m.unit.bath_temperature[0]) <= 964 + _C + 1e-6


@pytest.mark.unit
@pytest.mark.parametrize("option", ["cyclic", "fix_initial_state"])
def test_boolean_options_read_strings_and_reject_nonsense(option):
    """ "false" is False, not True; a value that is no boolean raises by name."""
    m = dummy_time_block(3)
    m.off = AluminumSmelter(**{option: "false"})
    m.on = AluminumSmelter(**{option: "true"})
    assert m.off.config[option] is False
    assert m.on.config[option] is True
    with pytest.raises(ValueError, match=option) as error:
        m.bad = AluminumSmelter(**{option: "maybe"})
    cause = error.value.__cause__ or error.value.__context__
    while cause is not None and not isinstance(cause, FlexConfigError):
        cause = cause.__cause__ or cause.__context__
    assert isinstance(cause, FlexConfigError)
    assert cause.field == option


# -- reach of a measured start, unfixing a start, None options -------------------


def _solve_from_start(step_minutes, start_celsius, **options):
    """Minimize the energy of 4 h from a fixed measured start; return the result."""
    m = _time_model(4, step_minutes)
    m.unit = AluminumSmelter(**options)
    m.unit.initial_bath_temperature.fix(start_celsius + _C)
    n = m.time_block.n_points
    m.objective = pyo.Objective(expr=sum(m.unit.power_electrical[t] for t in range(n)))
    return _solve(m).solver.termination_condition


@pytest.mark.component
@pytest.mark.needs_highs
@pytest.mark.parametrize(
    ("step_minutes", "reachable", "unreachable"),
    [
        # Cold side: the bath can warm by about 3.2 K per 15 min and 13 K per hour
        # at the top of the current range, so the lowest reachable start is
        # about 946.8 degC at 15 min and 937.1 degC at 1 h.
        (15, 947.5, 945.0),
        (60, 940.0, 934.0),
    ],
)
def test_a_cold_measured_start_is_feasible_only_within_reach(
    step_minutes, reachable, unreachable
):
    """The bounds apply from the end of step 0, so a start below the window is only
    feasible if the bath can re-enter it within one step."""
    optimal = pyo.TerminationCondition.optimal
    assert _solve_from_start(step_minutes, reachable) == optimal
    assert _solve_from_start(step_minutes, unreachable) != optimal


@pytest.mark.component
@pytest.mark.needs_highs
def test_a_hot_measured_start_is_feasible_only_within_reach():
    """The hot side is the same, with cooling faster: about 9 K above 970 degC at
    15 min."""
    optimal = pyo.TerminationCondition.optimal
    assert _solve_from_start(15, 975.0) == optimal
    assert _solve_from_start(15, 985.0) != optimal


@pytest.mark.component
@pytest.mark.needs_highs
@pytest.mark.parametrize("inside_at_build", [True, False])
def test_a_start_unfixed_after_the_build_is_held_to_the_window(inside_at_build):
    """Unfixing a start that was fixed at build puts the window back in force, for a
    start that was inside it at build and for one that was outside."""
    options = {"fidelity": "linear"}
    if not inside_at_build:
        options.update(
            min_bath_temperature=(956 + _C) * pyunits.K,
            max_bath_temperature=(964 + _C) * pyunits.K,
        )
    m = _time_model(4, 60)
    m.unit = AluminumSmelter(**options)
    m.unit.initial_bath_temperature.unfix()
    m.unit.initial_current.unfix()
    price = [0.9, 0.3, 0.3, 0.9]
    m.objective = pyo.Objective(
        expr=sum(price[t] * m.unit.power_electrical[t] for t in range(4))
    )
    m.output = pyo.Constraint(
        expr=sum(m.unit.production_aluminum[t] for t in range(4))
        >= 4 * 156.032421 * pyunits.kg / pyunits.hr
    )
    assert _solve(m).solver.termination_condition == pyo.TerminationCondition.optimal
    low, high = (950, 970) if inside_at_build else (956, 964)
    assert (
        low + _C - 1e-6
        <= pyo.value(m.unit.initial_bath_temperature)
        <= high + _C + 1e-6
    )
    assert 350 - 1e-6 <= pyo.value(m.unit.initial_current) <= 550 + 1e-6


@pytest.mark.unit
def test_cyclic_with_a_fixed_start_above_the_upper_bound_is_rejected():
    """The final temperature cannot reach a fixed start above max_bath_temperature."""
    m = dummy_time_block(3)
    with pytest.raises(FlexConfigError, match="cyclic") as error:
        m.unit = AluminumSmelter(
            min_bath_temperature=(956 + _C) * pyunits.K,
            max_bath_temperature=(964 + _C) * pyunits.K,
            cyclic=True,
        )
    assert error.value.field == "cyclic"
    # A free start, or a start inside the window, is fine.
    m.free = AluminumSmelter(
        min_bath_temperature=(956 + _C) * pyunits.K,
        max_bath_temperature=(964 + _C) * pyunits.K,
        initial_bath_temperature=(960 + _C) * pyunits.K,
        cyclic=True,
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "option",
    [
        "fidelity",
        "fix_initial_state",
        "cyclic",
        "n_cells",
        "rated_current",
        "min_current_fraction",
        "max_current_fraction",
        "faradaic_efficiency",
        "cell_emf",
        "bath_mass",
        "initial_bath_temperature",
        "min_bath_temperature",
        "bath_gas_resistance",
        "ledge_resistance_intercept",
    ],
)
def test_none_is_rejected_for_options_that_have_a_default(option):
    """Pyomo skips an option's domain for None; the build rejects it by name."""
    m = dummy_time_block(3)
    with pytest.raises(FlexConfigError, match=option) as error:
        m.unit = AluminumSmelter(**{option: None})
    assert error.value.field == option
    assert error.value.value is None


@pytest.mark.unit
def test_numpy_scalars_are_accepted_for_counts_and_fractions():
    """Options read from pandas or numpy arrive as numpy scalars."""
    import numpy as np

    _, unit = _smelter(
        "etp",
        n_cells=np.int64(3),
        min_current_fraction=np.float64(0.8),
        faradaic_efficiency=np.float64(0.9),
    )
    assert unit.config.n_cells == 3
    assert unit.current[0].lb == pytest.approx(400.0)


@pytest.mark.unit
def test_the_regressable_side_parameter_moves_the_side_and_bottom_conductance():
    """ledge_resistance_intercept can change g_side + g_bot by -50 % to +50 % inside
    its bounds, where bath_ledge_resistance (1 % of the side resistance) could
    change it by under 1 %."""
    _, unit = _smelter("etp")
    value = pyo.value
    k, thickness = value(unit.ledge_resistance_slope), value(
        unit.initial_ledge_thickness
    )
    r_ledge = value(unit.bath_ledge_resistance)
    bottom = 1 / (
        value(unit.metal_lining_resistance) + value(unit.lining_ambient_resistance)
    )
    nominal_side = 1 / (
        r_ledge + k * thickness + value(unit.ledge_resistance_intercept)
    )
    nominal = nominal_side + bottom

    def intercept_for(total):
        side = total - bottom
        return 1 / side - r_ledge - k * thickness

    lower, upper = unit.ledge_resistance_intercept.bounds
    assert upper is None
    for factor in (0.5, 1.5):
        needed = intercept_for(factor * nominal)
        assert needed > lower
        assert needed != pytest.approx(value(unit.ledge_resistance_intercept))
    # The bath-to-ledge resistance, at its lower bound 0, moves the total by < 1 %.
    at_zero = 1 / (k * thickness + value(unit.ledge_resistance_intercept)) + bottom
    assert abs(at_zero / nominal - 1) < 0.01
    # The lower bound keeps the side resistance positive, at 1 % of R_ledge + k L.
    assert lower == pytest.approx(-0.99 * (r_ledge + k * thickness))


@pytest.mark.unit
def test_electron_flow_carries_the_charge_and_faradays_law_goes_through_it():
    """electron_flow is n_cells * I / F in mol/s, as in Electrolyzer, and the
    aluminum rate follows from it: 156.032 kg/h per cell at the rated current."""
    _, unit = _smelter("etp", n_cells=2)
    unit.current[0].set_value(500.0)
    # 2 cells * 500 kA / 96485.33212 C/mol
    assert pyo.value(unit.electron_flow[0]) == pytest.approx(2 * 500e3 / 96485.33212)
    unit.production_aluminum[0].set_value(2 * 156.03242139723488)
    assert pyo.value(unit.faradaic_relation_aluminum[0].body) == pytest.approx(
        0.0, abs=1e-9
    )
    assert "mass rate" in unit.production_aluminum.doc
