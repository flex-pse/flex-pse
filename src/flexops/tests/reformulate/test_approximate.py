"""Tests for the approximate preset: grids, piecewise-linear curves and polish."""

import pyomo.environ as pyo
import pytest

import flexops.reformulate as fr
from flexcore.exceptions import FlexConfigError
from flexcore.solvers import ProblemClass
from flexops.tests.reformulate.test_safe import _ohmic_electrolyzer

MILP_SOLVERS = {"scip", "highs"}


def _sized_process(n: int = 4):
    """``out[t] == eff[t] * cap`` with a free size ``cap`` shared by every step.

    ``eff[t]`` is also limited by ``eff_limit``, so it cannot be eliminated,
    and the product stays bilinear for the approximate preset to discretize.
    """
    m = pyo.ConcreteModel()
    m.T = pyo.RangeSet(0, n - 1)
    m.cap = pyo.Var(bounds=(0, 100))
    m.eff = pyo.Var(m.T, bounds=(0.2, 1.0))
    m.out = pyo.Var(m.T, bounds=(0, None))
    m.relation = pyo.Constraint(m.T, rule=lambda b, t: b.out[t] == b.eff[t] * b.cap)
    m.eff_limit = pyo.Constraint(m.T, rule=lambda b, t: b.eff[t] <= 0.5 + 0.1 * t)
    m.demand = pyo.Constraint(m.T, rule=lambda b, t: b.out[t] >= 10 + 5 * t)
    m.objective = pyo.Objective(expr=m.cap + sum(m.eff[t] for t in m.T))
    return m


# -- plan --------------------------------------------------------------------


@pytest.mark.unit
def test_shared_size_is_the_factor_discretized():
    m = _sized_process()
    plan = fr.plan(m, "approximate", eligible=[m.relation])
    (action,) = plan.actions
    assert action.transformation == "discretize_factor"
    assert action.exactness is fr.Exactness.APPROXIMATION
    assert len(action.constraints) == 4
    assert "cap restricted to a grid" in action.reason
    for factors in action.details:
        ((uid, levels),) = factors
        assert str(uid) == "cap"
        assert levels == pytest.approx(tuple(100 * k / 7 for k in range(8)))
    # The product was handled, so no note says it was left alone.
    assert plan.notes == []


@pytest.mark.unit
def test_given_levels_override_the_automatic_grid():
    m = _sized_process()
    plan = fr.plan(
        m, "approximate", eligible=[m.relation], discretize=[(m.cap, [50, 25, 75])]
    )
    levels = {lv for factors in plan.actions[0].details for _, lv in factors}
    assert levels == {(25.0, 50.0, 75.0)}


@pytest.mark.unit
def test_empty_levels_are_rejected():
    m = _sized_process()
    with pytest.raises(FlexConfigError, match="at least one level"):
        fr.plan(m, "approximate", eligible=[m.relation], discretize=[(m.cap, [])])


@pytest.mark.unit
def test_product_with_an_unbounded_partner_is_not_discretized():
    m = _sized_process()
    m.eff[0].setub(None)
    plan = fr.plan(m, "approximate", eligible=[m.relation])
    assert len(plan.actions[0].constraints) == 3
    assert any("not discretized" in note for note in plan.notes)


@pytest.mark.unit
def test_approximate_plan_makes_ohmic_electrolyzer_piecewise_linear():
    m, _ = _ohmic_electrolyzer()
    (action,) = fr.plan(m, "approximate", pwl_points=5).actions
    assert action.transformation == "piecewise_linearize"
    assert "5-point piecewise-linear curve in current_density" in action.reason


@pytest.mark.unit
def test_two_variable_function_is_not_made_piecewise_linear():
    m = pyo.ConcreteModel()
    m.x = pyo.Var(bounds=(1, 2))
    m.y = pyo.Var(bounds=(1, 2))
    m.z = pyo.Var()
    m.relation = pyo.Constraint(expr=m.z == pyo.exp(m.x) * pyo.exp(m.y))
    plan = fr.plan(m, "approximate", eligible=[m.relation])
    assert plan.actions == []
    assert any("2 variables" in note for note in plan.notes)


@pytest.mark.unit
def test_discretized_clone_is_a_milp():
    m = _sized_process()
    clone = fr.reformulate(m, plan=fr.plan(m, "approximate", eligible=[m.relation]))
    assert fr.analyze(clone.model).problem_class is ProblemClass.MILP
    assert fr.analyze(m).problem_class is ProblemClass.NLP


# -- solve -------------------------------------------------------------------


@pytest.mark.component
@pytest.mark.needs_highs
@pytest.mark.needs_pounce
def test_discretized_size_is_polished_to_the_nlp_optimum():
    direct = _sized_process()
    pyo.SolverFactory("pounce").solve(direct)

    m = _sized_process()
    result = fr.solve(m, plan=fr.plan(m, "approximate", eligible=[m.relation]))
    assert result.solved
    assert result.polished is True
    milp_step, polish_step = [step.solver for r in result.reports for step in r.steps]
    # get_solver tries SCIP before HiGHS for a MILP when both are installed.
    assert milp_step in MILP_SOLVERS
    assert polish_step == "pounce"
    assert result.verification.ok
    assert pyo.value(m.cap) == pytest.approx(pyo.value(direct.cap), rel=1e-6)


@pytest.mark.component
@pytest.mark.needs_highs
def test_without_polish_the_grid_solution_is_kept():
    m = _sized_process()
    result = fr.solve(
        m,
        plan=fr.plan(
            m, "approximate", eligible=[m.relation], discretize=[(m.cap, [40, 60])]
        ),
        polish=False,
    )
    assert result.solved
    assert result.polished is None
    assert pyo.value(m.cap) == pytest.approx(40.0)
    assert result.verification.ok


@pytest.mark.component
@pytest.mark.needs_highs
@pytest.mark.needs_pounce
def test_ohmic_electrolyzer_is_solved_as_a_milp_then_polished():
    direct, _ = _ohmic_electrolyzer()
    pyo.SolverFactory("pounce").solve(direct)

    m, _ = _ohmic_electrolyzer()
    result = fr.solve(m, "approximate")
    assert result.solved
    assert result.polished is True
    assert result.reports[0].steps[0].solver in MILP_SOLVERS
    assert result.verification.ok
    assert pyo.value(m.objective) == pytest.approx(
        pyo.value(direct.objective), rel=1e-6
    )
