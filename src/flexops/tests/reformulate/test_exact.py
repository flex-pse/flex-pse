"""Tests for the plan, the clone, and the exact preset."""

import pyomo.environ as pyo
import pytest

import flexops.reformulate as fr
from flexcore.exceptions import FlexConfigError
from flexcore.solvers import ProblemClass, classify
from flexops.reformulate.analysis import protected_constraints
from flexops.reformulate.solve import BLOCK_NAME
from flexops.tests.reformulate.helpers import design_tank, product_model

# -- plan --------------------------------------------------------------------


@pytest.mark.unit
def test_exact_plan_eliminates_tank_level():
    plan = fr.plan(design_tank(4))
    (action,) = plan.actions
    assert action.transformation == "eliminate_definitional_products"
    assert action.target == "unit.level_definition"
    assert action.exactness is fr.Exactness.EXACT
    assert len(action.constraints) == 4
    assert "level appears only here" in str(plan)


@pytest.mark.unit
def test_plan_rejects_an_unknown_preset():
    with pytest.raises(FlexConfigError, match="preset must be one of"):
        fr.plan(design_tank(2), "aggressive")


@pytest.mark.unit
def test_skip_turns_an_action_off():
    plan = fr.plan(design_tank(2)).skip("unit.level_definition")
    assert plan.enabled_actions == []
    assert "(skipped)" in str(plan)


@pytest.mark.unit
def test_skip_an_unknown_name_lists_what_is_planned():
    with pytest.raises(FlexConfigError, match="unit.level_definition"):
        fr.plan(design_tank(2)).skip("unit.nothing")


@pytest.mark.unit
def test_protected_product_is_left_alone():
    assert fr.plan(product_model()).actions == []


@pytest.mark.unit
def test_opted_in_product_is_planned():
    plan = fr.plan(product_model(), eligible=[product_model().define])
    # A constraint from another model instance is not this model's.
    assert plan.actions == []
    m = product_model()
    (action,) = fr.plan(m, eligible=[m.define]).actions
    assert action.target == "define"


@pytest.mark.unit
def test_partner_that_can_be_negative_is_not_eliminated():
    m = product_model(partner_lb=-5.0)
    plan = fr.plan(m, eligible=[m.define])
    assert plan.actions == []
    assert any("is not eliminated" in note for note in plan.notes)


@pytest.mark.unit
def test_variable_used_elsewhere_is_not_eliminated():
    m = product_model()
    m.extra = pyo.Constraint(expr=m.b <= 0.7)
    assert fr.plan(m, eligible=[m.define]).actions == []


@pytest.mark.unit
def test_explain_shows_analysis_and_plan():
    text = fr.explain(design_tank(2), "exact")
    assert "Problem class NLP" in text
    assert "Preset 'exact'" in text


# -- clone -------------------------------------------------------------------


@pytest.mark.unit
def test_reformulate_leaves_the_original_untouched():
    m = design_tank(4)
    before = {
        con.name: (con.active, str(con.expr))
        for con in m.component_data_objects(pyo.Constraint)
    }
    reformulation = fr.reformulate(m)
    after = {
        con.name: (con.active, str(con.expr))
        for con in m.component_data_objects(pyo.Constraint)
    }
    assert before == after
    assert m.find_component(BLOCK_NAME) is None
    clone = reformulation.model
    assert not any(con.active for con in clone.unit.level_definition.values())
    assert len(clone.find_component(BLOCK_NAME).eliminated_limits) == 8
    assert fr.analyze(clone).nonlinear == []


@pytest.mark.unit
def test_protected_constraints_are_identical_on_the_clone():
    m = design_tank(4)
    clone = fr.reformulate(m).model
    for con in protected_constraints(m):
        twin = clone.find_component(con.name)
        assert twin.active
        assert str(twin.expr) == str(con.expr)


@pytest.mark.unit
def test_verify_reports_violations_worst_first():
    m = pyo.ConcreteModel()
    m.x = pyo.Var(initialize=5)
    m.small = pyo.Constraint(expr=m.x <= 4.9)
    m.large = pyo.Constraint(expr=m.x <= 1)
    m.fine = pyo.Constraint(expr=m.x >= 0)
    result = fr.verify(m)
    assert not result.ok
    assert [name for name, _ in result.violated] == ["large", "small"]
    assert result.max_violation == pytest.approx(4.0)


# -- solve -------------------------------------------------------------------


@pytest.mark.component
@pytest.mark.needs_highs
@pytest.mark.needs_pounce
def test_design_tank_solves_as_an_lp_with_the_nlp_optimum():
    nlp = design_tank(4)
    pyo.SolverFactory("pounce").solve(nlp)
    expected = pyo.value(nlp.unit.capacity)

    m = design_tank(4)
    assert classify(fr.reformulate(m, "exact").model) is ProblemClass.LP
    result = fr.solve(m)
    assert result.solved
    assert pyo.value(m.unit.capacity) == pytest.approx(expected, rel=1e-6)
    assert result.verification.ok
    for t in m.time_block.time_index:
        assert pyo.value(m.unit.level[t]) == pytest.approx(
            pyo.value(m.unit.volume[t]) / pyo.value(m.unit.capacity)
        )


@pytest.mark.component
@pytest.mark.needs_highs
def test_opted_in_product_solves_exactly():
    m = product_model()
    result = fr.solve(m, plan=fr.plan(m, eligible=[m.define]))
    assert result.solved
    # a >= 12 with b <= 0.8 needs c >= 15.
    assert pyo.value(m.c) == pytest.approx(15.0)
    assert pyo.value(m.b) == pytest.approx(0.8)
    assert result.verification.ok
