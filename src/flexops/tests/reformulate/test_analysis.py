"""Unit tests for the read-only analysis and the protected/eligible split."""

import pyomo.environ as pyo
import pytest
from pyomo.common.collections import ComponentSet
from pyomo.core.expr import identify_variables

import flexops.reformulate as fr
from flexcore.solvers import ProblemClass
from flexops.reformulate.analysis import protected_constraints, term_kind
from flexops.tests.reformulate.helpers import design_tank, product_model


@pytest.mark.unit
def test_design_tank_level_definition_is_an_eligible_bilinear_relation():
    m = design_tank(4)
    analysis = fr.analyze(m)
    assert analysis.problem_class is ProblemClass.NLP
    assert len(analysis.nonlinear) == 4
    for info in analysis.nonlinear:
        assert info.constraint.parent_component() is m.unit.level_definition
        assert info.kinds == {fr.TermKind.CONTINUOUS_CONTINUOUS}
        assert info.eligible
        assert info.relation.name == "level_definition"
        assert info.unit is m.unit


@pytest.mark.unit
def test_fixed_capacity_makes_the_tank_linear():
    m = design_tank(4)
    m.unit.capacity.fix(500)
    assert fr.analyze(m).nonlinear == []


@pytest.mark.unit
def test_tank_mass_balance_is_protected():
    m = design_tank(4)
    protected = protected_constraints(m)
    for con in m.unit.level_definition.values():
        assert con not in protected
    balance = [
        con
        for con in protected
        if con.parent_component().local_name != "level_definition"
        and m.unit.volume[1] in ComponentSet(identify_variables(con.body))
    ]
    assert balance, "the holdup balance on volume should be protected"


@pytest.mark.unit
def test_unregistered_constraint_is_protected_unless_opted_in():
    m = product_model()
    assert not fr.analyze(m).nonlinear[0].eligible
    assert fr.analyze(m, eligible=[m.define]).nonlinear[0].eligible


@pytest.mark.unit
def test_term_kinds():
    m = pyo.ConcreteModel()
    m.x = pyo.Var()
    m.y = pyo.Var()
    m.b = pyo.Var(domain=pyo.Binary)
    m.b2 = pyo.Var(domain=pyo.Binary)
    m.n = pyo.Var(domain=pyo.Integers)
    assert term_kind(m.x, m.y) is fr.TermKind.CONTINUOUS_CONTINUOUS
    assert term_kind(m.b, m.x) is fr.TermKind.BINARY_CONTINUOUS
    assert term_kind(m.x, m.n) is fr.TermKind.INTEGER_CONTINUOUS
    assert term_kind(m.b, m.b2) is fr.TermKind.DISCRETE_DISCRETE
    assert term_kind(m.x, m.x) is fr.TermKind.SQUARE


@pytest.mark.unit
def test_general_nonlinear_term_is_reported():
    m = pyo.ConcreteModel()
    m.x = pyo.Var()
    m.y = pyo.Var()
    m.c = pyo.Constraint(expr=m.y == pyo.exp(m.x))
    (info,) = fr.analyze(m).nonlinear
    assert info.kinds == {fr.TermKind.GENERAL}


@pytest.mark.unit
def test_analysis_summary_names_each_component():
    text = str(fr.analyze(design_tank(4)))
    assert "unit.level_definition: 4 point(s), continuous x continuous; eligible" in (
        text
    )
