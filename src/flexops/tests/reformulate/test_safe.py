"""Tests for the safe preset: declared directions, curvature, slack and repair."""

import pyomo.environ as pyo
import pytest
from pyomo.environ import units as pyunits

import flexops.reformulate as fr
from flexcore.exceptions import FlexConfigError
from flexops import RelaxDirection
from flexops.reformulate.transformations import Curvature, curvature
from flexops.tests.unit_models.test_electrolyzer import _water


def _ohmic_electrolyzer(n: int = 3):
    """A water electrolyzer whose power is quadratic in current density.

    Current density is free above a floor and total power is minimized, so the
    optimizer is pushed to keep power on its relation.
    """
    m, unit = _water(
        n,
        ohmic_loss=True,
        area_specific_resistance=0.1 * pyunits.ohm * pyunits.cm**2,
    )
    m.floor = pyo.Constraint(
        unit.current_density.index_set(),
        rule=lambda _b, t: unit.current_density[t] >= 1.0,
    )
    m.objective = pyo.Objective(
        expr=sum(unit.power_electrical[t] for t in unit.power_electrical)
    )
    return m, unit


def _quadratic(price: float = 1.0, y_upper=None):
    """``y == x**2 + 1`` with ``x >= 1.5``, and ``price * y`` minimized.

    A negative price rewards a larger ``y``, so ``y >= x**2 + 1`` is loose.
    """
    m = pyo.ConcreteModel()
    m.x = pyo.Var(bounds=(0, 3))
    m.y = pyo.Var(bounds=(None, y_upper))
    m.relation = pyo.Constraint(expr=m.y == m.x**2 + 1)
    m.need = pyo.Constraint(expr=m.x >= 1.5)
    m.objective = pyo.Objective(expr=price * m.y)
    return m


def _safe_plan(m, direction="ge"):
    return fr.plan(m, "safe", eligible=[m.relation], relax={m.relation: direction})


# -- declared directions -----------------------------------------------------


@pytest.mark.unit
def test_electrolyzer_power_relation_may_be_relaxed_upward():
    _, unit = _water()
    (record,) = [
        r for r in unit._io_registry.relations if r.name == "power_electrical_relation"
    ]
    assert record.relax is RelaxDirection.GE


@pytest.mark.unit
def test_register_relation_rejects_an_unknown_direction():
    _, unit = _water()
    with pytest.raises(FlexConfigError, match="relax must be one of"):
        unit.register_relation(
            unit.power_electrical_relation, target=unit.power_electrical, relax="up"
        )


@pytest.mark.unit
def test_plan_rejects_an_unknown_override_direction():
    m = _quadratic()
    with pytest.raises(FlexConfigError, match="relax direction must be one of"):
        fr.plan(m, eligible=[m.relation], relax={m.relation: "sideways"})


# -- curvature ---------------------------------------------------------------


@pytest.mark.unit
def test_curvature_of_quadratics_and_univariate_functions():
    m = pyo.ConcreteModel()
    m.x = pyo.Var(bounds=(1, 2))
    m.y = pyo.Var(bounds=(1, 2))
    m.free = pyo.Var()
    assert curvature(m.x**2 + 3 * m.x) == Curvature.CONVEX
    assert curvature(-(m.x**2)) == Curvature.CONCAVE
    assert curvature(m.x * m.y) == Curvature.UNKNOWN
    assert curvature(m.x**2 + m.y**2 + m.x * m.y) == Curvature.CONVEX
    assert curvature(pyo.exp(m.x) + m.y) == Curvature.CONVEX
    assert curvature(pyo.log(m.x)) == Curvature.CONCAVE
    assert curvature(pyo.exp(m.free)) == Curvature.UNKNOWN
    assert curvature(pyo.exp(m.x) * pyo.exp(m.y)) == Curvature.UNKNOWN


# -- plan --------------------------------------------------------------------


@pytest.mark.unit
def test_safe_plan_relaxes_ohmic_electrolyzer_power():
    m, _ = _ohmic_electrolyzer()
    (action,) = fr.plan(m, "safe").actions
    assert action.transformation == "relax_equalities"
    assert action.target == "unit.power_electrical_relation"
    assert action.exactness is fr.Exactness.RELAXATION
    assert len(action.constraints) == 3


@pytest.mark.unit
def test_exact_plan_leaves_ohmic_electrolyzer_power_alone():
    m, _ = _ohmic_electrolyzer()
    assert fr.plan(m, "exact").actions == []


@pytest.mark.unit
def test_relation_without_a_direction_is_not_relaxed():
    m = _quadratic()
    assert fr.plan(m, "safe", eligible=[m.relation]).actions == []


@pytest.mark.unit
def test_direction_that_does_not_match_curvature_is_refused():
    m = _quadratic()
    plan = _safe_plan(m, "le")
    assert plan.actions == []
    assert any("needs a concave relation" in note for note in plan.notes)


@pytest.mark.unit
def test_clone_keeps_one_slack_and_fixes_the_other():
    m = _quadratic()
    clone = fr.reformulate(m, plan=_safe_plan(m)).model
    slacks = clone.component("_core_add_slack_variables")
    fixed = [v for v in slacks.component_data_objects(pyo.Var) if v.fixed]
    free = [v for v in slacks.component_data_objects(pyo.Var) if not v.fixed]
    assert len(fixed) == 1 and len(free) == 1
    assert "minus" in free[0].name
    assert m.component("_core_add_slack_variables") is None


# -- solve -------------------------------------------------------------------


@pytest.mark.component
@pytest.mark.needs_pounce
def test_tight_relaxation_needs_no_repair():
    m = _quadratic(price=1.0)
    result = fr.solve(m, plan=_safe_plan(m))
    assert result.solved
    assert result.repaired == []
    assert pyo.value(m.x) == pytest.approx(1.5, rel=1e-6)
    assert pyo.value(m.y) == pytest.approx(3.25, rel=1e-6)
    assert result.verification.ok


@pytest.mark.component
@pytest.mark.needs_pounce
def test_loose_relaxation_is_repaired():
    m = _quadratic(price=-1.0, y_upper=20.0)
    result = fr.solve(m, plan=_safe_plan(m))
    assert result.solved
    assert result.repaired == [["relation"]]
    assert len(result.reports) == 2
    assert pyo.value(m.y) == pytest.approx(pyo.value(m.x) ** 2 + 1, rel=1e-6)
    assert result.verification.ok


@pytest.mark.component
@pytest.mark.needs_pounce
def test_unbounded_relaxation_is_restored_and_solved():
    m = _quadratic(price=-1.0)
    result = fr.solve(m, plan=_safe_plan(m))
    assert result.solved
    assert result.repaired == [["relation"]]
    assert pyo.value(m.y) == pytest.approx(10.0, rel=1e-6)
    assert result.verification.ok


@pytest.mark.component
@pytest.mark.needs_pounce
def test_ohmic_electrolyzer_matches_the_unrelaxed_solve():
    direct, unit = _ohmic_electrolyzer()
    pyo.SolverFactory("pounce").solve(direct)
    expected = [pyo.value(unit.power_electrical[t]) for t in unit.power_electrical]

    m, unit = _ohmic_electrolyzer()
    result = fr.solve(m)
    assert result.solved
    assert result.repaired == []
    assert result.verification.ok
    assert [pyo.value(unit.power_electrical[t]) for t in unit.power_electrical] == (
        pytest.approx(expected, rel=1e-6)
    )
