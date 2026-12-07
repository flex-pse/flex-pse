"""Tests for building a reformulation from an explicit list of steps."""

import pyomo.environ as pyo
import pytest

import flexops.reformulate as fr
from flexcore.exceptions import FlexConfigError
from flexcore.solvers import ProblemClass, classify
from flexops.tests.reformulate.helpers import product_model, sized_process
from flexops.tests.reformulate.test_safe import _ohmic_electrolyzer, _quadratic


def _two_curves():
    """Two one-variable relations, ``y == x**2`` and ``w == v**2``, both opted in."""
    m = pyo.ConcreteModel()
    m.x = pyo.Var(bounds=(0, 2))
    m.v = pyo.Var(bounds=(0, 2))
    m.y = pyo.Var()
    m.w = pyo.Var()
    m.first = pyo.Constraint(expr=m.y == m.x**2)
    m.second = pyo.Constraint(expr=m.w == m.v**2)
    m.objective = pyo.Objective(expr=m.y + m.w - m.x - m.v)
    return m


def _summary(plan):
    return [
        (a.transformation, a.target, a.constraints, a.exactness, a.details)
        for a in plan.actions
    ]


def _product():
    m = product_model()
    return m, {"eligible": [m.define]}, {}


def _quadratic_relation():
    m = _quadratic()
    return m, {"eligible": [m.relation]}, {"relax": {m.relation: "ge"}}


def _sized():
    m = sized_process()
    return m, {"eligible": [m.relation]}, {"discretize": [(m.cap, [20, 60])]}


def _electrolyzer():
    m, _ = _ohmic_electrolyzer()
    return m, {}, {"pwl_points": 5}


@pytest.mark.unit
@pytest.mark.parametrize("preset", list(fr.Preset))
@pytest.mark.parametrize(
    "build", [_product, _quadratic_relation, _sized, _electrolyzer]
)
def test_preset_plans_the_same_actions_as_its_steps_written_out(build, preset):
    m, plan_kwargs, step_kwargs = build()
    # Written out by hand, not with fr.steps, so the preset path is checked.
    written_out = {
        "exact": [fr.EliminateDefinitionalProducts()],
        "safe": [
            fr.EliminateDefinitionalProducts(),
            fr.RelaxEqualities(relax=step_kwargs.get("relax")),
        ],
        "approximate": [
            fr.EliminateDefinitionalProducts(),
            fr.DiscretizeFactor(levels=step_kwargs.get("discretize")),
            fr.PiecewiseLinearize(points=step_kwargs.get("pwl_points", 8)),
        ],
    }[preset]
    by_preset = fr.plan(m, preset, **plan_kwargs, **step_kwargs)
    by_steps = fr.plan(m, written_out, **plan_kwargs)
    assert _summary(by_steps) == _summary(by_preset)
    assert by_steps.preset is None


@pytest.mark.unit
def test_presets_differ_on_the_equivalence_models():
    # Guards the test above: each model must exercise more than one step kind.
    m, plan_kwargs, step_kwargs = _electrolyzer()
    kinds = {
        preset: {a.transformation for a in fr.plan(m, preset, **step_kwargs).actions}
        for preset in fr.Preset
    }
    assert kinds["safe"] == {"relax_equalities"}
    assert kinds["approximate"] == {"piecewise_linearize"}
    m, plan_kwargs, step_kwargs = _sized()
    actions = fr.plan(m, "approximate", **plan_kwargs, **step_kwargs).actions
    assert [a.transformation for a in actions] == ["discretize_factor"]


@pytest.mark.unit
def test_targets_do_not_make_a_protected_constraint_eligible():
    m = product_model()
    plan = fr.plan(m, [fr.EliminateDefinitionalProducts(targets=[m.define])])
    assert plan.actions == []


@pytest.mark.unit
def test_two_steps_of_one_kind_each_apply_their_own_settings():
    m = _two_curves()
    steps = [
        fr.PiecewiseLinearize(points=3, targets=[m.first]),
        fr.PiecewiseLinearize(points=6, targets=[m.second]),
    ]
    clone = fr.reformulate(m, plan=fr.plan(m, steps, eligible=[m.first, m.second]))
    binaries = [
        v
        for v in clone.model.component_data_objects(pyo.Var, descend_into=True)
        if v.is_binary()
    ]
    # An incremental curve on n breakpoints has n - 2 binaries: 1 + 4.
    assert len(binaries) == 5
    assert classify(clone.model) is ProblemClass.MILP


@pytest.mark.unit
def test_step_order_decides_which_step_claims_a_constraint():
    m = product_model()
    steps = [fr.DiscretizeFactor(), fr.EliminateDefinitionalProducts()]
    plan = fr.plan(m, steps, eligible=[m.define])
    assert [a.transformation for a in plan.actions] == ["discretize_factor"]


@pytest.mark.unit
def test_targets_limit_a_step_to_the_listed_constraints():
    m = _two_curves()
    steps = [fr.PiecewiseLinearize(targets=[m.first])]
    plan = fr.plan(m, steps, eligible=[m.first, m.second])
    assert [a.target for a in plan.actions] == ["first"]


@pytest.mark.unit
def test_two_steps_of_one_kind_keep_their_own_settings():
    m = _two_curves()
    steps = [
        fr.PiecewiseLinearize(points=3, targets=[m.first]),
        fr.PiecewiseLinearize(points=6, targets=[m.second]),
    ]
    plan = fr.plan(m, steps, eligible=[m.first, m.second])
    assert [(a.target, a.details) for a in plan.actions] == [
        ("first", [3]),
        ("second", [6]),
    ]
    assert [a.step for a in plan.actions] == steps


@pytest.mark.unit
def test_given_levels_on_the_step_override_the_automatic_grid():
    m = sized_process()
    steps = [fr.DiscretizeFactor(levels=[(m.cap, [50, 25, 75])])]
    plan = fr.plan(m, steps, eligible=[m.relation])
    levels = {lv for factors in plan.actions[0].details for _, lv in factors}
    assert levels == {(25.0, 50.0, 75.0)}


@pytest.mark.unit
def test_preset_options_are_rejected_with_explicit_steps():
    m = product_model()
    with pytest.raises(FlexConfigError, match="set it on the step"):
        fr.plan(m, [fr.PiecewiseLinearize()], pwl_points=5)


@pytest.mark.component
def test_solve_with_explicit_steps_satisfies_the_original():
    m = _two_curves()
    plan = fr.plan(m, [fr.PiecewiseLinearize(points=5)], eligible=[m.first, m.second])
    result = fr.solve(m, plan=plan)
    assert result.solved
    assert result.verification.ok
