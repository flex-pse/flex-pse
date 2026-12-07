"""Build and edit a reformulation plan before anything is changed."""

import dataclasses

from flexcore.exceptions import FlexConfigError
from flexops.reformulate._base import Action, PlanningContext, Preset, Transformation
from flexops.reformulate.analysis import Analysis, analyze
from flexops.reformulate.transformations import steps as make_steps


@dataclasses.dataclass
class Plan:
    """The actions a list of steps would take on a model, editable before they run.

    Attributes:
        preset: The preset the steps came from; ``None`` for a list of steps.
        analysis: The analysis the plan was built from.
        actions: The planned actions, in the order they are applied.
        notes: Candidates the planner left alone, and why.
        eligible: Extra constraints the caller opted in.
        steps: The steps, in the order they are applied.
    """

    preset: Preset | None
    analysis: Analysis
    actions: list[Action]
    notes: list[str]
    eligible: tuple = ()
    steps: list[Transformation] = dataclasses.field(default_factory=list)

    @property
    def enabled_actions(self) -> list[Action]:
        """The actions that will run."""
        return [action for action in self.actions if action.enabled]

    def skip(self, name: str) -> "Plan":
        """Turn off every action on a constraint component, or of a transformation.

        Args:
            name: A constraint component's full name (e.g.
                ``"tank.level_definition"``) or a transformation name (e.g.
                ``"eliminate_definitional_products"``).

        Returns:
            The plan, so calls can be chained.

        Raises:
            FlexConfigError: If no action matches ``name``.
        """
        matched = [
            action
            for action in self.actions
            if name in (action.target, action.transformation)
        ]
        if not matched:
            known = sorted(
                {a.target for a in self.actions}
                | {a.transformation for a in self.actions}
            )
            raise FlexConfigError(
                f"No planned action matches {name!r}. Planned targets and "
                f"transformations: {', '.join(known) or 'none'}.",
                value=name,
            )
        for action in matched:
            action.enabled = False
        return self

    def __str__(self) -> str:
        """Describe the plan in plain English, one line per action."""
        lines = [f"Preset {self.preset.value!r}:" if self.preset else "Steps:"]
        if not self.actions:
            lines.append("  nothing to change.")
        for action in self.actions:
            state = "" if action.enabled else " (skipped)"
            lines.append(
                f"  {action.transformation} on {action.target} "
                f"({len(action.constraints)} point(s), {action.exactness.value})"
                f"{state}: {action.reason}."
            )
        lines.extend(f"  note: {note}" for note in self.notes)
        return "\n".join(lines)


def plan(
    model,
    steps: Preset | str | list[Transformation] = Preset.SAFE,
    *,
    eligible=(),
    relax=None,
    discretize=None,
    n_levels: int = 8,
    pwl_points: int = 8,
) -> Plan:
    """Plan the actions ``steps`` would take on ``model``, in order.

    Each step proposes on the original model; a constraint an earlier step
    claimed is left to it. The model is not changed.

    Args:
        model: A constructed Pyomo model.
        steps: A :class:`~flexops.reformulate._base.Preset` (or its value), or
            a list of steps such as ``[RelaxEqualities(), PiecewiseLinearize()]``.
        eligible: Constraints, beyond the registered relations, the steps may
            change. Only pass constraints that are not conservation laws.
        relax: For a preset, passed to
            :func:`~flexops.reformulate.transformations.steps`.
        discretize: For a preset, passed to
            :func:`~flexops.reformulate.transformations.steps`. Pyomo variables
            cannot be dict keys, so pass a list of pairs:
            ``[(m.unit.capacity, [250, 500, 1000])]``.
        n_levels: For a preset, passed to
            :func:`~flexops.reformulate.transformations.steps`.
        pwl_points: For a preset, passed to
            :func:`~flexops.reformulate.transformations.steps`.

    Returns:
        The :class:`Plan`.

    Raises:
        FlexConfigError: If a preset or ``relax`` direction is not known, or a
            preset option is given with a list of steps.
    """
    preset = None
    if isinstance(steps, str):
        preset = steps
        steps = make_steps(
            preset,
            relax=relax,
            discretize=discretize,
            n_levels=n_levels,
            pwl_points=pwl_points,
        )
        preset = Preset(preset)
    elif relax or discretize or n_levels != 8 or pwl_points != 8:
        raise FlexConfigError(
            "relax, discretize, n_levels and pwl_points only apply to a preset; "
            "with a list of steps, set it on the step instead."
        )
    eligible = tuple(eligible)
    context = PlanningContext(analysis=analyze(model, eligible))
    actions = []
    for step in steps:
        for action in step.propose(context):
            action.step = step
            actions.append(action)
    return Plan(
        preset=preset,
        analysis=context.analysis,
        actions=actions,
        notes=context.summarized_notes(),
        eligible=eligible,
        steps=list(steps),
    )


def explain(model, steps: Preset | str | list = Preset.SAFE, *, eligible=()) -> str:
    """Describe a model's nonlinear constraints and what ``steps`` would do.

    Args:
        model: A constructed Pyomo model.
        steps: A preset or a list of steps, as for :func:`plan`.
        eligible: Extra eligible constraints, as for :func:`plan`.

    Returns:
        The analysis summary followed by the plan, in plain English.
    """
    built = plan(model, steps, eligible=eligible)
    return f"{built.analysis}\n{built}"
