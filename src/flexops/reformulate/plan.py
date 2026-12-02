"""Build and edit a reformulation plan before anything is changed."""

import dataclasses

from flexcore.exceptions import FlexConfigError
from flexops.reformulate._base import Action, PlanningContext, Preset
from flexops.reformulate.analysis import Analysis, analyze
from flexops.reformulate.transformations import TRANSFORMATIONS


@dataclasses.dataclass
class Plan:
    """The actions a preset would take on a model, editable before they run.

    Attributes:
        preset: The preset the plan was built for.
        analysis: The analysis the plan was built from.
        actions: The planned actions, in the order they are applied.
        notes: Candidates the planner left alone, and why.
        eligible: Extra constraints the caller opted in.
    """

    preset: Preset
    analysis: Analysis
    actions: list[Action]
    notes: list[str]
    eligible: tuple = ()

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
        lines = [f"Preset {self.preset.value!r}:"]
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


def plan(model, preset: Preset | str = Preset.EXACT, *, eligible=()) -> Plan:
    """Plan the transformations ``preset`` would apply to ``model``.

    The model is not changed.

    Args:
        model: A constructed Pyomo model.
        preset: The :class:`~flexops.reformulate._base.Preset`, or its value.
        eligible: Constraints, beyond the registered relations, the
            transformations may change. Only pass constraints that are not
            conservation laws.

    Returns:
        The :class:`Plan`.

    Raises:
        FlexConfigError: If ``preset`` is not a known preset.
    """
    try:
        preset = Preset(preset)
    except ValueError as exc:
        allowed = ", ".join(repr(p.value) for p in Preset)
        raise FlexConfigError(
            f"preset must be one of {allowed}, got {preset!r}.", value=preset
        ) from exc
    eligible = tuple(eligible)
    context = PlanningContext(analysis=analyze(model, eligible))
    actions = []
    for transformation in TRANSFORMATIONS:
        if preset in transformation.presets:
            actions.extend(transformation.propose(context))
    return Plan(
        preset=preset,
        analysis=context.analysis,
        actions=actions,
        notes=context.notes,
        eligible=eligible,
    )


def explain(model, preset: Preset | str = Preset.EXACT, *, eligible=()) -> str:
    """Describe a model's nonlinear constraints and what ``preset`` would do.

    Args:
        model: A constructed Pyomo model.
        preset: The preset to plan for.
        eligible: Extra eligible constraints, as for :func:`plan`.

    Returns:
        The analysis summary followed by the plan, in plain English.
    """
    built = plan(model, preset, eligible=eligible)
    return f"{built.analysis}\n{built}"
