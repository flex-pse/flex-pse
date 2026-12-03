"""Build and edit a reformulation plan before anything is changed."""

import dataclasses

from pyomo.common.collections import ComponentMap

from flexcore.exceptions import FlexConfigError
from flexops.core.registration import RelaxDirection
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


def plan(
    model,
    preset: Preset | str = Preset.SAFE,
    *,
    eligible=(),
    relax=None,
    discretize=None,
    n_levels: int = 8,
    pwl_points: int = 8,
) -> Plan:
    """Plan the transformations ``preset`` would apply to ``model``.

    The model is not changed.

    Args:
        model: A constructed Pyomo model.
        preset: The :class:`~flexops.reformulate._base.Preset`, or its value.
        eligible: Constraints, beyond the registered relations, the
            transformations may change. Only pass constraints that are not
            conservation laws.
        relax: A mapping (or ``(constraint, direction)`` pairs) from an
            eligible constraint (component or data) to the
            :class:`~flexops.core.registration.RelaxDirection` (or
            ``"ge"``/``"le"``) it may be relaxed in, overriding the direction
            its unit declared.
        discretize: For the ``approximate`` preset, ``(variable, levels)``
            pairs (or a ``ComponentMap``) giving the levels a variable
            (component or data) may take, overriding the automatic choice of
            factor and grid. Pyomo variables cannot be dict keys, so pass a
            list of pairs: ``[(m.unit.capacity, [250, 500, 1000])]``.
        n_levels: Number of evenly spaced levels for a factor chosen
            automatically.
        pwl_points: Breakpoints per piecewise-linear curve.

    Returns:
        The :class:`Plan`.

    Raises:
        FlexConfigError: If ``preset`` or a ``relax`` direction is not known.
    """
    try:
        preset = Preset(preset)
    except ValueError as exc:
        allowed = ", ".join(repr(p.value) for p in Preset)
        raise FlexConfigError(
            f"preset must be one of {allowed}, got {preset!r}.", value=preset
        ) from exc
    eligible = tuple(eligible)
    context = PlanningContext(
        analysis=analyze(model, eligible),
        directions=_directions(relax),
        levels=_levels(discretize),
        n_levels=n_levels,
        pwl_points=pwl_points,
    )
    actions = []
    for transformation in TRANSFORMATIONS:
        if preset in transformation.presets:
            actions.extend(transformation.propose(context))
    return Plan(
        preset=preset,
        analysis=context.analysis,
        actions=actions,
        notes=context.summarized_notes(),
        eligible=eligible,
    )


def _directions(relax) -> ComponentMap:
    """Expand a ``{constraint: direction}`` mapping to constraint data."""
    directions = ComponentMap()
    pairs = relax.items() if hasattr(relax, "items") else relax
    for component, direction in pairs or ():
        try:
            direction = RelaxDirection(direction)
        except ValueError as exc:
            allowed = ", ".join(repr(d.value) for d in RelaxDirection)
            raise FlexConfigError(
                f"relax direction must be one of {allowed}, got {direction!r}.",
                value=direction,
            ) from exc
        datas = component.values() if component.is_indexed() else (component,)
        for data in datas:
            directions[data] = direction
    return directions


def _levels(discretize) -> ComponentMap:
    """Expand ``(variable, levels)`` pairs to variable data."""
    levels = ComponentMap()
    pairs = discretize.items() if hasattr(discretize, "items") else discretize
    for component, values in pairs or ():
        values = tuple(sorted(float(v) for v in values))
        if not values:
            raise FlexConfigError(
                f"discretize needs at least one level for {component.name}.",
                value=component.name,
            )
        datas = component.values() if component.is_indexed() else (component,)
        for data in datas:
            levels[data] = values
    return levels


def explain(model, preset: Preset | str = Preset.SAFE, *, eligible=()) -> str:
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
