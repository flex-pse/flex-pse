"""Shared types for the reformulator: presets, actions and the transformation base."""

import dataclasses
import enum
from typing import Any, ClassVar

from pyomo.common.collections import ComponentSet


class Preset(enum.StrEnum):
    """How far the reformulator may move away from the model as built.

    * ``EXACT``: only rewrites that keep the same optimum.
    * ``SAFE``: also relaxations that are checked after the solve and repaired
      where they were not tight, so the final solution satisfies the model.
    * ``APPROXIMATE``: also approximations that make the clone a mixed-integer
      linear program (a factor on a grid, a function as a piecewise-linear
      curve). The solution is then polished on the original model with the
      integer decisions fixed.
    """

    EXACT = "exact"
    SAFE = "safe"
    APPROXIMATE = "approximate"


class Exactness(enum.StrEnum):
    """What a transformation guarantees about the solution it leads to.

    * ``EXACT``: the reformulated model has the same feasible set, once its
      solution is mapped back, as the original.
    * ``RELAXATION``: the reformulated model is larger; a solution must be
      checked against the original after the solve.
    * ``APPROXIMATION``: the reformulated model is a different, nearby model;
      the error is reported.
    """

    EXACT = "exact"
    RELAXATION = "relaxation"
    APPROXIMATION = "approximation"


@dataclasses.dataclass
class Action:
    """One planned use of a transformation on one constraint component.

    Attributes:
        transformation: The transformation's name.
        target: The full name of the constraint component it acts on.
        constraints: The ``ComponentUID`` of each constraint data it acts on.
            A UID finds the same constraint on a clone of the model.
        exactness: What the transformation guarantees.
        reason: A plain-English sentence on why it applies.
        details: Per-constraint data the transformation needs at apply time,
            index-aligned with ``constraints``.
        enabled: Whether ``Plan.skip`` has turned it off.
        step: The step that proposed it, and that applies it.
    """

    transformation: str
    target: str
    constraints: list[Any]
    exactness: Exactness
    reason: str
    details: list[Any] = dataclasses.field(default_factory=list)
    enabled: bool = True
    step: Any = dataclasses.field(default=None, repr=False, compare=False)


@dataclasses.dataclass
class PlanningContext:
    """What transformations share while a plan is built.

    Attributes:
        analysis: The model's :class:`~flexops.reformulate.analysis.Analysis`.
        claimed: Constraints an earlier transformation already acts on; a
            later one leaves them alone.
        notes: ``(constraint, reason)`` for each candidate left as it is; see
            :meth:`note`.
    """

    analysis: Any
    claimed: ComponentSet = dataclasses.field(default_factory=ComponentSet)
    notes: list[tuple[Any, str]] = dataclasses.field(default_factory=list)

    def note(self, constraint, reason: str) -> None:
        """Record why ``constraint`` was left as it is."""
        self.notes.append((constraint, reason))

    def summarized_notes(self) -> list[str]:
        """One line per constraint component and reason, for constraints left alone.

        A constraint a later transformation took on is not listed.
        """
        counts: dict[tuple[str, str], int] = {}
        for constraint, reason in self.notes:
            if constraint in self.claimed:
                continue
            key = (constraint.parent_component().name, reason)
            counts[key] = counts.get(key, 0) + 1
        return [
            f"{name}: {reason} ({count} point(s))."
            for (name, reason), count in counts.items()
        ]


class Transformation:
    """Base class of a reformulation step.

    A subclass proposes actions on the original model, applies them to the
    clone the solve runs on, and may recover values on the clone (for example
    a variable it eliminated) before the solution is copied back.

    Args:
        targets: Constraint components (or data) the step may act on; ``None``
            means every eligible constraint.
    """

    name: ClassVar[str]
    exactness: ClassVar[Exactness]
    presets: ClassVar[frozenset[Preset]]

    def __init__(self, targets=None):
        """Store the constraint data the step is limited to."""
        self.targets = None
        if targets is not None:
            self.targets = ComponentSet()
            for component in targets:
                datas = component.values() if component.is_indexed() else (component,)
                self.targets.update(datas)

    def candidates(self, context: PlanningContext) -> list[Any]:
        """Return the eligible, unclaimed analysis entries inside ``targets``."""
        return [
            info
            for info in context.analysis.nonlinear
            if info.eligible
            and info.constraint not in context.claimed
            and (self.targets is None or info.constraint in self.targets)
        ]

    def propose(self, context: PlanningContext) -> list[Action]:
        """Return the actions this transformation would take on the model."""
        raise NotImplementedError

    def apply(self, model, actions: list[Action], block) -> Any:
        """Apply ``actions`` to ``model`` (the clone), adding components to ``block``.

        Returns:
            Any state :meth:`recover` and later steps need.
        """
        raise NotImplementedError

    def recover(self, model, state) -> None:
        """Set values on ``model`` that the transformation removed from the solve."""

    def repair(self, model, state, tol: float) -> list[str]:
        """Undo the transformation where the solution shows it was not tight.

        Args:
            model: The solved clone.
            state: What :meth:`apply` returned.
            tol: How far off the original a point may be before it is repaired;
                a negative value repairs every point.

        Returns:
            The names of the constraints repaired; empty if none needed it.
        """
        return []
