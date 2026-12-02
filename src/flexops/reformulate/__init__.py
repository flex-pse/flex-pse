"""Reformulate a model before it is solved, without changing the model itself.

Typical use::

    import flexops.reformulate as fr

    print(fr.explain(m))                 # what is nonlinear, what would change
    result = fr.solve(m, preset="exact")  # solve a reformulated clone
    print(result.verification.ok)        # the original holds at the solution

Only eligible constraints are ever changed: the current form of each relation
a unit registered, plus any constraint passed as ``eligible=``. Conservation
laws are never registered, so they always stay exactly as built.

Public API:
    - :class:`Preset`, :class:`Exactness` -- what may change, and what it guarantees.
    - :func:`analyze`, :class:`Analysis`, :class:`TermKind` -- read-only analysis.
    - :func:`plan`, :class:`Plan`, :class:`Action`, :func:`explain` -- planning.
    - :func:`reformulate`, :class:`Reformulation` -- apply a plan to a clone.
    - :func:`solve`, :class:`ReformulationResult`, :func:`verify`,
      :class:`Verification` -- solve, map back, and check.
"""

from flexops.reformulate._base import Action, Exactness, Preset
from flexops.reformulate.analysis import Analysis, TermKind, analyze
from flexops.reformulate.plan import Plan, explain, plan
from flexops.reformulate.solve import (
    Reformulation,
    ReformulationResult,
    Verification,
    reformulate,
    solve,
    verify,
)

__all__ = [
    "Action",
    "Analysis",
    "Exactness",
    "Plan",
    "Preset",
    "Reformulation",
    "ReformulationResult",
    "TermKind",
    "Verification",
    "analyze",
    "explain",
    "plan",
    "reformulate",
    "solve",
    "verify",
]
