"""Reformulate a model before it is solved, without changing the model itself.

Typical use::

    import flexops.reformulate as fr

    print(fr.explain(m))                 # what is nonlinear, what would change
    result = fr.solve(m, "exact")         # solve a reformulated clone
    print(result.verification.ok)        # the original holds at the solution

    steps = [fr.EliminateDefinitionalProducts(), fr.PiecewiseLinearize(points=12)]
    result = fr.solve(m, steps)           # or build your own list of steps

Only eligible constraints are ever changed: the current form of each relation
a unit registered, plus any constraint passed as ``eligible=``. Conservation
laws are never registered, so they always stay exactly as built.

Public API:
    - :class:`Preset`, :class:`Exactness` -- what may change, and what it guarantees.
    - :class:`EliminateDefinitionalProducts`, :class:`RelaxEqualities`,
      :class:`DiscretizeFactor`, :class:`PiecewiseLinearize`, :func:`steps`
      -- the steps, and the default list for a preset.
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
from flexops.reformulate.transformations import (
    DiscretizeFactor,
    EliminateDefinitionalProducts,
    PiecewiseLinearize,
    RelaxEqualities,
    steps,
)

__all__ = [
    "Action",
    "Analysis",
    "DiscretizeFactor",
    "EliminateDefinitionalProducts",
    "Exactness",
    "PiecewiseLinearize",
    "Plan",
    "Preset",
    "Reformulation",
    "ReformulationResult",
    "RelaxEqualities",
    "TermKind",
    "Verification",
    "analyze",
    "explain",
    "plan",
    "reformulate",
    "solve",
    "steps",
    "verify",
]
