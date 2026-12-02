"""Read-only analysis: which constraints are nonlinear, and which may change.

:func:`analyze` walks a model's active constraints and records, for each
nonlinear one, the kinds of nonlinear terms it holds (a product of a binary and
a continuous variable, a product of two continuous variables, a general
function, ...) and whether the reformulator may touch it.

A constraint may be changed only if it is **eligible**: the current form of a
relation a unit registered with
:meth:`~flexops.core.ops_block.OpsBlockData.register_relation`, or a constraint
the caller opted in with ``eligible=``. Everything else is **protected**. Mass,
volume, energy and power balances are never registered, so they are protected
by construction and every transformation leaves them exactly as built.
"""

import dataclasses
import enum
from collections import defaultdict
from typing import Any

import pyomo.environ as pyo
from pyomo.common.collections import ComponentMap, ComponentSet
from pyomo.core.expr import identify_variables
from pyomo.repn import generate_standard_repn

from flexcore.solvers import ProblemClass, classify
from flexops.core.registration import RelationRecord, iter_io_registry


class TermKind(enum.StrEnum):
    """The kinds of nonlinear term the analysis tells apart."""

    BINARY_CONTINUOUS = "binary x continuous"
    INTEGER_CONTINUOUS = "integer x continuous"
    DISCRETE_DISCRETE = "discrete x discrete"
    CONTINUOUS_CONTINUOUS = "continuous x continuous"
    SQUARE = "square"
    GENERAL = "general nonlinear"


@dataclasses.dataclass
class ConstraintInfo:
    """What the analysis found about one nonlinear constraint.

    Attributes:
        constraint: The live ``ConstraintData``.
        repn: Its standard representation, with quadratic terms split out and
            fixed variables folded into constants.
        kinds: The kinds of nonlinear term it holds.
        eligible: Whether a transformation may change it.
        relation: The registered relation it is the current form of, if any.
        unit: The unit block that registered ``relation``, if any.
    """

    constraint: Any
    repn: Any
    kinds: frozenset[TermKind]
    eligible: bool
    relation: RelationRecord | None = None
    unit: Any = None

    @property
    def is_equality(self) -> bool:
        """Whether the constraint is an equality."""
        return self.constraint.equality


@dataclasses.dataclass
class Analysis:
    """The result of :func:`analyze`.

    Attributes:
        model: The analyzed model.
        problem_class: The model's class as :func:`~flexcore.solvers.classify`
            reports it.
        nonlinear: One entry per active nonlinear constraint, in model order.
    """

    model: Any
    problem_class: ProblemClass
    nonlinear: list[ConstraintInfo]
    _usage: ComponentMap | None = dataclasses.field(
        default=None, repr=False, init=False
    )

    def usage_count(self, var) -> int:
        """Count the active constraints and objectives ``var`` appears in.

        Computed on first use, since only some transformations need it.

        Args:
            var: A ``VarData`` of the analyzed model.

        Returns:
            The number of active constraints plus active objectives using it.
        """
        if self._usage is None:
            usage = ComponentMap()
            for kind in (pyo.Constraint, pyo.Objective):
                for data in self.model.component_data_objects(
                    kind, active=True, descend_into=True
                ):
                    expr = data.body if kind is pyo.Constraint else data.expr
                    for v in identify_variables(expr, include_fixed=False):
                        usage[v] = usage.get(v, 0) + 1
            self._usage = usage
        return self._usage.get(var, 0)

    def __str__(self) -> str:
        """Summarize the nonlinear constraints, one line per constraint component."""
        if not self.nonlinear:
            name = self.problem_class.value
            return f"Problem class {name}: no nonlinear constraints."
        groups: dict[str, list[ConstraintInfo]] = defaultdict(list)
        for info in self.nonlinear:
            groups[info.constraint.parent_component().name].append(info)
        lines = [
            f"Problem class {self.problem_class.value}: {len(self.nonlinear)} "
            f"nonlinear constraint(s) in {len(groups)} component(s)."
        ]
        for name, infos in groups.items():
            kinds = sorted({kind.value for info in infos for kind in info.kinds})
            status = "eligible" if infos[0].eligible else "protected"
            lines.append(
                f"  {name}: {len(infos)} point(s), {', '.join(kinds)}; {status}"
            )
        return "\n".join(lines)


def _constraint_datas(component):
    """Yield the ``ConstraintData`` objects of a scalar or indexed constraint."""
    if component.is_indexed():
        yield from component.values()
    else:
        yield component


def eligible_constraints(model, extra=()) -> ComponentMap:
    """Map each eligible ``ConstraintData`` to the relation and unit it came from.

    Args:
        model: The model to search.
        extra: Further constraints (components or data) the caller opts in;
            they map to ``(None, None)``.

    Returns:
        A ``ComponentMap`` from ``ConstraintData`` to ``(relation, unit)``.
    """
    found = ComponentMap()
    for unit, registry in iter_io_registry(model):
        for record in registry.relations:
            current = record.fitted if record.fitted is not None else record.constraint
            for data in _constraint_datas(current):
                found[data] = (record, unit)
    for component in extra:
        for data in _constraint_datas(component):
            found.setdefault(data, (None, None))
    return found


def _is_discrete(var) -> bool:
    return var.is_binary() or var.is_integer()


def term_kind(first, second) -> TermKind:
    """Classify the product of two variables.

    Args:
        first: One factor's ``VarData``.
        second: The other factor's ``VarData``.

    Returns:
        The :class:`TermKind` of ``first * second``.
    """
    if first is second:
        return TermKind.SQUARE
    first_discrete, second_discrete = _is_discrete(first), _is_discrete(second)
    if first_discrete and second_discrete:
        return TermKind.DISCRETE_DISCRETE
    if not first_discrete and not second_discrete:
        return TermKind.CONTINUOUS_CONTINUOUS
    discrete = first if first_discrete else second
    if discrete.is_binary():
        return TermKind.BINARY_CONTINUOUS
    return TermKind.INTEGER_CONTINUOUS


def analyze(model, eligible=()) -> Analysis:
    """Find every active nonlinear constraint and whether it may be changed.

    The model is not changed. Fixed variables count as constants, so a
    product with a fixed size (operations mode) is linear while the same
    product with a free size (design mode) is not.

    Args:
        model: A constructed Pyomo model.
        eligible: Constraints (components or data) to treat as eligible on top
            of the registered relations, for a user extension that is not a
            conservation law.

    Returns:
        The :class:`Analysis`.
    """
    eligible_map = eligible_constraints(model, eligible)
    nonlinear = []
    for con in model.component_data_objects(
        pyo.Constraint, active=True, descend_into=True
    ):
        degree = con.body.polynomial_degree()
        if degree is not None and degree <= 1:
            continue
        repn = generate_standard_repn(con.body, quadratic=True, compute_values=True)
        kinds = {term_kind(a, b) for a, b in repn.quadratic_vars}
        if repn.nonlinear_expr is not None:
            kinds.add(TermKind.GENERAL)
        if not kinds:
            continue
        relation, unit = eligible_map.get(con, (None, None))
        nonlinear.append(
            ConstraintInfo(
                constraint=con,
                repn=repn,
                kinds=frozenset(kinds),
                eligible=con in eligible_map,
                relation=relation,
                unit=unit,
            )
        )
    return Analysis(model=model, problem_class=classify(model), nonlinear=nonlinear)


def protected_constraints(model, eligible=()) -> ComponentSet:
    """Return every active constraint no transformation may change.

    Args:
        model: The model to search.
        eligible: Extra eligible constraints, as for :func:`analyze`.

    Returns:
        A ``ComponentSet`` of the active, non-eligible ``ConstraintData``.
    """
    eligible_map = eligible_constraints(model, eligible)
    return ComponentSet(
        con
        for con in model.component_data_objects(
            pyo.Constraint, active=True, descend_into=True
        )
        if con not in eligible_map
    )
