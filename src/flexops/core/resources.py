"""Resource blocks: streams reached by Arcs, utilities read from the unit registry."""

import enum
import warnings
from collections.abc import Iterator
from dataclasses import dataclass

import pyomo.environ as pyo
from idaes.core import UnitModelBlockData, declare_process_block_class
from pyomo.common.config import ConfigValue
from pyomo.core.base.units_container import UnitsError, _PyomoUnit
from pyomo.environ import units as pyunits
from pyomo.network import Arc, Port
from pyomo.util.check_units import check_units_equivalent

from flexcore import nomenclature as nm
from flexcore.exceptions import FlexConfigError, FlexResourceWarning
from flexops.core.registration import ResourceTerm, iter_resource_terms
from flexops.core.serialize import _quantity
from flexops.core.task_block import TaskData, task_of
from flexops.core.time_block import find_time_block
from flexops.logic._records import record
from flexops.properties.simple_utility import SimpleUtilityData


class ResourceKind(enum.StrEnum):
    """How a resource in the graph is conserved."""

    STREAM = "stream"
    UTILITY = "utility"
    ARC = "arc"
    OPEN = "open"


class ErrorType(enum.StrEnum):
    """How :func:`verify_resources` reports a one-sided balance."""

    WARN = "warn"
    ERROR = "error"


@dataclass
class GraphResource:
    """One resource node of a :class:`ResourceGraph`.

    Attributes:
        kind: How the resource is conserved.
        edges: Signed contribution of each task to the resource.
    """

    kind: ResourceKind
    edges: list[ResourceTerm]


@dataclass
class ResourceGraph:
    """The bipartite graph of tasks and resources under a block.

    Attributes:
        tasks: Task blocks, or lone units serving as tasks, with at least one edge,
            in model order.
        resources: Resources by name. A stream, a utility or an Arc appears under
            its own block's name, and an open resource under the registered name.
    """

    tasks: list
    resources: dict[str, GraphResource]

    def connections(self, task) -> set[tuple[str, bool]]:
        """Return the resource connections a task presents.

        Args:
            task: An entry of :attr:`tasks`.

        Returns:
            A ``(resource name, whether the task supplies it)`` pair for each
            connection. A task with the same set can replace this one.
        """
        return {
            (name, edge.coeff > 0)
            for name, entry in self.resources.items()
            if entry.kind is not ResourceKind.ARC
            for edge in entry.edges
            if task_of(edge.unit) is task
        }


def _live_arcs(block) -> Iterator:
    """Yield each Arc under ``block`` that conserves its flow.

    Args:
        block: Block to search.

    Yields:
        Arc data objects that are active or already expanded.
    """
    for arc in block.component_data_objects(Arc, active=None, descend_into=True):
        if arc.active or arc.expanded_block is not None:
            yield arc


def _arc_connected_ids(scope) -> set[int]:
    """Return the ids of every variable on a port an Arc connects.

    Args:
        scope: Block whose model holds the arcs.

    Returns:
        ``id()`` of each Var data object found on a connected port, and of each
        variable a connected utility port sums.
    """
    ids: set[int] = set()
    for arc in _live_arcs(scope.model()):
        for port in arc.ports:
            found = list(port.vars.values())
            utility = getattr(port, "_flex_utility", None)
            if utility is not None:
                registry = port.parent_block()._io_registry
                found.extend(registry.utility_draws.get(utility[0], []))
            for var in found:
                members = var.values() if var.is_indexed() else (var,)
                ids.update(id(member) for member in members)
    return ids


def _arc_conserved(scope, terms: list[ResourceTerm]) -> list[ResourceTerm]:
    """Return the terms whose variable is a flow an Arc already conserves.

    Args:
        scope: Block whose model holds the arcs.
        terms: Terms to check.

    Returns:
        The terms sitting on a connected port or metering the ports of a unit an
        Arc connects.
    """
    connected = _arc_connected_ids(scope)
    connected_units = {
        id(port.parent_block())
        for arc in _live_arcs(scope.model())
        for port in arc.ports
    }
    found = []
    for term in terms:
        members = term.var.values() if term.var.is_indexed() else (term.var,)
        meters_ports = id(term.unit) in connected_units and any(
            record.var is term.var for record in term.unit._io_registry.boundary
        )
        if meters_ports or any(id(member) in connected for member in members):
            found.append(term)
    return found


def _port_package(port):
    """Return the property package of the state block behind a port, if it has one."""
    member = next(iter(port.vars.values()))
    first = next(iter(member.values())) if member.is_indexed() else member
    return getattr(first.parent_block(), "params", None)


def _package_class(package):
    """Return a property package's declared class, or ``NoneType`` for none."""
    return type(None) if package is None else package.process_block_class()


def _live_port_arcs(port) -> list:
    """Return the arcs on a port that are active or already expanded."""
    return [
        arc
        for arc in port.arcs(active=None)
        if arc.active or arc.expanded_block is not None
    ]


def _check_units_match(node, port, far, arc) -> None:
    """Raise unless a far port carries each of a resource port's states in its units.

    Args:
        node: The stream resource.
        port: Its inlet or outlet.
        far: The port at the arc's other end.
        arc: The arc.

    Raises:
        FlexConfigError: If a state is missing from the far port or its units differ.
    """
    unit = far.parent_block()
    for name, var in port.vars.items():
        ours = next(iter(var.values())) if var.is_indexed() else var
        other = far.vars.get(name)
        if other is None:
            raise FlexConfigError(
                f"{unit.name!r} has no {name!r} on {far.name!r}, but {arc.name!r} "
                f"joins it to {node.name!r}, whose property package carries it.",
                field="units",
                value=name,
            )
        theirs = next(iter(other.values())) if other.is_indexed() else other
        if not check_units_equivalent(ours, theirs):
            raise FlexConfigError(
                f"{unit.name!r} has {name!r} in {pyunits.get_units(theirs)}, but "
                f"{arc.name!r} joins it to {node.name!r}, which holds it in "
                f"{pyunits.get_units(ours)}. Units must match at a connection.",
                field="units",
                value=name,
            )


def _check_utility_end(node, far, arc) -> None:
    """Raise unless the far end of a utility's arc carries that same utility.

    Args:
        node: The utility resource.
        far: The port at the arc's other end.
        arc: The arc.

    Raises:
        FlexConfigError: If ``far`` is a material port, or carries another utility.
    """
    unit = far.parent_block()
    utility = getattr(far, "_flex_utility", None)
    if utility is None:
        package = _port_package(far)
        utility = (
            (package.config.resource, package.kind)
            if isinstance(package, SimpleUtilityData)
            else None
        )
    if utility is None:
        raise FlexConfigError(
            f"{arc.name!r} joins {node.name!r}, the utility {node.utility_name!r}, to "
            f"{far.name!r}, a material port. Connect a unit's "
            f"'{nm.UTILITY_PORT_PREFIX}{node.utility_name}' port instead.",
            field="port",
            value=unit.name,
        )
    if utility[0] != node.utility_name:
        raise FlexConfigError(
            f"{arc.name!r} joins {far.name!r}, which carries {utility[0]!r}, to "
            f"{node.name!r}, which carries {node.utility_name!r}.",
            field="port",
            value=unit.name,
        )


def _check_node_port(node, port) -> None:
    """Raise unless a node port's arcs run the right way from matching, active units.

    Args:
        node: The resource.
        port: Its inlet or outlet.

    Raises:
        FlexConfigError: If an arc runs the wrong way through the port, joins a
            unit on another package class, another utility or different units, or
            joins a deactivated unit.
    """
    package = node.config.property_package
    for arc in _live_port_arcs(port):
        if (arc.source is port) == (port is node.inlet):
            raise FlexConfigError(
                f"{arc.name!r} runs the wrong way through {port.name!r}: a resource's "
                "inlet is an Arc's destination and its outlet an Arc's source.",
                field="port",
                value=port.name,
            )
        far = arc.source if arc.destination is port else arc.destination
        unit = far.parent_block()
        if node.utility is not None:
            _check_utility_end(node, far, arc)
        else:
            far_package = _port_package(far)
            far_class = _package_class(far_package)
            if getattr(far, "_flex_utility", None) is not None:
                raise FlexConfigError(
                    f"{arc.name!r} joins {far.name!r}, a utility port, to "
                    f"{node.name!r}, a material stream. Connect it to a Resource "
                    "on a SimpleUtility.",
                    field="port",
                    value=unit.name,
                )
            if far_class is not _package_class(package):
                raise FlexConfigError(
                    f"{unit.name!r} uses {far_class.__name__}, but {arc.name!r} joins "
                    f"it to {node.name!r}, which uses "
                    f"{_package_class(package).__name__}.",
                    field="property_package",
                    value=unit.name,
                )
        _check_units_match(node, port, far, arc)
        if not unit.active:
            raise FlexConfigError(
                f"{unit.name!r} is deactivated, but {arc.name!r} still joins it to "
                f"{node.name!r}, so its flow is no longer tied to anything. To "
                "switch a unit off, fix its flow to zero instead.",
                field="port",
                value=unit.name,
            )


def _check_utility_port(port) -> None:
    """Raise unless every arc on a unit's utility port comes from that utility's outlet.

    A utility port carries what its unit draws, negative when the unit supplies the
    utility, so it always connects from a utility resource's outlet. Into an inlet,
    or straight to another unit, the sign would be lost.

    Args:
        port: A unit's ``utility_<name>`` port.

    Raises:
        FlexConfigError: If an arc on it reaches anything else.
    """
    name = port._flex_utility[0]
    for arc in _live_port_arcs(port):
        far = arc.source if arc.destination is port else arc.destination
        node = far.parent_block()
        if not (isinstance(node, ResourceData) and far is node.outlet):
            raise FlexConfigError(
                f"{arc.name!r} joins {port.name!r} to {far.name!r}. A utility port "
                f"carries what its unit draws of {name!r}, negative when the unit "
                "supplies it, so connect it from the outlet of a Resource on that "
                "utility, whether the unit draws or supplies.",
                field="port",
                value=port.name,
            )


def stream_flow_rule(port, name: str, index_set) -> None:
    """Expand a port's flow over its arcs, conserving it across fan-in and fan-out.

    Args:
        port: The port being expanded.
        name: Name of the flow on the port.
        index_set: Index set of the flow.

    Raises:
        FlexConfigError: If the port already has an expanded arc, an undirected arc
            shares a port with another arc or touches a resource, a resource's
            arcs fail its checks, a utility port reaches anything but its
            utility's outlet, or a resource's flow was fixed by hand.

    Warns:
        FlexResourceWarning: The first time a resource's port is expanded, if its
            balance forces its flows to zero.
    """
    arcs = port.arcs(active=True)
    if any(not arc.active for arc in _live_port_arcs(port)):
        raise FlexConfigError(
            f"{port.name!r} already has an expanded arc, and its equations can't take "
            "a new one. Add every arc on a port before expanding.",
            field="port",
            value=port.name,
        )
    node = port.parent_block()
    is_node = isinstance(node, ResourceData)
    if not all(arc.directed for arc in arcs):
        if is_node or len(arcs) > 1:
            raise FlexConfigError(
                f"{port.name!r} has an undirected arc, which conserves flow only "
                "between two ports. Give the arc a source and a destination.",
                field="port",
                value=port.name,
            )
        Port.Equality(port, name, index_set)
        return
    if getattr(port, "_flex_utility", None) is not None:
        _check_utility_port(port)
    member = port.vars[name]
    if is_node:
        _check_node_port(node, port)
        if not getattr(node, "_flex_verified", False):
            # every arc exists by now, so the balance's sides are final
            node._flex_verified = True
            _check_beside_grid(node)
            _verify_node(node, ErrorType.WARN)
        # open a side closed at zero, off the bound where an interior point stalls
        far = arcs[0].source if arcs[0].destination is port else arcs[0].destination
        for key in index_set:
            if not member[key].fixed or member[key].value != 0:
                raise FlexConfigError(
                    f"{port.name!r}: {member[key].name!r} was changed before arcs were "
                    "expanded. Set a resource's flow through its arcs' units.",
                    field="port",
                    value=port.name,
                )
            member[key].unfix()
            member[key].set_value(pyo.value(far.vars[name][key], exception=False))
    first = member[next(iter(index_set))]
    for arc in arcs:
        one_to_one = (
            len(arc.source.dests(active=True)) == 1
            and len(arc.destination.sources(active=True)) == 1
        )
        block = arc.expanded_block
        if not one_to_one and block.component(name) is None:
            # Pyomo would create this flow without units
            block.add_component(
                name,
                pyo.Var(index_set, domain=first.domain, units=pyunits.get_units(first)),
            )
    Port.Extensive(port, name, index_set, include_splitfrac=False)


def sums_over_arcs(port, name: str) -> bool:
    """Return whether a port member is extensive, summed over the port's arcs.

    Args:
        port: The port.
        name: Name of the member.

    Returns:
        ``True`` for ``Port.Extensive`` and :func:`stream_flow_rule`.
    """
    return port.rule_for(name) in (Port.Extensive, stream_flow_rule)


def check_shared_ports(block) -> None:
    """Raise if a port with several arcs has no member summed over them.

    A port can take any number of arcs when its flow is extensive: each arc then
    carries its own share, and the port's flow is their sum. On a port whose members
    are all equalities, every arc would carry the whole flow.

    Args:
        block: Block to search, usually the whole model.

    Raises:
        FlexConfigError: If such a port has more than one arc.
    """
    for port in block.component_data_objects(Port, descend_into=True):
        arcs = _live_port_arcs(port)
        if len(arcs) > 1 and not any(sums_over_arcs(port, name) for name in port.vars):
            raise FlexConfigError(
                f"{port.name!r} has {len(arcs)} arcs, but none of its members is "
                "summed over arcs, so each arc would carry the whole flow. Give it "
                "one arc, or connect the units through a Resource.",
                field="port",
                value=port.name,
            )


def conserve_flow(port, flow_name: str) -> None:
    """Put a port's flow under :func:`stream_flow_rule`.

    Args:
        port: The port.
        flow_name: Name of the flow on the port.
    """
    member = port.vars[flow_name]
    port.remove(flow_name)
    port.add(member, flow_name, rule=stream_flow_rule)


HOLDUP_ENDS = ("free", "cyclic", "at_least_initial")
"""What a holdup's last level must be: anything, its initial level, or at least it."""


def _holdup_domain(value):
    """Check a Resource's ``holdup`` option and fill in its defaults.

    Args:
        value: ``None``, or a mapping with ``initial``, ``lower``, ``upper`` and
            ``end``, all optional.

    Returns:
        ``None``, or a dict with all four keys.

    Raises:
        FlexConfigError: If a key is unknown or ``end`` is not one of
            :data:`HOLDUP_ENDS`.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise FlexConfigError(
            "holdup must be a dict with initial, lower, upper and end.",
            field="holdup",
            value=value,
        )
    unknown = set(value) - {"initial", "lower", "upper", "end"}
    if unknown:
        raise FlexConfigError(
            f"holdup has unknown keys {sorted(unknown)}; it takes initial, lower, "
            "upper and end.",
            field="holdup",
            value=sorted(unknown),
        )
    holdup = {"initial": 0.0, "lower": 0.0, "upper": None, "end": "free", **value}
    if holdup["end"] not in HOLDUP_ENDS:
        raise FlexConfigError(
            f"holdup end must be one of {HOLDUP_ENDS}, not {holdup['end']!r}.",
            field="holdup",
            value=holdup["end"],
        )
    return holdup


@declare_process_block_class("Resource")
class ResourceData(UnitModelBlockData):
    """A resource node: what enters it equals what leaves it at every step.

    A resource has no limits and no price. Where the process meets the outside, a
    task does the work: a ``Feed`` supplies a resource and a ``Product`` takes it,
    with their limits and prices, so a feed is a ``Feed`` task plus a resource node,
    and a final product a resource node plus a ``Product`` task.

    With ``holdup``, the node keeps an inventory instead: ``level[t]`` is the last
    level plus what entered minus what left over the step, between ``lower`` and
    ``capacity``. That is the RTN balance with excess resource. A store with its
    own physics, like a battery or a tank, stays a task.
    """

    CONFIG = UnitModelBlockData.CONFIG()
    CONFIG.get("dynamic").set_default_value(False)
    CONFIG.get("has_holdup").set_default_value(False)
    CONFIG.declare(
        "property_package",
        ConfigValue(
            default=None,
            description="Property block setting the resource's states and units. "
            "A SimpleUtility makes a utility (electricity or a fuel), any other a "
            "material stream. Both are reached by arcs.",
        ),
    )
    CONFIG.declare(
        "holdup",
        ConfigValue(
            default=None,
            domain=_holdup_domain,
            description="None for a strict node (what enters equals what leaves). "
            "A dict gives the node a level instead: initial (default 0), lower "
            "(default 0), upper (default none, no capacity) and end, one of 'free' "
            "(default), 'cyclic' (the last level equals initial) or "
            "'at_least_initial'. Levels are quantities in flow units times time, "
            "e.g. 50 * m**3 for a flow in m**3/hr; a plain number is in flow units "
            "times hours.",
        ),
    )

    @property
    def utility(self) -> SimpleUtilityData | None:
        """The utility package, or ``None`` for a material stream."""
        package = self.config.property_package
        return package if isinstance(package, SimpleUtilityData) else None

    @property
    def utility_name(self) -> str | None:
        """The utility's name, which names units' ports for it, or ``None``."""
        utility = self.utility
        return None if utility is None else utility.config.resource

    def build(self) -> None:
        """Build the ports, the flow balance and one value of each other state.

        The flow balance is strict, or a level when ``holdup`` is given.

        Raises:
            FlexConfigError: If the property package is missing or the block is
                indexed.
        """
        super().build()
        package = self.config.property_package
        if package is None or self.parent_component().is_indexed():
            raise FlexConfigError(
                f"Resource {self.name!r} needs a property_package, and can't be "
                "indexed: a spec has no form for that.",
                field="property_package",
            )
        time_index = find_time_block(self.model()).time_index
        self.inlet_state = package.build_state_block(time_index=time_index)
        self.outlet_state = package.build_state_block(time_index=time_index)
        flow_name = package.get_flow_basis_var_name()
        inlet_vars = self.inlet_state.define_state_vars()
        outlet_vars = self.outlet_state.define_state_vars()
        for port_name, add in (
            ("inlet", self.add_inlet_port),
            ("outlet", self.add_outlet_port),
        ):
            state = self.find_component(f"{port_name}_state")
            conserve_flow(add(name=port_name, block=state), flow_name)
        inlet_vars[flow_name].fix(0.0)
        outlet_vars[flow_name].fix(0.0)
        holdup = self.config.holdup
        for name, inlet_var in inlet_vars.items():
            if name == flow_name and holdup is not None:
                self._build_holdup(inlet_var, outlet_vars[name], holdup)
                continue
            outlet_var = outlet_vars[name]

            def _relate(_, *index, _in=inlet_var, _out=outlet_var):
                key = index[0] if len(index) == 1 else index
                return _in[key] == _out[key]

            self.add_component(
                "balance" if name == flow_name else f"{name}_equal",
                pyo.Constraint(
                    inlet_var.index_set(),
                    rule=_relate,
                    doc=f"The {name} entering the resource equals what leaves.",
                ),
            )
        fields = {}
        if holdup is not None:
            fields["holdup"] = self._holdup_record(holdup)
        record(
            self.model(),
            "resource",
            name=self.getname(fully_qualified=True),
            property_package=package.getname(fully_qualified=True),
            **fields,
        )

    def _build_holdup(self, inlet_var, outlet_var, holdup: dict) -> None:
        """Build the level, its bounds and its balance in place of the flow balance.

        Args:
            inlet_var: The inlet flow, indexed by time and at most one phase.
            outlet_var: The outlet flow, indexed the same way.
            holdup: The checked ``holdup`` option.

        Raises:
            FlexConfigError: If the flow has more than one phase, or a level is not
                in flow units times time.
        """
        tb = find_time_block(self.model())
        times = list(tb.time_index)
        keys = {t: [] for t in times}
        for key in inlet_var.index_set():
            keys[key[0] if isinstance(key, tuple) else key].append(key)
        if any(len(found) != 1 for found in keys.values()):
            raise FlexConfigError(
                f"Resource {self.name!r} has a holdup, but its flow has more than "
                "one value per step, so the node can't keep one level. Use a "
                "package with one phase.",
                field="holdup",
            )
        flow_units = pyunits.get_units(inlet_var[keys[times[0]][0]])
        units = self._level_units(holdup, flow_units)
        self.level_units = units

        def _value(name):
            given = holdup[name]
            if given is None:
                return None
            if isinstance(given, (int, float)):
                given = given * flow_units * pyunits.hr
            return pyo.value(pyunits.convert(given, to_units=units))

        initial, lower, upper = (_value(n) for n in ("initial", "lower", "upper"))
        self._holdup_levels = {"initial": initial, "lower": lower, "upper": upper}
        self.capacity = pyo.Var(
            initialize=upper,
            bounds=(0.0, None),
            units=units,
            doc="Largest level the node can hold. Fixed at holdup's upper; unfix "
            "it to size the store. None means no capacity.",
        )
        if upper is not None:
            self.capacity.fix(upper)
        self.level_init = pyo.Param(
            initialize=initial,
            mutable=True,
            units=units,
            doc="Level before the first step (rolling-horizon initial state).",
        )
        tb.register_initial_state(self.level_init)
        self.level = pyo.Var(
            times,
            bounds=(lower, None),
            initialize=initial,
            units=units,
            doc="Level at the end of each step.",
        )

        @self.Constraint(
            times,
            doc="level[t] == level[t-1] + dt*(in[t] - out[t]); the first step "
            "starts from level_init.",
        )
        def balance(b, t):
            position = times.index(t)
            previous = b.level[times[position - 1]] if position else b.level_init
            key = keys[t][0]
            change = pyunits.convert(
                tb.dt * (inlet_var[key] - outlet_var[key]), to_units=units
            )
            return b.level[t] == previous + change

        if upper is not None:

            @self.Constraint(times, doc="The level stays within the capacity.")
            def level_capacity(b, t):
                return b.level[t] <= b.capacity

        end = holdup["end"]
        if end == "cyclic":
            self.level_end = pyo.Constraint(
                expr=self.level[times[-1]] == self.level_init,
                doc="The last level equals the initial level.",
            )
        elif end == "at_least_initial":
            self.level_end = pyo.Constraint(
                expr=self.level[times[-1]] >= self.level_init,
                doc="The last level is at least the initial level.",
            )

    def _level_units(self, holdup: dict, flow_units):
        """Return the units the level is kept in.

        Args:
            holdup: The checked ``holdup`` option.
            flow_units: Units of the flow.

        Returns:
            The units of the first level given with units, else flow units times
            hours.

        Raises:
            FlexConfigError: If a level's units are not flow units times time.
        """
        # Pyomo keeps m**3/h*h as written; pint cancels it to m**3.
        default = _PyomoUnit(
            pyunits._get_pint_units(flow_units * pyunits.hr), pyunits._pint_registry
        )
        chosen = None
        for name in ("initial", "lower", "upper"):
            given = holdup[name]
            if given is None or isinstance(given, (int, float)):
                continue
            given_units = pyunits.get_units(given)
            try:
                pyunits.convert_value(1.0, from_units=given_units, to_units=default)
            except UnitsError:
                raise FlexConfigError(
                    f"Resource {self.name!r}: holdup {name} is in {given_units}, "
                    f"but a level is a flow in {flow_units} times a time.",
                    field="holdup",
                    value=name,
                ) from None
            chosen = chosen if chosen is not None else given_units
        return chosen if chosen is not None else default

    def _holdup_record(self, holdup: dict) -> dict:
        """Return the holdup option as spec data, every level in the level's units."""
        fields = {"end": holdup["end"]}
        for name, value in self._holdup_levels.items():
            if value is not None:
                fields[name] = _quantity(value, self.level_units, f"holdup {name}")
        return fields


def _report_one_sided(message: str, error_type: ErrorType, resource: str) -> None:
    """Warn or raise about a balance that forces its flows to zero.

    Args:
        message: What's wrong.
        error_type: How to report it.
        resource: Name of the resource, for the error.

    Raises:
        FlexConfigError: If ``error_type`` is ``ERROR``.
    """
    if error_type is ErrorType.ERROR:
        raise FlexConfigError(message, field="property_package", value=resource)
    warnings.warn(message, FlexResourceWarning, stacklevel=3)


def _sides(node) -> tuple[bool, bool]:
    """Return whether anything can supply a resource, and whether anything can take it.

    Args:
        node: The resource.

    Returns:
        ``(has_supply, has_consumer)``. A material stream is supplied through its
        inlet and taken through its outlet. A power utility's units all draw from
        its outlet, so it also has a supply when one of them can supply power, and a
        consumer when two units share it (a lone unit can't balance itself).
    """
    inlet_arcs = _live_port_arcs(node.inlet)
    outlet_arcs = _live_port_arcs(node.outlet)
    has_supply, has_consumer = bool(inlet_arcs), bool(outlet_arcs)
    utility = node.utility
    if utility is not None and utility.kind is nm.UtilityKind.POWER:
        units = [arc.destination.parent_block() for arc in outlet_arcs]
        has_supply = has_supply or any(
            getattr(unit, "supplies_power", False) for unit in units
        )
        has_consumer = bool(units) and (len(units) > 1 or bool(inlet_arcs))
    return has_supply, has_consumer


def check_stream_arcs(block) -> None:
    """Check every arc on the resources under ``block``.

    Args:
        block: A plant, network or the whole model.

    Raises:
        FlexConfigError: If an arc runs the wrong way through a resource's port,
            joins an incompatible package, another utility or a deactivated unit, or
            an electricity resource sits beside a ``GridConnection``.
    """
    for candidate in block.component_data_objects(
        pyo.Block, active=True, descend_into=True
    ):
        if isinstance(candidate, ResourceData):
            _check_node_port(candidate, candidate.inlet)
            _check_node_port(candidate, candidate.outlet)
            _check_beside_grid(candidate)


def _check_beside_grid(node) -> None:
    """Raise if an electricity resource sits beside a unit that holds the power balance.

    Args:
        node: The resource.

    Raises:
        FlexConfigError: If ``node`` carries power and a ``GridConnection`` shares
            its parent.
    """
    utility = node.utility
    if utility is None or utility.kind is not nm.UtilityKind.POWER:
        return
    for block in node.parent_block().component_data_objects(
        pyo.Block, active=True, descend_into=True
    ):
        if getattr(block, "closes_power_balance", False):
            # TODO(#147): give GridConnection a utility port instead.
            raise FlexConfigError(
                f"{block.name!r} is a GridConnection, which already holds this "
                f"plant's power balance, so remove {node.name!r}.",
                field="property_package",
                value=node.utility_name,
            )


def _verify_node(node, error_type: ErrorType) -> None:
    """Report a resource whose balance forces its flows to zero.

    Args:
        node: The resource.
        error_type: How to report it.

    Raises:
        FlexConfigError: If nothing can supply it, or nothing can take it, while
            something is connected, and ``error_type`` is ``ERROR``.
    """
    if node.config.holdup is not None:
        return  # a level can fill with nothing taking it, or drain with no supply
    if not (_live_port_arcs(node.inlet) or _live_port_arcs(node.outlet)):
        return
    has_supply, has_consumer = _sides(node)
    if has_supply and has_consumer:
        return
    missing = "nothing supplying it" if not has_supply else "nothing taking it"
    hint = (
        "Connect a Feed or another unit to its inlet"
        if not has_supply
        else "Connect a Product or another unit to its outlet"
    )
    if node.utility is not None and node.utility.kind is nm.UtilityKind.POWER:
        hint = (
            "Connect a unit that can supply power (a custom one sets "
            "supplies_power = True) or a Feed of electricity, next to what draws it"
        )
    _report_one_sided(
        f"Resource {node.name!r} has {missing}, so its balance forces its flows to "
        f"zero. {hint}.",
        error_type,
        node.name,
    )


def verify_resources(block, *, error_type: ErrorType | str = ErrorType.WARN) -> None:
    """Check every resource under ``block`` against the model as it is now.

    Arc expansion runs the same checks on each resource it expands, warning about a
    one-sided balance, so a model built by hand is checked too. Call this with
    ``error_type="error"`` to make that an error, before arcs are expanded, or after
    changing the model.

    Args:
        block: A plant, network or the whole model.
        error_type: How to report a one-sided balance: ``"warn"`` or ``"error"``.

    Raises:
        FlexConfigError: If ``error_type`` is unknown, a resource's arc runs the wrong
            way, joins an incompatible package, another utility or a deactivated
            unit, an electricity resource sits beside a ``GridConnection``, or, with
            ``error_type`` ``"error"``, a balance is one-sided.

    Warns:
        FlexResourceWarning: If ``error_type`` is ``"warn"`` and a balance is
            one-sided.
    """
    try:
        error_type = ErrorType(error_type)
    except ValueError as exc:
        raise FlexConfigError(
            f"error_type must be 'warn' or 'error', got {error_type!r}.",
            field="error_type",
            value=error_type,
        ) from exc
    check_stream_arcs(block)
    for candidate in block.component_data_objects(
        pyo.Block, active=True, descend_into=True
    ):
        if isinstance(candidate, ResourceData):
            _verify_node(candidate, error_type)


def _inside_one_task(first, second) -> bool:
    """Return whether two blocks both sit in the same :class:`Task`."""
    task = task_of(first)
    return isinstance(task, TaskData) and task is task_of(second)


def _is_under(candidate, block) -> bool:
    """Return whether ``candidate`` is ``block`` or sits somewhere below it."""
    while candidate is not None:
        if candidate is block:
            return True
        candidate = candidate.parent_block()
    return False


def _arc_flow(arc, port):
    """Return the variable carrying an arc's flow, seen from one of its ports.

    Args:
        arc: The arc.
        port: The port on the arc to read a one-to-one flow from.

    Returns:
        The arc's own flow if expansion made one, or the port's flow if the arc is
        the only one on both its ports, or ``None`` if it isn't known yet.
    """
    utility = getattr(port, "_flex_utility", None)
    package = _port_package(port)
    if utility is not None:
        name = nm.UTILITY_FLOWS[utility[1]]
    else:
        name = None if package is None else package.get_flow_basis_var_name()
    block = arc.expanded_block
    own = None if block is None or name is None else block.component(name)
    if own is not None:
        return own
    shared = any(len(end.arcs(active=None)) > 1 for end in arc.ports)
    return None if shared or name is None else port.vars.get(name)


def resource_graph(block) -> ResourceGraph:
    """Return the tasks, resources and edges under ``block``.

    Args:
        block: A plant, network or the whole model.

    Returns:
        The graph. A resource's edges are the arcs that reach units or resources
        under ``block``, wherever the resource sits. An Arc between tasks is a
        private two-edge ``ARC`` resource, an Arc inside a task isn't in the graph,
        and terms units register but no arc connects (electricity billed through a
        tariff, say) are ``OPEN`` under their registered name.
    """
    nodes = [
        candidate
        for candidate in block.component_data_objects(
            pyo.Block, active=True, descend_into=True
        )
        if isinstance(candidate, ResourceData)
    ]
    resources = {
        node.name: GraphResource(
            ResourceKind.STREAM if node.utility is None else ResourceKind.UTILITY, []
        )
        for node in nodes
    }
    for name, terms in iter_resource_terms(block).items():
        conserved = {id(term) for term in _arc_conserved(block, terms)}
        rest = [term for term in terms if id(term) not in conserved]
        if rest:
            resources[name] = GraphResource(ResourceKind.OPEN, rest)
    for arc in _live_arcs(block.model()):
        source, destination = arc.ports
        ends = ((source, 1.0), (destination, -1.0))
        if not any(_is_under(port.parent_block(), block) for port, _ in ends):
            continue
        owners = [port.parent_block() for port, _ in ends]
        if _inside_one_task(*owners):
            continue
        if not any(isinstance(owner, ResourceData) for owner in owners):
            resources[arc.name] = GraphResource(
                ResourceKind.ARC,
                [
                    ResourceTerm(
                        arc.name, _arc_flow(arc, port), coeff, port.parent_block()
                    )
                    for port, coeff in ends
                ],
            )
            continue
        for port, coeff in ends:
            owner = port.parent_block()
            if isinstance(owner, ResourceData):
                far = source if port is destination else destination
                # what leaves a port's far end enters the resource, and vice versa
                resources.setdefault(
                    owner.name, GraphResource(ResourceKind.STREAM, [])
                ).edges.append(
                    ResourceTerm(
                        owner.name, _arc_flow(arc, far), -coeff, far.parent_block()
                    )
                )
    tasks = dict.fromkeys(
        task_of(edge.unit)
        for entry in resources.values()
        for edge in entry.edges
        if not isinstance(edge.unit, ResourceData)
    )
    return ResourceGraph(list(tasks), resources)


def _units_of(block) -> list:
    """Return the units a lone unit or a ``Task`` stands for."""
    if isinstance(block, TaskData):
        return [
            unit
            for unit in block.component_data_objects(pyo.Block, descend_into=True)
            if hasattr(unit, "_io_registry") and not isinstance(unit, ResourceData)
        ]
    return [block]


def task_problems(block) -> list[str]:
    """Return why a unit or a ``Task`` isn't a task of a pure resource-task network.

    A unit is a task by itself when every arc on its ports reaches a resource, so a
    lone unit needs no ``Task`` around it. A ``Task`` is only for grouping several
    units: arcs between its own units are internal, and every other arc has to
    reach a resource. A ``Feed`` or ``Product`` is a task like any other, and the
    resource it connects to names what it supplies or takes, so it must not set
    ``resource_name`` as well.

    Args:
        block: A unit or a ``Task``.

    Returns:
        One message per problem, empty when ``block`` is a task.
    """
    problems = []
    for unit in _units_of(block):
        resource_name = getattr(getattr(unit, "config", None), "resource_name", None)
        if resource_name is not None and unit._io_registry.boundary:
            problems.append(
                f"{unit.name!r} sets resource_name={resource_name!r}. In a "
                "resource-task network the Resource it connects to names what it "
                "supplies or takes, so leave resource_name unset."
            )
        for port in unit.component_data_objects(Port, descend_into=False):
            for arc in _live_port_arcs(port):
                far = arc.source if arc.destination is port else arc.destination
                owner = far.parent_block()
                if isinstance(owner, ResourceData) or _inside_one_task(unit, owner):
                    continue
                problems.append(
                    f"{unit.name!r} connects {port.local_name!r} to {owner.name!r} "
                    f"directly through {arc.name!r}. Connect it through a Resource, "
                    "or group both units in one Task."
                )
    return problems


def validate_rtn(model) -> None:
    """Check a model is a pure resource-task network and record that on it.

    It checks the model as it is when called, and sets ``model.rtn_validated`` to the
    outcome. Call it again after changing the model.

    Args:
        model: The whole model.

    Raises:
        FlexConfigError: If a unit or ``Task`` isn't a task (see
            :func:`task_problems`), an Arc joins two resources, or a resource sits
            inside a task. The message lists them all.
    """
    model.rtn_validated = False
    problems = [
        f"{block.name!r} is a resource inside a task; move it to the plant."
        for block in model.component_data_objects(pyo.Block, descend_into=True)
        if isinstance(block, ResourceData) and isinstance(task_of(block), TaskData)
    ]
    for arc in _live_arcs(model):
        if all(isinstance(port.parent_block(), ResourceData) for port in arc.ports):
            problems.append(
                f"{arc.name!r} joins two resources directly; represent the bypass as "
                "a task."
            )
    tasks = dict.fromkeys(
        task_of(block)
        for block in model.component_data_objects(pyo.Block, descend_into=True)
        if hasattr(block, "_io_registry") and not isinstance(block, ResourceData)
    )
    for task in tasks:
        problems.extend(
            problem for problem in task_problems(task) if problem not in problems
        )
    if problems:
        raise FlexConfigError(
            "Not a pure resource-task network:\n- " + "\n- ".join(problems),
            field="rtn",
        )
    model.rtn_validated = True
