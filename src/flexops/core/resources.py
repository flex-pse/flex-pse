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
    if utility is None and isinstance(_port_package(far), SimpleUtilityData):
        raise FlexConfigError(
            f"{arc.name!r} joins {unit.name!r} to {node.name!r}, the utility "
            f"{node.utility_name!r}. The grid and the gas main are outside the plant, "
            "so they aren't tasks: give the resource meter=True (or meter={"
            "'max_import': ..., 'max_export': ...}) and FlexCosting bills its net "
            "import on the tariff. Power made on site comes from a unit's "
            f"'{nm.UTILITY_PORT_PREFIX}{node.utility_name}' port.",
            field="meter",
            value=unit.name,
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

HOLDUP_KEYS = (
    "initial",
    "lower",
    "upper",
    "end",
    "holding_price",
    "throughput_price",
)
"""The keys a Resource's ``holdup`` option takes."""

METER_KEYS = ("max_import", "max_export")
"""The keys a Resource's ``meter`` option takes."""


def _price_value(value, name: str, option: str):
    """Return a price as a float, or ``None``, raising on anything else."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FlexConfigError(
            f"{option} {name} must be a number, in the costing currency per unit, "
            f"got {value!r}.",
            field=option,
            value=value,
        )
    return float(value)


def _holdup_domain(value):
    """Check a Resource's ``holdup`` option and fill in its defaults.

    Args:
        value: ``None``, or a mapping with the keys in :data:`HOLDUP_KEYS`, all
            optional.

    Returns:
        ``None``, or a dict with every key.

    Raises:
        FlexConfigError: If a key is unknown, ``end`` is not one of
            :data:`HOLDUP_ENDS`, or a price is not a number.
    """
    if value is None:
        return None
    if not isinstance(value, dict):
        raise FlexConfigError(
            f"holdup must be a dict with {', '.join(HOLDUP_KEYS)}.",
            field="holdup",
            value=value,
        )
    unknown = set(value) - set(HOLDUP_KEYS)
    if unknown:
        raise FlexConfigError(
            f"holdup has unknown keys {sorted(unknown)}; it takes "
            f"{', '.join(HOLDUP_KEYS)}.",
            field="holdup",
            value=sorted(unknown),
        )
    holdup = {
        "initial": 0.0,
        "lower": 0.0,
        "upper": None,
        "end": "free",
        "holding_price": None,
        "throughput_price": None,
        **value,
    }
    if holdup["end"] not in HOLDUP_ENDS:
        raise FlexConfigError(
            f"holdup end must be one of {HOLDUP_ENDS}, not {holdup['end']!r}.",
            field="holdup",
            value=holdup["end"],
        )
    for name in ("holding_price", "throughput_price"):
        holdup[name] = _price_value(holdup[name], name, "holdup")
    return holdup


def _meter_domain(value):
    """Check a Resource's ``meter`` option and fill in its defaults.

    Args:
        value: ``None`` or ``False`` for no meter, ``True`` for a meter with the
            defaults, or a mapping with ``max_import`` and ``max_export``.

    Returns:
        ``None``, or a dict with both keys.

    Raises:
        FlexConfigError: If the value isn't one of those, or a key is unknown.
    """
    if value is None or value is False:
        return None
    if value is True:
        value = {}
    if not isinstance(value, dict):
        raise FlexConfigError(
            "meter must be True, or a dict with max_import and max_export.",
            field="meter",
            value=value,
        )
    unknown = set(value) - set(METER_KEYS)
    if unknown:
        raise FlexConfigError(
            f"meter has unknown keys {sorted(unknown)}; it takes max_import and "
            "max_export.",
            field="meter",
            value=sorted(unknown),
        )
    return {"max_import": None, "max_export": 0.0, **value}


@declare_process_block_class("Resource")
class ResourceData(UnitModelBlockData):
    """A resource node: what enters it equals what leaves it at every step.

    A material stream has no limits and no price. Where the process meets the
    outside, a task does the work: a ``Feed`` supplies a stream and a ``Product``
    takes it, with their limits and prices.

    A utility (a :class:`~flexops.properties.simple_utility.SimpleUtility`, like
    electricity or natural gas) has no supplying task, since the grid and the gas
    main are outside the plant. With ``meter``, the node exchanges the utility with
    that outside through ``meter_import[t]`` and ``meter_export[t]``, and
    :class:`~flexops.costing.FlexCosting` bills the tariff on the plant's net
    import, summed over every metered node. Without a meter, the node is internal:
    only units on site, like a CHP, solar or a battery, can supply it, and what they
    make is costed through their own inputs.

    With ``holdup``, the node keeps an inventory instead: ``level[t]`` is the last
    level plus what entered minus what left over the step, between ``lower`` and
    ``capacity``. That is the RTN balance with excess resource. ``holding_price``
    and ``throughput_price`` charge the inventory and what enters it as operating
    cost, through ``costing_package``. A store with its own physics, like a battery
    or a tank, stays a task.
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
            "times hours. holding_price charges the level, per level unit per hour, "
            "and throughput_price what enters, per unit of flow times hours; both "
            "are operating costs in the costing currency and need costing_package.",
        ),
    )
    CONFIG.declare(
        "meter",
        ConfigValue(
            default=None,
            domain=_meter_domain,
            description="Utilities only. None for an internal node. True, or a dict "
            "with max_import (default none, no limit) and max_export (default 0, no "
            "export; none for no limit), connects the node to the grid or gas main "
            "outside the plant through meter_import and meter_export, which "
            "FlexCosting bills on the tariff. A plain number is in the utility's "
            "units (kW for power, m^3/hr for a fuel).",
        ),
    )
    CONFIG.declare(
        "costing_package",
        ConfigValue(
            default=None,
            description="FlexCosting block that bills holdup's holding_price and "
            "throughput_price. A meter needs none: FlexCosting finds every metered "
            "node when it bills the tariff.",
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

    @property
    def metered(self) -> bool:
        """Whether the node exchanges its utility with the outside."""
        return self.config.meter is not None

    def build(self) -> None:
        """Build the ports, the flow balance and one value of each other state.

        The flow balance is strict, or a level when ``holdup`` is given. A meter
        adds what it imports, less what it exports, to what enters.

        Raises:
            FlexConfigError: If the property package is missing, the block is
                indexed, a meter is on a material stream or exports a fuel, or a
                holdup price has no costing package.
        """
        super().build()
        package = self.config.property_package
        if package is None or self.parent_component().is_indexed():
            raise FlexConfigError(
                f"Resource {self.name!r} needs a property_package, and can't be "
                "indexed: a spec has no form for that.",
                field="property_package",
            )
        if self.metered and self.utility is None:
            raise FlexConfigError(
                f"Resource {self.name!r} has a meter, but it's a material stream. A "
                "meter connects a utility to the grid or gas main; a stream crosses "
                "the plant boundary through a Feed or a Product.",
                field="meter",
                value=self.name,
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
        if self.metered:
            self._build_meter(inlet_vars[flow_name])
        holdup = self.config.holdup
        for name, inlet_var in inlet_vars.items():
            if name == flow_name and holdup is not None:
                self._build_holdup(inlet_var, outlet_vars[name], holdup)
                continue
            outlet_var = outlet_vars[name]
            is_flow = name == flow_name

            def _relate(_, *index, _in=inlet_var, _out=outlet_var, _flow=is_flow):
                key = index[0] if len(index) == 1 else index
                external = self._external(key) if _flow else 0
                return _in[key] + external == _out[key]

            self.add_component(
                "balance" if is_flow else f"{name}_equal",
                pyo.Constraint(
                    inlet_var.index_set(),
                    rule=_relate,
                    doc=(
                        "What enters the resource, plus its net import, equals "
                        "what leaves."
                        if is_flow and self.metered
                        else f"The {name} entering the resource equals what leaves."
                    ),
                ),
            )
        fields = {}
        if holdup is not None:
            fields["holdup"] = self._holdup_record(holdup)
            self._register_holdup_costs(inlet_vars[flow_name], holdup)
        if self.metered:
            fields["meter"] = self._meter_record()
        costing = self.config.costing_package
        if costing is not None:
            fields["costing_package"] = costing.getname(fully_qualified=True)
        record(
            self.model(),
            "resource",
            name=self.getname(fully_qualified=True),
            property_package=package.getname(fully_qualified=True),
            **fields,
        )

    def _external(self, key):
        """Return the net import at a flow key, or 0 for a node with no meter."""
        if not self.metered:
            return 0
        t = key[0] if isinstance(key, tuple) else key
        return self.meter_net[t]

    def _build_meter(self, flow_var) -> None:
        """Build the import and export that exchange the utility with the outside.

        Args:
            flow_var: The inlet flow, indexed by time and the utility's one phase.

        Raises:
            FlexConfigError: If a limit isn't in the utility's units, or a fuel
                would be exported.
        """
        meter = self.config.meter
        tb = find_time_block(self.model())
        first = next(iter(flow_var.values()))
        units = pyunits.get_units(first)

        def _bound(name):
            given = meter[name]
            if given is None:
                return None
            if isinstance(given, (int, float)) and not isinstance(given, bool):
                return float(given)
            try:
                return pyo.value(pyunits.convert(given, to_units=units))
            except (UnitsError, AttributeError, TypeError):
                raise FlexConfigError(
                    f"Resource {self.name!r}: meter {name} must be a number in "
                    f"{units} or a quantity convertible to it, got {given!r}.",
                    field="meter",
                    value=name,
                ) from None

        max_import, max_export = _bound("max_import"), _bound("max_export")
        if self.utility.kind is nm.UtilityKind.FUEL and max_export != 0:
            raise FlexConfigError(
                f"Resource {self.name!r} carries the fuel {self.utility_name!r}, "
                "which can't be exported. Leave max_export at 0.",
                field="meter",
                value="max_export",
            )
        self._meter_bounds = {"max_import": max_import, "max_export": max_export}
        self.meter_units = units
        self.meter_import = pyo.Var(
            tb.time_index,
            bounds=(0.0, max_import),
            initialize=0.0,
            units=units,
            doc=f"What the plant imports of {self.utility_name!r} from outside.",
        )
        self.meter_export = pyo.Var(
            tb.time_index,
            bounds=(0.0, max_export),
            initialize=0.0,
            units=units,
            doc=f"What the plant exports of {self.utility_name!r} to outside.",
        )
        if max_export == 0:
            self.meter_export.fix(0.0)
        self.meter_net = pyo.Expression(
            tb.time_index,
            rule=lambda b, t: b.meter_import[t] - b.meter_export[t],
            doc="Net import, what the tariff bills.",
        )

    def _meter_record(self) -> dict:
        """Return the meter option as spec data, limits in the utility's units."""
        return {
            name: None if value is None else _quantity(value, self.meter_units, name)
            for name, value in self._meter_bounds.items()
        }

    def _register_holdup_costs(self, inlet_var, holdup: dict) -> None:
        """Add a holdup's holding and throughput prices to opex.

        Args:
            inlet_var: The inlet flow.
            holdup: The checked ``holdup`` option.

        Raises:
            FlexConfigError: If a price is set with no ``costing_package``.
        """
        prices = {
            name: holdup[name]
            for name in ("holding_price", "throughput_price")
            if holdup[name] is not None
        }
        if not prices:
            return
        costing = self.config.costing_package
        if costing is None:
            raise FlexConfigError(
                f"Resource {self.name!r} sets {sorted(prices)} but no "
                "costing_package to bill them through; pass costing_package=<your "
                "FlexCosting block>, or drop the prices.",
                field="costing_package",
                value=sorted(prices),
            )
        base = self.name.replace(".", "_")
        if "holding_price" in prices:
            costing.register_scalar_cost(
                name=f"{base}_holding",
                quantity=self.level,
                price=prices["holding_price"],
                quantity_units=self.level_units,
                unit=self,
            )
        if "throughput_price" in prices:
            key = self._holdup_keys
            self.throughput = pyo.Expression(
                find_time_block(self.model()).time_index,
                rule=lambda b, t: inlet_var[key[t]] + b._external(key[t]),
                doc="What enters the node at each step, charged throughput_price.",
            )
            costing.register_scalar_cost(
                name=f"{base}_throughput",
                quantity=self.throughput,
                price=prices["throughput_price"],
                quantity_units=pyunits.get_units(inlet_var[key[next(iter(key))]]),
                unit=self,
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
        self._holdup_keys = {t: found[0] for t, found in keys.items()}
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
            tb.time_index,
            bounds=(lower, None),
            initialize=initial,
            units=units,
            doc="Level at the end of each step.",
        )

        @self.Constraint(
            tb.time_index,
            doc="level[t] == level[t-1] + dt*(in[t] - out[t]); the first step "
            "starts from level_init.",
        )
        def balance(b, t):
            position = times.index(t)
            previous = b.level[times[position - 1]] if position else b.level_init
            key = keys[t][0]
            change = pyunits.convert(
                tb.dt * (inlet_var[key] + b._external(key) - outlet_var[key]),
                to_units=units,
            )
            return b.level[t] == previous + change

        if upper is not None:

            @self.Constraint(tb.time_index, doc="The level stays within the capacity.")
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
        for name in ("holding_price", "throughput_price"):
            if holdup[name] is not None:
                fields[name] = holdup[name]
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
        inlet and taken through its outlet. A utility's units all draw from its
        outlet, and a meter that can import supplies it. A power utility also has a
        supply when one of its units can supply power, and a consumer when two
        units share it or a meter can export (a lone unit can't balance itself).
    """
    inlet_arcs = _live_port_arcs(node.inlet)
    outlet_arcs = _live_port_arcs(node.outlet)
    has_supply, has_consumer = bool(inlet_arcs), bool(outlet_arcs)
    utility = node.utility
    if utility is None:
        return has_supply, has_consumer
    bounds = getattr(node, "_meter_bounds", None)
    imports = bounds is not None and bounds["max_import"] != 0
    exports = bounds is not None and bounds["max_export"] != 0
    has_supply = has_supply or imports
    if utility.kind is nm.UtilityKind.POWER:
        units = [arc.destination.parent_block() for arc in outlet_arcs]
        has_supply = has_supply or any(
            getattr(unit, "supplies_power", False) for unit in units
        )
        has_consumer = bool(units) and (len(units) > 1 or imports or exports)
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
                f"plant's power balance. Remove it and give {node.name!r} "
                "meter=True, so the grid is the resource's meter, or remove "
                f"{node.name!r}.",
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
    if node.utility is not None:
        hint = (
            "Give it meter=True to import from outside the plant"
            if not has_supply
            else "Connect what draws it to its outlet"
        )
    if node.utility is not None and node.utility.kind is nm.UtilityKind.POWER:
        hint = (
            "Give it meter=True to trade with the grid, or connect a unit that can "
            "supply power (a custom one sets supplies_power = True) next to what "
            "draws it"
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
            unit, an electricity resource sits beside a ``GridConnection``, a unit
            draws a utility the model has a resource for without connecting to
            it, or, with ``error_type`` ``"error"``, a balance is one-sided.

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
    check_utility_draws_connected(block)
    for candidate in block.component_data_objects(
        pyo.Block, active=True, descend_into=True
    ):
        if isinstance(candidate, ResourceData):
            _verify_node(candidate, error_type)


def utility_resources(block) -> dict[str, list]:
    """Return the active utility resources under ``block``, by utility name.

    Args:
        block: A plant, network or the whole model.

    Returns:
        ``{utility name: [Resource, ...]}`` in model order.
    """
    found: dict[str, list] = {}
    for candidate in block.component_data_objects(
        pyo.Block, active=True, descend_into=True
    ):
        if isinstance(candidate, ResourceData) and candidate.utility is not None:
            found.setdefault(candidate.utility_name, []).append(candidate)
    return found


def _fixed_at_zero(var) -> bool:
    """Return whether every member of a draw variable is fixed at zero."""
    members = var.values() if var.is_indexed() else (var,)
    return all(member.fixed and member.value == 0 for member in members)


def check_utility_draws_connected(block) -> None:
    """Raise if a unit draws a utility the model has a resource for, unconnected.

    Once a model has a resource for a utility, that resource is where the utility is
    balanced and, through its meter, billed. A unit drawing it without an arc on its
    ``utility_<name>`` port would sit outside both, so its draw would be neither
    supplied nor billed. Only units that draw are checked: a tank, a splitter, or a
    ``Task`` whose units draw nothing has no such port and needs no arc, and in a
    ``Task`` each unit that draws connects its own port. A draw fixed at zero
    needs no arc either.

    Args:
        block: Block whose model to check; the whole model is checked, since a
            resource anywhere in it decides how the utility is billed.

    Raises:
        FlexConfigError: Listing every unit whose draw isn't connected.
    """
    model = block.model()
    utilities = utility_resources(model)
    if not utilities:
        return
    problems, units = [], []
    for unit in model.component_data_objects(pyo.Block, active=True, descend_into=True):
        registry = getattr(unit, "_io_registry", None)
        if registry is None or isinstance(unit, ResourceData):
            continue
        if getattr(unit, "closes_power_balance", False):
            continue  # a GridConnection is the meter it would connect to
        for name, draws in getattr(registry, "utility_draws", {}).items():
            if name not in utilities or all(_fixed_at_zero(var) for var in draws):
                continue
            port = unit.component(f"{nm.UTILITY_PORT_PREFIX}{name}")
            if port is None or not _live_port_arcs(port):
                nodes = ", ".join(repr(node.name) for node in utilities[name])
                units.append(unit.name)
                problems.append(
                    f"{unit.name!r} draws {name!r} but its "
                    f"'{nm.UTILITY_PORT_PREFIX}{name}' port has no arc; connect it "
                    f"from the outlet of {nodes}."
                )
    if problems:
        raise FlexConfigError(
            "Every draw of a utility with a resource must be connected to it, or it "
            "is neither supplied nor billed:\n- " + "\n- ".join(problems),
            field="port",
            value=sorted(set(units)),
        )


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
        tariff, say) are ``OPEN`` under their registered name. A metered utility
        has two more edges, owned by the resource itself: ``meter_import``
        supplying it and ``meter_export`` taking it.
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
    for node in nodes:
        if node.metered:
            # the outside's side of the meter: import supplies, export takes
            resources[node.name].edges += [
                ResourceTerm(node.name, node.meter_import, 1.0, node),
                ResourceTerm(node.name, node.meter_export, -1.0, node),
            ]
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
