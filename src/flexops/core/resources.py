"""Resource blocks: the nodes of a resource-task network, reached by Arcs."""

import enum
import re
import warnings
import weakref
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import pyomo.environ as pyo
from idaes.core import UnitModelBlockData, declare_process_block_class
from pyomo.common.config import ConfigValue
from pyomo.environ import units as pyunits
from pyomo.network import Arc, Port
from pyomo.util.check_units import check_units_equivalent

from flexcore import nomenclature as nm
from flexcore.exceptions import FlexConfigError, FlexResourceWarning
from flexops.core.connect import (
    FlexPort,
    FlexPortsMixin,
    _connect,
    derive_arc_name,
    resource_ends,
    resource_supply,
)
from flexops.core.plant_block import PlantBlockData
from flexops.core.task_block import Task, TaskData, task_of
from flexops.core.task_block import _plant_of as _task_plant
from flexops.core.time_block import find_time_block
from flexops.core.units import parse_units
from flexops.logic._records import record


class ResourceKind(enum.StrEnum):
    """How a resource in the graph is conserved."""

    STREAM = "stream"
    UTILITY = "utility"
    ARC = "arc"


class ErrorType(enum.StrEnum):
    """How :func:`verify_resources` reports a one-sided balance."""

    WARN = "warn"
    ERROR = "error"


@dataclass
class ResourceEdge:
    """One edge of a :class:`ResourceGraph`: a task's flow into or out of a resource.

    Attributes:
        resource: Name of the resource.
        var: The variable carrying the arc's flow, or ``None`` until arcs are
            expanded when the arc shares a port with others.
        coeff: ``+1`` when the task supplies the resource, ``-1`` when it takes it.
            Every unit on a utility draws from its outlet, so it is ``-1`` there
            and ``var`` carries the signed draw (negative for a supplier). Either
            way the ``coeff * var`` of a resource's edges sum to its balance.
        unit: The unit at the task's end of the arc, or the ``Task`` when the arc
            reaches one of its task ports.
    """

    resource: str
    var: Any
    coeff: float
    unit: Any


@dataclass
class GraphResource:
    """One resource node of a :class:`ResourceGraph`.

    Attributes:
        kind: How the resource is conserved.
        edges: Signed contribution of each task to the resource.
    """

    kind: ResourceKind
    edges: list[ResourceEdge]


@dataclass
class ResourceGraph:
    """The bipartite graph of tasks and resources under a block.

    Attributes:
        tasks: Task blocks, or lone units serving as tasks, with at least one edge,
            in model order.
        resources: Resources by name. A stream, a utility or an Arc between two
            tasks appears under its own block's name.
    """

    tasks: list
    resources: dict[str, GraphResource]

    def connections(self, task) -> set[tuple[str, bool]]:
        """Return the resource connections a task presents.

        Args:
            task: An entry of :attr:`tasks`.

        Returns:
            A ``(resource name, whether the task supplies it)`` pair for each
            connection. A task with the same set can replace this one. On a
            utility, where every edge takes, a ``UtilityConnection`` is the one
            that supplies.
        """
        return {
            (name, edge.coeff > 0 or _trades_utility(edge.unit))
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


def utility_of_port(port) -> str | None:
    """Return the carrier a unit's port draws, or ``None`` for a material port.

    Args:
        port: Any Pyomo ``Port``.

    Returns:
        The carrier name, if ``port`` is a unit's ``utility_<carrier>`` port
        built by ``register_power`` or ``register_fuel_usage``, or a task port
        standing for one; else ``None``.
    """
    port = unit_port(port)
    registry = getattr(port.parent_block(), "_io_registry", None)
    if registry is None:
        return None
    carrier = port.local_name.removeprefix(nm.UTILITY_PORT_PREFIX)
    if carrier == port.local_name or carrier not in registry.utility_draws:
        return None
    return carrier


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
    """Raise unless the far end of a carrier's arc draws that same carrier.

    Args:
        node: The carrier node.
        far: The port at the arc's other end.
        arc: The arc.

    Raises:
        FlexConfigError: If ``far`` is not a utility port, or draws another
            carrier.
    """
    unit = far.parent_block()
    carrier = utility_of_port(far)
    if carrier is None:
        raise FlexConfigError(
            f"{arc.name!r} joins {node.name!r}, which carries "
            f"{node.carrier.value!r}, to {far.name!r}, a material port. A "
            f"unit reaches a carrier through its "
            f"'{nm.UTILITY_PORT_PREFIX}{node.carrier}' port, which register_power "
            "or register_fuel_usage builds; the grid and the gas main connect as a "
            "GridConnection or a GasConnection.",
            field="port",
            value=unit.name,
        )
    if carrier != node.carrier:
        raise FlexConfigError(
            f"{arc.name!r} joins {far.name!r}, which draws {carrier!r}, to "
            f"{node.name!r}, which carries {node.carrier.value!r}.",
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
        far = arc.source if arc.destination is port else arc.destination
        unit = far.parent_block()
        # before direction, so a material port gets the error that says how to connect
        if node.carrier is not None:
            _check_utility_end(node, far, arc)
        if (arc.source is port) == (port.local_name == "inlet"):
            raise FlexConfigError(
                f"{arc.name!r} runs the wrong way through {port.name!r}: a resource's "
                "inlet is an Arc's destination, and its outlet or a utility's "
                "connection an Arc's source.",
                field="port",
                value=port.name,
            )
        if node.carrier is None:
            far_package = _port_package(far)
            far_class = _package_class(far_package)
            if utility_of_port(far) is not None:
                raise FlexConfigError(
                    f"{arc.name!r} joins {far.name!r}, a utility port, to "
                    f"{node.name!r}, a material stream. Connect it to a Resource "
                    "with a carrier.",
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


def unit_port(port):
    """Return the unit port a task port stands for, or ``port`` itself."""
    task = port.parent_block()
    if isinstance(task, TaskData):
        return task.port_units.get(port.local_name, port)
    return port


def _trades_utility(block) -> bool:
    """Return whether a unit, or any unit of a task, trades a utility outside."""
    units = block.units if isinstance(block, TaskData) else [block]
    return any(_is_meter(unit, c) for unit in units for c in nm.UtilityCarrier)


def _task_link(first, second) -> bool:
    """Return whether two ports are a task port and the unit port it stands for."""
    for task_port, unit_port in ((first, second), (second, first)):
        task = task_port.parent_block()
        if isinstance(task, TaskData) and (
            task.port_units.get(task_port.local_name) is unit_port
        ):
            return True
    return False


def _check_utility_port(port) -> None:
    """Raise unless every arc on a unit's utility port comes from its utility.

    A utility port carries what its unit draws, negative when the unit supplies the
    utility, so it always connects from a utility resource's ``connection``. Into the
    resource, or straight to another unit, the sign would be lost.

    Args:
        port: A unit's ``utility_<name>`` port.

    Raises:
        FlexConfigError: If an arc on it reaches anything else.
    """
    name = utility_of_port(port)
    for arc in _live_port_arcs(port):
        far = arc.source if arc.destination is port else arc.destination
        node = far.parent_block()
        if _task_link(port, far):
            continue
        if not (isinstance(node, ResourceData) and far is node.component("connection")):
            raise FlexConfigError(
                f"{arc.name!r} joins {port.name!r} to {far.name!r}. A utility port "
                f"carries what its unit draws of {name!r}, negative when the unit "
                "supplies it, so connect it from the connection of a Resource on that "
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
            arcs fail its checks, several arcs share a port that carries states
            besides its flow, a utility port reaches anything but its
            utility's connection, or a resource's flow was fixed by hand.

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
    if utility_of_port(port) is not None:
        _check_utility_port(port)
    member = port.vars[name]
    if is_node:
        _check_node_port(node, port)
        shared = [n for n in port.vars if not sums_over_arcs(port, n)]
        if len(arcs) > 1 and shared:
            raise FlexConfigError(
                f"{port.name!r} has {len(arcs)} arcs and carries {shared}, which a "
                "resource holds equal across every arc rather than mixing. Mix the "
                "streams in a Mixer first.",
                field="port",
                value=port.name,
            )
        if not getattr(node, "_flex_verified", False):
            # every arc exists by now, so the balance's sides are final
            node._flex_verified = True
            _verify_node(node, ErrorType.ERROR)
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
            # shortcut: no explicit zero constraint; revisit if it churns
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


@declare_process_block_class("Resource")
class ResourceData(FlexPortsMixin, UnitModelBlockData):
    """A resource node: what enters it equals what leaves it at every step.

    A resource has no limits and no price. Where the process meets the outside, a
    task does that work: a ``Feed`` supplies a material stream and a ``Product``
    takes it, and a
    :class:`~flexops.unit_models.general.utility_connection.UtilityConnectionData`
    (a ``GridConnection`` or a ``GasConnection``) trades a metered carrier with the
    grid or the gas main. Each carries its own limits and prices.

    A resource on a :class:`~flexops.properties.simple_resource.SimpleResource`
    named ``electricity`` or ``natural_gas`` is a utility, held in kW or m^3/hr. Every
    unit that draws or supplies it connects its ``utility_<name>`` port to the
    resource's ``connection`` port, its only port. Any other resource is a material
    stream, with ``inlet`` and ``outlet`` ports.

    A resource holds nothing: storage is a task, like a ``Tank`` or a battery,
    whose ports connect to resources.
    """

    CONFIG = UnitModelBlockData.CONFIG()
    CONFIG.get("dynamic").set_default_value(False)
    CONFIG.get("has_holdup").set_default_value(False)
    CONFIG.declare(
        "property_package",
        ConfigValue(
            default=None,
            description="Property block setting the resource's states and units.",
        ),
    )

    @property
    def carrier(self) -> nm.UtilityCarrier | None:
        """The metered utility this resource balances, or ``None`` for a stream."""
        return getattr(self.config.property_package, "utility", None)

    def build(self) -> None:
        """Build the ports, the flow balance and one value of each other state.

        Raises:
            FlexConfigError: If there is no ``property_package``, or the block is
                indexed.
        """
        super().build()
        package = self.config.property_package
        if package is None or self.parent_component().is_indexed():
            raise FlexConfigError(
                f"Resource {self.name!r} needs a property_package and can't be "
                "indexed: a spec has no form for that.",
                field="property_package",
                value=None,
            )
        time_index = find_time_block(self.model()).time_index
        if self.carrier is None:
            self._build_stream(package, time_index)
        else:
            self._build_utility(package, time_index)
        record(
            self.model(),
            "resource",
            name=self.getname(fully_qualified=True),
            property_package=package.getname(fully_qualified=True),
        )

    def _build_utility(self, package, time_index) -> None:
        """Build a utility's one port: the signed draws on it sum to zero."""
        self.state = package.build_state_block(time_index=time_index)
        # by time, as a unit's draw is: the package also indexes flow by phase
        flow_name = package.get_flow_basis_var_name()
        phase = next(iter(package.phase_list))
        flow = pyo.Reference(self.state.define_state_vars()[flow_name][:, phase])
        self.flow = flow
        self.flow.fix(0.0)
        self.connection = FlexPort(doc="Where units draw or supply the utility.")
        self.connection.add(self.flow, nm.UTILITY_FLOW, rule=stream_flow_rule)
        self.balance = pyo.Constraint(
            time_index,
            rule=lambda _, t: self.flow[t] == 0,
            doc="The draws on the utility sum to zero.",
        )

    def _build_stream(self, package, time_index) -> None:
        """Build a material stream's ports and balance over its package's states."""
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
        for name, inlet_var in inlet_vars.items():
            outlet_var = outlet_vars[name]
            is_flow = name == flow_name

            def _relate(_, *index, _in=inlet_var, _out=outlet_var):
                key = index[0] if len(index) == 1 else index
                return _in[key] == _out[key]

            self.add_component(
                "balance" if is_flow else f"{name}_equal",
                pyo.Constraint(
                    inlet_var.index_set(),
                    rule=_relate,
                    doc=(
                        "What enters the resource equals what leaves."
                        if is_flow
                        else f"The {name} entering the resource equals what leaves."
                    ),
                ),
            )


# ``declare_process_block_class`` injects the constructible wrapper at runtime;
# bind the name so static tools resolve it.
Resource = globals()["Resource"]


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


def _is_meter(unit, carrier) -> bool:
    """Return whether a unit registers a boundary flow for ``carrier``."""
    registry = getattr(unit, "_io_registry", None)
    return registry is not None and any(
        rec.resource == carrier for rec in registry.boundary
    )


def _can_supply(unit, carrier) -> bool:
    """Return whether a unit on a carrier resource can supply it on site."""
    return _is_meter(unit, carrier) or getattr(unit, "supplies_power", False)


def _sides(node) -> tuple[bool, bool]:
    """Return whether anything can supply a resource, and whether anything can take it.

    Args:
        node: The resource.

    Returns:
        ``(has_supply, has_consumer)``. A material stream is supplied through its
        inlet and taken through its outlet. Every unit on a utility connects to its
        connection with a signed draw, so a utility has a supply when one of them can
        supply it (a ``UtilityConnection``, or for power a unit that sets
        ``supplies_power``), and a consumer when at least two units share it: one
        unit can't balance itself.
    """
    if node.carrier is None:
        return bool(_live_port_arcs(node.inlet)), bool(_live_port_arcs(node.outlet))
    units = [
        unit_port(arc.destination).parent_block()
        for arc in _live_port_arcs(node.connection)
    ]
    # shortcut: a free power var that may go either way isn't detected
    return any(_can_supply(unit, node.carrier) for unit in units), len(units) > 1


def check_stream_arcs(block) -> None:
    """Check every arc on the resources under ``block``.

    Args:
        block: A plant, network or the whole model.

    Raises:
        FlexConfigError: If an arc runs the wrong way through a resource's port,
            joins an incompatible package, another utility or a deactivated unit.
    """
    for candidate in block.component_data_objects(
        pyo.Block, active=True, descend_into=True
    ):
        if isinstance(candidate, ResourceData):
            for port in candidate.component_objects(Port):
                _check_node_port(candidate, port)


def _verify_node(node, error_type: ErrorType) -> None:
    """Report a resource whose balance forces its flows to zero.

    Args:
        node: The resource.
        error_type: How to report it.

    Raises:
        FlexConfigError: If nothing can supply it, or nothing can take it, while
            something is connected, and ``error_type`` is ``ERROR``.
    """
    if not any(_live_port_arcs(port) for port in node.component_objects(Port)):
        return
    if node.carrier is not None and all(
        _is_meter(arc.destination.parent_block(), node.carrier)
        for arc in _live_port_arcs(node.connection)
    ):
        return  # only connections to the outside: nothing on site draws it yet
    has_supply, has_consumer = _sides(node)
    if has_supply and has_consumer:
        return
    missing = "nothing supplying it" if not has_supply else "nothing taking it"
    hint = (
        "Connect a Feed or another unit to its inlet"
        if not has_supply
        else "Connect a Product or another unit to its outlet"
    )
    if node.carrier is not None:
        hint = (
            "Connect a GridConnection, a GasConnection or a unit that makes it"
            if not has_supply
            else "Connect what draws it to its connection"
        )
    _report_one_sided(
        f"Resource {node.name!r} has {missing}, so its balance forces its flows to "
        f"zero. {hint}.",
        error_type,
        node.name,
    )


def verify_resources(block, *, error_type: ErrorType | str = ErrorType.ERROR) -> None:
    """Check every resource under ``block`` against the model as it is now.

    Arc expansion runs the same checks on each resource it expands, so a model built
    by hand is checked too. A one-sided balance is an error; pass ``error_type="warn"``
    to report it as a warning while a model is being assembled.

    Args:
        block: A plant, network or the whole model.
        error_type: How to report a one-sided balance: ``"error"`` or ``"warn"``.

    Raises:
        FlexConfigError: If ``error_type`` is unknown, a resource's arc runs the wrong
            way, joins an incompatible package, another utility or a deactivated
            unit, a unit draws a utility without connecting its port to a
            resource, or, with ``error_type`` ``"error"``, a balance is one-sided.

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
    check_draws_accounted(block)
    for candidate in block.component_data_objects(
        pyo.Block, active=True, descend_into=True
    ):
        if isinstance(candidate, ResourceData):
            _verify_node(candidate, error_type)


def utility_resources(block) -> dict[str, list]:
    """Return the active carrier resources under ``block``, by carrier name.

    Args:
        block: A plant, network or the whole model.

    Returns:
        ``{utility name: [Resource, ...]}`` in model order.
    """
    found: dict[str, list] = {}
    for candidate in block.component_data_objects(
        pyo.Block, active=True, descend_into=True
    ):
        if isinstance(candidate, ResourceData) and candidate.carrier is not None:
            found.setdefault(str(candidate.carrier), []).append(candidate)
    return found


def _fixed_at_zero(var) -> bool:
    """Return whether every member of a draw is a Var fixed at zero."""
    members = var.values() if var.is_indexed() else (var,)
    return all(
        getattr(member, "fixed", False) and member.value == 0 for member in members
    )


def _utility_ports(block) -> Iterator:
    """Yield ``(unit, utility name, port)`` for each unit under ``block`` that draws.

    A unit whose draws of a utility are all fixed at zero is left out: it needs no
    connection.
    """
    for unit in block.component_data_objects(pyo.Block, active=True, descend_into=True):
        registry = getattr(unit, "_io_registry", None)
        if registry is None or isinstance(unit, ResourceData):
            continue
        for name, draws in getattr(registry, "utility_draws", {}).items():
            if not all(_fixed_at_zero(var) for var in draws):
                yield unit, name, unit.component(f"{nm.UTILITY_PORT_PREFIX}{name}")


def check_draws_accounted(block) -> None:
    """Raise if a unit draws a utility without connecting to a resource for it.

    Electricity and fuels are resources: a unit's draw is supplied, and billed
    through a ``UtilityConnection``, only through the resource its
    ``utility_<name>`` port connects to. An unconnected draw would be neither. A
    unit with no draw, or whose draw is fixed at zero, needs no connection.

    Args:
        block: Block whose model to check; the whole model is checked.

    Raises:
        FlexConfigError: Listing every unit whose draw isn't connected.
    """
    model = block.model()
    nodes = utility_resources(model)
    problems, units = [], []
    for unit, name, port in _utility_ports(model):
        if _live_port_arcs(port):
            continue
        found = nodes.get(name)
        hint = (
            "connect it from the connection of "
            + ", ".join(repr(n.name) for n in found)
            if found
            else f"add a Resource on a SimpleResource named {name!r} and connect "
            "it from that resource's connection"
        )
        units.append(unit.name)
        problems.append(
            f"{unit.name!r} draws {name!r} but its {port.local_name!r} port has no "
            f"arc; {hint}."
        )
    if problems:
        raise FlexConfigError(
            "Every draw of a utility must be connected to a resource for it, or it "
            "is neither supplied nor billed:\n- " + "\n- ".join(problems),
            field="port",
            value=sorted(set(units)),
        )


def _plant_of(block):
    """Return the plant ``block`` sits in, or the model if it is in none."""
    while not isinstance(block, PlantBlockData) and block.parent_block() is not None:
        block = block.parent_block()
    return block


def connect_utilities(plant) -> list:
    """Connect each unconnected utility port in a plant to the plant's resource.

    For each unit in ``plant`` that draws a utility and whose ``utility_<name>``
    port has no arc yet, adds an ``Arc`` from the connection of the plant's one resource
    for that utility. Given the model, it does the same for the units and resources
    on the model that are in no plant. A spec does this for every plant and for the
    model, so a unit's ``connections`` only need to name a utility resource when
    there is more than one for it. Each ``Arc`` goes on ``plant``, named
    ``<unit>_<port>_to_<resource>`` with dots as underscores. An indexed unit gets
    one indexed ``Arc``.

    Args:
        plant: The plant whose units to connect, or the model.

    Returns:
        The arcs added.

    Raises:
        FlexConfigError: If a unit draws a utility its plant has more than one
            resource for, so which one is ambiguous.
    """
    nodes: dict[str, list] = {}
    for node in plant.component_data_objects(pyo.Block, active=True, descend_into=True):
        if (
            isinstance(node, ResourceData)
            and node.carrier is not None
            and _plant_of(node) is plant
        ):
            nodes.setdefault(str(node.carrier), []).append(node)
    added, seen = [], set()
    for unit, name, port in list(_utility_ports(plant)):
        component = unit.parent_component()
        if name not in nodes or (id(component), name) in seen:
            continue
        if _plant_of(unit) is not plant or _live_port_arcs(port):
            continue
        if len(nodes[name]) > 1:
            raise FlexConfigError(
                f"{unit.name!r} draws {name!r} and {plant.name!r} has more than one "
                f"resource for it ({', '.join(n.name for n in nodes[name])}); "
                "connect its port to one of them explicitly.",
                field="port",
                value=unit.name,
            )
        seen.add((id(component), name))
        node = nodes[name][0]
        port_name = port.local_name
        path = component.getname(fully_qualified=True, relative_to=plant)
        # the block and name are this function's own, kept as they were
        options = {
            "block": plant,
            "name": derive_arc_name(path, port_name, node.local_name, ""),
            "directed": True,
            "arc_kwargs": {},
        }
        if component.is_indexed():
            # members wired by hand keep their own arc; connect only the rest
            open_members = [
                i
                for i, member in component.items()
                if not _live_port_arcs(member.component(port_name))
            ]
            indices = (
                component.index_set()
                if len(open_members) == len(component)
                else open_members
            )
            arc = _connect(
                None,
                None,
                index=indices,
                rule=lambda i, c=component, p=port_name, n=node: (
                    resource_supply(n),
                    c[i].component(p),
                ),
                **options,
            )
        else:
            arc = _connect(resource_supply(node), port, **options)
        added.append(arc)
    return added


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
    package = _port_package(port)
    if utility_of_port(port) is not None:
        name = nm.UTILITY_FLOW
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

    Every edge is an arc. An arc between a task and a resource is an edge of that
    resource, an arc between two tasks is a private two-edge ``ARC`` resource, and
    an arc inside one ``Task`` isn't in the graph. On a utility every unit draws
    from the ``connection``, so every edge has ``coeff`` ``-1`` and its flow is the
    signed draw (negative for a supplier); the edges of a resource sum to its
    balance.

    Args:
        block: A plant, network or the whole model.

    Returns:
        The graph. A resource's edges are the arcs that reach units or resources
        under ``block``, wherever the resource sits.
    """
    resources = {
        node.name: GraphResource(
            ResourceKind.STREAM if node.carrier is None else ResourceKind.UTILITY, []
        )
        for node in block.component_data_objects(
            pyo.Block, active=True, descend_into=True
        )
        if isinstance(node, ResourceData)
    }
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
                    ResourceEdge(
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
                    ResourceEdge(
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
    return list(block.units) if isinstance(block, TaskData) else [block]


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
            :func:`task_problems`), or an Arc joins two resources. The message
            lists them all; :func:`group_tasks` groups directly connected units.
    """
    model.rtn_validated = False
    problems = []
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
            "Not a pure resource-task network:\n- "
            + "\n- ".join(problems)
            + "\ngroup_tasks(model) puts each set of directly connected units in "
            "one task.",
            field="rtn",
        )
    model.rtn_validated = True


def direct_arcs(model) -> list[list]:
    """Return the direct arcs between tasks, grouped by the units they join.

    A direct arc joins two units; a resource arc joins a task and a resource. In a
    resource-task network the only direct arcs are those between the units of one
    ``Task``. Every other direct arc joins units that belong in one task, and
    arcs that share a unit belong in the same one.

    Args:
        model: The whole model.

    Returns:
        One list of arcs per task :func:`group_tasks` would make or extend, each in
        name order; empty when the model is a resource-task network.
    """
    found = [
        arc
        for arc in _live_arcs(model)
        if not any(isinstance(port.parent_block(), ResourceData) for port in arc.ports)
        and not _inside_one_task(*(port.parent_block() for port in arc.ports))
    ]
    parent: dict[int, int] = {}  # union-find over units, by id

    def root(key: int) -> int:
        while parent.setdefault(key, key) != key:
            key = parent[key]
        return key

    for arc in found:
        first, second = (root(id(port.parent_block())) for port in arc.ports)
        parent[first] = second
    groups: dict[int, list] = {}
    for arc in found:
        groups.setdefault(root(id(arc.ports[0].parent_block())), []).append(arc)
    return sorted(
        (sorted(group, key=lambda a: a.name) for group in groups.values()),
        key=lambda group: group[0].name,
    )


def _drop_arc(arc) -> None:
    """Delete an unexpanded arc (or one member of an indexed arc) and its port links.

    Pyomo unregisters an arc from its ports only when the arc is reassigned, not
    when it is deleted, so this does what ``Arc.set_value`` does first.
    """
    ref = weakref.ref(arc)
    for port in arc.ports:
        port._arcs.remove(ref)
    if arc.directed:
        arc.source._dests.remove(ref)
        arc.destination._sources.remove(ref)
    component = arc.parent_component()
    if component.is_indexed():
        del component[arc.index()]
    else:
        component.parent_block().del_component(component)


def _port_name(unit, port, task) -> str:
    """Return a task port's name: the unit's path, then its port.

    The path is relative to the task for a unit built on it, else to the plant.
    """
    root = task if unit.parent_block() is task else task.parent_block()
    path = re.sub(r"\W+", "_", unit.getname(fully_qualified=True, relative_to=root))
    return f"{path.strip('_')}_{port.local_name}"


def add_task_ports(model, tasks=None) -> list:
    """Give each ``Task`` a port for every port of its units that reaches a resource.

    The port is named ``<unit>_<port>``, has its own state on the resource's
    property package, and stands between the two: the resource connects to the task
    port, and the task port to the unit's port. Each such resource arc is moved
    onto the task port, so the task's resource boundary is explicit. The ports add
    only linear equalities, so the solved model is the same. Run it after every arc
    is added and before arcs are expanded; a spec task with ``ports`` does it on
    build.

    Args:
        model: The whole model.
        tasks: The tasks to give ports; ``None`` (the default) means every task.

    Returns:
        The task ports added.

    Raises:
        FlexConfigError: If an arc to move is already expanded.
    """
    added = []
    if tasks is None:
        tasks = [
            block
            for block in model.component_data_objects(pyo.Block, descend_into=True)
            if isinstance(block, TaskData)
        ]
    for task in tasks:
        plant = task.parent_block()
        for unit in task.units:
            for port in unit.component_data_objects(Port, descend_into=False):
                moving = [
                    arc
                    for arc in _live_port_arcs(port)
                    if any(
                        isinstance(p.parent_block(), ResourceData) for p in arc.ports
                    )
                ]
                if not moving:
                    continue
                for arc in moving:
                    if arc.expanded_block is not None or not arc.active:
                        raise FlexConfigError(
                            f"{arc.name!r} is already expanded, so it can't be moved "
                            "onto a task port. Add task ports before expanding arcs.",
                            field="arc",
                            value=arc.name,
                        )
                name = _port_name(unit, port, task)
                into_unit = moving[0].destination is port
                time_index = find_time_block(model).time_index
                carrier = utility_of_port(port)
                if carrier is not None:
                    # a utility port carries one time-indexed flow, as the unit's does
                    flow = pyo.Var(
                        time_index,
                        initialize=0.0,
                        units=parse_units(nm.UTILITY_CARRIERS[carrier][1]),
                    )
                    task.add_component(f"{name}_flow", flow)
                    task_port = FlexPort(doc=f"Draw of {carrier!r} by {port.name!r}.")
                    task.add_component(name, task_port)
                    task_port.add(flow, nm.UTILITY_FLOW, rule=stream_flow_rule)
                else:
                    package = next(
                        p.parent_block() for p in moving[0].ports if p is not port
                    ).config.property_package
                    state = package.build_state_block(time_index=time_index)
                    task.add_component(f"{name}_state", state)
                    conserve_flow(
                        task.add_port(name=name, block=state),
                        package.get_flow_basis_var_name(),
                    )
                    task_port = task.component(name)
                task.port_units[name] = port
                for arc in moving:
                    node = next(p.parent_block() for p in arc.ports if p is not port)
                    _drop_arc(arc)
                    source, destination = resource_ends(
                        task_port, node, draws=into_unit
                    )
                    _connect(
                        source,
                        destination,
                        name=_free_name(
                            plant,
                            derive_arc_name(task.local_name, name, node.local_name, ""),
                        ),
                        directed=True,
                        arc_kwargs={},
                        block=plant,
                    )
                link = (
                    {"source": task_port, "destination": port}
                    if into_unit
                    else {"source": port, "destination": task_port}
                )
                task.add_component(f"{name}_link", Arc(**link))
                added.append(task_port)
    return added


def _free_name(block, name: str) -> str:
    """Return ``name``, with ``_`` added until ``block`` has no component by it."""
    while block.component(name) is not None:
        name = f"{name}_"
    return name


def group_tasks(model) -> list:
    """Group directly connected units into tasks, making the network bipartite.

    Each group from :func:`direct_arcs` becomes a ``Task`` naming its units, on
    their plant, named after them, as ``pump_tank``. No unit is renamed and no arc
    changes: the direct arcs become the task's own. A unit already in a task brings
    the units it connects to into that task. Then the model is checked with
    :func:`validate_rtn`.

    Args:
        model: The whole model.

    Returns:
        The tasks made or extended, empty if there were no direct arcs between
        tasks.

    Raises:
        FlexConfigError: Before changing anything, if a group's units span two
            plants, sit in no plant, or are already in two different tasks; or
            after grouping, if :func:`validate_rtn` still finds a problem.
    """
    plans, problems = [], []
    for group in direct_arcs(model):
        units = sorted(
            {
                id(p.parent_block()): p.parent_block() for a in group for p in a.ports
            }.values(),
            key=lambda unit: unit.name,
        )
        names = ", ".join(repr(unit.name) for unit in units)
        plants = {id(_task_plant(unit)): _task_plant(unit) for unit in units}
        tasks = {
            id(task): task for task in map(task_of, units) if isinstance(task, TaskData)
        }
        if len(plants) != 1 or None in plants.values():
            problems.append(f"{names} aren't all on one plant")
        elif len(tasks) > 1:
            problems.append(f"{names} are in different tasks")
        else:
            plans.append((units, next(iter(plants.values())), [*tasks.values()]))
    if problems:
        raise FlexConfigError(
            "Can't group these directly connected units into one task; connect "
            "them through a Resource instead:\n- " + "\n- ".join(problems),
            field="arc",
        )
    grouped = []
    for units, plant, tasks in plans:
        if tasks:
            task = tasks[0]
            task.add_units([u for u in units if task_of(u) is not task])
        else:
            name = "_".join(
                dict.fromkeys(
                    re.sub(
                        r"\W+",
                        "_",
                        unit.getname(fully_qualified=True, relative_to=plant),
                    ).strip("_")
                    for unit in units
                )
            )
            while plant.component(name) is not None:
                name = f"{name}_"
            task = Task(units=units)
            plant.add_component(name, task)
        if task not in grouped:
            grouped.append(task)
    validate_rtn(model)
    return grouped
