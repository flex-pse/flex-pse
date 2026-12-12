"""Resource blocks: the nodes of a resource-task network, reached by Arcs."""

import enum
import warnings
from collections.abc import Iterator

import pyomo.environ as pyo
from idaes.core import UnitModelBlockData, declare_process_block_class
from pyomo.common.config import ConfigValue
from pyomo.environ import units as pyunits
from pyomo.network import Arc, Port
from pyomo.util.check_units import check_units_equivalent

from flexcore import nomenclature as nm
from flexcore.exceptions import FlexConfigError, FlexResourceWarning
from flexops.core.plant_block import PlantBlockData
from flexops.core.time_block import find_time_block
from flexops.core.units import parse_units
from flexops.logic._records import record


class ErrorType(enum.StrEnum):
    """How :func:`verify_resources` reports a one-sided balance."""

    WARN = "warn"
    ERROR = "error"


def utility_of_port(port) -> str | None:
    """Return the carrier a unit's port draws, or ``None`` for a material port.

    Args:
        port: Any Pyomo ``Port``.

    Returns:
        The carrier name, if ``port`` is a unit's ``utility_<carrier>`` port
        built by ``register_power`` or ``register_fuel_usage``; else ``None``.
    """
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
        if (arc.source is port) == (port is node.inlet):
            raise FlexConfigError(
                f"{arc.name!r} runs the wrong way through {port.name!r}: a resource's "
                "inlet is an Arc's destination and its outlet an Arc's source.",
                field="port",
                value=port.name,
            )
        far = arc.source if arc.destination is port else arc.destination
        unit = far.parent_block()
        if node.carrier is not None:
            _check_utility_end(node, far, arc)
        else:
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
    name = utility_of_port(port)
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
            arcs fail its checks, several arcs share a port that carries states
            besides its flow, a utility port reaches anything but its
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
class ResourceData(UnitModelBlockData):
    """A resource node: what enters it equals what leaves it at every step.

    A resource has no limits and no price. Where the process meets the outside, a
    task does that work: a ``Feed`` supplies a material stream and a ``Product``
    takes it, and a
    :class:`~flexops.unit_models.general.utility_connection.UtilityConnectionData`
    (a ``GridConnection`` or a ``GasConnection``) trades a metered carrier with the
    grid or the gas main. Each carries its own limits and prices.

    A carrier resource takes a ``carrier`` and no property package: electricity and
    natural gas have known units, so its flow is one time-indexed variable. Every
    unit that draws or supplies the carrier connects its ``utility_<carrier>`` port
    to the resource's outlet. Any other resource takes a ``property_package`` and is
    a material stream.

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
            description="Property block setting a material stream's states and "
            "units. Leave it out for a carrier resource.",
        ),
    )
    CONFIG.declare(
        "carrier",
        ConfigValue(
            default=None,
            domain=lambda value: None if value is None else nm.UtilityCarrier(value),
            description="'electricity' or 'natural_gas': the metered carrier this "
            "resource balances, in the carrier's fixed units. Leave it out for a "
            "material stream.",
        ),
    )

    @property
    def carrier(self) -> nm.UtilityCarrier | None:
        """The metered carrier this resource balances, or ``None`` for a stream."""
        return self.config.carrier

    def build(self) -> None:
        """Build the ports, the flow balance and one value of each other state.

        Raises:
            FlexConfigError: If neither or both of ``carrier`` and
                ``property_package`` are given, or the block is indexed.
        """
        super().build()
        package, carrier = self.config.property_package, self.carrier
        if (package is None) == (
            carrier is None
        ) or self.parent_component().is_indexed():
            raise FlexConfigError(
                f"Resource {self.name!r} needs exactly one of a carrier "
                f"({', '.join(repr(str(c)) for c in nm.UtilityCarrier)}) or a "
                "property_package, and can't be indexed: a spec has no form for "
                "that.",
                field="property_package",
                value=carrier,
            )
        time_index = find_time_block(self.model()).time_index
        if carrier is None:
            self._build_stream(package, time_index)
        else:
            self._build_carrier(carrier, time_index)

    def _build_carrier(self, carrier: nm.UtilityCarrier, time_index) -> None:
        """Build a carrier's inlet, outlet and balance over one flow variable each."""
        kind, units = nm.UTILITY_CARRIERS[carrier]
        flow_name = nm.UTILITY_FLOWS[kind]
        flows = {}
        for side in ("inlet", "outlet"):
            state = pyo.Block(doc=f"The {carrier.value} flow at the {side}.")
            self.add_component(f"{side}_state", state)
            flow = pyo.Var(
                time_index,
                initialize=0.0,
                domain=pyo.Reals,  # signed: a unit that supplies it draws less than 0
                units=parse_units(units),
                doc=f"{carrier.value} flow ({units}) by time",
            )
            state.add_component(flow_name, flow)
            # inlet is unused: a busbar has no direction, and only the outlet is arced
            flow.fix(0.0)
            port = Port(doc=f"The resource's {side}.")
            self.add_component(side, port)
            port.add(flow, flow_name, rule=stream_flow_rule)
            flows[side] = flow
        self.balance = pyo.Constraint(
            time_index,
            rule=lambda _, t: flows["inlet"][t] == flows["outlet"][t],
            doc="What enters the resource equals what leaves.",
        )
        record(
            self.model(),
            "resource",
            name=self.getname(fully_qualified=True),
            carrier=carrier.value,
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
        record(
            self.model(),
            "resource",
            name=self.getname(fully_qualified=True),
            property_package=package.getname(fully_qualified=True),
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
        outlet with a signed draw, so a utility has a supply when one of them can
        supply it (a ``UtilityConnection``, or for power a unit that sets
        ``supplies_power``), and a consumer when at least two units share it: one
        unit can't balance itself.
    """
    inlet_arcs = _live_port_arcs(node.inlet)
    outlet_arcs = _live_port_arcs(node.outlet)
    if node.carrier is None:
        return bool(inlet_arcs), bool(outlet_arcs)
    units = [arc.destination.parent_block() for arc in outlet_arcs]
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
            _check_node_port(candidate, candidate.inlet)
            _check_node_port(candidate, candidate.outlet)


def _verify_node(node, error_type: ErrorType) -> None:
    """Report a resource whose balance forces its flows to zero.

    Args:
        node: The resource.
        error_type: How to report it.

    Raises:
        FlexConfigError: If nothing can supply it, or nothing can take it, while
            something is connected, and ``error_type`` is ``ERROR``.
    """
    if not (_live_port_arcs(node.inlet) or _live_port_arcs(node.outlet)):
        return
    if node.carrier is not None and all(
        _is_meter(arc.destination.parent_block(), node.carrier)
        for arc in _live_port_arcs(node.outlet)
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
            else "Connect what draws it to its outlet"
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
            "connect it from the outlet of " + ", ".join(repr(n.name) for n in found)
            if found
            else f"add a Resource(carrier={name!r}) and connect "
            "it from that resource's outlet"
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
    port has no arc yet, adds an ``Arc`` from the outlet of the plant's one resource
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
        arc_name = f"{path}_{port_name}_to_{node.local_name}".replace(".", "_")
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
            arc = Arc(
                indices,
                rule=lambda _, i, c=component, p=port_name, n=node: {
                    "source": n.outlet,
                    "destination": c[i].component(p),
                },
            )
        else:
            arc = Arc(source=node.outlet, destination=port)
        plant.add_component(arc_name, arc)
        added.append(arc)
    return added
