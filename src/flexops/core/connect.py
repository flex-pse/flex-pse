"""Connect ports with arcs that are named and placed for you.

``fo.connect(a, b)``, or ``a.connect_to(b)`` on any port of a flex-pse unit,
resource, or task, builds the ``pyomo.network.Arc`` from ``a`` to ``b``. The
arc goes on the closest block that holds both ends, and is named the way a spec
names the same connection, so a model wired this way round-trips through
:func:`~flexops.core.emit.emit_model`.

Example:
    >>> m.plant.pump.outlet.connect_to(m.plant.tank.inlet)  # doctest: +SKIP
    >>> m.plant.pump.utility_electricity.connect_to(m.plant.grid)  # doctest: +SKIP

The ports get ``connect_to`` from :class:`FlexPort`, a :class:`ScalarPort` with
that one method. IDAES builds every unit port as a plain ``ScalarPort``, so
:class:`FlexPortsMixin` re-classes each port as it is added. ``FlexPort`` adds no
state, so the port is otherwise unchanged. Pyomo's own ``Port`` is not modified.

This module imports nothing else from flex-pse at load time, so the blocks that
build ports can import it.
"""

import re
import warnings

from pyomo.network import Arc
from pyomo.network.port import PortData, ScalarPort

from flexcore.exceptions import FlexConfigError, FlexConnectionWarning

# Arc arguments connect() sets itself.
_ENDS = ("source", "destination", "ports")


class FlexPort(ScalarPort):
    """A port that can connect itself to another port, or to a resource.

    Every port on a flex-pse unit, resource, or task is a ``FlexPort``. It is a
    :class:`~pyomo.network.port.ScalarPort` with one more method,
    :meth:`connect_to`.
    """

    def connect_to(self, destination, *, name=None, directed=True, **arc_kwargs):
        """Build the arc from this port to ``destination``; see :func:`connect`.

        Args:
            destination: The port to connect to, or a resource.
            name: The arc's name. Derived from the two ends when omitted.
            directed: ``False`` builds an undirected arc.
            **arc_kwargs: Passed on to ``pyomo.network.Arc``, such as ``doc``.

        Returns:
            The new arc.
        """
        return _connect(
            self, destination, name=name, directed=directed, arc_kwargs=arc_kwargs
        )


def as_flex_port(port):
    """Re-class a plain ``ScalarPort`` as a :class:`FlexPort`, in place.

    Anything else, such as an ``IndexedPort`` or a port that is already a
    ``FlexPort``, is returned unchanged.

    Args:
        port: The port.

    Returns:
        The same port object.
    """
    if type(port) is ScalarPort:
        port.__class__ = FlexPort
    return port


class FlexPortsMixin:
    """Make every port a block adds through IDAES's port helpers a :class:`FlexPort`.

    IDAES's ``add_inlet_port`` and ``add_outlet_port`` build their port with the
    state block's ``build_port`` rather than through ``add_port``, so all three are
    wrapped. List this mixin before ``UnitModelBlockData``.
    """

    def add_inlet_port(self, name=None, block=None, doc=None):
        """Add an inlet port as IDAES does, then make it a :class:`FlexPort`.

        Args:
            name: Name of the port; ``None`` takes the IDAES default.
            block: The control volume or state block the port exposes.
            doc: Port description.

        Returns:
            The new port.
        """
        return as_flex_port(super().add_inlet_port(name=name, block=block, doc=doc))

    def add_outlet_port(self, name=None, block=None, doc=None):
        """Add an outlet port as IDAES does, then make it a :class:`FlexPort`.

        Args:
            name: Name of the port; ``None`` takes the IDAES default.
            block: The control volume or state block the port exposes.
            doc: Port description.

        Returns:
            The new port.
        """
        return as_flex_port(super().add_outlet_port(name=name, block=block, doc=doc))

    def add_port(self, name, block, doc=None):
        """Add a port as IDAES does, then make it a :class:`FlexPort`.

        Args:
            name: Name of the port.
            block: The state block the port exposes.
            doc: Port description.

        Returns:
            The new port.
        """
        return as_flex_port(super().add_port(name=name, block=block, doc=doc))


def derive_arc_name(
    first: str, port: str, second: str, tail: str, *, keep_index: bool = False
) -> str:
    """Return the name of an arc from ``first``'s ``port`` to ``second``.

    Args:
        first: Path of the first end's unit, relative to the arc's block.
        port: Name of the first end's port.
        second: Path of the second end's unit or resource, relative to the arc's
            block.
        tail: Text ending the name, such as ``"_inlet"`` for the second end's port.
        keep_index: Keep indices as text (``pumps[1]`` becomes ``pumps_1``) rather
            than dropping them, so the members of an indexed unit get different
            names.

    Returns:
        A plain Pyomo component name.
    """
    derived = f"{first}_{port}_to_{second}{tail}"
    if keep_index:
        # pumps[1] -> pumps_1, pumps[1,'a'] -> pumps_1_a
        derived = re.sub(
            r"\[([^\]]*)\]",
            lambda index: "_" + re.sub(r"\W+", "_", index.group(1)).strip("_"),
            derived,
        )
        return derived.replace(".", "_")
    # Drop indices and {i} so the derived name is a plain Pyomo name.
    return re.sub(r"\[[^\]]*\]|\{i\}", "", derived).replace(".", "_")


def claim_arc_name(block, name: str, hint: str) -> None:
    """Raise if ``block`` already has a component called ``name``.

    Args:
        block: The block the arc goes on.
        name: The arc's name.
        hint: How to pick another name, ending the error message.

    Raises:
        FlexConfigError: If the name is taken.
    """
    if block.find_component(name) is not None:
        where = "the model" if block.parent_block() is None else block.name
        raise FlexConfigError(
            f"Cannot name the arc {name!r} on {where!r}: that name is taken. {hint}",
            field="name",
            value=name,
        )


def connect(source, destination, *, name=None, directed=True, **arc_kwargs):
    """Build the arc from ``source`` to ``destination``, named and placed for you.

    The arc goes on the closest block that holds both ends: the plant for two
    units in one plant, the network for units in two plants. It is named
    ``<unit>_<port>_to_<unit>_<port>``, relative to that block, the name a spec
    gives the same connection. Nothing is expanded; call ``network.expand_arcs``
    as before.

    Either end may be a resource rather than a port. The unit's port then decides
    the direction, as in a spec: a port that draws (an inlet, or a utility port)
    connects from the resource's ``outlet`` (a utility resource's ``connection``), and
    any other port to its ``inlet``.
    The arc is named ``<unit>_<port>_to_<resource>``. Passing the resource's
    ``inlet`` or ``outlet`` instead gives the same arc.

    Args:
        source: The port the arc leaves, or a resource.
        destination: The port the arc enters, or a resource.
        name: The arc's name. Derived from the two ends when omitted.
        directed: ``False`` builds an undirected arc.
        **arc_kwargs: Passed on to ``pyomo.network.Arc``, such as ``doc``.

    Returns:
        The new arc.

    Raises:
        FlexConfigError: If an end is neither a port nor a resource, the ends
            are on different models or are the same port, both ends are
            resources, the ports carry different members, ``arc_kwargs`` sets
            the ends, or the name is taken.

    Warns:
        FlexConnectionWarning: If a directed arc leaves a unit's inlet or enters
            its outlet.
    """
    return _connect(
        source, destination, name=name, directed=directed, arc_kwargs=arc_kwargs
    )


def _connect(source, destination, *, name, directed, arc_kwargs):
    """Build the arc for :func:`connect` and :meth:`FlexPort.connect_to`.

    Both call this directly, so a warning raised here points at the caller's line.
    """
    # Imported here: resources imports this module for FlexPortsMixin.
    from flexops.core.resources import ResourceData

    given = sorted(set(arc_kwargs) & set(_ENDS))
    if given:
        raise FlexConfigError(
            f"connect() sets the arc's ends itself, so it can't take {given}. Pass "
            "the two ends as source and destination.",
            field=given[0],
        )
    for label, end in (("source", source), ("destination", destination)):
        if not isinstance(end, (PortData, ResourceData)):
            raise FlexConfigError(
                f"connect() joins two ports, or a port and a resource, but its "
                f"{label} is {end!r} ({type(end).__name__}). Pass a port such as "
                "unit.outlet, or a resource block.",
                field=label,
            )
    if source is destination:
        raise FlexConfigError(
            f"connect() was given {source.name!r} as both ends. Connect it to a "
            "different port.",
            field="destination",
        )
    if source.model() is not destination.model():
        raise FlexConfigError(
            f"{source.name!r} and {destination.name!r} are on different models, so "
            "they can't be connected.",
            field="destination",
        )
    nodes = [_resource_of(end, ResourceData) for end in (source, destination)]
    if all(node is not None for node in nodes):
        raise FlexConfigError(
            f"{source.name!r} and {destination.name!r} are both resources. A "
            "resource connects to a unit's or a task's port.",
            field="destination",
        )
    if any(node is not None for node in nodes):
        source, destination, unit_port, node = _node_ends(
            source, destination, nodes, ResourceData
        )
        first, second = unit_port.parent_block(), node
        port, tail = unit_port.local_name, ""
    else:
        first, second = source.parent_block(), destination.parent_block()
        port, tail = source.local_name, f"_{destination.local_name}"
    if directed:
        _check_members_match(source, destination)
        if not any(node is not None for node in nodes):
            _warn_if_reversed(source, destination)
    block = _closest_common_block(first.parent_block(), second.parent_block())
    if name is None:
        name = derive_arc_name(
            first.getname(fully_qualified=True, relative_to=block),
            port,
            second.getname(fully_qualified=True, relative_to=block),
            tail,
            keep_index=True,
        )
    claim_arc_name(block, name, "Pass another name with name=.")
    if directed:
        arc = Arc(source=source, destination=destination, **arc_kwargs)
    else:
        arc = Arc(ports=(source, destination), **arc_kwargs)
    block.add_component(name, arc)
    return arc


def _check_members_match(source, destination) -> None:
    """Refuse ports that carry different members.

    An arc joins every member of one port to the same-named member of the
    other, so a member only one side carries would be silently dropped.
    """
    only_source = sorted(set(source.vars) - set(destination.vars))
    only_destination = sorted(set(destination.vars) - set(source.vars))
    if only_source or only_destination:
        raise FlexConfigError(
            f"{source.name!r} and {destination.name!r} carry different members, "
            f"so they can't be connected: {only_source} only on {source.name!r}, "
            f"{only_destination} only on {destination.name!r}. Connect ports that "
            "carry the same members, such as a stream outlet to a stream inlet, "
            "or a utility port to its resource.",
            field="destination",
        )


def _resource_of(end, resource_class):
    """Return the resource ``end`` is, or is a port of, or ``None``."""
    if isinstance(end, resource_class):
        return end
    parent = end.parent_block()
    return parent if isinstance(parent, resource_class) else None


def _port_coeff(port):
    """Return -1 for a unit's inlet, +1 for its outlet, or ``None`` if unknown."""
    registry = getattr(port.parent_block(), "_io_registry", None)
    if registry is None:
        return None
    return registry.port_coeffs.get(port.local_name)


def _node_ends(source, destination, nodes, resource_class):
    """Resolve the ends of an arc between a unit's port and a resource.

    Returns:
        The arc's source and destination ports, the unit's port, and the resource.

    Raises:
        FlexConfigError: If a resource port other than ``inlet`` or ``outlet`` is
            given, or the direction can't be told from the unit's port.
    """
    node = nodes[0] if nodes[0] is not None else nodes[1]
    unit_port, given = (
        (destination, source) if nodes[0] is not None else (source, destination)
    )
    coeff = _port_coeff(unit_port)
    outlet = resource_supply(node)
    inlet = node.component("inlet")
    if isinstance(given, resource_class):
        if coeff is None:
            raise FlexConfigError(
                f"Can't tell whether {unit_port.name!r} draws from or feeds "
                f"{node.name!r}. Connect it to {node.name}.outlet or "
                f"{node.name}.inlet instead.",
                field="destination",
            )
        draws = coeff < 0
    elif given is outlet:
        draws = True
    elif given is inlet:
        draws = False
    else:
        raise FlexConfigError(
            f"{given.name!r} is not a resource's inlet, outlet or connection. "
            f"Connect to the resource itself, {node.name!r}, or to one of those.",
            field="destination",
        )
    if coeff is not None and draws != (coeff < 0):
        kind = "an inlet" if coeff < 0 else "an outlet"
        warnings.warn(
            f"{unit_port.name!r} is {kind} but is connected to {given.name!r}. "
            f"Connect it to the resource itself, {node.name!r}, and the right "
            "side is picked for you.",
            FlexConnectionWarning,
            stacklevel=4,
        )
    return (*resource_ends(unit_port, node, draws=draws), unit_port, node)


def resource_supply(node):
    """Return the port a resource supplies from.

    A utility resource has one port, its ``connection``, in place of an outlet.

    Args:
        node: The resource.

    Returns:
        The resource's ``connection`` if it has one, else its ``outlet``.
    """
    port = node.component("connection")
    return node.component("outlet") if port is None else port


def resource_ends(unit_port, node, *, draws: bool):
    """Return the source and destination of an arc between a port and a resource.

    The one rule for which way such an arc runs: a port that draws connects from
    the resource's supply (:func:`resource_supply`), and any other port to its
    ``inlet``. :func:`connect`, the spec build, :func:`connect_utilities` and
    :func:`add_task_ports` all use it.

    Args:
        unit_port: The unit's or task's port.
        node: The resource.
        draws: Whether the port takes from the resource.

    Returns:
        The arc's source and destination ports.

    Raises:
        FlexConfigError: If the port feeds a utility resource, which has no inlet.
    """
    if draws:
        return resource_supply(node), unit_port
    inlet = node.component("inlet")
    if inlet is None:
        raise FlexConfigError(
            f"{node.name!r} is a utility resource: units draw it through its "
            f"connection, so {unit_port.name!r} can't feed it.",
            field="destination",
        )
    return unit_port, inlet


def _warn_if_reversed(source, destination) -> None:
    """Warn if a directed arc leaves a unit's inlet or enters its outlet."""
    problems = []
    if (_port_coeff(source) or 0) < 0:
        problems.append(f"{source.name!r} is an inlet")
    if (_port_coeff(destination) or 0) > 0:
        problems.append(f"{destination.name!r} is an outlet")
    if problems:
        warnings.warn(
            f"The arc from {source.name!r} to {destination.name!r} runs backwards: "
            f"{' and '.join(problems)}. Swap the two ends, or pass directed=False "
            "if the arc has no direction.",
            FlexConnectionWarning,
            stacklevel=4,
        )


def _closest_common_block(first, second):
    """Return the innermost block that is, or holds, both ``first`` and ``second``."""
    chain = set()
    block = first
    while block is not None:
        chain.add(id(block))
        block = block.parent_block()
    block = second
    while id(block) not in chain:
        block = block.parent_block()
    return block
