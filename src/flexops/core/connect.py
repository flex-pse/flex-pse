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

from pyomo.core.base.indexed_component_slice import IndexedComponent_slice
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


def connect(
    source=None,
    destination=None,
    *,
    name=None,
    directed=True,
    index=None,
    rule=None,
    **arc_kwargs,
):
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

    **Indexed arcs.** To connect the members of an indexed unit with one indexed
    ``Arc``, the way a spec connection with an ``{i}`` template does, give either
    end as a slice, or give an ``index`` and a ``rule``::

        fo.connect(p.train[:].outlet, p.split[:].inlet)
        fo.connect(p.pumps[:].inlet, p.raw)
        fo.connect(
            index=p.trains,
            rule=lambda i: (p.tank[i].outlet, p.mix.component(f"inlet_t{i}")),
        )

    The arc is indexed by the sliced unit's set, or by ``index``. With slices,
    ``index`` picks some of the members. Its name drops the index
    (``train_outlet_to_split_inlet``), as the spec's does. Every member must fit
    one ``{i}`` template, as :func:`~flexops.core.emit.emit_model` needs, so a
    model wired this way can be written to a spec.

    Args:
        source: The port the arc leaves, or a resource. A slice for an indexed arc.
        destination: The port the arc enters, or a resource. A slice for an
            indexed arc.
        name: The arc's name. Derived from the two ends when omitted.
        directed: ``False`` builds an undirected arc.
        index: The members of an indexed arc: a set or a list.
        rule: For an indexed arc, a function of a member returning its
            ``(source, destination)``. Takes the place of ``source`` and
            ``destination``.
        **arc_kwargs: Passed on to ``pyomo.network.Arc``, such as ``doc``.

    Returns:
        The new arc.

    Raises:
        FlexConfigError: If an end is neither a port nor a resource, the ends are
            on different models or are the same port, both ends are resources,
            ``arc_kwargs`` sets the ends, the name is taken, or an indexed arc's
            members don't fit one ``{i}`` template.

    Warns:
        FlexConnectionWarning: If a directed arc leaves a unit's inlet or enters
            its outlet.
    """
    return _connect(
        source,
        destination,
        name=name,
        directed=directed,
        arc_kwargs=arc_kwargs,
        index=index,
        rule=rule,
    )


def _connect(
    source,
    destination,
    *,
    name,
    directed,
    arc_kwargs,
    index=None,
    rule=None,
    check_template=True,
):
    """Build the arc for :func:`connect` and :meth:`FlexPort.connect_to`.

    Both call this directly, so a warning raised here points at the caller's line.
    The spec build passes ``check_template=False`` with a ``name``: its members
    come from a template already, and a spec whose template can't be re-derived
    still builds and is refused only when emitted, as before.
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
    pairs, arc_index = _members(source, destination, index, rule)
    if pairs is None:
        end = _resolve(source, destination, directed, ResourceData, warn=True)
        block = end.block()
        if name is None:
            name = derive_arc_name(
                end.first.parent_block().getname(
                    fully_qualified=True, relative_to=block
                ),
                end.first.local_name,
                end.second_block.getname(fully_qualified=True, relative_to=block),
                end.tail,
                keep_index=True,
            )
        claim_arc_name(block, name, "Pass another name with name=.")
        if directed:
            arc = Arc(source=end.source, destination=end.destination, **arc_kwargs)
        else:
            arc = Arc(ports=(end.source, end.destination), **arc_kwargs)
        block.add_component(name, arc)
        return arc

    ends, templates, blocks = {}, {}, {}
    for count, (member, (first, second)) in enumerate(pairs.items()):
        end = _resolve(first, second, directed, ResourceData, warn=count == 0)
        ends[member] = (end.source, end.destination)
        block = end.block()
        blocks[id(block)] = block
        if check_template:
            template = _template_of(end, member, block)
            templates.setdefault(template, []).append(member)
    if len(blocks) > 1:
        raise FlexConfigError(
            "An indexed arc's members must all sit on one block, but these sit on "
            f"{sorted(b.name for b in blocks.values())}. Connect them separately.",
            field="index",
        )
    if len(templates) > 1:
        shown = sorted(
            f"{first}.{port} -> {second}{tail}"
            for first, port, second, tail in templates
        )
        raise FlexConfigError(
            "An indexed arc's members don't fit one '{i}' template "
            f"({shown}), so it couldn't be written to a spec. Rename the "
            "ports so the index appears only where it varies, or connect the "
            "members separately.",
            field="index",
        )
    (block,) = blocks.values()
    if name is None:
        ((first, port, second, tail),) = templates
        name = derive_arc_name(first, port, second, tail)
    claim_arc_name(block, name, "Pass another name with name=.")
    if directed:
        arc = Arc(
            arc_index,
            rule=lambda _, i: {"source": ends[i][0], "destination": ends[i][1]},
            **arc_kwargs,
        )
    else:
        arc = Arc(arc_index, rule=lambda _, i: ends[i], **arc_kwargs)
    block.add_component(name, arc)
    return arc


class _Ends:
    """The resolved ends of one arc, and what names it."""

    def __init__(self, source, destination, first, second_block, tail, second_port):
        self.source = source
        self.destination = destination
        #: the port the name starts from: the source, or a resource arc's unit port
        self.first = first
        #: the destination's unit, or the resource
        self.second_block = second_block
        #: text ending a scalar arc's name: ``_<port>``, or empty for a resource
        self.tail = tail
        #: the destination port, or ``None`` for a resource
        self.second_port = second_port

    def block(self):
        """The innermost block holding both ends' units."""
        return _closest_common_block(
            self.first.parent_block().parent_block(), self.second_block.parent_block()
        )


def _resolve(source, destination, directed, resource_class, *, warn):
    """Check one pair of ends and resolve a resource end to its port.

    Raises:
        FlexConfigError: If an end is neither a port nor a resource, the ends are
            on different models or are the same port, or both are resources.
    """
    for label, end in (("source", source), ("destination", destination)):
        if not isinstance(end, (PortData, resource_class)):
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
    nodes = [_resource_of(end, resource_class) for end in (source, destination)]
    if all(node is not None for node in nodes):
        raise FlexConfigError(
            f"{source.name!r} and {destination.name!r} are both resources. A "
            "resource connects to a unit's or a task's port.",
            field="destination",
        )
    if any(node is not None for node in nodes):
        source, destination, unit_port, node = _node_ends(
            source, destination, nodes, resource_class, warn=warn
        )
        return _Ends(source, destination, unit_port, node, "", None)
    if directed and warn:
        _warn_if_reversed(source, destination)
    return _Ends(
        source,
        destination,
        source,
        destination.parent_block(),
        f"_{destination.local_name}",
        destination,
    )


def _members(source, destination, index, rule):
    """Return an indexed arc's ``{member: (source, destination)}`` and its index.

    Returns ``(None, None)`` for a scalar arc.

    Raises:
        FlexConfigError: If the arguments mix the scalar and indexed forms, or two
            slices have different members.
    """
    if rule is not None:
        if source is not None or destination is not None:
            raise FlexConfigError(
                "connect() takes either source and destination, or index and rule, "
                "not both.",
                field="rule",
            )
        if index is None:
            raise FlexConfigError(
                "connect(rule=...) needs the members to build: pass index=.",
                field="index",
            )
        pairs = {}
        for member in index:
            ends = rule(member)
            if not (isinstance(ends, tuple) and len(ends) == 2):
                raise FlexConfigError(
                    f"connect()'s rule returned {ends!r} for member {member!r}; it "
                    "must return a (source, destination) pair.",
                    field="rule",
                )
            pairs[member] = ends
        return pairs, index
    sliced = {
        label: dict(end.wildcard_items())
        for label, end in (("source", source), ("destination", destination))
        if isinstance(end, IndexedComponent_slice)
    }
    if not sliced:
        if index is not None:
            raise FlexConfigError(
                "connect(index=...) builds an indexed arc, so give a rule, or give "
                "an end as a slice such as p.train[:].outlet.",
                field="index",
            )
        return None, None
    keys = [list(items) for items in sliced.values()]
    if index is None:
        if len(keys) == 2 and set(keys[0]) != set(keys[1]):
            raise FlexConfigError(
                f"connect()'s two slices have different members ({keys[0]} and "
                f"{keys[1]}). Pass index= with the members to connect, or use a "
                "rule.",
                field="index",
            )
        members = keys[0]
    else:
        missing = [m for m in index if any(m not in found for found in keys)]
        if missing:
            raise FlexConfigError(
                f"connect(index=...) names {missing}, which a slice doesn't have.",
                field="index",
            )
        members = list(index)
    pairs = {
        member: tuple(
            sliced[label][member] if label in sliced else end
            for label, end in (("source", source), ("destination", destination))
        )
        for member in members
    }
    owner = next(iter(next(iter(sliced.values())).values())).parent_block()
    owner = owner.parent_component()
    if index is not None:
        return pairs, index
    if len(members) == len(owner.index_set()):
        return pairs, owner.index_set()
    return pairs, members


def _template_of(end, member, block):
    """Return one member's ``(first, port, second, tail)`` with its index as ``{i}``.

    The same rule as :func:`~flexops.core.emit.emit_model`'s: every occurrence of
    the member in a port's path past its unit is ``{i}``. The parts name the arc
    as a spec names the same connection.

    Raises:
        FlexConfigError: If the first end's unit is indexed but the arc isn't
            indexed over its members.
    """
    first, port = _unit_and_rest(end.first, block)
    port = port.replace(str(member), "{i}")
    if end.first.parent_block().parent_component().is_indexed():
        if not port.startswith("[{i}]."):
            raise FlexConfigError(
                f"{end.first.name!r} is a member of an indexed unit, so an arc from "
                "it must be indexed over the unit's own members.",
                field="index",
            )
        port = port.removeprefix("[{i}].")
    if end.second_port is None:
        return (
            first,
            port,
            end.second_block.getname(fully_qualified=True, relative_to=block),
            "",
        )
    second, rest = _unit_and_rest(end.second_port, block)
    return first, port, second, f"_{rest.replace(str(member), '{i}')}"


def _unit_and_rest(port, block):
    """Split a port's path into its unit's component path and the rest."""
    component = port.parent_block().parent_component()
    path = component.getname(fully_qualified=True, relative_to=block)
    full = port.getname(fully_qualified=True, relative_to=block)
    return path, full[len(path) :].lstrip(".")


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


def _node_ends(source, destination, nodes, resource_class, *, warn=True):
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
    if warn and coeff is not None and draws != (coeff < 0):
        kind = "an inlet" if coeff < 0 else "an outlet"
        warnings.warn(
            f"{unit_port.name!r} is {kind} but is connected to {given.name!r}. "
            f"Connect it to the resource itself, {node.name!r}, and the right "
            "side is picked for you.",
            FlexConnectionWarning,
            stacklevel=5,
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
            stacklevel=5,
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
