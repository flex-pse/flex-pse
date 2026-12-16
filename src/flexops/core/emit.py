"""emit_model: read the flat spec a live model was, or could have been, built from."""

import gzip
import json
import math
import re
import shutil
import warnings
from collections.abc import Mapping
from pathlib import Path

import pyomo.environ as pyo
from dateutil.relativedelta import relativedelta
from pydantic import TypeAdapter
from pyomo.core.base.componentuid import ComponentUID
from pyomo.environ import units as pyunits
from pyomo.network import Arc

from flexcore.config.layout import ConfigLayout
from flexcore.config.spec import (
    AUTO,
    SCHEMA_VERSION,
    Connection,
    CostingElement,
    DispatchElement,
    Element,
    ExtensionElement,
    FixElement,
    FlowsheetSpec,
    NetworkElement,
    ObjectiveElement,
    PlantElement,
    PropertyPackageElement,
    SetElement,
    SourcedPrice,
    SourceRef,
    SurrogateElement,
    TaskElement,
    TimeElement,
    UnfixElement,
    UnitElement,
    element_target,
    find_unit,
)
from flexcore.exceptions import FlexConfigError, FlexEmitWarning
from flexops import unit_models
from flexops.core.build import build_model
from flexops.core.compare import model_differences
from flexops.core.connect import index_template
from flexops.core.fixing import element_points, time_of, variable_points
from flexops.core.network_block import NetworkBlock
from flexops.core.ops_block import OpsBlockData
from flexops.core.plant_block import PlantBlock
from flexops.core.resources import ResourceData, _task_link, unit_port
from flexops.core.serialize import to_jsonable, units_to_str
from flexops.core.sources import resolve_model_sources
from flexops.core.task_block import Task
from flexops.core.time_block import find_time_block
from flexops.costing import FlexCosting
from flexops.properties import PROPERTY_PACKAGES
from flexops.surrogates import is_registered
from flexops.surrogates.base import log_parameter_state


def emit_model(
    model,
    *,
    data_dir: Path | None = None,
    config_dir: Path | None = None,
    inline_limit: int = 2000,
    check: bool = True,
    relative_to: Path | None = None,
    sources: Mapping[str, str | Path] | None = None,
) -> FlowsheetSpec:
    """Read the flat spec a live model was (or could have been) built from.

    Args:
        model: The built Pyomo model.
        data_dir: Directory to write lists longer than ``inline_limit`` to, as
            ``.json.gz`` files the spec references with ``$source``.
        config_dir: Config folder the spec will be saved in (see
            :mod:`flexcore.config.layout`). Long lists go to its data
            subfolders by element kind, e.g. prices to ``price/``; kinds with
            no subfolder, such as ``fix``, keep their values in the spec. Paths
            are written relative to it. Not with ``data_dir`` or
            ``relative_to``.
        inline_limit: Longest list kept inside the spec.
        check: Rebuild the spec and warn about every difference from ``model``.
        relative_to: Directory the spec will be saved in; file paths under it
            are written relative to it.
        sources: Existing data files to reference with ``$source`` in place of
            the values read from them, keyed by unit option, e.g.
            ``{"plant.pv.capacity_factor": "raw/solar.json"}``. Relative paths
            resolve against ``relative_to``.

    Returns:
        The validated :class:`~flexcore.config.spec.FlowsheetSpec`.

    Raises:
        FlexConfigError: If the model holds something the spec can't express
            and that would change the model if left out (an option with no
            spec form, indexed members that differ, an arc no template fits),
            or a ``sources`` entry names no unit option or a file whose data
            differs from the model's, or ``config_dir`` is passed with
            ``data_dir`` or ``relative_to``.

    Warns:
        FlexEmitWarning: For anything left out of the spec: a custom surrogate,
            an objective no costing block or extension made, a long list with
            no ``data_dir``, a costing block that
            has not run ``cost_process()``, fixes that can't be found because
            the model doesn't rebuild, and every difference the check finds.
    """
    layout = None
    if config_dir is not None:
        if data_dir is not None or relative_to is not None:
            raise FlexConfigError(
                "Pass config_dir alone: it sets where data files go and what "
                "their paths are relative to, so data_dir and relative_to "
                "would conflict with it.",
                field="config_dir",
                value=str(config_dir),
            )
        layout = ConfigLayout(config_dir)
        relative_to = layout.root
    original = getattr(model, "_flex_spec", None)
    zip_source = (
        original
        if original is not None and original._temporary_directory is not None
        else None
    )
    if zip_source is not None:
        zip_root = Path(zip_source._temporary_directory.name)
        zip_base = zip_root
        if not (zip_base / "config.json").is_file():
            zip_base = next(
                path for path in zip_root.iterdir() if (path / "config.json").is_file()
            )
    if layout is not None and zip_source is not None:
        for source in list(zip_base.rglob("*")):
            if source.is_file() and source != zip_base / "config.json":
                target = layout.root / source.relative_to(zip_base)
                if target.resolve() != source.resolve():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
    packages, costings = {}, {}
    for block in model.component_objects(pyo.Block, descend_into=False):
        if isinstance(block, FlexCosting):
            costings[block.local_name] = block
        elif any(isinstance(block, cls) for cls in PROPERTY_PACKAGES.values()):
            packages[block.local_name] = block
    for name, block in costings.items():
        if block.find_component("aggregate_operating_cost") is None:
            warnings.warn(
                f"{name} has not run cost_process(); build_model always runs it, "
                "so the rebuilt model will also hold its cost terms",
                FlexEmitWarning,
                stacklevel=2,
            )
    elements = [_time_element(find_time_block(model))]
    elements += [_package_element(n, b) for n, b in packages.items()]
    elements += [_costing_element(b, relative_to) for b in costings.values()]
    sets: dict[str, SetElement] = {}
    units: dict[str, list] = {}
    _structure(model, packages, costings, elements, sets, units)
    unit_elements = {el.name: el for el in elements if el.kind == "unit"}
    _connections(model, unit_elements, units, sets)
    elements += sets.values()
    elements += _mutable_elements(model, units)
    elements += _logic_elements(model, units)
    extensions = [
        ExtensionElement(kind="extension", **record)
        for record in model.__dict__.get("_flex_extensions", [])
    ]
    elements += extensions
    elements += _objectives(model, costings, bool(extensions))
    base_dir = relative_to or (None if data_dir is None else Path(data_dir).parent)
    _reference_sources(model, unit_elements, sources or {}, base_dir)
    elements += _state_elements(model, elements, base_dir)
    _offload(elements, data_dir, inline_limit, base_dir, layout)
    if layout is not None and zip_source is not None:
        elements = _zip_references(
            [element.model_dump(by_alias=True) for element in elements],
            zip_base,
        )
    spec = FlowsheetSpec(
        schema_version=SCHEMA_VERSION,
        name=model.name,
        elements=elements,
        rtn=_rtn(model, elements),
    )
    spec._base_dir = None if base_dir is None else Path(base_dir)
    if zip_source is not None and (
        layout is None or layout.root.resolve().is_relative_to(zip_root)
    ):
        spec._temporary_directory = zip_source._temporary_directory
    if check:
        _check(model, spec)
    return spec


def _zip_references(value, base: Path, tariff=False):
    """Rebase retained ZIP references after copying them to a config folder."""

    def path(source):
        original = Path(source)
        if original.is_absolute() and original.resolve().is_relative_to(base.resolve()):
            return original.resolve().relative_to(base.resolve()).as_posix()
        return source

    if isinstance(value, dict):
        if tariff and "tariff_data" in value:
            return value
        return {
            key: (
                path(item)
                if key == "$source"
                else _zip_references(item, base, tariff or key == "tariff_source")
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_zip_references(item, base, tariff) for item in value]
    return path(value) if tariff and isinstance(value, str) else value


def _reference_sources(model, unit_elements: dict, sources, base_dir) -> None:
    """Replace unit options with references to the files they were read from.

    Args:
        model: The model.
        unit_elements: Unit elements by name; their options are changed in place.
        sources: File paths keyed by ``"<unit>.<option>"``.
        base_dir: Directory the written ``$source`` paths are relative to.

    Raises:
        FlexConfigError: If a key names no unit option set on the model, or the
            file can't be read, is dated for other time points, or holds other
            data than the model does.
    """
    for key, path in sources.items():
        unit, _, option = key.rpartition(".")
        element = unit_elements.get(unit)
        if element is None or option not in element.construction_options:
            raise FlexConfigError(
                f"sources names {key!r}, which is not an option set on a unit of "
                "the model. Write it as '<unit name>.<option>'.",
                field="sources",
                value=key,
            )
        reference = {"$source": _relative_path(path, base_dir)}
        data = resolve_model_sources(model, reference, base_dir)
        if data != element.construction_options[option]:
            raise FlexConfigError(
                f"{key} differs from the data in {str(path)!r}, so the spec can't "
                "reference that file. Build the model from it first.",
                field="sources",
                value=key,
            )
        element.construction_options[option] = reference


def _package_element(name: str, block) -> PropertyPackageElement:
    """Describe a property package block as the spec element that builds it.

    Args:
        name: The package's name on the model root.
        block: The package block.

    Returns:
        The :class:`~flexcore.config.spec.PropertyPackageElement`.

    Raises:
        FlexConfigError: If an option has no spec form.
    """
    property_class = next(
        key for key, cls in PROPERTY_PACKAGES.items() if isinstance(block, cls)
    )
    options = {
        value.name(): to_jsonable(value.value(), where=f"{name}.{value.name()}")
        for value in block.config.user_values()
    }
    return PropertyPackageElement(
        kind="property_package",
        name=name,
        property_class=property_class,
        options=options,
    )


def _time_element(time_block) -> TimeElement:
    """Describe a TimeBlock as the spec's time element.

    Args:
        time_block: The model's TimeBlock.

    Returns:
        The :class:`~flexcore.config.spec.TimeElement`.

    Raises:
        FlexConfigError: If ``max_length`` is not the default (the spec has no
            field for it) or the time step's units can't be written.
    """
    config = time_block.config
    if config.max_length != relativedelta(months=1):
        raise FlexConfigError(
            f"{time_block.name}.max_length is not the default one month; the spec "
            "has no field for it.",
            field="max_length",
            value=config.max_length,
        )
    step = config.time_step
    units = units_to_str(pyunits.get_units(step), where="time_block.time_step")
    return TimeElement(
        kind="time",
        start_date=_iso(config.start_date),
        end_date=_iso(config.end_date),
        time_step=f"{pyo.value(step):g} {units}",
    )


def _iso(value) -> str:
    """Return a date as an ISO string, passing strings through."""
    return value if isinstance(value, str) else value.isoformat()


def _costing_element(block, relative_to) -> CostingElement:
    """Describe a FlexCosting block as the spec element that builds it.

    Args:
        block: The costing block.
        relative_to: Directory to write file paths under it relative to, or None.

    Returns:
        The :class:`~flexcore.config.spec.CostingElement`.

    Raises:
        FlexConfigError: If a tariff was passed as a loaded rate_data DataFrame,
            or a price has no units.
    """
    config = block.config
    prices = {"energy_prices": {}, "export_prices": {}}
    for field, entries in prices.items():
        for name, price in (config[field] or {}).items():
            data = to_jsonable(price, where=f"{field}[{name!r}]")
            if isinstance(data, list) and all(isinstance(d, dict) for d in data):
                units = {d["units"] for d in data}
                if len(units) == 1:
                    data = {"value": [d["value"] for d in data], "units": units.pop()}
            if not isinstance(data, dict):
                raise FlexConfigError(
                    f"{field}[{name!r}] needs units to be written to a spec",
                    field=field,
                    value=name,
                )
            entries[name] = SourcedPrice(**data)
    tariff = config.tariff_file if config.tariff is None else config.tariff
    return CostingElement(
        kind="costing",
        name=block.local_name,
        tariff_source=_tariff_source(tariff, relative_to),
        energy_prices=prices["energy_prices"] or None,
        export_prices=prices["export_prices"] or None,
        decomposition_type=config.decomposition_type,
        currency=config.currency,
        dr=_dr_source(config.demand_response, config.dr_file, relative_to),
        consumption_estimate=config.consumption_estimate,
        fixed_operating_cost=config.fixed_operating_cost,
        prorate_monthly_charges=config.prorate_monthly_charges,
        lifetime_years=config.lifetime_years,
        discount_rate=config.discount_rate,
        interest_rate=config.interest_rate,
    )


def _tariff_source(tariff, relative_to):
    """Return a configured tariff as a spec's tariff_source.

    Paths are written relative to ``relative_to``; tariff data passed in memory
    (a ``{"tariff_data": [...]}`` mapping or a list of row records) is written
    inline.

    Args:
        tariff: A ``tariff_file``/``tariff`` value of any shape, or None.
        relative_to: Directory to write paths relative to, or None.

    Raises:
        FlexConfigError: If a tariff is a loaded rate_data DataFrame, which has
            no spec form.
    """
    if tariff is None:
        return None
    if isinstance(tariff, Mapping):
        if "tariff_data" in tariff:
            return {"tariff_data": to_jsonable(tariff["tariff_data"], where="tariff")}
        return {k: _tariff_source(v, relative_to) for k, v in tariff.items()}
    if isinstance(tariff, (list, tuple)):
        if tariff and all(isinstance(item, Mapping) for item in tariff):
            if not any("tariff_data" in item for item in tariff):
                return {"tariff_data": to_jsonable(list(tariff), where="tariff")}
        return [_tariff_source(item, relative_to) for item in tariff]
    if isinstance(tariff, (str, Path)):
        return _relative_path(tariff, relative_to)
    raise FlexConfigError(
        f"a tariff passed as a {type(tariff).__name__} can't be written to a spec; "
        "pass tariff_file, or the tariff's data as {'tariff_data': [...]}",
        field="tariff",
    )


def _dr_source(demand_response, dr_file, relative_to):
    """Return a costing block's demand-response program as a spec's costing.dr.

    Args:
        demand_response: The configured program or its inline part, or None.
        dr_file: The configured DR file, or None.
        relative_to: Directory to write paths relative to, or None.

    Returns:
        The program as data, a ``$source`` reference to ``dr_file`` beside any
        inline fields, or None.
    """
    if isinstance(demand_response, Mapping):
        demand_response = _relative_sources(dict(demand_response), relative_to)
    elif demand_response is not None:
        demand_response = demand_response.model_dump(mode="json")
    if dr_file is None:
        return demand_response
    return {
        "$source": _relative_path(dr_file, relative_to),
        **(demand_response or {}),
    }


def _relative_sources(value, relative_to):
    """Return ``value`` with every ``$source`` path made relative to ``relative_to``."""
    if isinstance(value, Mapping):
        if set(value) == {"$source"}:
            return {"$source": _relative_path(value["$source"], relative_to)}
        return {k: _relative_sources(v, relative_to) for k, v in value.items()}
    if isinstance(value, list):
        return [_relative_sources(item, relative_to) for item in value]
    return value


def _relative_path(path, relative_to):
    """Return ``path`` relative to ``relative_to`` if it lies under it.

    Args:
        path: A file path, or None.
        relative_to: A directory, or None to leave ``path`` as it is.

    Returns:
        A POSIX-style relative path string, or ``path`` unchanged (as a string)
        when it is None, not absolute, or outside ``relative_to``.
    """
    if path is None:
        return None
    if relative_to is None or not Path(path).is_absolute():
        return str(path)
    try:
        return Path(path).resolve().relative_to(Path(relative_to).resolve()).as_posix()
    except ValueError:
        return str(path)


def _unit_element(unit, name: str, packages: dict, costings: dict) -> UnitElement:
    """Describe a unit as the spec element that builds it, without connections.

    Args:
        unit: The unit block (one member of an indexed unit).
        name: The unit element's name (the indexed component's for a member).
        packages: Property-package element names mapped to their blocks.
        costings: Costing element names mapped to their blocks.

    Returns:
        The :class:`~flexcore.config.spec.UnitElement`.

    Raises:
        FlexConfigError: If an option has no spec form, the class is not a
            flexops unit model, or the unit's package or costing block is not
            among those given.
    """
    # Set by the framework or build_from_config, or written as their own fields.
    skip = {
        "dynamic",
        "has_holdup",
        "property_package",
        "property_package_args",
        "costing_package",
        "flexops_config",
        "unit_commitment",
        "external_dispatch",
    }
    given = {value.name(): value.value() for value in unit.config.user_values()}
    options = {
        key: to_jsonable(value, where=f"{name}.{key}", packages=packages)
        for key, value in given.items()
        if key not in skip
    }

    def choose(block, named: dict, field: str):
        if block is None:
            return None
        matches = [key for key, other in named.items() if other is block]
        if not matches:
            raise FlexConfigError(
                f"{name}.{field} is a block that is not on the model root, so "
                "it can't be written to a spec.",
                field=f"{name}.{field}",
            )
        # a utility's package is never 'auto': a spec's auto skips it
        autos = [o for o in named.values() if getattr(o, "utility", None) is None]
        is_auto = getattr(block, "utility", None) is None and len(autos) == 1
        return AUTO if is_auto else matches[0]

    io_variables = [
        {
            "name": record.name,
            "role": record.role,
            "units": units_to_str(
                pyunits.get_units(next(iter(record.var.values()))),
                where=f"{name}.{record.name}",
            ),
            "tag_hint": record.tag_hint,
            "time_indexed": record.time_indexed,
        }
        for record in unit._io_registry.io_variables
    ]
    return UnitElement(
        kind="unit",
        name=name,
        unit_model_class=unit_model_class_name(unit),
        construction_options=options,
        property_package=choose(
            unit.config.property_package, packages, "property_package"
        ),
        costing_package=choose(
            unit.config.costing_package, costings, "costing_package"
        ),
        io_variables=io_variables,
        unit_commitment=given.get("unit_commitment"),
    )


def unit_model_class_name(unit_or_class) -> str:
    """Return the flexops.unit_models name of a unit or unit-model class.

    Args:
        unit_or_class: A built unit or a unit-model class.

    Returns:
        The first name in the type's MRO, minus a ``Data`` suffix, that
        ``flexops.unit_models.__all__`` lists.

    Raises:
        FlexConfigError: If nothing in the MRO is a flexops unit model.
    """
    declared = unit_or_class if isinstance(unit_or_class, type) else type(unit_or_class)
    for cls in declared.__mro__:
        name = cls.__name__.removesuffix("Data")
        if name in unit_models.__all__:
            return name
    raise FlexConfigError(
        f"{unit_or_class!r} is not a flexops unit model, so it can't be written "
        "to a spec.",
        field="unit_model_class",
        value=unit_or_class,
    )


def _set_element(owner, sets: dict) -> str:
    """Record the set element building ``owner``'s index set and return its name.

    A set that is not a component of its block (Pyomo's implicit set for an
    index given as a list) is named ``<owner>_index``.
    """
    index_set = owner.index_set()
    name = owner.getname(fully_qualified=True)
    if index_set.dimen != 1:
        raise FlexConfigError(
            f"{name}: multi-dimensional unit index sets aren't supported",
            field=name,
        )
    parent = index_set.parent_block()
    if parent is not None and parent.component(index_set.local_name) is index_set:
        name = index_set.getname(fully_qualified=True)
    else:
        name = f"{name}_index"
    sets[name] = SetElement(kind="set", name=name, values=list(index_set))
    return name


def _first_difference(a, b, path: str = ""):
    """Return ``(path, a value, b value)`` where two JSON values first differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(set(a) | set(b)):
            found = _first_difference(
                a.get(key), b.get(key), f"{path}.{key}" if path else key
            )
            if found:
                return found
        return None
    return None if a == b else (path, a, b)


def _shared(unit: str, labelled: list[tuple[str, object]]):
    """Return the value every member of an indexed unit shares.

    Args:
        unit: The unit element's name, for the error.
        labelled: ``(member name, JSON value)`` per member.

    Returns:
        The first member's value.

    Raises:
        FlexConfigError: If any member's value differs from the first's.
    """
    (first_label, first), *rest = labelled
    for label, value in rest:
        found = _first_difference(first, value)
        if found:
            path, a, b = found
            raise FlexConfigError(
                f"{first_label} and {label} differ in {path} ({a} vs {b}); build "
                "them as separate units to configure them differently",
                field=unit,
            )
    return first


def _structure(block, packages, costings, elements, sets, units) -> None:
    """Append network, plant and unit elements found under ``block``, depth first.

    Args:
        block: The block to walk (the model, a network or a plant).
        packages: Package element names mapped to their blocks.
        costings: Costing element names mapped to their blocks.
        elements: List the elements are appended to.
        sets: Set elements by name, filled for indexed units.
        units: Unit element names mapped to their member blocks, filled.
    """
    for component in block.component_objects(pyo.Block, descend_into=False):
        name = component.getname(fully_qualified=True)
        members = list(component.values())
        if isinstance(component, NetworkBlock):
            elements.append(NetworkElement(kind="network", name=name))
            _structure(component, packages, costings, elements, sets, units)
        elif isinstance(component, Task):
            listed = [u.getname(fully_qualified=True) for u in component._listed]
            elements.append(
                TaskElement(
                    kind="task",
                    name=name,
                    units=listed,
                    ports=bool(component.port_units),
                )
            )
            _structure(component, packages, costings, elements, sets, units)
        elif isinstance(component, PlantBlock):
            elements.append(PlantElement(kind="plant", name=name))
            _structure(component, packages, costings, elements, sets, units)
        elif members and all(isinstance(m, OpsBlockData) for m in members):
            described = [_unit_element(m, name, packages, costings) for m in members]
            _shared(
                name,
                [
                    (m.getname(fully_qualified=True), d.model_dump(mode="json"))
                    for m, d in zip(members, described, strict=True)
                ],
            )
            element = described[0]
            if component.is_indexed():
                element.index = _set_element(component, sets)
            elements.append(element)
            units[name] = members


def _connection_template(arc, found: dict, unit_elements: dict):
    """Return the ``(unit, port, to)`` of the connection an arc becomes.

    Args:
        arc: The arc.
        found: Each member's ``((unit, port path), (end, port path))``; the end's
            port path is ``None`` for a resource.
        unit_elements: Unit elements by name.

    Raises:
        FlexConfigError: If no ``{i}`` template (:func:`index_template`) gives
            every member's ports, or an arc from an indexed unit isn't indexed
            over its members.
    """
    ends = {(source[0], destination[0]) for source, destination in found.values()}
    port = index_template({m: source[1] for m, (source, _) in found.items()})
    rests = {m: destination[1] for m, (_, destination) in found.items()}
    to_node = all(rest is None for rest in rests.values())
    end_rest = None if to_node else index_template(rests)
    if len(ends) > 1 or port is None or (end_rest is None and not to_node):
        raise FlexConfigError(
            f"Arc {arc.name}'s members don't fit one '{{i}}' template "
            f"({sorted(ends)}); rename the ports so the index appears only where "
            "it varies.",
            field=arc.name,
        )
    ((unit, end),) = ends
    if unit_elements[unit].index is not None:
        if None in found or not port.startswith("[{i}]."):
            raise FlexConfigError(
                f"Arc {arc.name} leaves the indexed unit {unit}; an arc from an "
                "indexed unit must be indexed over the same members to be written "
                "to a spec.",
                field=arc.name,
            )
        port = port.removeprefix("[{i}].")
    if to_node:
        return unit, port, end
    return unit, port, end + ("" if end_rest.startswith("[") else ".") + end_rest


def _rtn(model, elements) -> bool:
    """Return whether the model was validated as an RTN and has a task to say so."""
    return getattr(model, "rtn_validated", False) and any(
        e.kind == "task" for e in elements
    )


def _connections(model, unit_elements: dict, units: dict, sets: dict) -> None:
    """Add a connection to each unit element for every Arc.

    Args:
        model: The model.
        unit_elements: Unit elements by name; their connections are filled.
        units: Unit element names mapped to their member blocks.
        sets: Set elements by name, filled for arcs over their own set.

    Raises:
        FlexConfigError: If an arc's ends are not unit or resource ports, or no
            ``{i}`` template reproduces every member of an indexed arc.
    """
    for arc in model.component_objects(Arc, active=None, descend_into=True):
        found = {}
        for member, data in arc.items() if arc.is_indexed() else [(None, arc)]:
            label = data.getname(fully_qualified=True)
            src, dst = (data.source, data.destination) if data.directed else data.ports
            if _task_link(src, dst):
                continue  # a task port's link to its unit: rebuilt from ports
            src, dst = (unit_port(end) for end in (src, dst))
            node = None
            for end, other in ((src, dst), (dst, src)):
                if isinstance(end.parent_block(), ResourceData):
                    node, src = end.parent_block(), other
            src_path = src.getname(fully_qualified=True)
            dst_path = dst.getname(fully_qualified=True)
            source = find_unit(unit_elements, src_path)
            destination = find_unit(unit_elements, dst_path)
            if source is None or (destination is None and node is None):
                raise FlexConfigError(
                    f"Arc {label} joins {src_path} and {dst_path}; both ends must be "
                    "ports of units to be written to a spec.",
                    field=label,
                )
            if node is not None:
                destination = (node.getname(fully_qualified=True), None)
            found[member] = (source, destination)
        if not found:
            continue
        unit, port, to = _connection_template(arc, found, unit_elements)
        index = None
        if arc.is_indexed():
            source_index = units[unit][0].parent_component()
            if not source_index.is_indexed() or (
                source_index.index_set() is not arc.index_set()
            ):
                if all(end[1] is None for _, end in found.values()):
                    raise FlexConfigError(
                        f"Arc {arc.name} is indexed over its own set, but an arc to a "
                        "resource can only be indexed over its unit, to be written "
                        "to a spec.",
                        field=arc.name,
                    )
                index = _set_element(arc, sets)
        unit_elements[unit].connections.append(
            Connection(
                port=port,
                to=to,
                name=arc.local_name,
                doc=arc.doc,
                index=index,
                directed=next(iter(arc.values())).directed,
            )
        )


def _mutable_elements(model, units: dict) -> list:
    """Return the surrogate and dispatch elements, one per target.

    Elements recorded by build_model and apply_spec come first, the latest one
    winning; what the live units hold then replaces them.

    Args:
        model: The model.
        units: Unit element names mapped to their member blocks.

    Returns:
        The surrogate and dispatch elements.
    """
    spec = getattr(model, "_flex_spec", None)
    recorded = [] if spec is None else spec.of_kind("surrogate", "dispatch")
    applied = getattr(model, "_flex_applied", [])
    targets = {}
    for element in [*recorded, *applied]:
        if element.kind in ("surrogate", "dispatch"):
            targets[(element.kind, *element_target(element))] = element
    for unit, members in units.items():
        for element in [*_surrogates(unit, members), *_dispatches(unit, members)]:
            targets[(element.kind, *element_target(element))] = element
    return list(targets.values())


def _live_surrogate_specs(unit: str, member) -> dict:
    """Return ``{relation: SurrogateSpec}`` read from a member's live surrogates.

    Swapped surrogates are read from their active block; a surrogate applied
    without a swap (``constant_intensity``) from the unit. A surrogate whose
    class is not the registered one for its type can't be rebuilt from a spec,
    so it is left out with a warning.
    """
    specs = {}
    for record in member._io_registry.relations:
        if record.fitted is None or not record.fitted.active:
            continue
        surrogate = record.surrogate_instance
        if surrogate is None or not is_registered(surrogate):
            warnings.warn(
                f"{unit}.{record.name} was swapped with a custom Surrogate "
                "object; it can't be written to a spec",
                FlexEmitWarning,
                stacklevel=5,
            )
            continue
        specs[record.name] = surrogate.read_spec(record.surrogate_block, record.target)
    for relation, surrogate in member._io_registry.applied_surrogates.items():
        if relation not in specs:
            specs[relation] = surrogate.read_from_unit(member)
    return specs


def _surrogates(unit: str, members: list) -> list[SurrogateElement]:
    """Return the surrogate elements of a unit's live surrogates.

    Each element is read back from the live block, so it carries the current
    parameter values and fixed flags and any recorded state. Members of an
    indexed unit must share each surrogate's type and config; their parameter
    values may differ, in which case the first member's are written and the
    rebuild check patches the rest.

    Raises:
        FlexConfigError: If members of an indexed unit carry surrogates of
            different types or configs.
    """
    per_member = [
        (member.getname(fully_qualified=True), _live_surrogate_specs(unit, member))
        for member in members
    ]
    _shared(
        unit,
        [
            (
                label,
                {
                    relation: spec.model_dump(
                        mode="json",
                        include={"surrogate_type", "config_version", "config"},
                    )
                    for relation, spec in specs.items()
                },
            )
            for label, specs in per_member
        ],
    )
    elements = []
    for relation, spec in per_member[0][1].items():
        target = f"{unit}.{relation}"
        log_parameter_state(target, spec, "written")
        elements.append(
            SurrogateElement.from_surrogate_spec(spec, unit=unit, relation=relation)
        )
    return elements


def _dispatches(unit: str, members: list) -> list[DispatchElement]:
    """Return the dispatch elements of a unit's externally dispatched variables."""
    per_member = [(m.getname(fully_qualified=True), m._flex_dispatch) for m in members]
    return [
        DispatchElement(kind="dispatch", unit=unit, variable=variable, **record)
        for variable, record in _shared(unit, per_member).items()
    ]


def _logic_elements(model, units: dict) -> list:
    """Return the logic elements recorded by logic-helper calls.

    Records that every member of an indexed unit shares become one element on
    the unit; otherwise each member gets its own.

    Args:
        model: The model, holding cross-unit records.
        units: Unit element names mapped to their member blocks.

    Returns:
        The validated logic elements.
    """
    found = []
    for unit, members in units.items():
        records = [m.__dict__.get("_flex_logic", []) for m in members]
        for kind in dict.fromkeys(r.kind for rs in records for r in rs):
            fields = [[r.fields for r in rs if r.kind == kind] for rs in records]
            if all(f == fields[0] for f in fields):
                found += [{"kind": kind, "unit": unit, **f} for f in fields[0]]
                continue
            for member, member_fields in zip(members, fields, strict=True):
                name = member.getname(fully_qualified=True)
                found += [{"kind": kind, "unit": name, **f} for f in member_fields]
    found += [
        {"kind": r.kind, **r.fields} for r in model.__dict__.get("_flex_logic", [])
    ]
    return TypeAdapter(list[Element]).validate_python(found)


def _state_elements(model, elements: list, base_dir) -> list:
    """Return the fix and unfix elements that bring a rebuild to the model's state.

    Recorded fix and unfix elements the live model still agrees with come first;
    then every point fixed or unfixed differently from a rebuild of ``elements``
    plus those becomes a new element.

    Args:
        model: The model.
        elements: Every other element emitted so far.
        base_dir: Directory the elements' file paths are relative to.

    Returns:
        The fix and unfix elements.

    Warns:
        FlexEmitWarning: If the rebuild fails, so code-made fixes can't be found.
    """
    spec = getattr(model, "_flex_spec", None)
    recorded = (
        []
        if spec is None
        else [(e, spec._base_dir) for e in spec.of_kind("fix", "unfix")]
    )
    recorded += [
        (e, None)
        for e in getattr(model, "_flex_applied", [])
        if e.kind in ("fix", "unfix")
    ]
    kept = [
        (
            e
            if e.kind == "unfix"
            else e.model_copy(
                update={"value": resolve_model_sources(model, e.value, base)}
            )
        )
        for e, base in recorded
        if _agrees(model, e, base)
    ]
    pristine_spec = FlowsheetSpec(
        schema_version=SCHEMA_VERSION,
        name=model.name,
        elements=[*elements, *kept],
        rtn=_rtn(model, elements),
    )
    pristine_spec._base_dir = None if base_dir is None else Path(base_dir)
    try:
        pristine = build_model(pristine_spec, expand_arcs=_arcs_expanded(model))
    except Exception as exc:
        warnings.warn(
            f"fixes and unfixes made in code can't be found: rebuilding the spec "
            f"failed ({exc})",
            FlexEmitWarning,
            stacklevel=3,
        )
        return kept
    return kept + _code_state(model, pristine)


def _agrees(model, element, base_dir) -> bool:
    """Return whether every point of a recorded fix or unfix element still holds."""
    try:
        points = element_points(model, element, base_dir)
    except FlexConfigError:
        return False
    return all(
        (
            not point.fixed
            if value is None
            else point.fixed and math.isclose(point.value, value, rel_tol=1e-12)
        )
        for point, value in points
    )


def _code_state(model, pristine) -> list:
    """Return elements for points fixed or unfixed differently from ``pristine``."""
    rebuilt = {
        v.name: v for v in pristine.component_data_objects(pyo.Var, descend_into=True)
    }
    time_index = find_time_block(model).time_index
    fixes, unfixes = {}, {}
    # Only active blocks: a deactivated block (an earlier surrogate a swap
    # replaced) is history a spec doesn't describe, and its paths can match a
    # different, active block in the rebuild.
    for point in model.component_data_objects(pyo.Var, active=True, descend_into=True):
        other = rebuilt.get(point.name)
        if other is None:
            continue
        if point.fixed and point.value is not None:
            if not other.fixed or not math.isclose(
                point.value, other.value, rel_tol=1e-12
            ):
                fixes[id(point)] = point
        elif not point.fixed and other.fixed:
            unfixes[id(point)] = point
    found = [
        *_fix_groups(model, fixes.values(), time_index),
        *_unfix_groups(model, unfixes.values()),
    ]
    return _merge_members(model, found)


def _path(component, model) -> str:
    """Return a component's ComponentUID path from the model root."""
    return str(ComponentUID(component, context=model))


def _fix_groups(model, points, time_index) -> list[dict]:
    """Group fixed points into fix element fields, one per variable and non-time index.

    Each group also carries ``base``, its variable's path, for merging.
    """
    groups: dict[tuple, list] = {}
    for point in points:
        index = point.index()
        timed = time_of(point, time_index) is not None
        rest = (index[1:] if isinstance(index, tuple) else ()) if timed else None
        groups.setdefault((id(point.parent_component()), rest), []).append(point)
    found = []
    for (_, rest), members in groups.items():
        var = members[0].parent_component()
        base = _path(var, model)
        if rest is not None:
            values = {time_of(p, time_index): float(p.value) for p in members}
            times = sorted(values)
            series = [values[t] for t in times]
            at = None if times == list(time_index) else times
            value = series[0] if at is None and len(set(series)) == 1 else series
            path = base
            if rest:
                # The point's path with its time position (the first index) made *.
                inner = _path(members[0], model)[len(base) + 1 : -1].split(",")
                path = f"{base}[{','.join(['*', *inner[1:]])}]"
            found.append({"variable": path, "value": value, "at": at, "base": base})
        elif len(members) == len(var) and len({p.value for p in members}) == 1:
            value = float(members[0].value)
            found.append({"variable": base, "value": value, "at": None, "base": base})
        else:
            for p in members:
                fields = {"variable": _path(p, model), "value": float(p.value)}
                found.append({**fields, "at": None, "base": base})
    return [{"kind": "fix", **fields} for fields in found]


def _unfix_groups(model, points) -> list[dict]:
    """Group unfixed points into unfix element fields: a whole variable, or each point.

    Each group also carries ``base``, its variable's path, for merging.
    """
    groups: dict[int, list] = {}
    for point in points:
        groups.setdefault(id(point.parent_component()), []).append(point)
    found = []
    for members in groups.values():
        var = members[0].parent_component()
        base = _path(var, model)
        whole = len(members) == len(var)
        paths = [base] if whole else [_path(p, model) for p in members]
        found += [{"kind": "unfix", "variable": p, "base": base} for p in paths]
    return found


def _merge_members(model, found: list[dict]) -> list:
    """Merge elements that differ only in block indices into one ``*`` element.

    Args:
        model: The model.
        found: Fix and unfix element fields, each with its variable's ``base``.

    Returns:
        The validated elements, sorted by kind and variable.
    """
    groups: dict[tuple, list[dict]] = {}
    for fields in found:
        base = fields.pop("base")
        # Every block index in the variable's path becomes '*', e.g. ro[0] -> ro[*].
        stars = re.sub(
            r"\[([^\]]*)\]",
            lambda g: "[" + ",".join(["*"] * len(g[1].split(","))) + "]",
            base,
        )
        wildcard = stars + fields["variable"][len(base) :]
        value, at = json.dumps(fields.get("value")), json.dumps(fields.get("at"))
        groups.setdefault((fields["kind"], wildcard, value, at), []).append(fields)
    merged = []
    for (_, wildcard, _, _), members in groups.items():
        covered = {
            id(p) for f in members for p in variable_points(model, f["variable"])
        }
        everything = {id(p) for p in variable_points(model, wildcard)}
        if len(members) > 1 and covered == everything:
            members = [{**members[0], "variable": wildcard}]
        merged += members
    merged.sort(key=lambda f: (f["kind"], f["variable"]))
    return [
        FixElement(**f) if f["kind"] == "fix" else UnfixElement(**f) for f in merged
    ]


def _objectives(model, costings: dict, extensions: bool) -> list[ObjectiveElement]:
    """Return the objective, warning about any no costing block or extension made.

    Args:
        model: The model.
        costings: Costing element names mapped to their blocks.
        extensions: Whether the model has extensions, which may have added a
            custom objective.

    Returns:
        The objective elements.
    """
    found = []
    for objective in model.component_data_objects(
        pyo.Objective, active=True, descend_into=True
    ):
        costing = next(
            (
                name
                for name, block in costings.items()
                if objective.parent_block() is model
                and objective.expr is block.find_component("aggregate_operating_cost")
            ),
            None,
        )
        if costing is None and extensions:
            found.append(
                ObjectiveElement(
                    kind="objective",
                    name=objective.local_name,
                    expression="extension",
                )
            )
            continue
        if costing is None:
            warnings.warn(
                f"Objective {objective.name} is not a costing block's "
                "aggregate_operating_cost; it can't be written to a spec yet",
                FlexEmitWarning,
                stacklevel=3,
            )
            continue
        found.append(
            ObjectiveElement(
                kind="objective",
                name=objective.local_name,
                costing_package="auto" if len(costings) == 1 else costing,
                sense="minimize" if objective.sense == pyo.minimize else "maximize",
            )
        )
    return found


def _slug(text: str) -> str:
    """Replace every character but letters, digits, ``_`` and ``-`` with ``_``."""
    return re.sub(r"[^\w-]", "_", text)


def _offload(
    elements: list, data_dir, inline_limit: int, base_dir, layout=None
) -> None:
    """Move every list longer than ``inline_limit`` into a ``.json.gz`` file.

    Args:
        elements: The emitted elements; changed in place.
        data_dir: Directory for the files, or None to keep lists inline.
        inline_limit: Longest list kept inline.
        base_dir: Directory the written ``$source`` paths are relative to.
        layout: A :class:`~flexcore.config.layout.ConfigLayout` that picks the
            directory by element kind, in place of ``data_dir``.

    Warns:
        FlexEmitWarning: For a long list when neither ``data_dir`` nor
            ``layout`` gives it a directory, except for a kind the layout keeps
            in the spec.
    """

    def write(owner: str, field: str, values: list, kind: str):
        if len(values) <= inline_limit:
            return None
        directory = data_dir
        if layout is not None:
            directory = layout.emit_dir(kind)
            if directory is None:
                return None
        if directory is None:
            warnings.warn(
                f"{owner}.{field} has {len(values)} values; pass data_dir to "
                "write it to a file beside the spec",
                FlexEmitWarning,
                stacklevel=4,
            )
            return None
        path = Path(directory) / f"{_slug(owner)}.{field}.json.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(json.dumps(values).encode(), mtime=0))
        return _relative_path(path, base_dir)

    def walk(owner: str, field: str, value):
        if isinstance(value, dict):
            return {k: walk(owner, f"{field}.{k}", v) for k, v in value.items()}
        if isinstance(value, list):
            source = write(owner, field, value, "surrogate")
            return value if source is None else {"$source": source}
        return value

    for element in elements:
        if element.kind == "costing":
            for field in ("energy_prices", "export_prices"):
                for carrier, price in (getattr(element, field) or {}).items():
                    if isinstance(price.value, list):
                        source = write(
                            element.name, f"{field}.{carrier}", price.value, "costing"
                        )
                        if source is not None:
                            price.value = SourceRef(source=source)
            history = None if element.dr is None else element.dr.historical_power
            if history is not None and isinstance(history.values_kW, list):
                source = write(
                    element.name, "dr.historical_power", history.values_kW, "costing"
                )
                if source is not None:
                    history.values_kW = SourceRef(source=source)
        elif element.kind == "fix" and isinstance(element.value, list):
            source = write(element.variable, "value", element.value, "fix")
            if source is not None:
                element.value = SourceRef(source=source)
        elif element.kind == "dispatch" and isinstance(element.values, list):
            source = write(
                ".".join(element_target(element)), "values", element.values, "dispatch"
            )
            if source is not None:
                element.values = SourceRef(source=source)
        elif element.kind == "surrogate":
            element.config = walk(
                ".".join(element_target(element)), "config", element.config
            )


def _arcs_expanded(model) -> bool:
    """Return whether the model's arcs have been expanded (any arc is inactive)."""
    return any(
        not arc.active
        for arc in model.component_data_objects(Arc, active=None, descend_into=True)
    )


def _check(model, spec: FlowsheetSpec) -> None:
    """Rebuild ``spec`` and warn once about every difference from ``model``."""
    try:
        rebuilt = build_model(spec, expand_arcs=_arcs_expanded(model))
    except Exception as exc:
        warnings.warn(
            f"emit_model's check was skipped: rebuilding the spec failed ({exc})",
            FlexEmitWarning,
            stacklevel=3,
        )
        return
    diffs = model_differences(model, rebuilt)
    if diffs:
        warnings.warn(
            f"The spec rebuilds a model with {len(diffs)} difference(s); these "
            "parts can't be written to a spec yet:\n" + "\n".join(diffs[:30]),
            FlexEmitWarning,
            stacklevel=3,
        )
