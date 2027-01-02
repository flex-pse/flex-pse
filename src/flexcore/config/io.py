"""Load, dump, and export the flat flowsheet spec.

JSON is the canonical on-disk format (pydantic stays the schema authority); an
already-parsed dict is accepted directly. Loading validates the version first
(a missing, malformed, or too-new ``schema_version`` is an error; older
versions step through :data:`MIGRATIONS`), then validates against
:class:`~flexcore.config.spec.FlowsheetSpec`, wrapping any pydantic error in a
:class:`~flexcore.exceptions.FlexConfigError` that preserves the offending field
path.
"""

import copy
import csv
import datetime
import gzip
import io
import json
import re
import stat
import tempfile
import warnings
import zipfile
import zlib
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath, PureWindowsPath

from pydantic import ValidationError

from flexcore import nomenclature as nm
from flexcore.config.layout import ConfigLayout, spec_file
from flexcore.config.schema import DRConfig, HistoricalPower, PriceSpec, TimeConfig
from flexcore.config.spec import (
    KINDS,
    SCHEMA_VERSION,
    STAGE_ORDER,
    FlowsheetSpec,
    SourceRef,
    element_target,
)
from flexcore.config.surrogate_migration import (
    is_legacy_surrogate,
    migrate_surrogate_spec,
)
from flexcore.exceptions import FlexConfigError, FlexMigrationWarning


def _migrate_0_1_0(data: dict) -> dict:
    """Rename BatteryModel's ``capacity`` option and Var to ``energy_capacity``.

    Args:
        data: A parsed 0.1.0 spec; left unchanged.

    Returns:
        A copy of the spec at version 0.1.1.
    """

    migrated = copy.deepcopy(data)
    raw = migrated.get("elements")
    elements = (
        [el for el in raw if isinstance(el, dict)] if isinstance(raw, list) else []
    )

    batteries = set()
    for el in elements:
        if el.get("kind") == "unit" and el.get("unit_model_class") == "BatteryModel":
            batteries.add(el.get("name"))
            options = el.get("construction_options")
            if isinstance(options, dict) and "capacity" in options:
                options["energy_capacity"] = options.pop("capacity")

    for el in elements:
        variable = el.get("variable")
        if el.get("kind") in ("fix", "unfix") and isinstance(variable, str):
            owner, dot, leaf = variable.rpartition(".")
            if leaf == "capacity" and re.sub(r"\[.*?\]", "", owner) in batteries:
                el["variable"] = f"{owner}{dot}energy_capacity"

    warnings.warn(
        "The spec was migrated from schema_version 0.1.0 to 0.1.1. The "
        "BatteryModel option and variable 'capacity' were renamed to "
        "'energy_capacity'. Please update your config files accordingly.",
        FlexMigrationWarning,
        stacklevel=3,
    )

    return {**migrated, "schema_version": "0.1.1"}


def _migrate_0_1_1(data: dict) -> dict:
    """Split every surrogate element's ``data`` into ``config`` and ``parameters``.

    See :func:`~flexcore.config.surrogate_migration.migrate_surrogate_spec` for
    the per-type translation. The migrated spec builds the same model as
    before, with every coefficient fixed.

    Args:
        data: A parsed 0.1.1 spec; left unchanged.

    Returns:
        A copy of the spec at version 0.2.0.

    Raises:
        FlexConfigError: If a surrogate element cannot be translated
            faithfully; the message names the element.
    """
    migrated = copy.deepcopy(data)
    raw = migrated.get("elements")
    elements = raw if isinstance(raw, list) else []
    count = 0
    for position, el in enumerate(elements):
        if not (isinstance(el, dict) and el.get("kind") == "surrogate"):
            continue
        if not is_legacy_surrogate(el):
            continue
        try:
            elements[position] = migrate_surrogate_spec(el)
        except FlexConfigError as exc:
            target = (
                f"{el.get('unit')}.{el.get('relation', 'power_electrical_relation')}"
            )
            raise FlexConfigError(
                f"Cannot migrate the surrogate element on {target} to schema_version "
                f"0.2.0: {exc}",
                field=f"elements.{position}.{exc.field}" if exc.field else None,
                value=exc.value,
            ) from exc
        count += 1

    if count:
        warnings.warn(
            f"The spec was migrated from schema_version 0.1.1 to 0.2.0. {count} "
            "surrogate element(s) had their 'data' split into 'config' and "
            "'parameters' (each parameter now records its value and whether it "
            "is fixed). Please re-export your config files.",
            FlexMigrationWarning,
            stacklevel=3,
        )

    return {**migrated, "schema_version": "0.2.0"}


def _migrate_0_2_0(data: dict) -> dict:
    """Drop an empty ``costing.dr`` and refuse one that names an events file.

    Version 0.2.1 replaced the ``costing.dr = {"events_source": ...}``
    placeholder with a full demand-response program. An empty placeholder meant
    "no program", so it is dropped. One that names an events file cannot be
    translated: the program also needs meter history, a baseline and a payment.

    Args:
        data: A parsed 0.2.0 spec; left unchanged.

    Returns:
        A copy of the spec at version 0.2.1.

    Raises:
        FlexConfigError: If a costing element sets ``dr.events_source``.
    """
    migrated = copy.deepcopy(data)
    raw = migrated.get("elements")
    for element in raw if isinstance(raw, list) else []:
        if not isinstance(element, dict) or element.get("kind") != "costing":
            continue
        program = element.get("dr")
        if not isinstance(program, dict):
            continue
        if program.get("events_source") is not None:
            name = element.get("name")
            raise FlexConfigError(
                f"The costing element {name!r} sets dr.events_source, which "
                "schema_version 0.2.1 replaced with a full demand-response "
                "program (events, historical_power, baseline and payment). "
                "Replace dr with that program; see "
                "docs/explanation/demand_response.md.",
                field=f"{name}.dr.events_source",
                value=program["events_source"],
            )
        if set(program) <= {"events_source"}:
            del element["dr"]
    return {**migrated, "schema_version": "0.2.1"}


def _migrate_0_2_1(data: dict) -> dict:
    """Make electricity, and each priced fuel, a resource on every plant.

    Version 0.3.0 bills electricity and fuel only where they cross the plant
    boundary, at a ``GridConnection`` or a ``GasConnection`` on the utility's
    resource, and every unit that draws a utility connects to that resource. Each
    plant, and the model root when units sit on it, gets an ``electricity``
    resource on an ``electricity_utility`` package and, unless it has one, a
    ``GridConnection`` named ``grid``. Each fuel with an ``energy_prices`` entry
    gets a ``<fuel>`` resource and a ``GasConnection`` named ``<fuel>_main`` on
    each of them too. One that already has a resource for a utility gets nothing
    for it. A unit's utility port connects to its plant's one resource for the
    utility without a connection entry, so nothing else changes and the bill is
    the same as before.

    Args:
        data: A parsed 0.2.1 spec; left unchanged.

    Returns:
        A copy of the spec at version 0.3.0.
    """
    migrated = copy.deepcopy(data)
    raw = migrated.get("elements")
    if not isinstance(raw, list):
        return {**migrated, "schema_version": "0.3.0"}
    elements = [el for el in raw if isinstance(el, dict)]
    names = {el.get("name") for el in elements}
    fuels = set()
    for el in elements:
        if el.get("kind") == "costing":
            fuels.update(
                key
                for key in (el.get("energy_prices") or {})
                if key in nm.carriers_of_kind(nm.UtilityKind.FUEL)
            )
    plants = [el["name"] for el in elements if el.get("kind") == "plant"]
    if any(
        el.get("kind") == "unit" and "." not in str(el.get("name")) for el in elements
    ):
        plants.append("")  # units on the model root, in no plant
    grids = {
        el["name"].rpartition(".")[0]
        for el in elements
        if el.get("kind") == "unit" and el.get("unit_model_class") == "GridConnection"
    }

    packages = {
        el["name"]: el.get("options", {}).get("resource")
        for el in elements
        if el.get("kind") == "property_package"
        and el.get("property_class") == "SimpleResource"
    }
    present = {
        (el["name"].rpartition(".")[0], packages.get(el.get("property_package")))
        for el in elements
        if el.get("kind") == "resource"
    }

    def free(name: str) -> str:
        while name in names:
            name = f"{name}_"
        names.add(name)
        return name

    added = []
    for utility in ("electricity", *sorted(fuels)):
        package = next((n for n, u in packages.items() if u == utility), None)
        for plant in plants:
            if (plant, utility) in present:
                continue
            if package is None:
                package = free(f"{utility}_utility")
                packages[package] = utility
                added.append(
                    {
                        "kind": "property_package",
                        "name": package,
                        "property_class": "SimpleResource",
                        "options": {
                            "resource": utility,
                            "units": nm.UTILITY_CARRIERS[nm.UtilityCarrier(utility)][1],
                        },
                    }
                )
            added.append(
                {
                    "kind": "resource",
                    "name": free(f"{plant}.{utility}".lstrip(".")),
                    "property_package": package,
                }
            )
            if utility != "electricity":
                added.append(
                    {
                        "kind": "unit",
                        "name": free(f"{plant}.{utility}_main".lstrip(".")),
                        "unit_model_class": "GasConnection",
                        "property_package": None,
                        "costing_package": None,
                        "construction_options": {"fuel": utility},
                    }
                )
            elif plant not in grids:
                added.append(
                    {
                        "kind": "unit",
                        "name": free(f"{plant}.grid".lstrip(".")),
                        "unit_model_class": "GridConnection",
                        "property_package": None,
                        "costing_package": None,
                    }
                )
    if added:
        migrated["elements"] = raw + added
        warnings.warn(
            "The spec was migrated from schema_version 0.2.1 to 0.3.0. Electricity "
            "and fuels are now resources: each plant, and the model root where "
            "units sit on it, got an electricity resource and a GridConnection, and "
            "a resource and a GasConnection for each fuel in energy_prices. A fuel "
            "billed only through a tariff needs its resource and GasConnection "
            "added by hand, and a fuel other than natural_gas is no longer a "
            "metered utility: model it as a resource on a property package. "
            "Please update your config files accordingly.",
            FlexMigrationWarning,
            stacklevel=3,
        )
    return {**migrated, "schema_version": "0.3.0"}


def _migrate_0_3_0(data: dict) -> dict:
    """Set the version: 0.3.1 only adds the optional signals and deployment."""
    return {**data, "schema_version": "0.3.1"}


MIGRATIONS: dict[str, Callable[[dict], dict]] = {
    "0.1.0": _migrate_0_1_0,
    "0.1.1": _migrate_0_1_1,
    "0.2.0": _migrate_0_2_0,
    "0.2.1": _migrate_0_2_1,
    "0.3.0": _migrate_0_3_0,
}
"""Source version -> upgrade hook, applied in sequence on load. Each hook must
set the new ``schema_version`` on the dict it returns."""

TimeCheck = Callable[[TimeConfig, str], None]
"""Refuses (raises for) a series made for other time points than the model's."""

_SEMVER = re.compile(r"^\d+\.\d+\.\d+$")


def _format_validation_error(exc: ValidationError) -> str:
    """Render a pydantic ValidationError with dotted field paths.

    Args:
        exc: The pydantic validation error.

    Returns:
        A multi-line message; each line names the dotted field path (e.g.
        ``elements.3.unit.io_variables.0.role``) and what was wrong.
    """
    lines = []
    for err in exc.errors():
        path = ".".join(str(part) for part in err["loc"])
        lines.append(f"{path}: {err['msg']}" if path else err["msg"])
    return "Invalid model config:\n" + "\n".join(lines)


def _parse_version(version, source: str) -> tuple[int, int, int]:
    """Parse an ``X.Y.Z`` schema version into a comparable tuple.

    Args:
        version: The declared ``schema_version`` value.
        source: Where the version came from, for the error message.

    Raises:
        FlexConfigError: If ``version`` is not a semantic-version string.
    """
    if not isinstance(version, str) or not _SEMVER.match(version):
        raise FlexConfigError(
            f"'schema_version' must be a semantic-version string like "
            f"{SCHEMA_VERSION!r}, got {version!r} in {source}.",
            field="schema_version",
            value=version,
        )
    major, minor, patch = version.split(".")
    return (int(major), int(minor), int(patch))


def _read(path: Path) -> dict:
    """Parse a JSON config file to a plain dict.

    Args:
        path: The config file path (``.json``).

    Returns:
        The parsed top-level mapping.

    Raises:
        FlexConfigError: For a non-``.json`` suffix or a non-mapping document.
    """
    if path.suffix.lower() != ".json":
        raise FlexConfigError(
            f"Unsupported config format {path.suffix!r} for {path}. Use a "
            ".json file.",
            value=str(path),
        )
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise FlexConfigError(
            f"Config file {path} must contain a mapping at the top level, got "
            f"{type(data).__name__}.",
            value=str(path),
        )
    return data


def resolve_source_path(source: str, base_dir, *, root=None, field="$source") -> Path:
    """Resolve a config-relative path against the config file's directory.

    Args:
        source: The path as written in the config.
        base_dir: The config file's directory, or None for the working directory.
        root: Optional boundary for references loaded from an archive.
        field: The spec field to name if a reference escapes that boundary.

    Returns:
        The path itself if absolute or ``base_dir`` is None, else ``base_dir / source``.
    """
    path = Path(source)
    path = path if base_dir is None or path.is_absolute() else Path(base_dir) / path
    if root is not None and not path.resolve().is_relative_to(Path(root).resolve()):
        raise FlexConfigError(
            f"{field}: reference {source!r} resolves outside the unpacked ZIP "
            f"folder {root}.",
            field=field,
            value=source,
        )
    return path


def _csv_number(cell: str, source: str, row: int) -> float:
    """Parse one CSV value, naming the file and row if it is not a number."""
    try:
        return float(cell)
    except ValueError:
        raise FlexConfigError(
            f"Row {row} of $source file {source!r} has {cell!r} where a number "
            "belongs.",
            field="$source",
            value=source,
        ) from None


def _csv_timestamp(cell: str, source: str, row: int) -> datetime.datetime:
    """Parse one CSV timestamp as a naive local datetime."""
    try:
        stamp = datetime.datetime.fromisoformat(cell)
    except ValueError:
        stamp = None
    if stamp is None or stamp.tzinfo is not None:
        raise FlexConfigError(
            f"Row {row} of $source file {source!r} has {cell!r} where a naive "
            "ISO-8601 timestamp (local time, no UTC offset) belongs.",
            field="$source",
            value=source,
        )
    return stamp


def _read_csv_source(text: str, source: str):
    """Parse a CSV ``$source`` file into a list of values or a dated series.

    Two layouts are read, each with an optional header row: one column of
    numbers, which becomes a list; or ``timestamp,value`` rows, evenly spaced,
    which become a time series document (``{"time": ..., "values": ...}``) so the
    times can be checked against what the values are for.

    Args:
        text: The file's text.
        source: The file's path as written, for error messages.

    Returns:
        The values, or the time series document.

    Raises:
        FlexConfigError: If the file is empty, has rows of another width, holds
            a cell that does not parse, or its timestamps are not evenly spaced
            and increasing.
    """
    rows = [
        (number, [cell.strip() for cell in row])
        for number, row in enumerate(csv.reader(io.StringIO(text)), start=1)
        if any(cell.strip() for cell in row)
    ]
    if rows:
        _, first = rows[0]
        try:
            float(first[-1])
        except ValueError:
            rows = rows[1:]  # a header row
    if not rows:
        raise FlexConfigError(
            f"$source file {source!r} has no values.", field="$source", value=source
        )
    width = len(rows[0][1])
    for number, row in rows:
        if len(row) != width or width not in (1, 2):
            raise FlexConfigError(
                f"Row {number} of $source file {source!r} has {len(row)} columns. "
                "A CSV $source has one column of values, or timestamp,value rows.",
                field="$source",
                value=source,
            )
    values = [_csv_number(row[-1], source, number) for number, row in rows]
    if width == 1:
        return values

    stamps = [_csv_timestamp(row[0], source, number) for number, row in rows]
    if len(stamps) < 2:
        raise FlexConfigError(
            f"$source file {source!r} has one timestamp, too few to tell the time "
            "step; give at least two rows, or drop the timestamp column.",
            field="$source",
            value=source,
        )
    step = stamps[1] - stamps[0]
    for index in range(1, len(stamps)):
        if step <= datetime.timedelta(0) or stamps[index] - stamps[index - 1] != step:
            raise FlexConfigError(
                f"The timestamps in $source file {source!r} are not evenly spaced "
                f"and increasing (row {rows[index][0]}).",
                field="$source",
                value=source,
            )
    return {
        "time": {
            "start_date": stamps[0].isoformat(),
            "end_date": (stamps[-1] + step).isoformat(),
            "time_step": f"{step.total_seconds():g} s",
        },
        "values": values,
    }


def read_source(source: str, base_dir, *, root=None, field="$source"):
    """Read the data a ``$source`` reference names.

    Args:
        source: Path of a ``.json``, ``.json.gz`` or ``.csv`` file. A CSV holds
            one column of values, or ``timestamp,value`` rows (see
            :func:`resolve_sources`), each with an optional header row.
        base_dir: Directory a relative path resolves against, or None.
        root: Optional archive boundary, checked before reading the file.
        field: Spec field to name if the path escapes the archive.

    Returns:
        JSON data, a CSV's values, or a time series document for
        a CSV with timestamps.

    Raises:
        FlexConfigError: If the file has another suffix, cannot be read, or is a
            CSV that does not parse.
    """
    path = resolve_source_path(source, base_dir, root=root, field=field)
    name = path.name.lower()
    if not name.endswith((".json", ".json.gz", ".csv")):
        raise FlexConfigError(
            f"Unsupported $source format for {source!r}. Use a .json, .json.gz or "
            ".csv file.",
            field=field,
            value=source,
        )
    try:
        raw = path.read_bytes()
        if name.endswith(".csv"):
            return _read_csv_source(raw.decode("utf-8-sig"), source)
        return json.loads(gzip.decompress(raw) if path.suffix.lower() == ".gz" else raw)
    except (OSError, ValueError, EOFError) as exc:
        raise FlexConfigError(
            f"Could not read the $source file {path}: {exc}.",
            field=field,
            value=source,
        ) from exc


def _series_values(data, source: str, check_time: TimeCheck | None):
    """Return the values of a time series document, or other data unchanged.

    Args:
        data: The parsed JSON data of a ``$source`` file.
        source: The file's path as written, for error messages.
        check_time: Called with a document's time and ``source``, or None.

    Raises:
        FlexConfigError: If a document's ``time`` is not a valid time
            definition, or ``check_time`` refuses it.
    """
    if not (
        isinstance(data, dict)
        and {"time", "values"} <= set(data)
        and isinstance(data["time"], dict)
    ):
        return data
    try:
        time = TimeConfig.model_validate(data["time"])
    except ValidationError as exc:
        raise FlexConfigError(
            f"The 'time' of $source file {source!r} is not a time definition. "
            f"{_format_validation_error(exc)}",
            field="$source",
            value=source,
        ) from exc
    if check_time is not None:
        check_time(time, source)
    return data["values"]


def resolve_sources(
    value, base_dir, check_time: TimeCheck | None = None, *, root=None, field=None
):
    """Replace every ``$source`` reference in ``value`` with the data it names.

    A file may hold a time series document, ``{"time": {...}, "values": [...]}``,
    whose ``time`` has the fields of a spec's time element. It is replaced by its
    ``values``; other keys, such as notes on where the data came from, are ignored.
    A CSV file of one column is its values; a CSV of ``timestamp,value`` rows is
    read as a time series document whose time the timestamps give.

    Args:
        value: A :class:`~flexcore.config.spec.SourceRef`, a
            ``{"$source": path}`` mapping, or any JSON data containing them.
        base_dir: Directory a relative path resolves against, or None.
        check_time: Called with each document's time and path, to refuse a series
            made for other time points. None skips the check.
        root: Optional archive boundary for every resolved reference.
        field: Spec field prefix for reference errors.

    Returns:
        ``value`` with each reference replaced; the input is not mutated.

    Raises:
        FlexConfigError: If a referenced file cannot be read, or a document's
            ``time`` is invalid or refused.
    """
    if isinstance(value, SourceRef):
        value = {"$source": value.source}
    if isinstance(value, dict):
        if set(value) == {"$source"}:
            source = value["$source"]
            data = read_source(
                source,
                base_dir,
                root=root,
                field=f"{field}.$source" if field else "$source",
            )
            return _series_values(data, source, check_time)
        return {
            key: resolve_sources(
                item,
                base_dir,
                check_time,
                root=root,
                field=f"{field}.{key}" if field else None,
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            resolve_sources(
                item,
                base_dir,
                check_time,
                root=root,
                field=f"{field}.{index}" if field else None,
            )
            for index, item in enumerate(value)
        ]
    return value


def _program_part(data, where: str) -> dict:
    """Return one part of a DR program as a dict of its top-level fields.

    Args:
        data: A ``DRConfig``, a mapping of some of its fields, or a list, which
            is taken as the program's events.
        where: Where the part came from, for error messages.

    Raises:
        FlexConfigError: If ``data`` is none of these.
    """
    if isinstance(data, DRConfig):
        return data.model_dump()
    if isinstance(data, list):
        return {"events": data}
    if isinstance(data, Mapping):
        return dict(data)
    raise FlexConfigError(
        f"{where} must hold a demand-response program (an object with any of "
        "events, historical_power, baseline and payment) or a list of events; got "
        f"{type(data).__name__}.",
        field="demand_response",
    )


def resolve_dr_program(
    demand_response=None,
    dr_file=None,
    check_time: Callable[[HistoricalPower, TimeConfig, str], None] | None = None,
    *,
    base_dir=None,
    root=None,
) -> DRConfig | None:
    """Assemble a demand-response program from a DR file and inline data.

    A program can be written whole in either place or split between them: the
    file holds some of the program's top-level fields (a JSON list in the file is
    its events) and ``demand_response`` the rest. ``$source`` references are
    read, those in the file against the file's directory. A meter history read
    from a dated file is checked against ``historical_power`` only when a
    ``check_time`` callback is supplied.

    Args:
        demand_response: A ``DRConfig``, a mapping of some or all of its fields,
            or None.
        dr_file: Path of a DR JSON file, or None.
        check_time: Called with the validated history, each dated file's time,
            and its path. None leaves time alignment to the model build.
        base_dir: Directory for inline file references, or None.
        root: Optional archive boundary for the program and its references.

    Returns:
        The validated program, or None if neither part is given.

    Raises:
        FlexConfigError: If the file cannot be read, a field is given in both
            places, the assembled program is invalid, or a dated meter history
            does not match ``historical_power``.
    """
    if demand_response is None and dr_file is None:
        return None
    parts = []
    if dr_file is not None:
        path = Path(dr_file)
        data = read_source(str(path), None, root=root, field="demand_response.$source")
        parts.append((_program_part(data, f"dr_file {str(path)!r}"), path.parent))
    if demand_response is not None:
        parts.append((_program_part(demand_response, "demand_response"), base_dir))

    merged: dict = {}
    dated: list[tuple[TimeConfig, str]] = []
    for part, base_dir in parts:
        for key in sorted(part.keys() & merged.keys()):
            raise FlexConfigError(
                f"demand-response field {key!r} is given both in dr_file "
                f"{str(dr_file)!r} and inline; give it in one place.",
                field=f"demand_response.{key}",
            )
        merged.update(
            resolve_sources(
                part,
                base_dir,
                lambda time, source: dated.append((time, source)),
                root=root,
                field="demand_response",
            )
        )
    try:
        program = DRConfig.model_validate(merged)
    except ValueError as exc:
        where = "" if dr_file is None else f" (with dr_file {str(dr_file)!r})"
        raise FlexConfigError(
            f"The demand-response program{where} is not valid: {exc}",
            field="demand_response",
        ) from exc
    if check_time is not None:
        for time, source in dated:
            check_time(program.historical_power, time, source)
    return program


def _check_costing_files(spec: FlowsheetSpec) -> None:
    """Check costing references and structure without importing EECO."""

    def tariff_files(value, field):
        if isinstance(value, str):
            path = resolve_source_path(
                value, spec._base_dir, root=spec._source_root, field=field
            )
            if not path.is_file():
                raise FlexConfigError(
                    f"{field}: referenced tariff file {path} does not exist.",
                    field=field,
                    value=value,
                )
        elif isinstance(value, list):
            for index, item in enumerate(value):
                tariff_files(item, f"{field}.{index}")
        elif isinstance(value, dict) and "tariff_data" not in value:
            for key, item in value.items():
                tariff_files(item, f"{field}.{key}")

    for element in spec.of_kind("costing"):
        tariff_files(
            element.model_dump()["tariff_source"], f"{element.name}.tariff_source"
        )
        for kind in ("energy_prices", "export_prices"):
            for name, price in (getattr(element, kind) or {}).items():
                if not isinstance(price.value, SourceRef):
                    continue
                field = f"{element.name}.{kind}.{name}.value.$source"
                path = resolve_source_path(
                    price.value.source,
                    spec._base_dir,
                    root=spec._source_root,
                    field=field,
                )
                try:
                    values = resolve_sources(
                        price.value,
                        spec._base_dir,
                        root=spec._source_root,
                        field=f"{element.name}.{kind}.{name}.value",
                    )
                    PriceSpec.model_validate({**price.model_dump(), "value": values})
                except (FlexConfigError, ValueError, TypeError) as exc:
                    raise FlexConfigError(
                        f"{field}: invalid price file {path}: {exc}",
                        field=field,
                        value=price.value.source,
                    ) from exc

        if element.dr is not None:
            inline = element.dr.model_dump(by_alias=True, exclude_unset=True)
            source = inline.pop("$source", None)
            dr_file = (
                resolve_source_path(
                    source,
                    spec._base_dir,
                    root=spec._source_root,
                    field=f"{element.name}.dr.$source",
                )
                if source is not None
                else None
            )
            try:
                resolve_dr_program(
                    inline or None,
                    dr_file,
                    base_dir=spec._base_dir,
                    root=spec._source_root,
                )
            except FlexConfigError as exc:
                suffix = (exc.field or "demand_response").removeprefix(
                    "demand_response"
                )
                field = f"{element.name}.dr"
                if suffix.startswith("."):
                    field += suffix
                elif suffix == "$source":
                    field += ".$source"
                where = f" in {dr_file}" if dr_file is not None else ""
                raise FlexConfigError(
                    f"{field}{where}: {exc}", field=field, value=exc.value
                ) from exc

    if spec._source_root is not None:
        _check_archive_references(
            spec.model_dump(by_alias=True),
            spec._base_dir,
            spec._source_root,
            "spec",
            set(),
        )


_MAX_ZIP_ENTRIES = 10_000
_MAX_ZIP_BYTES = 256 * 1024 * 1024


def _extract_zip(archive: zipfile.ZipFile, root: Path) -> None:
    """Validate every entry before extracting, with a streamed byte limit."""
    entries = archive.infolist()
    if len(entries) > _MAX_ZIP_ENTRIES:
        raise FlexConfigError("ZIP has too many entries.", field="zip")
    names = set()
    for entry in entries:
        name = entry.orig_filename
        path = PurePosixPath(name)
        if (
            not name
            or "\x00" in name
            or path.is_absolute()
            or PureWindowsPath(name).drive
            or "\\" in name
            or ".." in path.parts
            or any(re.match(r"^[A-Za-z]:", part) for part in path.parts)
        ):
            raise FlexConfigError(
                f"Unsafe ZIP entry {name!r}.", field="zip", value=name
            )
        if stat.S_ISLNK(entry.external_attr >> 16):
            raise FlexConfigError(f"ZIP symlink {name!r} is not allowed.", field="zip")
        if path in names:
            raise FlexConfigError(f"Duplicate ZIP entry {name!r}.", field="zip")
        names.add(path)
    if sum(entry.file_size for entry in entries) > _MAX_ZIP_BYTES:
        raise FlexConfigError("ZIP unpacked size exceeds the byte limit.", field="zip")

    total = 0
    for entry in entries:
        target = root / entry.filename
        if entry.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(entry.filename) as source, target.open("xb") as destination:
            while chunk := source.read(min(64 * 1024, _MAX_ZIP_BYTES - total + 1)):
                total += len(chunk)
                if total > _MAX_ZIP_BYTES:
                    raise FlexConfigError(
                        "ZIP unpacked size exceeds the byte limit while extracting.",
                        field="zip",
                    )
                destination.write(chunk)


def _load_zip_spec(path: Path) -> FlowsheetSpec:
    """Retain a safely unpacked config folder for as long as its spec lives."""
    temporary = tempfile.TemporaryDirectory(prefix="flex-pse-")
    root = Path(temporary.name)
    try:
        try:
            with zipfile.ZipFile(path) as archive:
                _extract_zip(archive, root)
        except (
            OSError,
            zipfile.BadZipFile,
            RuntimeError,
            NotImplementedError,
            zlib.error,
        ) as exc:
            raise FlexConfigError(
                f"Could not unpack ZIP {path}: {exc}", field="zip", value=str(path)
            ) from exc
        folder = root
        if not (folder / "config.json").is_file():
            children = list(root.iterdir())
            if len(children) == 1 and children[0].is_dir():
                folder = children[0]
            if not (folder / "config.json").is_file():
                raise FlexConfigError(
                    f"ZIP {path} needs config.json at its root or inside a single "
                    "top-level folder.",
                    field="zip",
                    value=str(path),
                )
        spec = load_spec(folder, _source_root=root)
        spec._temporary_directory = temporary
        return spec
    except BaseException:
        temporary.cleanup()
        raise


def _check_archive_references(value, base_dir, root, field, active) -> None:
    """Guard references in every element and in referenced JSON documents."""
    if isinstance(value, dict):
        if "$source" in value:
            source_field = f"{field}.$source"
            path = resolve_source_path(
                value["$source"], base_dir, root=root, field=source_field
            ).resolve()
            if path in active:
                raise FlexConfigError(
                    f"{source_field}: circular file reference to {path}.",
                    field=source_field,
                )
            active.add(path)
            try:
                data = read_source(str(path), None, root=root, field=source_field)
                _check_archive_references(data, path.parent, root, source_field, active)
            finally:
                active.remove(path)
        for key, item in value.items():
            if key != "$source":
                _check_archive_references(
                    item, base_dir, root, f"{field}.{key}", active
                )
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _check_archive_references(item, base_dir, root, f"{field}.{index}", active)


def load_spec(source, *, _source_root=None) -> FlowsheetSpec:
    """Load and validate a flat spec.

    Args:
        source: A ``.json`` path, a ``.zip`` archive, a config folder holding
            ``config.json`` (see :mod:`flexcore.config.layout`), a parsed mapping (not
            mutated), or a :class:`~flexcore.config.spec.FlowsheetSpec`
            (returned as is).

    Returns:
        The validated spec, with its base directory set for relative paths.

    Raises:
        FlexConfigError: If the document is unreadable, has a missing,
            malformed or too-new ``schema_version``, lacks a migration, or fails
            validation (the message names the bad field path).
    """
    if isinstance(source, FlowsheetSpec):
        _check_costing_files(source)
        return source
    if isinstance(source, Mapping):
        data, name, base_dir = dict(source), "the config dict", None
    else:
        path = Path(source)
        if path.is_dir():
            path = spec_file(path)
        elif path.suffix.lower() == ".zip":
            return _load_zip_spec(path)
        data, name, base_dir = _read(path), str(path), path.parent

    version = data.get("schema_version")
    if version is None:
        raise FlexConfigError(
            f"Config {name} has no 'schema_version'. Every persisted config "
            f"must declare one (this build writes version {SCHEMA_VERSION!r}).",
            field="schema_version",
        )
    parsed = _parse_version(version, name)
    current = _parse_version(SCHEMA_VERSION, "this build")
    if parsed > current:
        raise FlexConfigError(
            f"Config {name} declares schema_version {version!r}, newer than "
            f"this build supports ({SCHEMA_VERSION!r}). Upgrade flex-pse.",
            field="schema_version",
            value=version,
        )
    while parsed < current:
        migrate = MIGRATIONS.get(version)
        if migrate is None:
            raise FlexConfigError(
                f"No migration registered from schema_version {version!r}; "
                f"cannot upgrade {name} to {SCHEMA_VERSION!r}.",
                field="schema_version",
                value=version,
            )
        data = migrate(data)
        version = data.get("schema_version")
        parsed = _parse_version(version, name)

    try:
        spec = FlowsheetSpec.model_validate(data)
    except ValidationError as exc:
        raise FlexConfigError(_format_validation_error(exc)) from exc
    spec._base_dir = base_dir
    spec._source_root = _source_root
    _check_costing_files(spec)
    return spec


def dumps_spec(spec: FlowsheetSpec) -> str:
    """Return a flat spec as indented JSON, elements in canonical order.

    Elements are sorted by build stage, kind and name so files diff cleanly;
    defaults are left out.

    Args:
        spec: The spec to serialize; it is not reordered.

    Returns:
        The text :func:`dump_spec` writes.
    """
    ordered = sorted(
        spec.elements,
        key=lambda el: (
            STAGE_ORDER.index(KINDS[el.kind][0]),
            el.kind,
            getattr(el, "name", None) or "",
            element_target(el),
        ),
    )
    return spec.model_copy(update={"elements": ordered}).model_dump_json(
        indent=2, by_alias=True, exclude_defaults=True
    )


def dump_spec(spec: FlowsheetSpec, path) -> None:
    """Write a flat spec to disk in the form :func:`dumps_spec` returns.

    Args:
        spec: The spec to serialize; it is not reordered.
        path: Destination path ending in ``.json``, or a config folder (a path
            with no suffix), which gets the spec as ``config.json`` and a
            ``README.md`` describing its layout, and is created if missing. A
            README edited by hand is kept (see
            :meth:`~flexcore.config.layout.ConfigLayout.write_readme`).

    Raises:
        FlexConfigError: For any other suffix.
    """
    folder = Path(path).is_dir() or not Path(path).suffix
    path = spec_file(path)
    if path.suffix.lower() != ".json":
        raise FlexConfigError(
            f"Unsupported config format {path.suffix!r} for {path}. Use a "
            ".json file.",
            value=str(path),
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(dumps_spec(spec))
    if folder:
        ConfigLayout(path.parent).write_readme()


def _plain_descriptions(node) -> None:
    """Collapse every ``description`` in an exported schema to one line."""
    if isinstance(node, dict):
        description = node.get("description")
        if isinstance(description, str):
            node["description"] = " ".join(description.split())
        for value in node.values():
            _plain_descriptions(value)
    elif isinstance(node, list):
        for value in node:
            _plain_descriptions(value)


def export_json_schemas(
    directory, filename: str = "flowsheet_spec.schema.json"
) -> None:
    """Write the exported JSON Schema for the flat spec to ``directory``.

    Serializes :class:`~flexcore.config.spec.FlowsheetSpec`'s JSON Schema with
    ``indent=2`` and ``sort_keys=True`` so the checked-in schema diffs only on
    real schema changes. Descriptions are collapsed to single-line plain text.
    Run once and commit the result to ``src/flexcore/config/schemas/``.

    Args:
        directory: Destination directory for the schema file.
        filename: Output filename; override it to keep schemas for several
            versions side by side in one directory.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    schema = FlowsheetSpec.model_json_schema()
    _plain_descriptions(schema)
    text = json.dumps(schema, indent=2, sort_keys=True)
    (directory / filename).write_text(text)
