"""Tests for spec references: $source sidecar files and $package options."""

import copy
import datetime
import gzip
import json

import pytest
from pydantic import ValidationError

from flexcore.config.io import (
    load_spec,
    read_source,
    resolve_dr_program,
    resolve_sources,
)
from flexcore.config.spec import SCHEMA_VERSION, FlowsheetSpec, SourceRef
from flexcore.exceptions import FlexConfigError

TIME = {
    "kind": "time",
    "start_date": "2025-01-01",
    "end_date": "2025-01-02",
    "time_step": "1 hr",
}
PACKAGE = {
    "kind": "property_package",
    "name": "properties",
    "property_class": "SimpleAqueousFlow",
}


def spec_dict(*elements) -> dict:
    """Return a spec dict holding time, a package and ``elements``."""
    return {
        "schema_version": SCHEMA_VERSION,
        "name": "m",
        "elements": copy.deepcopy([TIME, PACKAGE, *elements]),
    }


def costing(value) -> dict:
    """Return a costing element pricing electricity at ``value``."""
    return {
        "kind": "costing",
        "name": "costing",
        "energy_prices": {"electrical": {"value": value, "units": "USD/kWh"}},
    }


def unit(**options) -> dict:
    """Return a Tank unit element with ``options`` as construction options."""
    return {
        "kind": "unit",
        "name": "tank",
        "unit_model_class": "Tank",
        "construction_options": options,
    }


@pytest.mark.unit
def test_source_ref_reads_and_writes_the_dollar_source_key():
    ref = SourceRef.model_validate({"$source": "data/p.json.gz"})

    assert ref.source == "data/p.json.gz"
    assert ref.model_dump(by_alias=True) == {"$source": "data/p.json.gz"}


@pytest.mark.unit
def test_price_value_may_be_a_source_ref():
    spec = FlowsheetSpec.model_validate(spec_dict(costing({"$source": "p.json.gz"})))

    price = spec.of_kind("costing")[0].energy_prices["electrical"]
    assert price.value == SourceRef(source="p.json.gz")


@pytest.mark.unit
def test_dispatch_values_may_be_a_source_ref():
    dispatch = {
        "kind": "dispatch",
        "unit": "tank",
        "variable": "flow_in",
        "values": {"$source": "d.json.gz"},
    }
    spec = FlowsheetSpec.model_validate(spec_dict(costing(0.1), unit(), dispatch))

    assert spec.of_kind("dispatch")[0].values == SourceRef(source="d.json.gz")


@pytest.mark.unit
def test_package_reference_must_name_a_property_package():
    data = spec_dict(costing(0.1), unit(extra={"feed": {"$package": "missing"}}))

    with pytest.raises(ValidationError, match="missing"):
        FlowsheetSpec.model_validate(data)


@pytest.mark.unit
def test_package_reference_to_a_known_package_validates():
    data = spec_dict(costing(0.1), unit(extra={"feed": {"$package": "properties"}}))

    FlowsheetSpec.model_validate(data)


@pytest.mark.unit
@pytest.mark.parametrize("name", ["v.json", "v.json.gz"])
def test_read_source_reads_json_and_gzipped_json(tmp_path, name):
    text = json.dumps([1.0, 2.0])
    path = tmp_path / name
    if name.endswith(".gz"):
        path.write_bytes(gzip.compress(text.encode()))
    else:
        path.write_text(text)

    assert read_source(name, tmp_path) == [1.0, 2.0]


@pytest.mark.unit
def test_read_source_rejects_other_formats(tmp_path):
    (tmp_path / "v.txt").write_text("1,2")

    with pytest.raises(FlexConfigError, match="v.txt"):
        read_source("v.txt", tmp_path)


@pytest.mark.unit
@pytest.mark.parametrize("text", ["1.5\n2\n3\n", "value\n1.5\n2\n\n3\n"])
def test_read_source_reads_a_csv_column_with_or_without_a_header(tmp_path, text):
    (tmp_path / "v.csv").write_text(text)

    assert read_source("v.csv", tmp_path) == [1.5, 2.0, 3.0]


@pytest.mark.unit
@pytest.mark.parametrize("header", ["", "timestamp,kW\n"])
def test_read_source_reads_timestamped_csv_as_a_time_series(tmp_path, header):
    (tmp_path / "v.csv").write_text(
        f"{header}2025-01-01T00:00,1\n2025-01-01T00:15,2\n2025-01-01T00:30,3\n"
    )

    assert read_source("v.csv", tmp_path) == {
        "time": {
            "start_date": "2025-01-01T00:00:00",
            "end_date": "2025-01-01T00:45:00",
            "time_step": "900 s",
        },
        "values": [1.0, 2.0, 3.0],
    }


@pytest.mark.unit
def test_resolve_sources_checks_a_timestamped_csv_and_keeps_its_values(tmp_path):
    (tmp_path / "v.csv").write_text("2025-01-01T00:00,1\n2025-01-01T01:00,2\n")
    seen = []

    values = resolve_sources(
        {"$source": "v.csv"}, tmp_path, lambda time, source: seen.append(time)
    )

    assert values == [1.0, 2.0]
    assert seen[0].start_date == "2025-01-01T00:00:00"
    assert seen[0].time_step == "3600 s"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("", "no values"),
        ("a,b,c\n1,2,3\n", "3 columns"),
        ("1\n2,3\n", "2 columns"),
        ("1\nx\n", "'x' where a number"),
        ("2025-01-01T00:00,1\n", "one timestamp"),
        ("yesterday,1\ntoday,2\n", "naive ISO-8601"),
        ("2025-01-01T00:00+01:00,1\n2025-01-01T01:00+01:00,2\n", "naive ISO-8601"),
        (
            "2025-01-01T00:00,1\n2025-01-01T01:00,2\n2025-01-01T03:00,3\n",
            "evenly spaced",
        ),
        ("2025-01-01T01:00,1\n2025-01-01T00:00,2\n", "evenly spaced"),
    ],
)
def test_read_source_refuses_a_malformed_csv(tmp_path, text, match):
    (tmp_path / "v.csv").write_text(text)

    with pytest.raises(FlexConfigError, match=match):
        read_source("v.csv", tmp_path)


@pytest.mark.unit
def test_read_source_names_a_missing_file(tmp_path):
    with pytest.raises(FlexConfigError, match="nope.json.gz"):
        read_source("nope.json.gz", tmp_path)


@pytest.mark.unit
def test_resolve_sources_replaces_refs_at_any_depth(tmp_path):
    (tmp_path / "a.json").write_text("[1, 2]")
    value = {
        "x": SourceRef(source="a.json"),
        "y": [{"$source": "a.json"}, 3],
        "z": "kept",
    }

    assert resolve_sources(value, tmp_path) == {
        "x": [1, 2],
        "y": [[1, 2], 3],
        "z": "kept",
    }


@pytest.mark.unit
@pytest.mark.parametrize(
    ("source", "field"),
    [
        ("missing.json", "costing.tariff_source"),
        (["missing.json"], "costing.tariff_source.0"),
        ({"electric": "missing.json"}, "costing.tariff_source.electric"),
    ],
)
def test_load_spec_checks_tariff_files(tmp_path, source, field):
    data = spec_dict({"kind": "costing", "name": "costing", "tariff_source": source})
    path = tmp_path / "config.json"
    path.write_text(json.dumps(data))
    with pytest.raises(FlexConfigError, match="missing.json") as exc:
        load_spec(path)
    assert exc.value.field == field
    assert field in str(exc.value)


@pytest.mark.unit
def test_load_spec_checks_files_on_an_existing_spec(tmp_path):
    spec = FlowsheetSpec.model_validate(spec_dict(costing({"$source": "missing.csv"})))
    spec._base_dir = tmp_path
    with pytest.raises(FlexConfigError, match="missing.csv"):
        load_spec(spec)


@pytest.mark.unit
def test_load_spec_does_not_read_tariff_contents_or_import_eeco(tmp_path, monkeypatch):
    import builtins

    original_import = builtins.__import__

    def reject_eeco(name, *args, **kwargs):
        if name == "eeco" or name.startswith("eeco."):
            pytest.fail("load_spec must not import EECO")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_eeco)
    (tmp_path / "tariff.json").write_text("contents are checked only at build")
    inline = {"tariff_data": [{"no_eeco_columns": "structurally valid"}]}
    for source in (
        ["tariff.json", inline],
        {"electric": "tariff.json", "gas": inline},
    ):
        data = spec_dict(
            {"kind": "costing", "name": "costing", "tariff_source": source}
        )
        path = tmp_path / "config.json"
        path.write_text(json.dumps(data))
        assert load_spec(path).of_kind("costing")[0].tariff_source is not None
    prices = tmp_path / "prices.csv"
    prices.write_text("\n".join(
        f"2025-01-01T{hour:02d}:00,0.1" for hour in range(24)
    ))
    load_spec(spec_dict(costing({"$source": str(prices)})))


@pytest.mark.unit
@pytest.mark.parametrize("kind", ["energy_prices", "export_prices"])
def test_load_spec_checks_missing_price_files(tmp_path, kind):
    element = costing(0.1)
    element[kind] = {
        "electrical": {"value": {"$source": "missing.csv"}, "units": "USD/kWh"}
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(spec_dict(element)))
    with pytest.raises(FlexConfigError, match="missing.csv") as exc:
        load_spec(path)
    assert exc.value.field == f"costing.{kind}.electrical.value.$source"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "suffix"),
    [
        ("value,extra,third\n1,2,3\n", ".csv"),
        ("1\nbad\n", ".csv"),
        ("not json", ".json"),
        ('{"values": []}', ".json"),
    ],
)
def test_load_spec_rejects_bad_price_file_contents(tmp_path, text, suffix):
    source = tmp_path / f"prices{suffix}"
    source.write_text(text)
    with pytest.raises(FlexConfigError, match=source.name) as exc:
        load_spec(spec_dict(costing({"$source": str(source)})))
    assert exc.value.field == "costing.energy_prices.electrical.value.$source"
    assert exc.value.field in str(exc.value)


@pytest.mark.unit
@pytest.mark.parametrize("dated", [True, False])
@pytest.mark.parametrize("header", [True, False])
@pytest.mark.parametrize("offset", [0, 1])
def test_load_spec_checks_price_csv_shape_without_time_alignment(
    tmp_path, dated, header, offset
):
    start = datetime.datetime(2025, 1, 1) + datetime.timedelta(hours=offset)
    rows = ["timestamp,value" if dated else "value"] if header else []
    rows.extend(
        f"{(start + datetime.timedelta(hours=i)).isoformat()},0.1" if dated else "0.1"
        for i in range(24)
    )
    path = tmp_path / "prices.csv"
    path.write_text("\n".join(rows))
    data = spec_dict(costing({"$source": str(path)}))
    loaded = load_spec(data)
    price = loaded.of_kind("costing")[0].energy_prices["electrical"]
    assert price.value.source == str(path)


def _dr_program_data():
    return {
        "events": [
            {
                "event_date": "2025-01-01",
                "start_hour": 12,
                "duration_hours": 1,
                "baseline_days": ["2024-12-31"],
                "bid_capacity_kW": 10,
                "capacity_price": 1,
            }
        ],
        "historical_power": {
            "start": "2024-12-31",
            "time_step_minutes": 60,
            "values_kW": [10.0] * 24,
        },
        "baseline": {"method": "fixed_level", "firm_level_kW": 10},
        "payment": {"kind": "capacity", "payout": 1},
    }


@pytest.mark.unit
@pytest.mark.parametrize("events_only", [True, False])
def test_load_spec_combines_dr_files_without_changing_references(tmp_path, events_only):
    program = _dr_program_data()
    folder = tmp_path / "price"
    folder.mkdir()
    file_part = (
        program.pop("events")
        if events_only
        else {"historical_power": program.pop("historical_power")}
    )
    if not events_only:
        file_part["historical_power"]["values_kW"] = {"$source": "history.csv"}
        (folder / "history.csv").write_text("value\n" + "10\n" * 24)
    else:
        program["historical_power"]["values_kW"] = {"$source": "meter.csv"}
        (tmp_path / "meter.csv").write_text("10\n" * 24)
    (folder / "dr.json").write_text(json.dumps(file_part))
    element = costing(0.1)
    element["dr"] = {"$source": "price/dr.json", **program}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(spec_dict(element)))
    before = path.read_text()
    loaded = load_spec(path)
    assert loaded.of_kind("costing")[0].dr.source == "price/dr.json"
    assert path.read_text() == before
    expected = FlowsheetSpec.model_validate(spec_dict(element))
    assert loaded.of_kind("costing")[0].dr == expected.of_kind("costing")[0].dr


@pytest.mark.unit
@pytest.mark.parametrize(
    ("case", "filename"),
    [
        ("missing", "dr.json"),
        ("bad_json", "dr.json"),
        ("invalid", "dr.json"),
        ("duplicate", "dr.json"),
        ("missing_history", "history.csv"),
        ("bad_history", "history.csv"),
    ],
)
def test_load_spec_rejects_bad_dr_files(tmp_path, case, filename):
    program = _dr_program_data()
    file_part = copy.deepcopy(program)
    inline = {}
    if case == "duplicate":
        inline["baseline"] = program["baseline"]
    elif case == "invalid":
        file_part["events"] = []
    elif case in ("missing_history", "bad_history"):
        file_part["historical_power"]["values_kW"] = {"$source": "history.csv"}
        if case == "bad_history":
            (tmp_path / "history.csv").write_text("a,b,c\n1,2,3\n")
    if case != "missing":
        (tmp_path / "dr.json").write_text(
            "not json" if case == "bad_json" else json.dumps(file_part)
        )
    element = costing(0.1)
    element["dr"] = {"$source": "dr.json", **inline}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(spec_dict(element)))
    with pytest.raises(FlexConfigError, match=filename) as exc:
        load_spec(path)
    assert exc.value.field.startswith("costing.dr")
    assert exc.value.field in str(exc.value)
    if case == "duplicate":
        assert exc.value.field == "costing.dr.baseline"


@pytest.mark.unit
def test_core_dr_resolver_uses_optional_history_time_callback(tmp_path, monkeypatch):
    import builtins

    original_import = builtins.__import__

    def reject_model_imports(name, *args, **kwargs):
        if name.split(".")[0] in {"eeco", "pyomo", "flexops"}:
            pytest.fail(f"core DR resolver must not import {name}")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", reject_model_imports)
    program = _dr_program_data()
    history = tmp_path / "history.csv"
    history.write_text("2025-01-01T00:00,10\n2025-01-01T01:00,10\n")
    program["historical_power"]["values_kW"] = {"$source": str(history)}
    # CSV shape and DRConfig are valid; alignment with history.start is not.
    element = costing(0.1)
    element["dr"] = program
    assert load_spec(spec_dict(element)).of_kind("costing")[0].dr is not None
    resolved = resolve_dr_program(program)
    seen = []
    checked = resolve_dr_program(
        program,
        check_time=lambda power, time, source: seen.append((power, time, source)),
    )
    assert checked == resolved
    assert len(seen) == 1
    assert seen[0][0] == resolved.historical_power
    assert seen[0][1].start_date == "2025-01-01T00:00:00"
    assert seen[0][2] == str(history)
