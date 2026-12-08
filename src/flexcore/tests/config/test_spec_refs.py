"""Tests for spec references: $source sidecar files and $package options."""

import copy
import gzip
import json

import pytest
from pydantic import ValidationError

from flexcore.config.io import read_source, resolve_sources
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
