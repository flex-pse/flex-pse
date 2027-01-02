"""The optional signals and deployment fields, which other tools read."""

import json

import pytest

from flexcore.config.io import dump_spec, load_spec
from flexcore.config.spec import SCHEMA_VERSION
from flexcore.exceptions import FlexConfigError
from flexops import build_model, emit_model

SECTIONS = {
    "signals": {"name": "site", "inputs": [{"kind": "csv", "path": "opsdata/a.csv"}]},
    "deployment": {"every": "24h", "inputs": [{"target": "plant.load", "column": "a"}]},
}


def minimal(**fields) -> dict:
    """Return a spec with only a time element, and these top-level fields."""
    time = {
        "kind": "time",
        "start_date": "2025-01-01",
        "end_date": "2025-01-02",
        "time_step": "1 h",
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "name": "m",
        "elements": [time],
        **fields,
    }


@pytest.mark.unit
def test_the_sections_survive_build_emit_and_dump(tmp_path):
    spec = emit_model(build_model(minimal(**SECTIONS)))
    dump_spec(spec, tmp_path / "config.json")

    saved = json.loads((tmp_path / "config.json").read_text())
    assert {name: saved[name] for name in SECTIONS} == SECTIONS


@pytest.mark.unit
def test_a_spec_without_them_is_saved_without_them(tmp_path):
    dump_spec(load_spec(minimal()), tmp_path / "config.json")

    assert not set(SECTIONS) & set(json.loads((tmp_path / "config.json").read_text()))


@pytest.mark.unit
def test_a_0_3_0_spec_still_loads():
    spec = load_spec(minimal(schema_version="0.3.0"))

    assert spec.schema_version == SCHEMA_VERSION
    assert spec.signals is None and spec.deployment is None


@pytest.mark.unit
@pytest.mark.parametrize("name", SECTIONS)
def test_a_section_must_be_an_object(name):
    with pytest.raises(FlexConfigError, match=name):
        load_spec(minimal(**{name: "file.json"}))
