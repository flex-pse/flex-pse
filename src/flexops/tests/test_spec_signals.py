"""The optional signals field, which flex-pse keeps but doesn't read."""

import json

import pytest

from flexcore.config.io import dump_spec, load_spec
from flexcore.config.spec import SCHEMA_VERSION
from flexcore.exceptions import FlexConfigError
from flexops import build_model, emit_model

SIGNALS = {
    "pipeline": {"inputs": [{"kind": "csv", "name": "a", "path": "opsdata/a.csv"}]},
    "targets": {"plant.solar.capacity_factor": {"column": "solar_cf"}},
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
def test_signals_survive_build_emit_and_dump(tmp_path):
    spec = emit_model(build_model(minimal(signals=SIGNALS)))
    dump_spec(spec, tmp_path / "config.json")

    assert json.loads((tmp_path / "config.json").read_text())["signals"] == SIGNALS


@pytest.mark.unit
def test_a_spec_without_signals_is_saved_without_them(tmp_path):
    dump_spec(load_spec(minimal()), tmp_path / "config.json")

    assert "signals" not in json.loads((tmp_path / "config.json").read_text())


@pytest.mark.unit
def test_a_0_3_0_spec_still_loads():
    spec = load_spec(minimal(schema_version="0.3.0"))

    assert spec.schema_version == SCHEMA_VERSION
    assert spec.signals is None


@pytest.mark.unit
def test_signals_must_be_an_object():
    with pytest.raises(FlexConfigError, match="signals"):
        load_spec(minimal(signals="signals.json"))
