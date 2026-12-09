"""The spec migration command: upgrade a saved spec file to the current version."""

import json

import pytest

from flexcore.config.migrate import main
from flexcore.config.spec import SCHEMA_VERSION
from flexcore.exceptions import FlexMigrationWarning
from flexcore.tests.config.test_spec_io import _spec_0_1_0

BATTERY = {
    "kind": "unit",
    "name": "site.battery",
    "unit_model_class": "BatteryModel",
    "construction_options": {"capacity": {"value": 10.0, "units": "kWh"}},
}


@pytest.fixture
def old_spec(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps(_spec_0_1_0(BATTERY)))
    return path


def _battery(data: dict) -> dict:
    return next(el for el in data["elements"] if el.get("name") == "site.battery")


@pytest.mark.unit
def test_prints_the_upgraded_spec(old_spec, capsys):
    with pytest.warns(FlexMigrationWarning, match="energy_capacity"):
        assert main([str(old_spec)]) == 0

    data = json.loads(capsys.readouterr().out)
    assert data["schema_version"] == SCHEMA_VERSION
    assert "energy_capacity" in _battery(data)["construction_options"]


@pytest.mark.unit
def test_upgrades_a_file_in_place(old_spec):
    with pytest.warns(FlexMigrationWarning):
        assert main([str(old_spec), "-o", str(old_spec)]) == 0

    data = json.loads(old_spec.read_text())
    assert data["schema_version"] == SCHEMA_VERSION
    assert "energy_capacity" in _battery(data)["construction_options"]


@pytest.mark.unit
def test_a_current_spec_is_written_back_unchanged(old_spec, tmp_path):
    upgraded, again = tmp_path / "upgraded.json", tmp_path / "again.json"
    with pytest.warns(FlexMigrationWarning):
        main([str(old_spec), "-o", str(upgraded)])

    assert main([str(upgraded), "-o", str(again)]) == 0
    assert again.read_text() == upgraded.read_text()


@pytest.mark.unit
def test_a_bad_spec_reports_an_error_and_writes_nothing(tmp_path, capsys):
    bad, out = tmp_path / "bad.json", tmp_path / "out.json"
    bad.write_text(json.dumps({"elements": []}))

    assert main([str(bad), "-o", str(out)]) == 1

    assert "schema_version" in capsys.readouterr().err
    assert not out.exists()
