"""Tests for loading and dumping flat specs."""

import json

import pytest

from flexcore.config import io as io_module
from flexcore.config.io import dump_spec, load_spec
from flexcore.config.spec import SCHEMA_VERSION, FlowsheetSpec
from flexcore.exceptions import FlexConfigError, FlexMigrationWarning

FLAT = {
    "schema_version": SCHEMA_VERSION,
    "name": "site",
    "elements": [
        {"kind": "objective"},
        {"kind": "unit", "name": "site.tank", "unit_model_class": "Tank"},
        {"kind": "plant", "name": "site"},
        {
            "kind": "costing",
            "name": "costing",
            "energy_prices": {"electrical": {"value": 0.1, "units": "USD/kWh"}},
        },
        {
            "kind": "property_package",
            "name": "p",
            "property_class": "SimpleAqueousFlow",
        },
        {
            "kind": "time",
            "start_date": "2025-01-01",
            "end_date": "2025-01-02",
            "time_step": "1 hr",
        },
        {
            "kind": "surrogate",
            "unit": "site.tank",
            "surrogate_type": "multilinear",
            "config": {"terms": []},
            "parameters": {"intercept": {"value": 1.0, "fixed": True}},
        },
    ],
}


@pytest.mark.unit
def test_load_spec_accepts_every_form(tmp_path):
    """Path, dict and FlowsheetSpec all load."""
    (tmp_path / "flat.json").write_text(json.dumps(FLAT))
    spec = load_spec(FLAT)

    sources = [tmp_path / "flat.json", FLAT, spec]

    for source in sources:
        assert isinstance(load_spec(source), FlowsheetSpec)
    assert load_spec(spec) is spec
    assert load_spec(tmp_path / "flat.json")._base_dir == tmp_path


@pytest.mark.unit
def test_load_spec_dict_is_not_mutated():
    """Loading leaves the input mapping alone."""
    before = json.loads(json.dumps(FLAT))

    load_spec(FLAT)

    assert FLAT == before


@pytest.mark.unit
def test_load_spec_newer_version_raises():
    """A spec newer than this build says to upgrade flex-pse."""
    with pytest.raises(FlexConfigError, match="Upgrade flex-pse"):
        load_spec({**FLAT, "schema_version": "9.0.0"})


@pytest.mark.unit
def test_load_spec_runs_spec_migrations(monkeypatch):
    """An older flat spec steps through MIGRATIONS to the current version."""
    monkeypatch.setattr(io_module, "SCHEMA_VERSION", "0.2.2")
    monkeypatch.setitem(
        io_module.MIGRATIONS, "0.2.1", lambda data: {**data, "schema_version": "0.2.2"}
    )

    assert load_spec({**FLAT, "schema_version": "0.2.1"}).schema_version == "0.2.2"


def _flat_at_0_2_0_with_dr(dr) -> dict:
    """Return FLAT at version 0.2.0 with ``dr`` set on its costing element."""
    elements = [
        {**el, "dr": dr} if el["kind"] == "costing" else el for el in FLAT["elements"]
    ]
    return {**FLAT, "schema_version": "0.2.0", "elements": elements}


def _costing_element(spec: FlowsheetSpec):
    """Return the spec's costing element."""
    return next(el for el in spec.elements if el.kind == "costing")


@pytest.mark.unit
def test_0_2_0_spec_without_dr_migrates_to_the_current_version():
    """A 0.2.0 spec with no demand-response placeholder loads as is."""
    spec = load_spec({**FLAT, "schema_version": "0.2.0"})

    assert spec.schema_version == SCHEMA_VERSION
    assert _costing_element(spec).dr is None


@pytest.mark.unit
@pytest.mark.parametrize("placeholder", [{}, {"events_source": None}])
def test_0_2_0_migration_drops_an_empty_dr_placeholder(placeholder):
    """An empty ``dr`` meant no program, so it is dropped."""
    spec = load_spec(_flat_at_0_2_0_with_dr(placeholder))

    assert spec.schema_version == SCHEMA_VERSION
    assert _costing_element(spec).dr is None


@pytest.mark.unit
def test_0_2_0_migration_refuses_an_events_source_and_says_how_to_migrate():
    """A ``dr.events_source`` cannot be translated; the error names it and the fix."""
    with pytest.raises(FlexConfigError, match="events_source") as exc:
        load_spec(_flat_at_0_2_0_with_dr({"events_source": "dr_events.json"}))

    assert exc.value.field == "costing.dr.events_source"
    assert exc.value.value == "dr_events.json"
    message = str(exc.value)
    assert "historical_power" in message
    assert "docs/explanation/demand_response.md" in message


@pytest.mark.unit
def test_0_2_0_migration_leaves_the_callers_dict_alone():
    """Migrating does not mutate the mapping passed in."""
    data = _flat_at_0_2_0_with_dr({})
    before = json.loads(json.dumps(data))

    load_spec(data)

    assert data == before


@pytest.mark.unit
def test_a_0_1_0_spec_with_an_events_source_is_refused_after_its_own_migration():
    """The 0.1.0, 0.1.1, and 0.2.0 migrations chain, so an old events_source still fails
    with the migration message."""
    data = {
        **_flat_at_0_2_0_with_dr({"events_source": "e.json"}),
        "schema_version": "0.1.0",
    }

    with (
        pytest.warns(FlexMigrationWarning),
        pytest.raises(FlexConfigError, match="demand-response program"),
    ):
        load_spec(data)


@pytest.mark.unit
def test_load_spec_missing_migration_raises():
    """A version with no migration path is an error naming it."""
    with pytest.raises(FlexConfigError, match="0.0.9"):
        load_spec({**FLAT, "schema_version": "0.0.9"})


@pytest.mark.unit
@pytest.mark.parametrize("bad_version", [1, "1", "0.1", "v0.0.1", True])
def test_load_spec_malformed_version_raises(bad_version):
    """A schema_version that is not an X.Y.Z string is rejected."""
    with pytest.raises(FlexConfigError, match="semantic-version"):
        load_spec({**FLAT, "schema_version": bad_version})


@pytest.mark.unit
def test_load_spec_missing_version_raises():
    """A document with no schema_version is an error."""
    data = {k: v for k, v in FLAT.items() if k != "schema_version"}

    with pytest.raises(FlexConfigError, match="schema_version"):
        load_spec(data)


@pytest.mark.unit
def test_load_spec_validation_error_names_field():
    """A bad element is a FlexConfigError naming the field path."""
    bad = {**FLAT, "elements": [*FLAT["elements"], {"kind": "plant"}]}

    with pytest.raises(FlexConfigError, match="elements"):
        load_spec(bad)


@pytest.mark.unit
def test_load_spec_rejects_other_suffix(tmp_path):
    """Only .json loads."""
    path = tmp_path / "spec.yaml"
    path.write_text(json.dumps(FLAT))

    with pytest.raises(FlexConfigError):
        load_spec(path)


@pytest.mark.unit
def test_dump_spec_sorted_and_minimal(tmp_path):
    """Elements are sorted, defaults are omitted, and a reload is equal."""
    spec = load_spec(FLAT)
    path = tmp_path / "spec.json"

    dump_spec(spec, path)

    written = json.loads(path.read_text())
    assert [el["kind"] for el in written["elements"]] == [
        "costing",
        "property_package",
        "time",
        "plant",
        "unit",
        "surrogate",
        "objective",
    ]
    unit = written["elements"][4]
    assert "costing_package" not in unit and "connections" not in unit
    surrogate = written["elements"][5]
    assert surrogate["parameters"] == {"intercept": {"value": 1.0, "fixed": True}}
    assert surrogate["config_version"] == 1
    reloaded = load_spec(path)
    assert sorted(el.model_dump_json() for el in reloaded.elements) == sorted(
        el.model_dump_json() for el in spec.elements
    )
    assert reloaded.model_dump(exclude={"elements"}) == spec.model_dump(
        exclude={"elements"}
    )


@pytest.mark.unit
def test_dump_spec_orders_elements_with_equal_kind_by_name(tmp_path):
    """Within a kind, elements sort by name, whatever the in-memory order."""
    data = {
        **FLAT,
        "elements": [
            *FLAT["elements"],
            {"kind": "unit", "name": "site.a", "unit_model_class": "Tank"},
        ],
    }
    path = tmp_path / "spec.json"

    dump_spec(load_spec(data), path)

    names = [
        e["name"]
        for e in json.loads(path.read_text())["elements"]
        if e["kind"] == "unit"
    ]
    assert names == ["site.a", "site.tank"]


@pytest.mark.unit
def test_dump_spec_does_not_reorder_the_spec(tmp_path):
    """Only the written file is sorted; the in-memory spec keeps its order."""
    spec = load_spec(FLAT)

    dump_spec(spec, tmp_path / "spec.json")

    assert [el.kind for el in spec.elements] == [e["kind"] for e in FLAT["elements"]]


def _spec_0_1_0(*elements) -> dict:
    """Return a 0.1.0 spec of the FLAT elements plus ``elements``."""
    return {
        **FLAT,
        "schema_version": "0.1.0",
        "elements": [*FLAT["elements"], *elements],
    }


def _unit_named(spec: FlowsheetSpec, name: str):
    """Return the unit element called ``name``."""
    return next(el for el in spec.of_kind("unit") if el.name == name)


@pytest.mark.unit
def test_0_1_0_migration_renames_only_the_battery_capacity_option():
    """A BatteryModel gets energy_capacity; another unit's capacity is untouched."""
    energy = {"value": 10.0, "units": "kWh"}
    power = {"value": 5.0, "units": "kW"}
    spec = load_spec(
        _spec_0_1_0(
            {
                "kind": "unit",
                "name": "site.battery",
                "unit_model_class": "BatteryModel",
                "construction_options": {"capacity": energy},
            },
            {
                "kind": "unit",
                "name": "site.solar",
                "unit_model_class": "GenericRenewables",
                "construction_options": {"capacity": power},
            },
        )
    )

    assert spec.schema_version == SCHEMA_VERSION
    assert _unit_named(spec, "site.battery").construction_options == {
        "energy_capacity": energy
    }
    assert _unit_named(spec, "site.solar").construction_options == {"capacity": power}


@pytest.mark.unit
def test_0_1_0_migration_rewrites_fix_and_unfix_of_a_battery_capacity():
    """Fix and unfix paths move to energy_capacity, on battery units only."""
    spec = load_spec(
        _spec_0_1_0(
            {
                "kind": "unit",
                "name": "site.battery",
                "unit_model_class": "BatteryModel",
            },
            {"kind": "unit", "name": "site.tank2", "unit_model_class": "Tank"},
            {"kind": "fix", "variable": "site.battery.capacity", "value": 3.0},
            {"kind": "fix", "variable": "site.battery[*].capacity", "value": 3.0},
            {"kind": "unfix", "variable": "site.battery.capacity"},
            {"kind": "fix", "variable": "site.tank2.capacity", "value": 3.0},
        )
    )

    assert [el.variable for el in spec.of_kind("fix", "unfix")] == [
        "site.battery.energy_capacity",
        "site.battery[*].energy_capacity",
        "site.battery.energy_capacity",
        "site.tank2.capacity",
    ]


@pytest.mark.unit
def test_0_1_0_migration_leaves_the_callers_dict_alone():
    """Loading an old spec does not rewrite the mapping passed in."""
    options = {"capacity": {"value": 10.0, "units": "kWh"}}
    data = _spec_0_1_0(
        {
            "kind": "unit",
            "name": "site.battery",
            "unit_model_class": "BatteryModel",
            "construction_options": options,
        }
    )

    load_spec(data)

    assert data["schema_version"] == "0.1.0"
    assert options == {"capacity": {"value": 10.0, "units": "kWh"}}
