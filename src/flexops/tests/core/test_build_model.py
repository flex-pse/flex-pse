"""build_model: the config-driven path equals the imperative one."""

import datetime
import gc
import gzip
import json
import warnings
import zipfile
from pathlib import Path

import pyomo.environ as pyo
import pytest
from pyomo.environ import units as pyunits
from pyomo.network import Arc
from pyomo.opt import assert_optimal_termination

from flexcore.config.io import dump_spec, load_spec
from flexcore.config.spec import SCHEMA_VERSION, DispatchElement, UnfixElement
from flexcore.exceptions import FlexConfigError, FlexEmitWarning
from flexcore.solvers import ProblemClass, classify, get_solver
from flexops import (
    BatteryModel,
    ConstantEnergyIntensityModel,
    FlexCosting,
    PlantBlock,
    SimpleAqueousFlow,
    SimpleGasFlow,
    Tank,
    TimeBlock,
    build_model,
    emit_model,
)
from flexops.core import stages as stages_module
from flexops.core.build import parse_quantity, parse_units
from flexops.core.compare import assert_models_equivalent
from flexops.core.fixing import apply_state
from flexops.core.ops_block import OpsBlock
from flexops.core.stages import BuildContext
from flexops.properties import PROPERTY_PACKAGES
from flexops.tests.fixtures.utility_units import add_grid, grid_elements

_FIXTURES = Path(__file__).parent.parent / "fixtures"
_CONFIG = _FIXTURES / "plant_config_demo.json"


def _hand_built() -> pyo.ConcreteModel:
    """Build the twin of ``plant_config_demo.json`` imperatively."""
    m = pyo.ConcreteModel()
    m.time_block = TimeBlock(
        start_date="2025-07-08", end_date="2025-07-09", time_step=1 * pyunits.hr
    )
    m.properties = SimpleAqueousFlow()
    m.costing = FlexCosting(
        time_block=m.time_block, tariff_file=str(_FIXTURES / "tariff_tou_demo.json")
    )
    m.demo = PlantBlock(time_block=m.time_block)
    m.demo.tank = Tank(
        property_package=m.properties,
        max_volume=1000.0 * pyunits.m**3,
        initial_volume=500.0 * pyunits.m**3,
    )
    m.demo.surrogate = ConstantEnergyIntensityModel(
        property_package=m.properties,
        energy_intensity=0.5 * pyunits.kWh / pyunits.m**3,
        costing_package=m.costing,
    )
    m.demo.battery = BatteryModel(
        energy_capacity=10.0 * pyunits.kWh, costing_package=m.costing
    )
    m.demo.arc_0 = Arc(source=m.demo.tank.outlet, destination=m.demo.surrogate.inlet)
    add_grid(m.demo)
    m.costing.cost_process()
    m.objective = pyo.Objective(expr=m.costing.aggregate_operating_cost)
    return m


def _solve(model) -> float:
    """Expand arcs, solve, and return the objective value."""
    pyo.TransformationFactory("network.expand_arcs").apply_to(model)
    results = get_solver(model=model, prefer="highs").solve(model)
    assert_optimal_termination(results)
    return pyo.value(model.objective)


@pytest.mark.component
@pytest.mark.needs_highs
def test_build_model_matches_hand_built():
    """Config-driven and imperative builds solve to the same objective."""
    from_config = build_model(_CONFIG)
    assert from_config.demo.tank.find_component("holdup") is not None
    assert from_config.demo.surrogate.find_component("power_electrical") is not None

    assert _solve(from_config) == pytest.approx(_solve(_hand_built()), rel=1e-6)


@pytest.mark.unit
def test_build_model_export_prices_split_electrical_power():
    """Config export_prices reach FlexCosting and build the import/export split."""
    cfg = _demo_dict()
    costing = _element(cfg, "costing")
    del costing["tariff_source"]
    costing["energy_prices"] = {"electrical": {"value": 0.1, "units": "USD/kWh"}}
    costing["export_prices"] = {"electrical": {"value": 0.05, "units": "USD/kWh"}}
    m = build_model(cfg)
    assert m.costing.opex.find_component("export_electrical") is not None


@pytest.mark.component
@pytest.mark.needs_highs
def test_build_model_with_an_inline_tariff_matches_the_tariff_file():
    """A tariff written into the spec prices the model as its file does."""
    cfg = _demo_dict()
    costing = _element(cfg, "costing")
    costing["tariff_source"] = json.loads(
        (_FIXTURES / "tariff_tou_demo.json").read_text()
    )

    m = build_model(cfg)

    assert m.costing.config.tariff_file is None
    assert _solve(m) == pytest.approx(_solve(build_model(_demo_dict())), rel=1e-6)


@pytest.mark.unit
def test_emit_model_writes_an_inline_tariff_back_inline():
    """emit_model keeps an inline tariff inline, and a merged file as a path."""
    rows = json.loads((_FIXTURES / "tariff_tou_demo.json").read_text())
    cfg = _demo_dict()
    _element(cfg, "costing")["tariff_source"] = {"electric": rows}

    spec = emit_model(build_model(cfg), check=False)

    source = spec.of_kind("costing")[0].tariff_source
    assert source["electric"].tariff_data == rows["tariff_data"]


@pytest.mark.unit
def test_emit_model_refuses_a_tariff_passed_as_a_dataframe():
    from flexops.costing import load_tariff

    m = pyo.ConcreteModel()
    m.time_block = TimeBlock(
        start_date="2025-07-08", end_date="2025-07-09", time_step=1 * pyunits.hr
    )
    m.costing = FlexCosting(
        time_block=m.time_block, tariff=load_tariff(_FIXTURES / "tariff_tou_demo.json")
    )
    add_grid(m)
    m.costing.cost_process()
    with pytest.raises(FlexConfigError, match="DataFrame"):
        emit_model(m, check=False)


_DR_HISTORY_DAYS = 22  # hourly history 2025-06-16 .. 2025-07-07


def _dr_config_folder(tmp_path, history_start="2025-06-16T00:00") -> Path:
    """Write the demo spec as a config folder whose DR program is split.

    The events are in ``price/dr_events.json`` (the ``dr_events_demo.json``
    fixture), the meter history in a timestamped ``price/history.csv``, and the
    baseline and payment inline in ``config.json``.
    """
    cfg = _demo_dict()
    price = tmp_path / "price"
    price.mkdir()
    (price / "tariff.json").write_text((_FIXTURES / "tariff_tou_demo.json").read_text())
    (price / "dr_events.json").write_text(
        (_FIXTURES / "dr_events_demo.json").read_text()
    )
    first = datetime.datetime(2025, 6, 16)
    lines = ["timestamp,kW"] + [
        f"{(first + datetime.timedelta(hours=hour)).isoformat()},100"
        for hour in range(_DR_HISTORY_DAYS * 24)
    ]
    (price / "history.csv").write_text("\n".join(lines) + "\n")
    costing = _element(cfg, "costing")
    costing["tariff_source"] = "price/tariff.json"
    costing["dr"] = {
        "$source": "price/dr_events.json",
        "historical_power": {
            "start": history_start,
            "time_step_minutes": 60,
            "values_kW": {"$source": "price/history.csv"},
        },
        "baseline": {"method": "fixed_level", "firm_level_kW": 150.0},
        "payment": {
            "kind": "capacity",
            "regions": [
                {"x1": 0.0, "x2": 1.0, "y1": 0.0, "y2": 1.0},
                {"x1": 1.0, "x2": None, "y1": 1.0, "y2": 1.0},
            ],
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    return tmp_path


@pytest.mark.unit
def test_build_model_loads_a_dr_program_split_across_a_config_folder(tmp_path):
    """Events from a DR file, history from a CSV, the rest inline, end to end."""
    folder = _dr_config_folder(tmp_path)

    m = build_model(folder)

    program = m.costing.dr_program
    assert [e.event_date.isoformat() for e in program.events] == ["2025-07-08"]
    assert program.historical_power.values_kW == [100.0] * (_DR_HISTORY_DAYS * 24)
    assert m.costing.opex.find_component("dr") is not None

    spec = emit_model(m, config_dir=folder, check=False)
    dr = spec.of_kind("costing")[0].dr
    assert dr.source == "price/dr_events.json"
    assert dr.events is None
    assert dr.historical_power.values_kW.source == "price/history.csv"


@pytest.mark.unit
@pytest.mark.parametrize("prefix", ["", "folder/"])
def test_zip_config_builds_and_emits_an_independent_folder(tmp_path, prefix):
    source = tmp_path / "source"
    source.mkdir()
    _dr_config_folder(source)
    archive_path = tmp_path / "config.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        for path in source.rglob("*"):
            if path.is_file():
                archive.write(path, prefix + path.relative_to(source).as_posix())
    model = build_model(archive_path)
    root = Path(model._flex_spec._temporary_directory.name)
    expected = model.costing.dr_program
    output = tmp_path / "output"
    emitted = emit_model(model, config_dir=output, check=False)
    dump_spec(emitted, output)
    costing = emitted.of_kind("costing")[0]
    assert costing.tariff_source == "price/tariff.json"
    assert costing.dr.source == "price/dr_events.json"
    assert costing.dr.historical_power.values_kW.source == "price/history.csv"
    del model
    gc.collect()
    assert not root.exists()
    assert build_model(output).costing.dr_program == expected


@pytest.mark.unit
def test_emitted_in_memory_spec_keeps_zip_files_alive(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    _dr_config_folder(source)
    archive_path = tmp_path / "config.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        for path in source.rglob("*"):
            if path.is_file():
                archive.write(path, path.relative_to(source).as_posix())
    model = build_model(archive_path)
    root = Path(model._flex_spec._temporary_directory.name)
    emitted = emit_model(model, check=False)
    del model
    gc.collect()
    assert root.exists()
    assert load_spec(emitted) is emitted
    rebuilt = build_model(emitted)
    output = tmp_path / "saved"
    saved = emit_model(rebuilt, config_dir=output, check=False)
    dump_spec(saved, output)
    del rebuilt
    del emitted
    gc.collect()
    assert not root.exists()
    assert build_model(output).costing.dr_program is not None


@pytest.mark.unit
def test_build_model_refuses_a_csv_history_that_starts_elsewhere(tmp_path):
    folder = _dr_config_folder(tmp_path, history_start="2025-06-15T00:00")

    with pytest.raises(FlexConfigError, match="history.csv"):
        build_model(folder)


@pytest.mark.unit
def test_build_model_bad_config_raises():
    """A malformed unit element errors with the offending field path in the message."""
    bad = _demo_dict()
    del _element(bad, "unit")["unit_model_class"]
    with pytest.raises(FlexConfigError) as excinfo:
        build_model(bad)
    assert "unit.unit_model_class" in str(excinfo.value)


@pytest.mark.unit
def test_build_model_applies_and_prices_configured_degradation():
    """A degradation element is built on its unit and billed through costing."""
    cfg = _demo_dict()
    cfg["elements"].append(
        {
            "kind": "degradation",
            "unit": "demo.surrogate",
            "name": "wear",
            "terms": [
                {"kind": "variation", "variable": "power_electrical", "price": 1.5}
            ],
        }
    )

    model = build_model(cfg)

    unit = model.demo.surrogate
    assert unit.find_component("wear_rate") is not None
    assert pyo.value(unit.wear_0_price) == 1.5
    assert model.costing.opex.find_component("scalar_cost_surrogate_wear") is not None


@pytest.mark.unit
def test_parse_units_multi_factor_and_exponent():
    """Compact unit strings parse into the expected dimensioned quantity."""
    assert pyo.value(
        pyunits.convert(1 * parse_units("kWh/m^3"), pyunits.kWh / pyunits.m**3)
    ) == pytest.approx(1.0)
    assert pyo.value(
        pyunits.convert(1 * parse_units("m^3/hr"), pyunits.m**3 / pyunits.hr)
    ) == pytest.approx(1.0)
    assert pyo.value(
        pyunits.convert(1 * parse_units("kWh*/hr"), pyunits.kWh / pyunits.hr)
    ) == pytest.approx(1.0)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("kg/m^2/s", pyunits.kg / pyunits.m**2 / pyunits.s),
        ("J/K/kg", pyunits.J / pyunits.K / pyunits.kg),
        ("1/s", 1 / pyunits.s),
        ("1/m^3", 1 / pyunits.m**3),
    ],
)
def test_parse_units_reads_chained_division_and_unit_numerator(text, expected):
    """Every '/' after the first divides again, and a bare '1' is dimensionless."""
    assert pyo.value(pyunits.convert(1 * parse_units(text), expected)) == (
        pytest.approx(1.0)
    )


@pytest.mark.unit
def test_parse_units_unknown_token_becomes_currency():
    """A token pyomo does not know is registered as a currency.

    Uses a token ("XYZ") no other test in the suite registers, so this stays
    deterministic regardless of test order (unlike "USD", which FlexCosting's
    default currency registers globally the first time any test builds one).
    """
    assert str(parse_units("XYZ")) == "XYZ"


@pytest.mark.unit
def test_parse_units_bad_token_raises():
    """A token that is not a name-and-exponent pair is a config error."""
    with pytest.raises(FlexConfigError, match="Could not parse"):
        parse_units("1min")


@pytest.mark.unit
def test_parse_quantity_mapping_and_string_forms():
    """Both the {value, units} mapping and the '<number> <units>' string parse."""
    from_mapping = parse_quantity({"value": 1500.0, "units": "L"})
    from_string = parse_quantity("1.5 m^3")
    assert pyo.value(pyunits.convert(from_mapping, pyunits.m**3)) == pytest.approx(1.5)
    assert pyo.value(pyunits.convert(from_string, pyunits.m**3)) == pytest.approx(1.5)


@pytest.mark.unit
def test_parse_quantity_list_of_mappings_gives_a_list_of_quantities():
    """A list of {value, units} mappings (a per-period series) parses item-wise."""
    parsed = parse_quantity(
        [{"value": 1.0, "units": "kW"}, {"value": 2, "units": "MW"}]
    )
    assert [pyo.value(pyunits.convert(q, pyunits.kW)) for q in parsed] == [
        pytest.approx(1.0),
        pytest.approx(2000.0),
    ]


@pytest.mark.unit
def test_parse_quantity_non_numeric_string_strict_raises():
    """strict=True (the default) rejects a string with no numeric magnitude."""
    with pytest.raises(FlexConfigError, match="Could not read"):
        parse_quantity("polarization")


@pytest.mark.unit
def test_parse_quantity_non_numeric_string_lenient_passthrough():
    """strict=False returns a non-quantity string unchanged (an enum member name)."""
    assert parse_quantity("polarization", strict=False) == "polarization"


@pytest.mark.unit
def test_parse_quantity_passes_through_non_dict_non_string_values():
    """A value that is neither a {value, units} mapping nor a string is untouched."""
    assert parse_quantity(5.0) == 5.0
    assert parse_quantity(None) is None


@pytest.mark.unit
def test_apply_dispatch_noop_without_dispatch_elements():
    """A spec with no dispatch elements leaves every variable free."""
    m = pyo.ConcreteModel()
    m.time_block = TimeBlock(
        start_date="2025-01-01", end_date="2025-01-01T01:00", time_step=15 * pyunits.min
    )
    m.unit = OpsBlock()
    m.unit.power_electrical = pyo.Var(m.time_block.time_index, units=pyunits.kW)
    stages_module.stage_state(m, load_spec(_demo_dict()), BuildContext(base_dir=None))
    assert not m.unit.power_electrical[0].fixed


@pytest.mark.unit
def test_apply_dispatch_unknown_variable_raises():
    """A dispatched variable that is not on the unit is a config error."""
    m = pyo.ConcreteModel()
    m.time_block = TimeBlock(
        start_date="2025-01-01", end_date="2025-01-01T01:00", time_step=15 * pyunits.min
    )
    m.unit = OpsBlock()
    element = DispatchElement(
        kind="dispatch", unit="unit", variable="nope", values=[1.0]
    )
    with pytest.raises(FlexConfigError, match="not on"):
        apply_state(m, [element])


@pytest.mark.unit
def test_apply_dispatch_applies_series(tmp_path):
    """A JSON dispatch series fixes the named var, coercing string keys to ints."""
    m = pyo.ConcreteModel()
    m.time_block = TimeBlock(
        start_date="2025-01-01", end_date="2025-01-01T01:00", time_step=15 * pyunits.min
    )
    m.unit = OpsBlock()
    m.unit.power_electrical = pyo.Var(m.time_block.time_index, units=pyunits.kW)

    series_file = tmp_path / "series.json"
    series_file.write_text(json.dumps({"0": 1.0, "1": 2.0, "2": 3.0, "3": 4.0}))
    element = DispatchElement(
        kind="dispatch",
        unit="unit",
        variable="power_electrical",
        values=json.loads(series_file.read_text()),
    )

    apply_state(m, [element])

    for t in m.time_block.time_index:
        assert m.unit.power_electrical[t].fixed
        assert pyo.value(m.unit.power_electrical[t]) == pytest.approx(t + 1.0)


@pytest.mark.unit
def test_build_keeps_fix_report():
    """build_model keeps the state stage's FixReport on the model."""
    spec = load_spec(_CONFIG)
    spec.elements.append(
        UnfixElement(kind="unfix", variable="demo.surrogate.energy_intensity")
    )

    model = build_model(spec)

    report = model._flex_fix_report
    assert report.unfixed == ["demo.surrogate.energy_intensity"]
    assert report.skipped == []
    assert not model.demo.surrogate.energy_intensity.fixed


def _demo_dict() -> dict:
    """The demo spec as a dict, its tariff path made absolute."""
    spec = json.loads(_CONFIG.read_text())
    _element(spec, "costing")["tariff_source"] = str(_FIXTURES / "tariff_tou_demo.json")
    return spec


def _element(spec: dict, kind: str) -> dict:
    """Return the first element of ``kind`` in a spec dict."""
    return next(el for el in spec["elements"] if el["kind"] == kind)


@pytest.mark.unit
def test_build_model_gas_package():
    """A SimpleGasFlow property_package element builds as a named gas block."""
    cfg = _demo_dict()
    cfg["elements"].append(
        {"kind": "property_package", "name": "gas", "property_class": "SimpleGasFlow"}
    )
    for unit in cfg["elements"]:
        if unit["kind"] == "unit" and unit.get("property_package", "auto") == "auto":
            unit["property_package"] = "properties"

    model = build_model(cfg)

    assert isinstance(model.gas, SimpleGasFlow)


@pytest.mark.unit
def test_build_model_unknown_property_class():
    """An unknown property_class lists the registered package names."""
    cfg = _demo_dict()
    _element(cfg, "property_package")["property_class"] = "Nope"

    with pytest.raises(FlexConfigError) as excinfo:
        build_model(cfg)
    assert all(name in str(excinfo.value) for name in PROPERTY_PACKAGES)


@pytest.mark.unit
def test_unit_without_package_or_costing():
    """A null property_package or costing_package leaves that unit without one."""
    model = build_model(_CONFIG)

    assert model.demo.battery.config.property_package is None
    assert model.demo.tank.config.costing_package is None
    assert model.demo.battery.config.costing_package is model.costing


def _write_demo_in(directory: Path) -> Path:
    """Write the demo spec and its tariff into ``directory``; return the spec."""
    directory.mkdir()
    (directory / "tariff_tou_demo.json").write_text(
        (_FIXTURES / "tariff_tou_demo.json").read_text()
    )
    path = directory / "config.json"
    path.write_text(_CONFIG.read_text())
    return path


@pytest.mark.unit
def test_tariff_path_resolves_against_config_dir(tmp_path, monkeypatch):
    """A tariff beside the config loads even when the working directory is elsewhere."""
    path = _write_demo_in(tmp_path / "sub")
    monkeypatch.chdir(tmp_path)

    model = build_model(path)

    assert model.costing is not None


@pytest.mark.unit
def test_dispatch_source_resolves_against_config_dir(tmp_path, monkeypatch):
    """A dispatch series in a $source file beside the config loads from another cwd."""
    path = _write_demo_in(tmp_path / "sub")
    spec = json.loads(path.read_text())
    spec["elements"].append(
        {
            "kind": "dispatch",
            "unit": "demo.surrogate",
            "variable": "power_electrical",
            "values": {"$source": "series.json"},
        }
    )
    path.write_text(json.dumps(spec))
    (tmp_path / "sub" / "series.json").write_text(json.dumps([1.0] * 24))
    monkeypatch.chdir(tmp_path)

    model = build_model(path)

    assert model.demo.surrogate.power_electrical[0].fixed


def _solar_spec(capacity_factor) -> dict:
    """Return a one-day solar spec with the given capacity_factor option."""
    return {
        "schema_version": SCHEMA_VERSION,
        "name": "solar",
        "elements": [
            {
                "kind": "time",
                "start_date": "2025-07-01",
                "end_date": "2025-07-02",
                "time_step": "6 hr",
            },
            {
                "kind": "costing",
                "name": "costing",
                "energy_prices": {"electrical": {"value": 0.1, "units": "USD/kWh"}},
            },
            {
                "kind": "unit",
                "name": "pv",
                "unit_model_class": "GenericRenewables",
                "property_package": None,
                "construction_options": {
                    "capacity": {"value": 10.0, "units": "kW"},
                    "capacity_factor": capacity_factor,
                },
            },
            *grid_elements(""),
            {"kind": "objective"},
        ],
    }


def _write_solar_files(tmp_path, values) -> Path:
    """Write a capacity factor file and a spec referencing it, returning the spec."""
    (tmp_path / "pv.json").write_text(json.dumps(values))
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(_solar_spec({"$source": "pv.json"})))
    return path


@pytest.mark.unit
def test_unit_option_loads_values_from_source_file(tmp_path):
    """A $source in construction_options resolves relative to the spec file."""
    m = build_model(_write_solar_files(tmp_path, [0.0, 0.5, 1.0, 0.25]))
    assert pyo.value(m.pv._capacity_factor[2]) == pytest.approx(1.0)


@pytest.mark.unit
def test_unit_option_source_with_wrong_length_raises(tmp_path):
    """A $source series that doesn't match the horizon raises."""
    with pytest.raises(FlexConfigError, match="capacity_factor has 3 values"):
        build_model(_write_solar_files(tmp_path, [0.0, 0.5, 1.0]))


@pytest.mark.unit
def test_unit_option_source_missing_file_raises(tmp_path):
    """A $source naming a missing file raises."""
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(_solar_spec({"$source": "missing.json"})))
    with pytest.raises(FlexConfigError, match="missing.json"):
        build_model(path)


@pytest.mark.unit
def test_unit_option_source_round_trips_through_emit(tmp_path):
    """A model built from a $source option emits and rebuilds equivalently."""
    m = build_model(_write_solar_files(tmp_path, [0.0, 0.5, 1.0, 0.25]))
    with warnings.catch_warnings():
        warnings.simplefilter("error", FlexEmitWarning)
        rebuilt = build_model(emit_model(m, check=True))
    assert_models_equivalent(m, rebuilt)


@pytest.mark.unit
def test_classify_treats_spec_built_native_prices_as_linear():
    """Parsed price units don't make a spec-built linear model look nonlinear."""
    m = build_model(_solar_spec([0.0, 0.5, 1.0, 0.25]))
    assert classify(m) is ProblemClass.LP


@pytest.mark.unit
def test_classify_treats_a_spec_built_battery_as_linear_when_sizes_are_free():
    """A battery's fixed efficiencies and time step leave its rows linear."""
    spec = _solar_spec([0.0, 0.5, 1.0, 0.25])
    spec["elements"].append(
        {
            "kind": "unit",
            "name": "battery",
            "unit_model_class": "BatteryModel",
            "property_package": None,
            "construction_options": {
                "energy_capacity": {"value": 10.0, "units": "kWh"}
            },
        }
    )
    m = build_model(spec)
    m.battery.energy_capacity.unfix()
    m.battery.power_capacity.unfix()
    assert classify(m) is ProblemClass.LP


def _solar_document(values=(0.0, 0.5, 1.0, 0.25), **time) -> dict:
    """Return a time series document dated as ``_solar_spec`` unless overridden."""
    spec_time = next(
        el for el in _solar_spec([0.0] * 4)["elements"] if el["kind"] == "time"
    )
    dated = {k: v for k, v in spec_time.items() if k != "kind"}
    return {
        "time": {**dated, **time},
        "values": list(values),
        "meta": {"origin": "made up"},
    }


@pytest.mark.unit
def test_dated_series_builds_the_same_model_as_a_plain_list(tmp_path):
    """A document dated for the model's time points is replaced by its values."""
    plain, dated = tmp_path / "plain", tmp_path / "dated"
    plain.mkdir()
    dated.mkdir()
    a = build_model(_write_solar_files(plain, [0.0, 0.5, 1.0, 0.25]))
    b = build_model(_write_solar_files(dated, _solar_document()))
    assert_models_equivalent(a, b)


@pytest.mark.unit
def test_dated_series_accepts_equivalent_spellings(tmp_path):
    """Grids are compared, not text: a date with a time and another time unit match."""
    document = _solar_document()
    start = document["time"]["start_date"]
    minutes = 60 * float(document["time"]["time_step"].split()[0])
    document["time"].update(start_date=f"{start}T00:00", time_step=f"{minutes:g} min")
    m = build_model(_write_solar_files(tmp_path, document))
    assert pyo.value(m.pv._capacity_factor[2]) == pytest.approx(1.0)


@pytest.mark.unit
@pytest.mark.parametrize(
    "time",
    [
        {"start_date": "2025-06-01", "end_date": "2025-06-02"},
        {"time_step": "15 min"},
    ],
)
def test_dated_series_for_other_time_points_raises(tmp_path, time):
    """A series of the right length but the wrong dates or step is refused."""
    path = _write_solar_files(tmp_path, _solar_document(**time))
    with pytest.raises(FlexConfigError, match="pv.json.*Regenerate"):
        build_model(path)


@pytest.mark.unit
def test_dated_series_with_a_bad_time_raises(tmp_path):
    """A document whose time misses a field names the file and the field."""
    document = _solar_document()
    del document["time"]["time_step"]
    with pytest.raises(FlexConfigError, match="(?s)pv.json.*time_step"):
        build_model(_write_solar_files(tmp_path, document))


@pytest.mark.unit
def test_gzipped_dated_series_is_checked(tmp_path):
    """The .json.gz form is unwrapped and checked too."""
    path = tmp_path / "spec.json"
    path.write_text(json.dumps(_solar_spec({"$source": "pv.json.gz"})))
    for document, ok in (
        (_solar_document(), True),
        (_solar_document(start_date="2025-06-01", end_date="2025-06-02"), False),
    ):
        data = gzip.compress(json.dumps(document).encode())
        (tmp_path / "pv.json.gz").write_bytes(data)
        if ok:
            build_model(path)
        else:
            with pytest.raises(FlexConfigError, match="Regenerate"):
                build_model(path)
