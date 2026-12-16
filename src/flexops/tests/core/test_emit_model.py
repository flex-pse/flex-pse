"""Tests for flexops.emit_model: a live model -> the flat spec it was built from."""

import gzip
import json
import shutil
import warnings
from pathlib import Path

import pyomo.environ as pyo
import pytest
from pyomo.environ import units as pyunits
from pyomo.network import Arc

import flexops as fo
from flexcore.config.io import dump_spec, dumps_spec
from flexcore.config.spec import SCHEMA_VERSION, SurrogateElement
from flexcore.exceptions import FlexConfigError, FlexEmitWarning
from flexops import apply_spec, build_model, emit_model, logic
from flexops.core.compare import assert_models_equivalent
from flexops.core.stages import INTENSITY_PARAMETER
from flexops.costing import currency_units, load_tariff
from flexops.surrogates import MultilinearSurrogate
from flexops.tests.fixtures.utility_units import add_grid

FIXTURES = Path(__file__).parent.parent / "fixtures"
USD_PER_KWH = currency_units("USD") / pyunits.kWh
INTENSITY = 0.5 * pyunits.kWh / pyunits.m**3
SURROGATE_DATA = {
    "input_variables": {"flow_out": "m^3/hr"},
    "output_variables": {"power_electrical": "kW"},
    "coefficients": {"flow_out": 0.8, "intercept": 0.0},
}


def base_model(n_hours: int = 3, **costing_options) -> pyo.ConcreteModel:
    """Return a model with time, one package, one costing block and a plant ``p``."""
    m = pyo.ConcreteModel(name="site")
    m.time_block = fo.TimeBlock(
        start_date="2025-01-01",
        end_date=f"2025-01-01T{n_hours:02d}:00",
        time_step=1 * pyunits.hr,
    )
    m.properties = fo.SimpleAqueousFlow()
    costing_options.setdefault("energy_prices", {"electrical": 0.1 * USD_PER_KWH})
    m.costing = fo.FlexCosting(time_block=m.time_block, **costing_options)
    m.p = fo.PlantBlock(time_block=m.time_block)
    return m


def emit_quietly(model, **kwargs):
    """Process costing as build_model does, then emit; fail on any FlexEmitWarning."""
    if model.costing.find_component("aggregate_operating_cost") is None:
        if model.p.component("grid") is None:
            add_grid(model.p)
        model.costing.cost_process()
    with warnings.catch_warnings():
        warnings.simplefilter("error", FlexEmitWarning)
        return emit_model(model, **kwargs)


def elements(spec, kind: str) -> dict:
    """Return the spec's elements of ``kind`` keyed by name (or target)."""
    found = {}
    for el in spec.of_kind(kind):
        key = getattr(el, "name", None)
        if kind in ("surrogate", "dispatch"):
            key = (el.unit, el.relation if kind == "surrogate" else el.variable)
        found[key] = el
    return found


@pytest.mark.unit
def test_emits_time_package_costing_plant_and_units():
    m = base_model()
    m.p.tank = fo.Tank(property_package=m.properties)
    m.p.pump = fo.ConstantEnergyIntensityModel(
        property_package=m.properties,
        energy_intensity=INTENSITY,
        costing_package=m.costing,
    )

    spec = emit_quietly(m)

    (time,) = spec.of_kind("time")
    assert (time.start_date, time.end_date, time.time_step) == (
        "2025-01-01",
        "2025-01-01T03:00",
        "1 h",
    )
    assert set(elements(spec, "property_package")) == {
        "properties",
        "electricity_utility",
    }
    assert elements(spec, "costing")["costing"].energy_prices["electrical"].units == (
        "USD/kWh"
    )
    assert set(elements(spec, "plant")) == {"p"}
    units = elements(spec, "unit")
    assert units["p.tank"].unit_model_class == "Tank"
    assert units["p.tank"].costing_package is None
    assert units["p.pump"].costing_package == "auto"
    assert units["p.pump"].property_package == "auto"
    assert units["p.pump"].construction_options == {
        "energy_intensity": {"value": 0.5, "units": "kWh/m^3"}
    }


@pytest.mark.unit
def test_emits_units_on_the_model_and_in_a_network():
    m = base_model()
    m.root_tank = fo.Tank(property_package=m.properties)
    m.net = fo.NetworkBlock(time_block=m.time_block)
    m.net.a = fo.PlantBlock(time_block=m.time_block)
    m.net.a.tank = fo.Tank(property_package=m.properties)

    spec = emit_quietly(m)

    assert set(elements(spec, "network")) == {"net"}
    assert set(elements(spec, "plant")) == {"p", "net.a"}
    assert set(elements(spec, "unit")) == {"root_tank", "net.a.tank", "p.grid"}


@pytest.mark.unit
def test_names_the_package_when_there_are_several():
    m = base_model()
    m.gas = fo.SimpleGasFlow()
    m.p.tank = fo.Tank(property_package=m.properties)

    spec = emit_quietly(m)

    assert elements(spec, "unit")["p.tank"].property_package == "properties"


@pytest.mark.unit
def test_connection_carries_port_destination_name_and_doc():
    m = base_model()
    m.p.tank = fo.Tank(property_package=m.properties)
    m.p.pump = fo.ConstantEnergyIntensityModel(
        property_package=m.properties, energy_intensity=INTENSITY
    )
    m.p.tank.outlet.connect_to(m.p.pump.inlet, name="feed", doc="Feed line.")

    (connection,) = elements(emit_quietly(m), "unit")["p.tank"].connections

    assert (connection.port, connection.to, connection.name, connection.doc) == (
        "outlet",
        "p.pump.inlet",
        "feed",
        "Feed line.",
    )
    assert connection.directed and connection.index is None


@pytest.mark.unit
def test_undirected_arc_is_written_on_its_first_port():
    m = base_model()
    m.p.tank = fo.Tank(property_package=m.properties)
    m.p.pump = fo.ConstantEnergyIntensityModel(
        property_package=m.properties, energy_intensity=INTENSITY
    )
    m.p.tank.outlet.connect_to(m.p.pump.inlet, directed=False)

    (connection,) = elements(emit_quietly(m), "unit")["p.tank"].connections

    assert not connection.directed
    assert connection.to == "p.pump.inlet"


@pytest.mark.unit
def test_indexed_unit_over_a_list_emits_its_implicit_set():
    m = base_model()
    m.p.tank = fo.Tank(["x", "y"], property_package=m.properties)

    spec = emit_quietly(m)

    assert elements(spec, "set")["p.tank_index"].values == ["x", "y"]
    assert elements(spec, "unit")["p.tank"].index == "p.tank_index"


@pytest.mark.unit
def test_indexed_arc_becomes_a_templated_connection():
    m = base_model()
    m.p.trains = pyo.Set(initialize=[0, 1], ordered=True)
    m.p.tank = fo.Tank(m.p.trains, property_package=m.properties)
    m.p.mix = fo.Mixer(property_package=m.properties, inlet_names=("t0", "t1"))
    fo.connect(
        index=m.p.trains,
        rule=lambda i: (m.p.tank[i].outlet, m.p.mix.find_component(f"inlet_t{i}")),
    )

    spec = emit_quietly(m)

    (connection,) = elements(spec, "unit")["p.tank"].connections
    assert (connection.port, connection.to) == ("outlet", "p.mix.inlet_t{i}")
    assert connection.index is None
    assert elements(spec, "set")["p.trains"].values == [0, 1]


@pytest.mark.unit
def test_indexed_arc_from_a_scalar_unit_names_its_set():
    m = base_model()
    m.p.trains = pyo.Set(initialize=["a", "b"], ordered=True)
    m.p.split = fo.Splitter(property_package=m.properties, outlet_names=("a", "b"))
    m.p.tank = fo.Tank(m.p.trains, property_package=m.properties)
    fo.connect(
        index=m.p.trains,
        rule=lambda i: (m.p.split.find_component(f"outlet_{i}"), m.p.tank[i].inlet),
    )

    (connection,) = elements(emit_quietly(m), "unit")["p.split"].connections

    assert (connection.port, connection.to, connection.index) == (
        "outlet_{i}",
        "p.tank[{i}].inlet",
        "p.trains",
    )


@pytest.mark.unit
def test_an_index_that_also_appears_in_a_port_name_gets_the_template_that_fits():
    m = base_model()
    m.p.trains = pyo.Set(initialize=[0, 1], ordered=True)
    m.p.tank = fo.Tank(m.p.trains, property_package=m.properties)
    m.p.mix = fo.Mixer(property_package=m.properties, inlet_names=("10", "11"))
    m.p.to_mix = Arc(
        m.p.trains,
        rule=lambda b, i: (b.tank[i].outlet, b.mix.find_component(f"inlet_1{i}")),
    )

    # inlet_11 alone reads as inlet_{i}1, inlet_1{i} or inlet_{i}{i}; only
    # inlet_1{i} also gives inlet_10
    (connection,) = elements(emit_quietly(m), "unit")["p.tank"].connections

    assert connection.to == "p.mix.inlet_1{i}"


@pytest.mark.unit
def test_string_members_inside_a_port_name_still_emit():
    m = base_model()
    m.p.pump = fo.Pump(
        ["x", "y"], property_package=m.properties, energy_intensity=INTENSITY
    )

    # "y" is in utility_electricity; only the bracketed one is the index
    spec = emit_quietly(m)
    (connection,) = elements(spec, "unit")["p.pump"].connections
    rebuilt = build_model(spec)

    assert connection.port == "utility_electricity"
    assert rebuilt.p.pump_utility_electricity_to_electricity["y"].destination is (
        rebuilt.p.pump["y"].utility_electricity
    )


@pytest.mark.unit
def test_members_with_no_shared_template_are_an_error():
    m = base_model()
    m.p.trains = pyo.Set(initialize=[0, 1], ordered=True)
    m.p.tank = fo.Tank(m.p.trains, property_package=m.properties)
    m.p.mix = fo.Mixer(property_package=m.properties, inlet_names=("a", "b"))
    m.p.to_mix = Arc(
        m.p.trains,
        rule=lambda b, i: (b.tank[i].outlet, b.mix.component("inlet_" + "ab"[i])),
    )

    with pytest.raises(FlexConfigError, match=r"p\.to_mix.*template"):
        emit_model(m, check=False)


@pytest.mark.unit
def test_indexed_members_that_differ_are_an_error_naming_both():
    m = base_model()
    m.p.trains = pyo.Set(initialize=[0, 1, 2], ordered=True)
    m.p.ro = fo.ConstantEnergyIntensityModel(
        m.p.trains,
        property_package=m.properties,
        energy_intensity=INTENSITY,
        initialize={
            2: {
                "property_package": m.properties,
                "energy_intensity": 0.6 * pyunits.kWh / pyunits.m**3,
            }
        },
    )

    with pytest.raises(FlexConfigError, match=r"p\.ro\[0\] and p\.ro\[2\] differ"):
        emit_model(m, check=False)


@pytest.mark.unit
def test_unitless_price_is_an_error():
    m = base_model(energy_prices={"electrical": 0.1})

    with pytest.raises(FlexConfigError, match="needs units"):
        emit_model(m, check=False)


@pytest.mark.unit
def test_tariff_object_is_an_error():
    tariff = load_tariff(str(FIXTURES / "tariff_tou_demo.json"))
    m = base_model(energy_prices=None, tariff=tariff)

    with pytest.raises(FlexConfigError, match="tariff_file"):
        emit_model(m, check=False)


@pytest.mark.unit
def test_tariff_file_is_written_relative_to_the_spec_directory(tmp_path):
    shutil.copy(FIXTURES / "tariff_tou_demo.json", tmp_path)
    m = base_model(
        energy_prices=None, tariff_file=str(tmp_path / "tariff_tou_demo.json")
    )

    spec = emit_quietly(m, relative_to=tmp_path)

    assert elements(spec, "costing")["costing"].tariff_source == "tariff_tou_demo.json"


@pytest.mark.unit
def test_custom_objective_warns_naming_it():
    m = base_model()
    m.p.tank = fo.Tank(property_package=m.properties)
    m.custom = pyo.Objective(expr=m.p.tank.volume[0])

    with pytest.warns(FlexEmitWarning, match="custom"):
        spec = emit_model(m)

    assert spec.of_kind("objective") == []


@pytest.mark.unit
def test_cost_objective_is_emitted():
    m = base_model()
    m.p.pump = fo.ConstantEnergyIntensityModel(
        property_package=m.properties,
        energy_intensity=INTENSITY,
        costing_package=m.costing,
    )
    add_grid(m.p)
    m.costing.cost_process()
    m.obj = pyo.Objective(expr=m.costing.aggregate_operating_cost, sense=pyo.maximize)

    (objective,) = emit_quietly(m).of_kind("objective")

    assert (objective.name, objective.sense, objective.costing_package) == (
        "obj",
        "maximize",
        "auto",
    )


@pytest.mark.unit
def test_extra_constraint_warns_from_the_check():
    m = base_model()
    m.p.tank = fo.Tank(property_package=m.properties)
    m.p.extra = pyo.Constraint(expr=m.p.tank.volume[0] >= 1)
    add_grid(m.p)
    m.costing.cost_process()

    with pytest.warns(FlexEmitWarning, match=r"p\.extra"):
        emit_model(m)


@pytest.mark.unit
def test_check_warns_when_the_rebuild_fails(tmp_path):
    tariff = tmp_path / "tariff_tou_demo.json"
    shutil.copy(FIXTURES / "tariff_tou_demo.json", tariff)
    m = base_model(energy_prices=None, tariff_file=str(tariff))
    tariff.unlink()

    with pytest.warns(FlexEmitWarning, match="check was skipped"):
        emit_model(m)


@pytest.mark.unit
def test_custom_surrogate_object_warns():
    """A subclass of a registered class can't be rebuilt from a spec."""

    class Custom(MultilinearSurrogate):
        pass

    m = base_model()
    m.p.pump = fo.Pump(property_package=m.properties)
    m.p.pump.swap_relation(
        "power_electrical_relation",
        Custom(MultilinearSurrogate.make_spec(**SURROGATE_DATA)),
    )
    add_grid(m.p)

    with pytest.warns(FlexEmitWarning, match="custom Surrogate object"):
        emit_model(m, check=False)


@pytest.mark.unit
def test_directly_constructed_surrogate_is_emitted():
    """A registered class built by its constructor is written like any other."""
    m = base_model()
    m.p.pump = fo.Pump(property_package=m.properties)
    spec = MultilinearSurrogate.make_spec(**SURROGATE_DATA)
    m.p.pump.swap_relation("power_electrical_relation", MultilinearSurrogate(spec))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        emitted = emit_model(m, check=False)
    assert not [w for w in caught if "custom Surrogate" in str(w.message)]
    surrogate = elements(emitted, "surrogate")[("p.pump", "power_electrical_relation")]
    assert surrogate.to_surrogate_spec() == spec


@pytest.mark.unit
def test_spec_built_surrogate_swapped_in_code_is_emitted():
    m = base_model()
    m.p.pump = fo.Pump(property_package=m.properties)
    apply_spec(
        m,
        [
            SurrogateElement.from_surrogate_spec(
                MultilinearSurrogate.make_spec(**SURROGATE_DATA), unit="p.pump"
            )
        ],
    )

    surrogate = elements(emit_quietly(m), "surrogate")[
        ("p.pump", "power_electrical_relation")
    ]

    assert surrogate.to_surrogate_spec() == MultilinearSurrogate.make_spec(
        **SURROGATE_DATA
    )


@pytest.mark.unit
def test_constant_intensity_applied_with_apply_spec_is_emitted(tmp_path):
    m = base_model()
    m.p.pump = fo.ConstantEnergyIntensityModel(
        property_package=m.properties, energy_intensity=INTENSITY
    )
    apply_spec(
        m,
        [
            {
                "kind": "surrogate",
                "unit": "p.pump",
                "surrogate_type": "constant_intensity",
                "parameters": {INTENSITY_PARAMETER: {"value": 0.7}},
            }
        ],
    )

    spec = emit_quietly(m)

    (surrogate,) = spec.of_kind("surrogate")
    assert surrogate.parameters[INTENSITY_PARAMETER].value == 0.7
    assert surrogate.parameters[INTENSITY_PARAMETER].fixed
    dump_spec(spec, tmp_path / "spec.json")
    assert_models_equivalent(m, build_model(tmp_path / "spec.json"))


@pytest.mark.unit
def test_external_dispatch_is_emitted():
    m = base_model()
    m.p.battery = fo.BatteryModel(energy_capacity=10 * pyunits.kWh)
    m.p.battery.set_external_dispatch(
        m.p.battery.power_charge, {0: 1.0, 1: 2.0, 2: 0.0}, fix=False
    )

    dispatch = elements(emit_quietly(m), "dispatch")[("p.battery", "power_charge")]

    assert (dispatch.values, dispatch.fix) == ([1.0, 2.0, 0.0], False)


@pytest.mark.unit
def test_long_list_goes_to_a_gzipped_sidecar(tmp_path):
    m = base_model(energy_prices={"electrical": [0.1 * USD_PER_KWH] * 3})

    spec = emit_quietly(m, data_dir=tmp_path / "data", inline_limit=2)

    ref = elements(spec, "costing")["costing"].energy_prices["electrical"].value
    assert ref.source == "data/costing.energy_prices.electrical.json.gz"
    data = json.loads(gzip.decompress((tmp_path / ref.source).read_bytes()))
    assert data == [0.1, 0.1, 0.1]


@pytest.mark.unit
def test_long_list_without_data_dir_warns_and_stays_inline():
    m = base_model(energy_prices={"electrical": [0.1 * USD_PER_KWH] * 3})

    with pytest.warns(FlexEmitWarning, match="data_dir"):
        spec = emit_model(m, inline_limit=2)

    price = elements(spec, "costing")["costing"].energy_prices["electrical"]
    assert price.value == [0.1, 0.1, 0.1]


@pytest.mark.unit
def test_export_prices_and_decomposition_type_are_emitted():
    m = base_model(
        export_prices={"electrical": 0.05 * USD_PER_KWH}, decomposition_type="linear"
    )

    costing = elements(emit_quietly(m), "costing")["costing"]

    assert costing.export_prices["electrical"].value == 0.05
    assert costing.decomposition_type == "linear"


@pytest.mark.unit
def test_long_export_prices_go_to_a_gzipped_sidecar(tmp_path):
    m = base_model(export_prices={"electrical": [0.05 * USD_PER_KWH] * 3})

    spec = emit_quietly(m, data_dir=tmp_path / "data", inline_limit=2)

    ref = elements(spec, "costing")["costing"].export_prices["electrical"].value
    assert ref.source == "data/costing.export_prices.electrical.json.gz"
    data = json.loads(gzip.decompress((tmp_path / ref.source).read_bytes()))
    assert data == [0.05, 0.05, 0.05]


@pytest.mark.unit
def test_per_period_limit_series_round_trips(tmp_path):
    m = base_model()
    rate = pyunits.m**3 / pyunits.hr
    limits = [float(i + 1) * rate for i in range(len(m.time_block.time_index))]
    m.p.feed = fo.Feed(
        property_package=m.properties, outlet_names=("a",), max_withdrawal=limits
    )

    spec = emit_quietly(m)
    dump_spec(spec, tmp_path / "spec.json")

    options = elements(spec, "unit")["p.feed"].construction_options
    assert [item["units"] for item in options["max_withdrawal"]] == ["m^3/h"] * len(
        limits
    )
    assert_models_equivalent(m, build_model(tmp_path / "spec.json"))


@pytest.mark.unit
def test_emit_deterministic(tmp_path):
    m = base_model()
    m.p.tank = fo.Tank(property_package=m.properties)
    m.p.pump = fo.ConstantEnergyIntensityModel(
        property_package=m.properties,
        energy_intensity=INTENSITY,
        costing_package=m.costing,
    )
    m.p.tank.outlet.connect_to(m.p.pump.inlet, name="feed")

    dump_spec(emit_quietly(m), tmp_path / "a.json")
    dump_spec(emit_quietly(m), tmp_path / "b.json")

    assert (tmp_path / "a.json").read_bytes() == (tmp_path / "b.json").read_bytes()


@pytest.mark.unit
def test_digester_package_options_become_package_references():
    m = base_model()
    m.biogas = fo.SimpleGasFlow()
    m.sludge = fo.SimpleAqueousFlow()
    m.p.digester = fo.Digester(
        inlet_packages={"feed": m.properties},
        biogas_property_package=m.biogas,
        sludge_property_package=m.sludge,
    )

    unit = elements(emit_quietly(m), "unit")["p.digester"]

    assert unit.construction_options["inlet_packages"] == {
        "feed": {"$package": "properties"}
    }
    assert unit.construction_options["biogas_property_package"] == {
        "$package": "biogas"
    }
    assert unit.construction_options["sludge_property_package"] == {
        "$package": "sludge"
    }
    assert unit.property_package is None


@pytest.mark.unit
def test_unprocessed_costing_warns():
    m = base_model()

    with pytest.warns(FlexEmitWarning, match=r"costing has not run cost_process\(\)"):
        emit_model(m, check=False)


def fixes(spec) -> dict:
    """Return the spec's fix and unfix elements keyed by (kind, variable)."""
    return {(el.kind, el.variable): el for el in spec.of_kind("fix", "unfix")}


def round_trips(m, spec) -> None:
    """Assert ``spec`` rebuilds ``m``."""
    assert_models_equivalent(m, build_model(spec))


@pytest.mark.unit
def test_fix_in_code_over_the_horizon_collapses_to_one_value():
    m = base_model()
    m.p.pump = fo.ConstantEnergyIntensityModel(
        property_package=m.properties, energy_intensity=INTENSITY
    )
    m.p.pump.flow_in.fix(2.0)

    spec = emit_quietly(m)

    element = fixes(spec)[("fix", "p.pump.inlet_state.flow_vol_phase[*,Liq]")]
    assert (element.value, element.at, element.units) == (2.0, None, None)
    round_trips(m, spec)


@pytest.mark.unit
def test_fix_in_code_over_the_horizon_keeps_a_varying_list():
    m = base_model()
    m.p.battery = fo.BatteryModel(energy_capacity=10 * pyunits.kWh)
    for t, value in enumerate([1.0, 2.0, 0.5]):
        m.p.battery.power_charge[t].fix(value)

    spec = emit_quietly(m)

    assert fixes(spec)[("fix", "p.battery.power_charge")].value == [1.0, 2.0, 0.5]
    round_trips(m, spec)


@pytest.mark.unit
def test_fix_in_code_on_some_points_uses_at():
    m = base_model()
    m.p.battery = fo.BatteryModel(energy_capacity=10 * pyunits.kWh)
    m.p.battery.power_charge[0].fix(1.0)
    m.p.battery.power_charge[2].fix(3.0)

    spec = emit_quietly(m)

    element = fixes(spec)[("fix", "p.battery.power_charge")]
    assert (element.at, element.value) == ([0, 2], [1.0, 3.0])
    round_trips(m, spec)


@pytest.mark.unit
def test_fix_in_code_on_every_member_uses_a_member_wildcard():
    m = base_model()
    m.p.trains = pyo.Set(initialize=[0, 1, 2], ordered=True)
    m.p.ro = fo.ConstantEnergyIntensityModel(
        m.p.trains, property_package=m.properties, energy_intensity=INTENSITY
    )
    for train in m.p.ro.values():
        flow = pyunits.m**3 / pyunits.hr
        status = logic.add_status(train, train.flow_in, 0 * flow, 5 * flow)
        status.fix(1)

    spec = emit_quietly(m)

    assert fixes(spec)[("fix", "p.ro[*].status")].value == 1.0
    round_trips(m, spec)


@pytest.mark.unit
def test_fix_in_code_on_one_member_names_it():
    m = base_model()
    m.p.trains = pyo.Set(initialize=[0, 1], ordered=True)
    m.p.ro = fo.ConstantEnergyIntensityModel(
        m.p.trains, property_package=m.properties, energy_intensity=INTENSITY
    )
    m.p.ro[1].power_electrical.fix(4.0)

    spec = emit_quietly(m)

    assert ("fix", "p.ro[1].power_electrical") in fixes(spec)
    round_trips(m, spec)


@pytest.mark.unit
def test_unfix_in_code_is_emitted():
    m = base_model()
    m.p.pump = fo.ConstantEnergyIntensityModel(
        property_package=m.properties, energy_intensity=INTENSITY
    )
    m.p.pump.energy_intensity.unfix()

    spec = emit_quietly(m)

    assert ("unfix", "p.pump.energy_intensity") in fixes(spec)
    round_trips(m, spec)


@pytest.mark.unit
def test_long_fixed_series_goes_to_a_sidecar(tmp_path):
    m = base_model()
    m.p.battery = fo.BatteryModel(energy_capacity=10 * pyunits.kWh)
    for t, value in enumerate([1.0, 2.0, 0.5]):
        m.p.battery.power_charge[t].fix(value)

    spec = emit_quietly(
        m, data_dir=tmp_path / "data", relative_to=tmp_path, inline_limit=2
    )

    source = fixes(spec)[("fix", "p.battery.power_charge")].value.source
    assert (tmp_path / source).is_file()
    dump_spec(spec, tmp_path / "spec.json")
    assert_models_equivalent(m, build_model(tmp_path / "spec.json"))


@pytest.mark.unit
def test_fix_from_the_spec_changed_in_code_writes_the_new_value():
    m = build_model(
        {
            "schema_version": SCHEMA_VERSION,
            "name": "site",
            "elements": [
                {
                    "kind": "time",
                    "start_date": "2025-01-01",
                    "end_date": "2025-01-01T03:00",
                    "time_step": "1 hr",
                },
                {
                    "kind": "unit",
                    "name": "battery",
                    "unit_model_class": "BatteryModel",
                    "construction_options": {
                        "energy_capacity": {"value": 10.0, "units": "kWh"}
                    },
                    "property_package": None,
                    "costing_package": None,
                },
                {"kind": "fix", "variable": "battery.power_charge", "value": 1.0},
            ],
        }
    )
    m.battery.power_charge[1].fix(3.0)
    m.battery.power_charge[2].unfix()

    with warnings.catch_warnings():
        warnings.simplefilter("error", FlexEmitWarning)
        spec = emit_model(m)

    round_trips(m, spec)


@pytest.mark.unit
def test_bounds_changed_in_code_warn():
    m = base_model()
    m.p.pump = fo.ConstantEnergyIntensityModel(
        property_package=m.properties, energy_intensity=INTENSITY
    )
    add_grid(m.p)
    m.costing.cost_process()
    m.p.pump.flow_in[0].setub(5.0)

    with pytest.warns(FlexEmitWarning, match="ub"):
        emit_model(m)


def _solar_site(values) -> pyo.ConcreteModel:
    """Return a site with one solar unit driven by ``values``."""
    m = base_model(len(values))
    m.p.pv = fo.GenericRenewables(
        capacity=10 * pyunits.kW, capacity_factor=values, costing_package=m.costing
    )
    return m


@pytest.mark.unit
def test_sources_reference_the_file_an_option_was_read_from(tmp_path):
    """A named option is written as a $source and rebuilds the same model."""
    values = [0.0, 0.5, 1.0]
    (tmp_path / "raw").mkdir()
    (tmp_path / "raw" / "pv.json").write_text(json.dumps(values))
    spec = emit_quietly(
        _solar_site(values),
        relative_to=tmp_path,
        sources={"p.pv.capacity_factor": "raw/pv.json"},
    )
    options = elements(spec, "unit")["p.pv"].construction_options
    assert options["capacity_factor"] == {"$source": "raw/pv.json"}
    dump_spec(spec, tmp_path / "spec.json")
    assert (tmp_path / "spec.json").read_text() == dumps_spec(spec)
    assert_models_equivalent(
        _processed(_solar_site(values)), build_model(tmp_path / "spec.json")
    )


def _processed(model):
    """Return ``model`` with its costing processed."""
    add_grid(model.p)
    model.costing.cost_process()
    return model


@pytest.mark.unit
def test_sources_refuse_a_file_with_other_data(tmp_path):
    """A file that doesn't hold the model's values can't stand in for them."""
    (tmp_path / "pv.json").write_text(json.dumps([0.0, 0.5, 0.9]))
    with pytest.raises(FlexConfigError, match="differs from the data"):
        emit_quietly(
            _solar_site([0.0, 0.5, 1.0]),
            relative_to=tmp_path,
            sources={"p.pv.capacity_factor": "pv.json"},
        )


@pytest.mark.unit
@pytest.mark.parametrize("key", ["p.pv.missing", "p.other.capacity_factor", "x"])
def test_sources_refuse_an_unknown_option(tmp_path, key):
    """A key that is no option of a unit raises."""
    with pytest.raises(FlexConfigError, match="not an option"):
        emit_quietly(_solar_site([0.0, 0.5, 1.0]), sources={key: "pv.json"})


@pytest.mark.unit
def test_config_dir_sorts_long_lists_into_the_layout(tmp_path):
    """Prices go to price/; fixed values stay in config.json; the folder rebuilds."""
    m = base_model(energy_prices={"electrical": [0.1 * USD_PER_KWH] * 3})
    m.p.battery = fo.BatteryModel(energy_capacity=10 * pyunits.kWh)
    for t, value in enumerate([1.0, 2.0, 0.5]):
        m.p.battery.power_charge[t].fix(value)
    config = tmp_path / "config"

    spec = emit_quietly(m, config_dir=config, inline_limit=2)

    price = elements(spec, "costing")["costing"].energy_prices["electrical"].value
    assert price.source == "price/costing.energy_prices.electrical.json.gz"
    assert (config / price.source).is_file()
    assert fixes(spec)[("fix", "p.battery.power_charge")].value == [1.0, 2.0, 0.5]
    dump_spec(spec, config)
    assert_models_equivalent(m, build_model(config))


@pytest.mark.unit
@pytest.mark.parametrize("other", ["data_dir", "relative_to"])
def test_config_dir_refuses_data_dir_and_relative_to(tmp_path, other):
    with pytest.raises(FlexConfigError, match="config_dir alone"):
        emit_quietly(base_model(), config_dir=tmp_path, **{other: tmp_path})


@pytest.mark.unit
def test_config_dir_writes_surrogate_data_to_its_own_folder(tmp_path):
    """Surrogate data goes to surrogate/, apart from sweep/ results."""
    m = base_model()
    m.p.pump = fo.Pump(property_package=m.properties)
    surrogate = MultilinearSurrogate(MultilinearSurrogate.make_spec(**SURROGATE_DATA))
    m.p.pump.swap_relation("power_electrical_relation", surrogate)
    config = tmp_path / "config"

    emit_quietly(m, config_dir=config, inline_limit=0)

    assert list((config / "surrogate").glob("p_pump_*.json.gz"))
    assert not (config / "sweep").exists()
