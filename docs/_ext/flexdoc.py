"""Sphinx directives that generate unit-model reference tables from built models.

Two directives:

``.. flexops-unit-tables:: <dotted class path>``
    Builds the named unit-model class on a throwaway model and renders three
    tables (Variables, Constraints, Degrees of Freedom) straight from its
    registered IO and built Pyomo components, so a reference page can never
    drift from the code it describes.

``.. flexops-config-table:: <dotted pydantic model path>``
    Renders a pydantic model's fields (name, type, default, description) as
    one table.

It also hooks ``autodoc-process-docstring`` so an IDAES process block's page
(and its autosummary row) leads with the unit's own docstring, from its
``*Data`` class, and folds IDAES's generated constructor text into a dropdown.

:func:`collect_unit_tables` and :func:`collect_config_table` are plain
functions with no Sphinx dependency, so the unit test in
``src/flexops/tests/docs/test_flexdoc_tables.py`` calls them directly.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

import pyomo.environ as pyo
from docutils import nodes
from docutils.parsers.rst import Directive
from docutils.statemachine import StringList
from pyomo.environ import units as pyunits

from flexcore.config.schema import UnitCommitmentConfig
from flexops.properties.simple_aqueous import SimpleAqueousFlow
from flexops.properties.simple_gas import SimpleGasFlow
from flexops.testing import dummy_gas_time_block, dummy_time_block
from flexops.unit_models.base.constant_intensity import ConstantEnergyIntensityModel
from flexops.unit_models.base.dido import DIDOBlock
from flexops.unit_models.base.exchanger import Exchanger
from flexops.unit_models.base.feed import Feed
from flexops.unit_models.base.mixer import Mixer
from flexops.unit_models.base.product import Product
from flexops.unit_models.base.sido import SIDOBlock
from flexops.unit_models.base.siso import SISOBlock
from flexops.unit_models.base.splitter import Splitter
from flexops.unit_models.datacenter import Server
from flexops.unit_models.general.battery import BatteryModel
from flexops.unit_models.general.pump import Pump
from flexops.unit_models.general.tank import Tank
from flexops.unit_models.metals.aluminum_smelter import AluminumSmelter
from flexops.unit_models.powergeneration.boiler import Boiler
from flexops.unit_models.powergeneration.combustor import Combustor
from flexops.unit_models.powergeneration.generic_renewables import GenericRenewables
from flexops.unit_models.thermalmanagement import SpaceCooling
from flexops.unit_models.watertreatment.digester import Digester
from flexops.unit_models.watertreatment.electrolyzer import (
    CO2Electrolyzer,
    Electrolyzer,
    WaterElectrolyzer,
)
from flexops.unit_models.watertreatment.reverseosmosis import ReverseOsmosis


def _build_siso():
    m = dummy_time_block(3)
    m.unit = SISOBlock(property_package=m.properties)
    return m, m.unit


def _build_sido():
    m = dummy_time_block(3)
    m.unit = SIDOBlock(property_package=m.properties)
    return m, m.unit


def _build_dido():
    m = dummy_time_block(3)
    m.unit = DIDOBlock(property_package=m.properties)
    return m, m.unit


def _build_pump():
    m = dummy_time_block(3)
    m.unit = Pump(property_package=m.properties)
    return m, m.unit


def _build_tank():
    m = dummy_time_block(3)
    m.unit = Tank(property_package=m.properties)
    return m, m.unit


def _build_battery():
    m = dummy_time_block(3)
    m.unit = BatteryModel(
        energy_capacity=10 * pyunits.kWh,
        unit_commitment=UnitCommitmentConfig(status=False),
    )
    return m, m.unit


def _build_exchanger():
    m = dummy_time_block(3)
    m.unit = Exchanger(property_package=m.properties)
    return m, m.unit


def _build_reverseosmosis():
    m = dummy_time_block(3)
    m.unit = ReverseOsmosis(property_package=m.properties)
    return m, m.unit


def _build_constant_energy_intensity():
    m = dummy_time_block(3)
    m.unit = ConstantEnergyIntensityModel(property_package=m.properties)
    return m, m.unit


def _build_feed():
    m = dummy_time_block(3)
    m.unit = Feed(property_package=m.properties, outlet_names=("a",))
    return m, m.unit


def _build_product():
    m = dummy_time_block(3)
    m.unit = Product(property_package=m.properties, inlet_names=("a",))
    return m, m.unit


def _build_mixer():
    m = dummy_time_block(3)
    m.unit = Mixer(property_package=m.properties, inlet_names=("a", "b"))
    return m, m.unit


def _build_splitter():
    m = dummy_time_block(3)
    m.unit = Splitter(property_package=m.properties, outlet_names=("a", "b"))
    return m, m.unit


def _build_combustor():
    m = dummy_gas_time_block(3)
    m.unit = Combustor(property_package=m.properties, inlet_names=("fuel",))
    return m, m.unit


def _build_boiler():
    m = dummy_gas_time_block(3)
    m._water_pkg = SimpleAqueousFlow()
    m.unit = Boiler(
        feedwater_property_package=m._water_pkg,
        steam_property_package=m.properties,
        utility_fuel_source="natural_gas",
        heating_values={"natural_gas": 10.5 * pyunits.kWh / pyunits.m**3},
        unit_commitment=UnitCommitmentConfig(status=False),
    )
    return m, m.unit


def _build_generic_renewables():
    m = dummy_time_block(3)
    m.unit = GenericRenewables(
        capacity=10 * pyunits.kW, capacity_factor=[0.2, 0.5, 0.8]
    )
    return m, m.unit


def _build_digester():
    m = dummy_time_block(3)
    m._biogas_pkg = SimpleGasFlow()
    m._sludge_pkg = SimpleAqueousFlow()
    m.unit = Digester(
        inlet_packages={"feed": m.properties},
        biogas_property_package=m._biogas_pkg,
        sludge_property_package=m._sludge_pkg,
    )
    return m, m.unit


def _build_server():
    m = dummy_time_block(3)
    m.unit = Server(
        utilization=[0.5, 0.6, 0.7],
        idle_power=4 * pyunits.kW,
        peak_power=12 * pyunits.kW,
        fan_rated_power=0.3 * pyunits.kW,
        rated_airflow=1.0 * pyunits.kg / pyunits.s,
        airflow=[0.9, 0.9, 0.9],
    )
    return m, m.unit


def _build_cooling(cls):
    m = dummy_time_block(3)
    m.unit = cls()
    return m, m.unit


def _build_aluminum_smelter():
    m = dummy_time_block(3)
    m.etp = AluminumSmelter()
    m.linear = AluminumSmelter(fidelity="linear")
    return m, (m.etp, m.linear)


def _build_electrolyzer(cls):
    m = dummy_time_block(3)
    m._gas_pkg = SimpleGasFlow()
    m.unit = cls(liquid_property_package=m.properties, gas_property_package=m._gas_pkg)
    return m, m.unit


_BUILDERS: dict[type, Callable[[], tuple[Any, Any]]] = {
    SISOBlock: _build_siso,
    SIDOBlock: _build_sido,
    DIDOBlock: _build_dido,
    Pump: _build_pump,
    Tank: _build_tank,
    BatteryModel: _build_battery,
    Exchanger: _build_exchanger,
    ReverseOsmosis: _build_reverseosmosis,
    ConstantEnergyIntensityModel: _build_constant_energy_intensity,
    Feed: _build_feed,
    Product: _build_product,
    Mixer: _build_mixer,
    Splitter: _build_splitter,
    Combustor: _build_combustor,
    Boiler: _build_boiler,
    GenericRenewables: _build_generic_renewables,
    Digester: _build_digester,
    Electrolyzer: lambda: _build_electrolyzer(Electrolyzer),
    WaterElectrolyzer: lambda: _build_electrolyzer(WaterElectrolyzer),
    CO2Electrolyzer: lambda: _build_electrolyzer(CO2Electrolyzer),
    AluminumSmelter: _build_aluminum_smelter,
    Server: _build_server,
    SpaceCooling: lambda: _build_cooling(SpaceCooling),
}


def _import_object(dotted_path: str) -> Any:
    """Import an object from its dotted ``module.attribute`` path.

    Args:
        dotted_path: e.g. ``"flexops.unit_models.general.pump.Pump"``.

    Returns:
        The imported object.

    Raises:
        ImportError: If the module or the attribute does not exist.
    """
    module_path, _, name = dotted_path.rpartition(".")
    if not module_path:
        raise ImportError(f"{dotted_path!r} is not a dotted module.attribute path")
    module = importlib.import_module(module_path)
    try:
        return getattr(module, name)
    except AttributeError as exc:
        raise ImportError(f"{module_path!r} has no attribute {name!r}") from exc


def collect_unit_tables(cls: type) -> dict[str, list[list[str]]]:
    """Build ``cls`` and read back its Variables/Constraints/DoF tables.

    Constructs ``cls`` via its entry in the module-level builder registry (a
    throwaway model on :func:`flexops.testing.dummy_time_block`, mirroring
    what a unit's own ``UnitModelTestHarness.configure`` builds), then reads
    the tables straight from the built unit's ``_io_registry`` and its Pyomo
    ``Constraint`` components -- the same live objects the docs directive
    renders.

    Args:
        cls: The unit-model class, e.g.
            :class:`~flexops.unit_models.general.pump.Pump`.

    Returns:
        A dict with keys ``"variables"``, ``"constraints"``, ``"dof"``, each a
        list of rows (a header row, then one row per component).

    Raises:
        KeyError: If ``cls`` has no registered builder.
        ValueError: If a registered IO variable has no ``doc=`` string, or a
            table would otherwise render empty.
    """
    builder = _BUILDERS.get(cls)
    if builder is None:
        raise KeyError(
            f"no flexdoc builder registered for "
            f"{cls.__module__}.{cls.__qualname__}; add one to "
            "docs/_ext/flexdoc.py's _BUILDERS"
        )
    _model, built = builder()
    # A builder may return several units (one per fidelity or mode) so that the
    # tables show every component; a row that repeats is listed once.
    units = built if isinstance(built, (tuple, list)) else (built,)

    variable_rows = [["Name", "Index", "Units", "Role", "Description"]]
    dof_rows = [["Name", "Units", "Description"]]
    constraint_rows = [["Name", "Description"]]
    seen_variables: set[tuple[str, str]] = set()
    seen_constraints: set[tuple[str, str]] = set()
    for unit in units:
        for record in unit._io_registry.io_variables:
            if not record.var.doc:
                raise ValueError(
                    f"registered IO variable {record.name!r} on "
                    f"{cls.__module__}.{cls.__qualname__} has no doc= string"
                )
            if (record.name, record.var.doc) in seen_variables:
                continue
            seen_variables.add((record.name, record.var.doc))
            index = "time" if record.time_indexed else "scalar"
            variable_rows.append(
                [record.name, index, record.units, record.role, record.var.doc]
            )
            if record.role == "input":
                dof_rows.append([record.name, record.units, record.var.doc])

        for constraint in unit.component_objects(pyo.Constraint, descend_into=True):
            key = (constraint.local_name, constraint.doc or "")
            if key not in seen_constraints:
                seen_constraints.add(key)
                constraint_rows.append([constraint.local_name, constraint.doc or ""])

    if len(variable_rows) == 1 or len(constraint_rows) == 1:
        raise ValueError(
            f"{cls.__module__}.{cls.__qualname__} rendered an empty "
            "Variables or Constraints table -- a unit with no registered IO "
            "or no built constraints is a construction bug, not real output"
        )

    return {
        "variables": variable_rows,
        "constraints": constraint_rows,
        "dof": dof_rows,
    }


def collect_config_table(cls: type) -> list[list[str]]:
    """Render a pydantic model's fields as one table.

    Args:
        cls: A pydantic ``BaseModel`` subclass, e.g.
            :class:`~flexcore.config.spec.FlowsheetSpec`.

    Returns:
        A list of rows (a header row, then one row per field): name, type,
        default, description.
    """
    rows = [["Field", "Type", "Default", "Description"]]
    for name, info in cls.model_fields.items():
        default = "required" if info.is_required() else repr(info.default)
        annotation = getattr(info.annotation, "__name__", str(info.annotation))
        rows.append([name, annotation, default, info.description or ""])
    return rows


def _rows_to_list_table(title: str, rows: list[list[str]]) -> list[str]:
    """Render ``rows`` (a header row + data rows) as RST ``list-table`` lines."""
    lines = [f".. rubric:: {title}", ""] if title else []
    if len(rows) == 1:
        # A header with no data rows is legitimate (e.g. a unit with no inputs).
        return [*lines, "None.", ""]
    lines += [
        ".. list-table::",
        "   :header-rows: 1",
        "",
    ]
    for row in rows:
        lines.append(f"   * - {row[0]}")
        for cell in row[1:]:
            lines.append(f"     - {cell}")
    lines.append("")
    return lines


class FlexopsUnitTables(Directive):
    """``.. flexops-unit-tables:: <dotted class path>``."""

    required_arguments = 1
    has_content = False

    def run(self) -> list[nodes.Node]:
        cls = _import_object(self.arguments[0])
        tables = collect_unit_tables(cls)

        lines: list[str] = []
        lines += _rows_to_list_table("Variables", tables["variables"])
        lines += _rows_to_list_table("Constraints", tables["constraints"])
        lines += _rows_to_list_table("Degrees of Freedom", tables["dof"])

        node = nodes.section()
        node.document = self.state.document
        view = StringList(lines, source=self.arguments[0])
        self.state.nested_parse(view, self.content_offset, node)
        return node.children


class FlexopsConfigTable(Directive):
    """``.. flexops-config-table:: <dotted pydantic model path>``."""

    required_arguments = 1
    has_content = False

    def run(self) -> list[nodes.Node]:
        cls = _import_object(self.arguments[0])
        rows = collect_config_table(cls)

        lines = _rows_to_list_table("", rows)
        node = nodes.section()
        node.document = self.state.document
        view = StringList(lines, source=self.arguments[0])
        self.state.nested_parse(view, self.content_offset, node)
        return node.children


def _lead_with_own_docstring(app, what, name, obj, options, lines) -> None:
    """Put a process block's own docstring first and fold the IDAES text away.

    ``declare_process_block_class`` gives the wrapper class a generated
    docstring (``rule``, ``concrete``, ``ctype``, the config args), so the
    unit's description on its ``*Data`` class never reached its page or its
    autosummary summary.
    """
    data_cls = getattr(obj, "_ComponentDataClass", None) if what == "class" else None
    if data_cls is None or not data_cls.__doc__:
        return
    # Imported here: the table functions above are tested without Sphinx installed.
    from sphinx.ext.napoleon.docstring import GoogleDocstring
    from sphinx.util.docstrings import prepare_docstring

    # Runs after napoleon (priority 600), so convert the Data docstring here.
    own = GoogleDocstring(
        prepare_docstring(data_cls.__doc__), app.config, app, what, name, obj, options
    ).lines()
    generic = [f"   {line}" if line else "" for line in lines]
    lines[:] = [
        *own,
        "",
        ".. dropdown:: Constructor arguments and config options",
        "",
        *generic,
    ]


def setup(app) -> dict[str, bool]:
    """Register the directives and the process-block docstring hook."""
    app.add_directive("flexops-unit-tables", FlexopsUnitTables)
    app.add_directive("flexops-config-table", FlexopsConfigTable)
    app.connect("autodoc-process-docstring", _lead_with_own_docstring, priority=600)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
