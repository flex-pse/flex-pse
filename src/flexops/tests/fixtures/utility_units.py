"""Small units that draw or supply a utility, and helpers that wire them to the grid."""

import pyomo.environ as pyo
from idaes.core import declare_process_block_class
from pyomo.common.config import ConfigValue
from pyomo.environ import units as pyunits

from flexcore import nomenclature as nm
from flexops.core.ops_block import OpsBlockData
from flexops.core.resources import Resource, connect_utilities
from flexops.properties import SimpleResource
from flexops.unit_models import GasConnection, GridConnection


@declare_process_block_class("Load")
class LoadData(OpsBlockData):
    """A unit drawing a fixed electrical power, like a blower or a pump."""

    CONFIG = OpsBlockData.CONFIG()
    CONFIG.declare("kw", ConfigValue(default=0.0, description="Fixed draw, kW."))

    def build(self) -> None:
        super().build()
        tb = self._find_time_block()
        self.power_electrical = pyo.Var(tb.time_index, units=pyunits.kW)
        self.power_electrical.fix(self.config.kw)
        self.register_power(self.power_electrical)


@declare_process_block_class("Generator")
class GeneratorData(OpsBlockData):
    """An on-site generator, like a CHP: draws a negative power up to a capacity."""

    supplies_power = True
    CONFIG = OpsBlockData.CONFIG()
    CONFIG.declare("kw", ConfigValue(default=0.0, description="Capacity, kW."))

    def build(self) -> None:
        super().build()
        tb = self._find_time_block()
        self.power_electrical = pyo.Var(
            tb.time_index, bounds=(-self.config.kw, 0.0), units=pyunits.kW
        )
        self.register_power(self.power_electrical)


@declare_process_block_class("GasBurner")
class GasBurnerData(OpsBlockData):
    """A minimal unit that burns one named fuel."""

    CONFIG = OpsBlockData.CONFIG()
    CONFIG.declare(
        "fuel_name",
        ConfigValue(default="natural_gas", domain=str, description="Fuel name."),
    )

    def build(self) -> None:
        super().build()
        tb = self._find_time_block()
        usage = pyo.Var(
            tb.time_index,
            initialize=0.0,
            units=pyunits.m**3 / pyunits.hr,
            doc="Fuel usage flow.",
        )
        self.add_component(f"{nm.FUEL_USAGE}_{self.config.fuel_name}", usage)
        self.register_fuel_usage(usage, fuel_name=self.config.fuel_name)


# ``declare_process_block_class`` injects the constructible wrappers at runtime;
# bind the names so static tools resolve them.
Load = globals()["Load"]
Generator = globals()["Generator"]
GasBurner = globals()["GasBurner"]


def utility_package(model, name: str):
    """Return the model's ``SimpleResource`` for a utility, built on first use."""
    key = f"{name}_utility"
    if model.component(key) is None:
        units = nm.UTILITY_CARRIERS[nm.UtilityCarrier(name)][1]
        model.add_component(key, SimpleResource(resource=name, units=units))
    return model.component(key)


def add_grid(plant, *, fuels=(), expand=True, **limits):
    """Connect every unit on ``plant`` to the grid, and to a gas main per fuel.

    Adds an electricity resource and a ``GridConnection`` with ``limits``, and for
    each name in ``fuels`` a fuel resource and a ``GasConnection``, then connects
    every unit's utility ports and, with ``expand``, expands the model's arcs.
    Call it once every unit is on the plant.

    Returns:
        The ``GridConnection``.
    """
    model = plant.model()
    for name in (nm.UtilityCarrier.ELECTRICITY.value, *fuels):
        plant.add_component(
            name, Resource(property_package=utility_package(model, name))
        )
        if name != nm.UtilityCarrier.ELECTRICITY.value:
            plant.add_component(f"{name}_main", GasConnection(fuel=name))
    plant.grid = GridConnection(**limits)
    connect_utilities(plant)
    if expand:
        pyo.TransformationFactory("network.expand_arcs").apply_to(model)
    return plant.grid


def grid_elements(plant: str, *, fuels=()):
    """Return the spec elements that wire ``plant`` to the grid (and gas mains).

    Pass ``plant=""`` for units on the model, in no plant.

    An electricity resource and ``GridConnection``, and per fuel a resource and
    ``GasConnection``. Units connect to them by default.
    """
    elements = []
    prefix = f"{plant}." if plant else ""
    for name in ("electricity", *fuels):
        package = f"{prefix.replace('.', '_')}{name}_utility"
        elements.append(
            {
                "kind": "property_package",
                "name": package,
                "property_class": "SimpleResource",
                "options": {
                    "resource": name,
                    "units": nm.UTILITY_CARRIERS[nm.UtilityCarrier(name)][1],
                },
            }
        )
        elements.append(
            {
                "kind": "resource",
                "name": f"{prefix}{name}",
                "property_package": package,
            }
        )
        if name != "electricity":
            elements.append(
                {
                    "kind": "unit",
                    "name": f"{prefix}{name}_main",
                    "unit_model_class": "GasConnection",
                    "property_package": None,
                    "costing_package": None,
                    "construction_options": {"fuel": name},
                }
            )
    elements.append(
        {
            "kind": "unit",
            "name": f"{prefix}grid",
            "unit_model_class": "GridConnection",
            "property_package": None,
            "costing_package": None,
        }
    )
    return elements
