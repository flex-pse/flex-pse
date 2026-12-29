"""FlexOps: the flex-pse unit-model and plant-composition library."""

from importlib.metadata import version as _dist_version

from flexcore.nomenclature import PowerKind
from flexops.core.build import build_model
from flexops.core.connect import FlexPort, connect
from flexops.core.emit import emit_model
from flexops.core.extensions import extension
from flexops.core.fixing import FixReport, FixViolation
from flexops.core.network_block import NetworkBlock
from flexops.core.plant_block import PlantBlock
from flexops.core.registration import BoundaryKind, RelaxDirection
from flexops.core.resources import (
    Resource,
    add_task_ports,
    connect_utilities,
    direct_arcs,
    group_tasks,
    resource_graph,
    task_problems,
    validate_rtn,
    verify_resources,
)
from flexops.core.stages import apply_spec
from flexops.core.task_block import Task
from flexops.core.time_block import TimeBlock
from flexops.costing import FlexCosting
from flexops.properties.simple_aqueous import SimpleAqueousFlow
from flexops.properties.simple_gas import SimpleGasFlow
from flexops.properties.simple_resource import SimpleResource
from flexops.unit_models import (
    AluminumSmelter,
    AncillaryLoad,
    BatteryModel,
    Boiler,
    CO2Electrolyzer,
    Combustor,
    ConstantEnergyIntensityModel,
    DIDOBlock,
    Digester,
    Electrolyzer,
    Exchanger,
    Feed,
    GasConnection,
    GenericRenewables,
    GridConnection,
    Mixer,
    Product,
    Pump,
    ReverseOsmosis,
    Server,
    SIDOBlock,
    SISOBlock,
    SpaceCooling,
    Splitter,
    Tank,
    WaterElectrolyzer,
)
from flexops.unit_models.base.mixer import MixerTemperatureRule
from flexops.unit_models.metals import SmelterFidelity
from flexops.unit_models.powergeneration.boiler import BoilerType
from flexops.unit_models.powergeneration.combustor import CombustorPowerRelation
from flexops.unit_models.watertreatment.electrolyzer import (
    ElectrolyzerTechnology,
    ProductPhase,
)

__version__ = _dist_version("flex-pse")

__all__ = [
    "AluminumSmelter",
    "AncillaryLoad",
    "BatteryModel",
    "Boiler",
    "BoilerType",
    "BoundaryKind",
    "CO2Electrolyzer",
    "Combustor",
    "CombustorPowerRelation",
    "ConstantEnergyIntensityModel",
    "DIDOBlock",
    "Digester",
    "Electrolyzer",
    "ElectrolyzerTechnology",
    "Exchanger",
    "Feed",
    "FixReport",
    "FixViolation",
    "FlexCosting",
    "FlexPort",
    "GenericRenewables",
    "GasConnection",
    "GridConnection",
    "Mixer",
    "MixerTemperatureRule",
    "NetworkBlock",
    "PlantBlock",
    "Resource",
    "add_task_ports",
    "Task",
    "resource_graph",
    "task_problems",
    "validate_rtn",
    "verify_resources",
    "connect",
    "connect_utilities",
    "direct_arcs",
    "group_tasks",
    "PowerKind",
    "Product",
    "ProductPhase",
    "Pump",
    "RelaxDirection",
    "ReverseOsmosis",
    "SIDOBlock",
    "SISOBlock",
    "Server",
    "SpaceCooling",
    "SimpleAqueousFlow",
    "SimpleGasFlow",
    "SmelterFidelity",
    "SimpleResource",
    "Splitter",
    "Tank",
    "TimeBlock",
    "WaterElectrolyzer",
    "__version__",
    "apply_spec",
    "build_model",
    "emit_model",
    "extension",
]


def __getattr__(name: str):
    """Resolve a renamed unit-model class (``Digestor``) through ``unit_models``."""
    from flexops import unit_models

    if name in unit_models._RENAMED:
        import warnings

        new = unit_models._RENAMED[name]
        warnings.warn(
            f"flexops.{name} is renamed {new}; the old name will be removed in "
            "the next release.",
            DeprecationWarning,
            stacklevel=2,
        )
        return getattr(unit_models, new)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
