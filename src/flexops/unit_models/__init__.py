"""Physical unit-model library.

``__all__`` is the unit-model registry ``UnitConfig.unit_model_class`` resolves
against, so it lists **only** constructible unit models; the enum-typed config
vocabularies live on their own modules and on the top-level ``flexops``.
"""

from flexops.unit_models.base import DIDOBlock, SIDOBlock, SISOBlock
from flexops.unit_models.base.constant_intensity import ConstantEnergyIntensityModel
from flexops.unit_models.base.exchanger import Exchanger
from flexops.unit_models.base.feed import Feed
from flexops.unit_models.base.mixer import Mixer
from flexops.unit_models.base.product import Product
from flexops.unit_models.base.splitter import Splitter
from flexops.unit_models.datacenter import Server
from flexops.unit_models.general.ancillary_load import AncillaryLoad
from flexops.unit_models.general.battery import BatteryModel
from flexops.unit_models.general.pump import Pump
from flexops.unit_models.general.tank import Tank
from flexops.unit_models.general.utility_connection import (
    GasConnection,
    GridConnection,
    UtilityConnectionData,
)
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

__all__ = [
    "AluminumSmelter",
    "AncillaryLoad",
    "BatteryModel",
    "Boiler",
    "CO2Electrolyzer",
    "Combustor",
    "ConstantEnergyIntensityModel",
    "DIDOBlock",
    "Digester",
    "Electrolyzer",
    "Exchanger",
    "Feed",
    "GenericRenewables",
    "GasConnection",
    "GridConnection",
    "UtilityConnectionData",
    "Mixer",
    "Product",
    "Pump",
    "ReverseOsmosis",
    "SIDOBlock",
    "SISOBlock",
    "Server",
    "SpaceCooling",
    "Splitter",
    "Tank",
    "WaterElectrolyzer",
]

#: Renamed classes still reachable under their old name for one release. A
#: saved spec naming ``"Digestor"`` still builds, and is emitted as ``"Digester"``.
_RENAMED = {"Digestor": "Digester"}


def __getattr__(name: str):
    """Resolve a renamed unit-model class, with a ``DeprecationWarning``."""
    if name in _RENAMED:
        import warnings

        new = _RENAMED[name]
        warnings.warn(
            f"flexops.unit_models.{name} is renamed {new}; the old name will be "
            "removed in the next release.",
            DeprecationWarning,
            stacklevel=2,
        )
        return globals()[new]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
