"""Deprecated: the storage units moved to :mod:`flexops.unit_models.general`."""

import warnings

warnings.warn(
    "flexops.unit_models.storage moved to flexops.unit_models.general; import "
    "BatteryModel and Tank from flexops.unit_models. The old path will be removed "
    "in the next release.",
    DeprecationWarning,
    stacklevel=2,
)

from flexops.unit_models.general.battery import BatteryModel  # noqa: E402
from flexops.unit_models.general.tank import Tank  # noqa: E402

__all__ = ["BatteryModel", "Tank"]
