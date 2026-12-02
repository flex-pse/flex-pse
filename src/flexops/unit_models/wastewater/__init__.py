"""Deprecated: the digester moved to :mod:`flexops.unit_models.watertreatment`."""

import warnings

warnings.warn(
    "flexops.unit_models.wastewater moved to flexops.unit_models.watertreatment, "
    "and Digestor is now Digester; import Digester from flexops.unit_models. The "
    "old path will be removed in the next release.",
    DeprecationWarning,
    stacklevel=2,
)

from flexops.unit_models.watertreatment.digester import (  # noqa: E402
    Digester as Digestor,
)

__all__ = ["Digestor"]
