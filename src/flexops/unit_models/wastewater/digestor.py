"""Deprecated: moved to :mod:`flexops.unit_models.watertreatment.digester`."""

from flexops.unit_models._moved import reexport

reexport(
    globals(),
    "flexops.unit_models.watertreatment.digester",
    Digestor="Digester",
    DigestorData="DigesterData",
)
