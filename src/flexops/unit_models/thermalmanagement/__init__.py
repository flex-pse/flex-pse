"""Thermal-management unit models: space cooling and chiller plants.

A chiller plant has no class of its own: build it as ``SpaceCooling(cop=5.0)``.
"""

from flexops.unit_models.thermalmanagement.space_cooling import SpaceCooling

__all__ = ["SpaceCooling"]
