"""Physical constants shared by unit models, carrying Pyomo units."""

from pyomo.environ import units as pyunits

KELVIN_OFFSET = 273.15  # Pyomo units don't change degC and K in expressions.

FARADAY = 96485.33212 * pyunits.C / pyunits.mol

# Metals
ELECTRONS_PER_ALUMINUM = 3
MOLAR_MASS_ALUMINUM = 26.98 * pyunits.g / pyunits.mol
MOLAR_MASS_ALUMINA = 101.96 * pyunits.g / pyunits.mol
