"""Constants and closed-form relations of the aluminum reduction cell.

The physical constants carry Pyomo units, as in ``Electrolyzer``. The functions take
and return plain floats: compositions in wt.%, temperatures in K, resistances in
K/W, and other quantities in the units their arguments name.

``AluminumSmelter`` uses these to give its thermal parameters defaults that are
consistent with each other: the thermal resistances of the reference cell are the
ones that make its initial state a steady state, and that steady state needs the
liquidus temperature of the initial bath.

References:
    Shen et al., "Thermal-Mass Coupled Modeling and Optimal Scheduling of Aluminum
    Smelting Loads for Safe Demand Response Participation", *IEEE Trans. Smart
    Grid*, 2026, DOI 10.1109/TSG.2026.3736640 (Table II for the reference cell).
    The liquidus correlation is the expression in ``matlab/Setup_base.m``, lines
    223 to 227, of tag ``v1.1.0`` of the public reproduction repository,
    https://github.com/ruikelyu/thermal-mass-coupled-aluminum-smelting/blob/v1.1.0/matlab/Setup_base.m#L223-L227
    It has no LiF term. No other source is cited for it.
"""

from typing import NamedTuple

import pyomo.environ as pyo
from pyomo.environ import units as pyunits

# A plain float: Pyomo units do not handle the offset between degC and K in
# expressions, so the defaults convert with it by hand.
KELVIN_OFFSET = 273.15

# The values of the authors' reference code (``matlab/Setup_base.m``, lines 149
# to 152), not CODATA: Electrolyzer's 96485.33212 C/mol differs by 3.4e-6.
FARADAY = 96485.0 * pyunits.C / pyunits.mol
ELECTRONS_PER_ALUMINUM = 3
MOLAR_MASS_ALUMINUM = 26.98 * pyunits.g / pyunits.mol
MOLAR_MASS_ALUMINA = 101.96 * pyunits.g / pyunits.mol

# Bath composition of the reference cell, wt.% (paper Table II). LiF is part of the
# composition but does not enter the liquidus correlation.
REFERENCE_COMPOSITION_WT = {
    "al2o3": 3.0,
    "alf3": 11.0,
    "caf2": 6.0,
    "lif": 1.5,
    "mgf2": 1.0,
}

# The steady-state heat loss of the reference cell leaves through the top, the
# side ledge and the bottom in these shares. The split is a tuning choice of the
# authors' reference code and a modeling choice, not a measured value; the
# resistances of the paper's Table II follow from it.
HEAT_LOSS_SPLIT = {"top": 0.55, "side": 0.30, "bottom": 0.15}


def liquidus_temperature(al2o3_wt, alf3_wt, caf2_wt, mgf2_wt):
    """Liquidus temperature of the cryolite bath, in K.

    Args:
        al2o3_wt: Dissolved alumina, wt.%.
        alf3_wt: Excess aluminum fluoride, wt.%.
        caf2_wt: Calcium fluoride, wt.%.
        mgf2_wt: Magnesium fluoride, wt.%.

    Returns:
        The temperature below which the bath starts to freeze, K.
    """
    celsius = (
        1011
        + 0.5 * alf3_wt
        - 0.13 * alf3_wt**2.2
        - (3.45 * caf2_wt) / (1 + 0.0173 * caf2_wt)
        + 0.124 * caf2_wt * alf3_wt
        - 0.00542 * (caf2_wt * alf3_wt) ** 1.5
        - (7.93 * al2o3_wt)
        / (1 + 0.0936 * al2o3_wt - 0.0017 * al2o3_wt**2 - 0.0023 * alf3_wt * al2o3_wt)
        - 3.95 * mgf2_wt
    )
    return celsius + KELVIN_OFFSET


def reference_liquidus_temperature() -> float:
    """Liquidus temperature of the reference cell's bath, in K."""
    composition = REFERENCE_COMPOSITION_WT
    return liquidus_temperature(
        composition["al2o3"],
        composition["alf3"],
        composition["caf2"],
        composition["mgf2"],
    )


def cell_heat_loss(
    *,
    current_ka: float,
    emf_v: float,
    voltage_slope_v_per_ka: float,
    faradaic_efficiency: float,
    reaction_heat_kwh_per_kg: float,
) -> float:
    """Heat that one cell loses to its surroundings at steady state, in W.

    The electrical input ``(emf + slope * I) * I`` minus the heat the reduction
    reaction absorbs, which is proportional to the aluminum made (Faraday's law).

    Args:
        current_ka: Cell current, kA.
        emf_v: Back EMF of the cell voltage, V.
        voltage_slope_v_per_ka: Ohmic slope of the cell voltage, V/kA.
        faradaic_efficiency: Fraction of the charge that makes aluminum.
        reaction_heat_kwh_per_kg: Heat absorbed per kg of aluminum, kWh/kg.

    Returns:
        The heat loss, W.
    """
    current = current_ka * pyunits.kA
    voltage = (emf_v + voltage_slope_v_per_ka * current_ka) * pyunits.V
    aluminum = (
        faradaic_efficiency
        * current
        * MOLAR_MASS_ALUMINUM
        / (ELECTRONS_PER_ALUMINUM * FARADAY)
    )
    reaction = reaction_heat_kwh_per_kg * pyunits.kWh / pyunits.kg * aluminum
    input_w = pyunits.convert(voltage * current, pyunits.W)
    reaction_w = pyunits.convert(reaction, pyunits.W)
    return float(pyo.value(input_w - reaction_w))


class SteadyStateResistances(NamedTuple):
    """Thermal resistances that make a given operating point a steady state, K/W."""

    bath_gas: float
    bath_ledge: float
    metal_lining: float
    lining_ambient: float
    ledge_intercept: float


def steady_state_resistances(
    *,
    heat_loss_w: float,
    bath_temperature: float,
    gas_temperature: float,
    ambient_temperature: float,
    lining_temperature: float,
    liquidus_temperature: float,
    ledge_thickness: float,
    ledge_slope: float,
) -> SteadyStateResistances:
    """Resistances for which the heat that the bath loses balances ``heat_loss_w``.

    The loss, the electrical input minus the reaction heat of one cell, leaves in
    the shares of :data:`HEAT_LOSS_SPLIT`. Each resistance is the temperature drop
    along its path over its share of the loss. The ledge-to-ambient resistance
    ``R(L) = ledge_slope * L + ledge_intercept`` is split so that the ledge at
    ``ledge_thickness`` carries the side share at its liquidus temperature.

    Args:
        heat_loss_w: Heat lost by one cell at the operating point, W.
        bath_temperature: Bath temperature at the operating point, K.
        gas_temperature: Gas temperature above the bath, K.
        ambient_temperature: Ambient temperature, K.
        lining_temperature: Lining temperature at the operating point, K.
        liquidus_temperature: Liquidus temperature at the operating point, K.
        ledge_thickness: Ledge thickness at the operating point, m.
        ledge_slope: Slope of the ledge-to-ambient resistance in the thickness,
            K/(W m).

    Returns:
        The five resistances.
    """
    top = HEAT_LOSS_SPLIT["top"] * heat_loss_w
    side = HEAT_LOSS_SPLIT["side"] * heat_loss_w
    bottom = HEAT_LOSS_SPLIT["bottom"] * heat_loss_w
    return SteadyStateResistances(
        bath_gas=(bath_temperature - gas_temperature) / top,
        bath_ledge=(bath_temperature - liquidus_temperature) / side,
        metal_lining=(bath_temperature - lining_temperature) / bottom,
        lining_ambient=(lining_temperature - ambient_temperature) / bottom,
        ledge_intercept=(liquidus_temperature - ambient_temperature) / side
        - ledge_slope * ledge_thickness,
    )
