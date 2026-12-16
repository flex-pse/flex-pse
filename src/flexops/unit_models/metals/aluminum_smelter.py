"""AluminumSmelter: a potline of aluminum reduction cells (Hall-Heroult).

The unit has no fluid ports and no property package: a smelter is an energy
load whose lever is the cell current ``current[t]`` (kA, the same in every cell
of the series circuit). Power, aluminum, alumina use and the bath temperature
follow from it. States are per cell; ``power_electrical``, ``alumina_feed`` and
``production_aluminum`` are for the whole potline (``n_cells`` cells).

Fidelity (``fidelity=``):

* ``etp`` (default): equivalent thermal parameters, a one-node bath energy balance
  with heat loss through the top, side and bottom at a fixed bath mass and ledge.
  Linear in the variables (LP).
* ``linear``: a screening baseline. The bath temperature moves with the change in
  power, with no heat loss. Linear in the variables (LP). It is not credible for
  scheduling: replayed in the paper's reference model, its schedules fall up to
  27 K below 950 degC, which the paper's audit counts as a freeze-out (see the
  model page).

Both are linear programs with the process parameters fixed and the registered
relations unswapped. The unit enforces bounds on the bath temperature and on the
current as variable bounds. The temperature bounds are the model's, not a
certificate of a safe cell: neither fidelity tracks the superheat or the ledge.
The unit does not limit how fast the current may change; add that with the ramp
logic (``add_ramp_rate``) or a regulation rule at the plant level.

``etp`` is discretized by backward Euler against ``time_block.dt``, so it is
stable and consistent at any step. ``linear`` is a direct map from the change in
power to the change in temperature, with no time integration.

References:
    Shen et al., "Thermal-Mass Coupled Modeling and Optimal Scheduling of Aluminum
    Smelting Loads for Safe Demand Response Participation", *IEEE Trans. Smart
    Grid*, 2026, DOI 10.1109/TSG.2026.3736640. The equations and parameters of
    both fidelities are in ``docs/explanation/aluminum_smelter_model.md``.
    The liquidus correlation is the expression in ``matlab/Setup_base.m``, lines
    223 to 227, of tag ``v1.1.0`` of the public reproduction repository,
    https://github.com/ruikelyu/thermal-mass-coupled-aluminum-smelting/blob/v1.1.0/matlab/Setup_base.m#L223-L227
    It has no LiF term. No other source is cited for it.
"""

import enum
import math
import numbers
from typing import NamedTuple

import pyomo.environ as pyo
from idaes.core import declare_process_block_class
from pyomo.common.config import Bool, ConfigValue
from pyomo.environ import units as pyunits

from flexcore import nomenclature as nm
from flexcore.exceptions import FlexConfigError
from flexops.core.constants import (
    ELECTRONS_PER_ALUMINUM,
    FARADAY,
    KELVIN_OFFSET,
    MOLAR_MASS_ALUMINA,
    MOLAR_MASS_ALUMINUM,
)
from flexops.core.ops_block import OpsBlockData
from flexops.core.registration import BoundaryKind

K = KELVIN_OFFSET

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


# Reference cell: the potline of the paper's case study (Table II), also the
# default of every option below. The thermal resistances are not copied from the
# paper; they are the ones that make the reference cell's initial state a steady
# state (see ``steady_state_resistances``).
_RATED_CURRENT_KA = 500.0
_CELL_EMF_V = 2.16
_CELL_VOLTAGE_SLOPE_V_PER_KA = 3.58e-3
_FARADAIC_EFFICIENCY = 0.93
# Heat absorbed per kg of aluminum: reaction plus feed preheating, the two terms
# of paper eq. (24) as coded by the authors (1.126 + 5.474 kWh/kg).
_REACTION_HEAT_KWH_PER_KG = 6.6
_BATH_TEMPERATURE_C = 966.0
_LINING_TEMPERATURE_C = 680.0
_AMBIENT_TEMPERATURE_C = 30.0
_GAS_TEMPERATURE_C = 50.0
_LEDGE_THICKNESS_M = 0.09
# Side wall of the molten zone, 2 * (20 m + 4 m) * (0.20 m bath + 0.22 m metal).
_LEDGE_AREA_M2 = 2 * (20.0 + 4.0) * (0.20 + 0.22)
_LEDGE_SLOPE_K_PER_W_M = 1 / (1.5 * _LEDGE_AREA_M2)

_REFERENCE_RESISTANCES = steady_state_resistances(
    heat_loss_w=cell_heat_loss(
        current_ka=_RATED_CURRENT_KA,
        emf_v=_CELL_EMF_V,
        voltage_slope_v_per_ka=_CELL_VOLTAGE_SLOPE_V_PER_KA,
        faradaic_efficiency=_FARADAIC_EFFICIENCY,
        reaction_heat_kwh_per_kg=_REACTION_HEAT_KWH_PER_KG,
    ),
    bath_temperature=_BATH_TEMPERATURE_C + K,
    gas_temperature=_GAS_TEMPERATURE_C + K,
    ambient_temperature=_AMBIENT_TEMPERATURE_C + K,
    lining_temperature=_LINING_TEMPERATURE_C + K,
    liquidus_temperature=reference_liquidus_temperature(),
    ledge_thickness=_LEDGE_THICKNESS_M,
    ledge_slope=_LEDGE_SLOPE_K_PER_W_M,
)


class SmelterFidelity(enum.StrEnum):
    """Model fidelity of an :class:`AluminumSmelter`, simplest first."""

    LINEAR = "linear"
    ETP = "etp"


def _fidelity_domain(value):
    """ConfigValue domain: coerce to a :class:`SmelterFidelity`."""
    try:
        return SmelterFidelity(value)
    except ValueError as exc:
        allowed = ", ".join(repr(f.value) for f in SmelterFidelity)
        raise FlexConfigError(
            f"fidelity must be one of {allowed}, got {value!r}.",
            field="fidelity",
            value=value,
        ) from exc


def _bool_domain(field: str):
    """Return a domain for a boolean option that rejects anything else by name.

    Pyomo's ``Bool`` reads the strings "true" and "false" as booleans, where
    ``bool("false")`` would be True; a value it cannot read raises
    :class:`FlexConfigError` naming the field.
    """

    def domain(value):
        try:
            return Bool(value)
        except (TypeError, ValueError):
            raise FlexConfigError(
                f"{field} must be True or False, got {value!r}.",
                field=field,
                value=value,
            ) from None

    return domain


def _n_cells_domain(value):
    """ConfigValue domain: a positive integer number of cells."""
    if (
        isinstance(value, numbers.Integral)
        and not isinstance(value, bool)
        and value >= 1
    ):
        return int(value)
    raise FlexConfigError(
        f"n_cells must be a positive integer, got {value!r}.",
        field="n_cells",
        value=value,
    )


def _fraction_domain(field: str):
    """Return a domain for a positive float (a fraction of the rated current)."""

    def domain(value):
        if (
            isinstance(value, numbers.Real)
            and not isinstance(value, bool)
            and math.isfinite(value)
            and value > 0
        ):
            return float(value)
        raise FlexConfigError(
            f"{field} must be a positive number, got {value!r}.",
            field=field,
            value=value,
        )

    return domain


def _efficiency_domain(value):
    """ConfigValue domain: the Faradaic efficiency is a fraction in (0, 1]."""
    if (
        isinstance(value, numbers.Real)
        and not isinstance(value, bool)
        and 0 < value <= 1
    ):
        return float(value)
    raise FlexConfigError(
        f"faradaic_efficiency must be a number in (0, 1], got {value!r}.",
        field="faradaic_efficiency",
        value=value,
    )


def _describe(value) -> str:
    """A value for an error message: its magnitude and units, not its repr."""
    try:
        units = pyunits.get_units(value)
        return f"{pyo.value(value):g} {units if units is not None else '(no units)'}"
    except Exception:
        return repr(value)


def _quantity_domain(field: str, units, *, allow_negative: bool = False):
    """Return a domain for a quantity that converts to ``units``.

    The value is positive unless ``allow_negative`` is set, in which case any
    finite value is accepted. A bare number is rejected: the value must carry
    units, so that a kilowatt cannot be mistaken for a watt.
    """

    def domain(value):
        try:
            magnitude = float(pyo.value(pyunits.convert(value, units)))
        except Exception:
            magnitude = None
        valid = magnitude is not None and math.isfinite(magnitude)
        if valid and (allow_negative or magnitude > 0):
            return value
        kind = "finite" if allow_negative else "positive"
        raise FlexConfigError(
            f"{field} must be a {kind} quantity in units convertible to "
            f"{units}, such as 1.0 * {units!s}; got {_describe(value)}.",
            field=field,
            value=value,
        )

    return domain


def _quantity(config_value, units) -> float:
    """The magnitude of a validated config quantity in ``units``."""
    return float(pyo.value(pyunits.convert(config_value, units)))


def _declare_quantity(
    config,
    name: str,
    default,
    units,
    description: str,
    *,
    allow_negative: bool = False,
):
    """Declare a config option holding a quantity (positive unless told otherwise)."""
    config.declare(
        name,
        ConfigValue(
            default=default,
            domain=_quantity_domain(name, units, allow_negative=allow_negative),
            description=description,
        ),
    )


# Options that only one fidelity uses. A user who sets one for the other fidelity
# gets an error, as for Boiler and Combustor, instead of a silently ignored value.
_ETP_ONLY_OPTIONS = (
    "ambient_temperature",
    "gas_temperature",
    "initial_ledge_thickness",
    "reaction_heat",
    "bath_gas_resistance",
    "bath_ledge_resistance",
    "metal_lining_resistance",
    "lining_ambient_resistance",
    "ledge_resistance_intercept",
    "ledge_resistance_slope",
)
_LINEAR_ONLY_OPTIONS = ("linear_response_time", "initial_current")

# A configuration plausibility guard, not a physical claim: a molten cryolite bath
# is operated between about 900 and 1100 degC, so a temperature option outside this
# range is almost certainly a units slip (a delta_degC value read as kelvin, say),
# and the build rejects it. The bound is on
# the configured values, not on the Vars: a start measured on a real cell may lie
# outside the scheduling window and the controller must still re-solve from it.
_PLAUSIBLE_BATH_RANGE_K = (900.0 + K, 1100.0 + K)

# The regressable ledge intercept may not take the side resistance below this share
# of its value without the intercept.
_MIN_SIDE_SHARE = 0.01


def _declare_resistances(config) -> None:
    """Declare the five thermal-resistance options of the ETP model."""
    for name, value, description in (
        (
            "bath_gas_resistance",
            _REFERENCE_RESISTANCES.bath_gas,
            "Thermal resistance from the bath to the gas above it.",
        ),
        (
            "bath_ledge_resistance",
            _REFERENCE_RESISTANCES.bath_ledge,
            "Thermal resistance from the bath to the surface of the ledge.",
        ),
        (
            "metal_lining_resistance",
            _REFERENCE_RESISTANCES.metal_lining,
            "Thermal resistance from the metal pad to the bottom lining.",
        ),
        (
            "lining_ambient_resistance",
            _REFERENCE_RESISTANCES.lining_ambient,
            "Thermal resistance from the lining to the ambient.",
        ),
        (
            "ledge_resistance_intercept",
            _REFERENCE_RESISTANCES.ledge_intercept,
            "Intercept b of the ledge-to-ambient resistance k * L + b.",
        ),
    ):
        _declare_quantity(
            config,
            name,
            value * pyunits.K / pyunits.W,
            pyunits.K / pyunits.W,
            f"'etp' only: {description} The default makes the reference cell's "
            "initial state a steady state.",
            # R(L) = k * L + b only has to be positive at the ledge thickness, so
            # b itself may be negative (see _check_config).
            allow_negative=name == "ledge_resistance_intercept",
        )


@declare_process_block_class("AluminumSmelter")
class AluminumSmelterData(OpsBlockData):
    """A potline of aluminum reduction cells with bounds on its bath temperature.

    Config:
        ``fidelity`` (default ``"etp"``): ``"etp"`` or ``"linear"``, a screening
        baseline that is not credible for scheduling.
        ``fix_initial_state`` (default True), ``cyclic`` (default False): as for
        ``Tank`` and ``BatteryModel``. The start is ``initial_bath_temperature``
        and, for ``"linear"``, ``initial_current``. ``fix_initial_state=False``
        frees it (inside the model's bounds) so the unit can be used in a design
        study, and ``cyclic`` requires the final bath temperature to be at least
        the starting one.
        ``n_cells`` (default 1): identical cells in series. States are per cell;
        power and the boundary flows are for all cells.
        ``rated_current``, ``min_current_fraction``, ``max_current_fraction``:
        the current range, as bounds on ``current``.
        ``cell_emf``, ``cell_voltage_slope``: the cell voltage ``emf + slope * I``.
        ``faradaic_efficiency``: share of the charge that makes aluminum (what smelting
        calls the current efficiency).
        ``bath_mass``, ``bath_specific_heat``, ``metal_heat_capacity``: thermal
        mass of one cell.
        ``initial_bath_temperature``, ``min_bath_temperature``,
        ``max_bath_temperature``: the starting bath temperature and the model's
        bounds on ``bath_temperature``. They are not a safety certificate (no
        superheat or ledge is tracked).
        ``linear_response_time``, ``initial_current`` (``"linear"``): a modeling
        choice, and the current before step 0.
        ``ambient_temperature``, ``gas_temperature``, ``initial_ledge_thickness``,
        ``reaction_heat``, ``bath_gas_resistance``, ``bath_ledge_resistance``,
        ``metal_lining_resistance``, ``lining_ambient_resistance``,
        ``ledge_resistance_slope``, ``ledge_resistance_intercept`` (``"etp"``):
        the heat-loss network of the cell. An option that the chosen fidelity does
        not use raises ``FlexConfigError``.

    The unit never has a status. Its Taylor power law has a non-zero intercept,
    which ``CONTRIBUTING.md`` says to tie to a status, but a potline is not
    switched off in scheduling and ``current`` is bounded below by
    ``min_current_fraction * rated_current`` > 0, so the law is only evaluated
    where it is positive (the build rejects a range where it is not).
    ``allows_status_element = False`` refuses a spec ``status`` element.

    Defaults describe one reference cell of the paper's case study (500 kA, about
    2 MW; ``n_cells=1``, where the paper's potline has 280). Parameter estimation
    can regress the cell voltage law, the Faradaic efficiency and, in ETP, the top
    resistance, the ledge intercept (the side path) and the heat capacity: one
    parameter for each combination that the balance can identify.

    A fixed start (``initial_bath_temperature``) may lie outside the bath-temperature
    bounds, which are on the initial-state Var and ignored while it is fixed, but
    the model is feasible only if the window is reachable in the first step: with
    the defaults, about 3.2 K below the lower bound at a 15 min step and 12.9 K at
    1 h. Widen the bounds for the first steps otherwise.
    """

    allows_status_element = False

    CONFIG = OpsBlockData.CONFIG()
    CONFIG.declare(
        "fidelity",
        ConfigValue(
            default=SmelterFidelity.ETP,
            domain=_fidelity_domain,
            description="Model fidelity: 'etp' (one-node bath energy balance, the "
            "default) or 'linear' (a screening baseline whose bath temperature "
            "follows the change in power, with no heat loss).",
        ),
    )
    CONFIG.declare(
        "fix_initial_state",
        ConfigValue(
            default=True,
            domain=_bool_domain("fix_initial_state"),
            description="Fix the initial_bath_temperature Var (and, for 'linear', "
            "initial_current) and register it as rolling-horizon initial state; "
            "False leaves it free, so the solve chooses the start inside the "
            "model's bath-temperature and current bounds.",
        ),
    )
    CONFIG.declare(
        "cyclic",
        ConfigValue(
            default=False,
            domain=_bool_domain("cyclic"),
            description="Require the final bath temperature to be at least the "
            "starting bath temperature, initial_bath_temperature.",
        ),
    )
    CONFIG.declare(
        "n_cells",
        ConfigValue(
            default=1,
            domain=_n_cells_domain,
            description="Number of identical cells in the potline.",
        ),
    )
    _declare_quantity(
        CONFIG,
        "rated_current",
        _RATED_CURRENT_KA * pyunits.kA,
        pyunits.kA,
        "Rated cell current; the cell power law is expanded about it.",
    )
    CONFIG.declare(
        "min_current_fraction",
        ConfigValue(
            default=0.7,
            domain=_fraction_domain("min_current_fraction"),
            description="Lower bound of the cell current, as a fraction of the "
            "rated current.",
        ),
    )
    CONFIG.declare(
        "max_current_fraction",
        ConfigValue(
            default=1.1,
            domain=_fraction_domain("max_current_fraction"),
            description="Upper bound of the cell current, as a fraction of the "
            "rated current.",
        ),
    )
    _declare_quantity(
        CONFIG,
        "cell_emf",
        _CELL_EMF_V * pyunits.V,
        pyunits.V,
        "Back EMF of the cell voltage, V = emf + slope * I.",
    )
    _declare_quantity(
        CONFIG,
        "cell_voltage_slope",
        _CELL_VOLTAGE_SLOPE_V_PER_KA * pyunits.V / pyunits.kA,
        pyunits.V / pyunits.kA,
        "Ohmic slope of the cell voltage with the current, V per kA.",
    )
    CONFIG.declare(
        "faradaic_efficiency",
        ConfigValue(
            default=_FARADAIC_EFFICIENCY,
            domain=_efficiency_domain,
            description="Share of the charge that makes aluminum (Faraday's "
            "law); also sets the alumina fed and the reaction heat.",
        ),
    )
    _declare_quantity(
        CONFIG,
        "bath_mass",
        9324.0 * pyunits.kg,
        pyunits.kg,
        "Electrolyte mass in one cell.",
    )
    _declare_quantity(
        CONFIG,
        "bath_specific_heat",
        1200.0 * pyunits.J / pyunits.kg / pyunits.K,
        pyunits.J / pyunits.kg / pyunits.K,
        "Specific heat of the electrolyte.",
    )
    _declare_quantity(
        CONFIG,
        "metal_heat_capacity",
        4.4528e7 * pyunits.J / pyunits.K,
        pyunits.J / pyunits.K,
        "Heat capacity of the aluminum pad in one cell. The bath node lumps "
        "it with the electrolyte.",
    )
    _declare_quantity(
        CONFIG,
        "initial_bath_temperature",
        (_BATH_TEMPERATURE_C + K) * pyunits.K,
        pyunits.K,
        "Bath temperature before step 0 (the initial state).",
    )
    _declare_quantity(
        CONFIG,
        "min_bath_temperature",
        (950.0 + K) * pyunits.K,
        pyunits.K,
        "Lower bound of the bath temperature in the model. The default is the "
        "paper's baseline window, whose lower end is below the reference "
        "liquidus; the bounds do not certify a safe cell.",
    )
    _declare_quantity(
        CONFIG,
        "max_bath_temperature",
        (970.0 + K) * pyunits.K,
        pyunits.K,
        "Upper bound of the bath temperature in the model.",
    )
    _declare_quantity(
        CONFIG,
        "linear_response_time",
        1.0 * pyunits.hr,
        pyunits.hr,
        "'linear' only: the time over which a change in power acts on the bath. "
        "The temperature gain is this time over the heat capacity. The default "
        "of 1 h is a modeling choice, not a measured value.",
    )
    _declare_quantity(
        CONFIG,
        "initial_current",
        None,
        pyunits.kA,
        "'linear' only: the cell current before step 0, the initial state that the "
        "change in power at step 0 is taken from. None is the rated current.",
    )
    _declare_quantity(
        CONFIG,
        "ambient_temperature",
        (_AMBIENT_TEMPERATURE_C + K) * pyunits.K,
        pyunits.K,
        "'etp' only: ambient temperature outside the cell.",
    )
    _declare_quantity(
        CONFIG,
        "gas_temperature",
        (_GAS_TEMPERATURE_C + K) * pyunits.K,
        pyunits.K,
        "'etp' only: temperature of the gas above the bath.",
    )
    _declare_quantity(
        CONFIG,
        "initial_ledge_thickness",
        _LEDGE_THICKNESS_M * pyunits.m,
        pyunits.m,
        "'etp' only: the side-ledge thickness, held fixed.",
    )
    _declare_quantity(
        CONFIG,
        "reaction_heat",
        _REACTION_HEAT_KWH_PER_KG * pyunits.kWh / pyunits.kg,
        pyunits.kWh / pyunits.kg,
        "'etp' only: heat absorbed per kg of aluminum made, the reduction "
        "reaction plus the preheating of the feed.",
    )
    _declare_resistances(CONFIG)
    _declare_quantity(
        CONFIG,
        "ledge_resistance_slope",
        _LEDGE_SLOPE_K_PER_W_M * pyunits.K / pyunits.W / pyunits.m,
        pyunits.K / pyunits.W / pyunits.m,
        "'etp' only: slope k of the ledge-to-ambient resistance k * L + b in "
        "the ledge thickness L.",
    )

    # Pyomo skips an option's domain for None, so the build rejects None itself for
    # every option of this unit whose default is not None (initial_current is the
    # one that means "rated" when None).
    _OWN_OPTIONS = frozenset(set(CONFIG) - set(OpsBlockData.CONFIG()))
    _NONE_ALLOWED = frozenset({"initial_current"})

    # ------------------------------------------------------------------ build
    def build(self) -> None:
        """Build the parameters, the power and flow relations and the bath balance."""
        super().build()
        tb = self._find_time_block()
        self._check_config()

        self._build_electrical_parameters()
        self._build_power_and_flows(tb)
        self._build_bath_parameters(tb)
        self._declare_bath_temperature(tb)
        if self.config.fidelity is SmelterFidelity.LINEAR:
            self._build_linear(tb)
        else:
            self._build_etp_parameters()
            self._build_etp(tb)
        self._build_state_conditions(tb)

    def _check_config(self) -> None:
        """Reject option combinations the individual domains cannot see."""
        cfg = self.config
        for name in sorted(self._OWN_OPTIONS - self._NONE_ALLOWED):
            if cfg[name] is None:
                raise FlexConfigError(
                    f"{name} must not be None; leave it out to use its default.",
                    field=name,
                    value=None,
                )
        self._check_options_for_fidelity()
        if cfg.min_current_fraction >= cfg.max_current_fraction:
            user_set = {v.name() for v in cfg.user_values()}
            blamed = (
                "max_current_fraction"
                if "max_current_fraction" in user_set
                and "min_current_fraction" not in user_set
                else "min_current_fraction"
            )
            raise FlexConfigError(
                f"min_current_fraction ({cfg.min_current_fraction}) must be below "
                f"max_current_fraction ({cfg.max_current_fraction}).",
                field=blamed,
                value=cfg[blamed],
            )
        self._check_power_law_is_positive()
        self._check_temperatures()

    def _check_options_for_fidelity(self) -> None:
        """Reject an option that the chosen fidelity does not use."""
        cfg = self.config
        user_set = {v.name() for v in cfg.user_values()}
        linear = cfg.fidelity is SmelterFidelity.LINEAR
        unused, needs = (
            (_ETP_ONLY_OPTIONS, SmelterFidelity.ETP)
            if linear
            else (_LINEAR_ONLY_OPTIONS, SmelterFidelity.LINEAR)
        )
        for option in unused:
            if option in user_set:
                raise FlexConfigError(
                    f"{option} needs fidelity={needs.value!r}; it is not used by "
                    f"fidelity={cfg.fidelity.value!r}.",
                    field=option,
                    value=cfg[option],
                )

    def _check_temperatures(self) -> None:
        """Check the bath window, the start and the surroundings against each other.

        As a configuration plausibility guard (not a physical claim), a bath
        temperature outside 900 to 1100 degC is taken to be a units slip, such as
        ``delta_degC`` values read as kelvin. The gas and ambient temperatures must
        lie below the lowest bath temperature, or the ETP losses become gains.
        """
        cfg = self.config
        low = _quantity(cfg.min_bath_temperature, pyunits.K)
        high = _quantity(cfg.max_bath_temperature, pyunits.K)
        start = _quantity(cfg.initial_bath_temperature, pyunits.K)
        plausible_low, plausible_high = _PLAUSIBLE_BATH_RANGE_K
        for field, kelvin in (
            ("min_bath_temperature", low),
            ("max_bath_temperature", high),
            ("initial_bath_temperature", start),
        ):
            if not plausible_low <= kelvin <= plausible_high:
                raise FlexConfigError(
                    f"{field} is {kelvin:g} K ({kelvin - K:g} degC), outside the "
                    f"{plausible_low - K:g} to {plausible_high - K:g} degC range that "
                    "this check treats as plausible for a molten cryolite bath. Give "
                    "absolute temperatures in K (a delta_degC value converts without "
                    "the 273.15 K offset).",
                    field=field,
                    value=cfg[field],
                )
        if not low < high:
            raise FlexConfigError(
                f"min_bath_temperature ({low:g} K) must be below "
                f"max_bath_temperature ({high:g} K).",
                field="min_bath_temperature",
                value=cfg.min_bath_temperature,
            )
        # A start that is fixed may be measured outside the scheduling window; the
        # controller must still be able to re-solve from it. A free start is chosen
        # by the solve and has to lie inside the window.
        if not cfg.fix_initial_state and not low <= start <= high:
            raise FlexConfigError(
                f"initial_bath_temperature ({start:g} K) must lie inside the "
                f"bath-temperature window [{low:g}, {high:g}] K when "
                "fix_initial_state=False; the solve chooses the start.",
                field="initial_bath_temperature",
                value=cfg.initial_bath_temperature,
            )
        if cfg.cyclic and cfg.fix_initial_state and start > high:
            raise FlexConfigError(
                f"cyclic=True needs the final bath temperature to reach the fixed "
                f"start ({start:g} K), but max_bath_temperature is {high:g} K, so no "
                "schedule can satisfy it. Lower the start, raise the bound or drop "
                "cyclic.",
                field="cyclic",
                value=cfg.cyclic,
            )
        if cfg.fidelity is SmelterFidelity.ETP:
            for field in ("gas_temperature", "ambient_temperature"):
                kelvin = _quantity(cfg[field], pyunits.K)
                if kelvin >= low:
                    raise FlexConfigError(
                        f"{field} ({kelvin:g} K) must lie below "
                        f"min_bath_temperature ({low:g} K); the cell loses heat to "
                        "its surroundings. Check that it is absolute kelvin.",
                        field=field,
                        value=cfg[field],
                    )
            self._check_ledge_resistance()

    def _check_ledge_resistance(self) -> None:
        """The ledge-to-ambient resistance k * L + b must be positive at L.

        The intercept b itself may be negative: re-tuning the default resistances
        for a thicker ledge gives one (``steady_state_resistances``).
        """
        cfg = self.config
        thickness = _quantity(cfg.initial_ledge_thickness, pyunits.m)
        slope = _quantity(cfg.ledge_resistance_slope, pyunits.K / pyunits.W / pyunits.m)
        intercept = _quantity(cfg.ledge_resistance_intercept, pyunits.K / pyunits.W)
        if slope * thickness + intercept <= 0:
            raise FlexConfigError(
                f"ledge_resistance_slope * initial_ledge_thickness + "
                f"ledge_resistance_intercept is {slope * thickness + intercept:g} "
                "K/W; the ledge-to-ambient resistance must be positive.",
                field="ledge_resistance_intercept",
                value=cfg.ledge_resistance_intercept,
            )

    def _check_power_law_is_positive(self) -> None:
        """Reject a current range in which the Taylor power law is not positive.

        The expansion ``E I + 2 r I_N I - r I_N^2`` has a negative intercept, so it
        goes negative at small current. It is positive from
        ``r I_N^2 / (E + 2 r I_N)`` upward (about 156 kA for the reference cell).
        This check uses the configured values; the lower bound on
        ``power_electrical`` is what keeps a later parameter update or swapped
        relation from drawing negative power. Being positive does not make the law
        accurate: the error grows with the distance from the rated current (see the
        model page). LINEAR's ``initial_current`` must also give a positive power.
        """
        cfg = self.config
        rated = _quantity(cfg.rated_current, pyunits.kA)
        emf = _quantity(cfg.cell_emf, pyunits.V)
        slope = _quantity(cfg.cell_voltage_slope, pyunits.V / pyunits.kA)
        minimum = cfg.min_current_fraction * rated
        power_kw = emf * minimum + 2 * slope * rated * minimum - slope * rated**2
        if power_kw <= 0:
            threshold = slope * rated**2 / (emf + 2 * slope * rated)
            raise FlexConfigError(
                f"min_current_fraction ({cfg.min_current_fraction}) puts the lowest "
                f"current at {minimum:g} kA, where the Taylor power law is "
                f"{power_kw:g} kW per cell. It is positive only above "
                f"{threshold:g} kA ({threshold / rated:.3f} of the rated current); "
                "raise min_current_fraction.",
                field="min_current_fraction",
                value=cfg.min_current_fraction,
            )
        if cfg.fidelity is SmelterFidelity.LINEAR and cfg.initial_current is not None:
            initial = _quantity(cfg.initial_current, pyunits.kA)
            initial_kw = emf * initial + 2 * slope * rated * initial - slope * rated**2
            if initial_kw <= 0:
                raise FlexConfigError(
                    f"initial_current ({initial:g} kA) gives a Taylor power of "
                    f"{initial_kw:g} kW per cell, which is not positive; the power "
                    "before step 0 must be a draw. It may lie outside the current "
                    "range, but not below the positivity threshold.",
                    field="initial_current",
                    value=cfg.initial_current,
                )

    # ------------------------------------------------------------ parameters
    def _build_electrical_parameters(self) -> None:
        """Declare the rated current and the cell-voltage law."""
        cfg = self.config
        self.declare_process_parameter(
            "rated_current",
            cfg.rated_current,
            pyunits.kA,
            "Rated cell current.",
            bounds=(0.0, None),
            regressable=False,
        )
        self.declare_process_parameter(
            "cell_emf",
            cfg.cell_emf,
            pyunits.V,
            "Back EMF of the cell voltage V = emf + slope * I.",
            bounds=(0.0, None),
        )
        self.declare_process_parameter(
            "cell_voltage_slope",
            cfg.cell_voltage_slope,
            pyunits.V / pyunits.kA,
            "Ohmic slope of the cell voltage with the current.",
            bounds=(0.0, None),
        )
        self.declare_process_parameter(
            "faradaic_efficiency_aluminum",
            cfg.faradaic_efficiency,
            pyunits.dimensionless,
            "Fraction of the potline charge that makes aluminum (what smelting "
            "calls the current efficiency).",
            bounds=(0.0, 1.0),
        )

    def _build_bath_parameters(self, tb) -> None:
        """Declare the thermal mass and the initial bath temperature.

        Of the three thermal-mass parameters only their sum enters the bath
        balance (as ``C = m_E c_E + m_M c_M``), so in ETP only the pad heat
        capacity is regressable; it stands for the whole of ``C``.
        """
        cfg = self.config
        etp = cfg.fidelity is SmelterFidelity.ETP
        self.declare_process_parameter(
            "bath_mass",
            cfg.bath_mass,
            pyunits.kg,
            "Electrolyte mass in one cell.",
            bounds=(0.0, None),
            regressable=False,
        )
        self.declare_process_parameter(
            "bath_specific_heat",
            cfg.bath_specific_heat,
            pyunits.J / pyunits.kg / pyunits.K,
            "Specific heat of the electrolyte.",
            bounds=(0.0, None),
            regressable=False,
        )
        self.declare_process_parameter(
            "metal_heat_capacity",
            cfg.metal_heat_capacity,
            pyunits.J / pyunits.K,
            "Heat capacity of the aluminum pad in one cell. In ETP it stands for "
            "the whole heat capacity of the bath node, which is the only "
            "combination of the thermal masses that the balance can identify.",
            bounds=(0.0, None),
            regressable=etp,
        )
        # Declared with the plausibility range of a molten bath, then narrowed to the
        # scheduling window by _bound_initial_state once the value is fixed: a
        # solver ignores the bounds of a fixed Var, so a start measured outside the
        # window can still be re-solved from, and unfixing it puts the window back.
        self.declare_process_parameter(
            "initial_bath_temperature",
            cfg.initial_bath_temperature,
            pyunits.K,
            "Bath temperature before step 0. Fixed and registered as "
            "rolling-horizon initial state by default; free when "
            "fix_initial_state=False. Its bounds are the model's bath-temperature "
            "bounds, which hold once it is unfixed; a fixed start may lie outside.",
            bounds=_PLAUSIBLE_BATH_RANGE_K,
            regressable=False,
        )
        self._register_initial_state(tb, self.initial_bath_temperature)
        self._bound_initial_state(
            self.initial_bath_temperature,
            _quantity(cfg.min_bath_temperature, pyunits.K),
            _quantity(cfg.max_bath_temperature, pyunits.K),
        )

    def _register_initial_state(self, tb, var) -> None:
        """Register ``var`` as rolling-horizon initial state, or leave it free."""
        if self.config.fix_initial_state:
            tb.register_initial_state(var)
        else:
            var.unfix()

    def _build_state_conditions(self, tb) -> None:
        """Add the cyclic condition.

        The window of the start is on the initial-state Vars as bounds (set after
        the Var is fixed, see ``_bound_initial_state``), not as rows.
        """
        if self.config.cyclic:
            last = tb.n_points - 1

            @self.Constraint(
                doc="Final bath temperature is at least the starting temperature."
            )
            def cyclic_bath_temperature(b):
                return b.bath_temperature[last] >= b.initial_bath_temperature

    def _bound_initial_state(self, var, low: float, high: float) -> None:
        """Bound an initial-state Var to its window, which holds once it is free.

        A solver treats a fixed Var as a constant and ignores its bounds, so a start
        measured outside the window can still be fixed and re-solved from. Unfixing
        the Var later (a free start, a scenario solving for it) puts the window back
        in force. The bounds are set after the value, so building with a start
        outside the window raises no warning; setting a measured value outside them
        later makes Pyomo log one.
        """
        var.setlb(low)
        var.setub(high)

    def _build_etp_parameters(self) -> None:
        """Declare the heat-loss network of the ETP model.

        Only the gas path conductance and the combined side and bottom conductance
        enter the balance, and each ledge, lining and side resistance only through
        that sum. So there is one regressable parameter per group: the bath-to-gas
        resistance (the top path) and the ledge intercept (the side path), and the
        other resistances are not regressable. The intercept carries the side group
        because it can move the combined side and bottom conductance over a wide
        range: the bath-to-ledge resistance is only about 1 % of the side
        resistance, so fitting it could change that conductance by under 1 %.
        """
        cfg = self.config
        for name, units, doc in (
            ("ambient_temperature", pyunits.K, "Ambient temperature."),
            ("gas_temperature", pyunits.K, "Gas temperature above the bath."),
            ("initial_ledge_thickness", pyunits.m, "Side-ledge thickness, held fixed."),
        ):
            self.declare_process_parameter(
                name,
                cfg[name],
                units,
                doc,
                bounds=(0.0, None),
                regressable=False,
            )
        self.declare_process_parameter(
            "reaction_heat",
            cfg.reaction_heat,
            pyunits.kWh / pyunits.kg,
            "Heat absorbed per kg of aluminum made (reaction plus feed preheating).",
            bounds=(0.0, None),
            regressable=False,
        )
        for name, doc, regressable in (
            (
                "bath_gas_resistance",
                "Thermal resistance, bath to the gas above it. Regressable: it is "
                "the whole top path.",
                True,
            ),
            (
                "bath_ledge_resistance",
                "Thermal resistance, bath to the ledge surface. About 1 % of the "
                "side resistance, so not regressable.",
                False,
            ),
            (
                "metal_lining_resistance",
                "Thermal resistance, metal pad to the bottom lining.",
                False,
            ),
            (
                "lining_ambient_resistance",
                "Thermal resistance, lining to ambient.",
                False,
            ),
        ):
            self.declare_process_parameter(
                name,
                cfg[name],
                pyunits.K / pyunits.W,
                doc,
                bounds=(0.0, None),
                regressable=regressable,
            )
        # b may be negative; only the side resistance R_ledge + k * L + b has to be
        # positive. The lower bound keeps it at 1 % of its value without b at least,
        # so a fit cannot make the side path a short circuit or a negative
        # conductance.
        ledge_to_ambient = _quantity(
            cfg.ledge_resistance_slope, pyunits.K / pyunits.W / pyunits.m
        ) * _quantity(cfg.initial_ledge_thickness, pyunits.m) + _quantity(
            cfg.bath_ledge_resistance, pyunits.K / pyunits.W
        )
        intercept = _quantity(cfg.ledge_resistance_intercept, pyunits.K / pyunits.W)
        self.declare_process_parameter(
            "ledge_resistance_intercept",
            cfg.ledge_resistance_intercept,
            pyunits.K / pyunits.W,
            "Intercept b of the ledge-to-ambient resistance k * L + b; may be "
            "negative. Regressable: it carries the side path, and so moves the "
            "combined side and bottom conductance over a wide range.",
            bounds=(min(intercept, -(1 - _MIN_SIDE_SHARE) * ledge_to_ambient), None),
        )
        self.declare_process_parameter(
            "ledge_resistance_slope",
            cfg.ledge_resistance_slope,
            pyunits.K / pyunits.W / pyunits.m,
            "Slope k of the ledge-to-ambient resistance k * L + b in the "
            "ledge thickness L.",
            bounds=(0.0, None),
            regressable=False,
        )

    def _taylor_power(self, current):
        """First-order Taylor expansion of ``(emf + slope * I) * I`` about ``I_N``."""
        return (
            self.cell_emf * current
            + 2 * self.cell_voltage_slope * self.rated_current * current
            - self.cell_voltage_slope * self.rated_current**2
        )

    # ----------------------------------------------------- power and flows
    def _build_power_and_flows(self, tb) -> None:
        """Current, Taylor power law, aluminum output and the alumina balance."""
        cfg = self.config
        n_cells = cfg.n_cells
        rated_ka = _quantity(cfg.rated_current, pyunits.kA)
        self.current = pyo.Var(
            tb.time_index,
            initialize=rated_ka,
            bounds=(
                cfg.min_current_fraction * rated_ka,
                cfg.max_current_fraction * rated_ka,
            ),
            units=pyunits.kA,
            doc="Cell current (decision), kA per cell.",
        )
        self.register_io_variable(self.current, role="input")
        power = self.declare_power(nm.PowerKind.ELECTRICAL)
        # A smelter draws power, never generates it. The bound is on the Var, not in
        # the relation, so that a parameter update (a lower emf) or a swapped power
        # relation that would need a negative draw makes the model infeasible
        # instead of silently selling power back.
        power.setlb(0.0)
        self.register_io_variable(power, role="output")

        @self.Constraint(
            tb.time_index,
            doc="First-order Taylor expansion of P = (emf + slope * I) * I about "
            "the rated current, summed over the cells.",
        )
        def power_electrical_relation(b, t):
            return b.power_electrical[t] == n_cells * pyunits.convert(
                b._taylor_power(b.current[t]), pyunits.kW
            )

        # LINEAR takes the power before step 0 from this same law at initial_current,
        # which no swapped closure can supply, so only ETP may swap it.
        # Unlike Electrolyzer, neither this relation nor the Faraday one takes
        # relax=...: the bath balance reads power_electrical (and, in ETP, the
        # aluminum made), so moving either off its relation would let the solver heat
        # the bath with power that no current draws, or absorb less reaction heat
        # than the current's metal would.
        if cfg.fidelity is SmelterFidelity.ETP:
            self.register_relation(self.power_electrical_relation, power)

        faraday = FARADAY
        electrons = ELECTRONS_PER_ALUMINUM
        aluminum_molar_mass = MOLAR_MASS_ALUMINUM

        # As in Electrolyzer, the charge through the cells is an Expression, and
        # each product's rate follows from it by Faraday's law. The current of this
        # unit is per cell, in kA.
        self.electron_flow = pyo.Expression(
            tb.time_index,
            rule=lambda b, t: pyunits.convert(
                n_cells * b.current[t] / faraday, pyunits.mol / pyunits.s
            ),
            doc="Molar flow of electrons through the potline, n_cells * I / F.",
        )

        self.alumina_feed = pyo.Var(
            tb.time_index,
            initialize=0.0,
            bounds=(0.0, None),
            units=pyunits.kg / pyunits.hr,
            doc="Alumina fed to all cells (boundary flow).",
        )
        self.production_aluminum = pyo.Var(
            tb.time_index,
            initialize=0.0,
            bounds=(0.0, None),
            units=pyunits.kg / pyunits.hr,
            doc="Aluminum produced by all cells, as a mass rate (boundary flow). "
            "Electrolyzer's production_* are molar; this one is kg/h, because the "
            "boundary flow is priced per kg.",
        )

        @self.Constraint(
            tb.time_index,
            doc="Faraday's law: production_aluminum == faradaic_efficiency_aluminum "
            f"* electron_flow / {electrons} * M_Al, as a mass rate.",
        )
        def faradaic_relation_aluminum(b, t):
            produced = (
                b.faradaic_efficiency_aluminum
                * b.electron_flow[t]
                / electrons
                * aluminum_molar_mass
            )
            return b.production_aluminum[t] == pyunits.convert(
                produced, pyunits.kg / pyunits.hr
            )

        # The alumina balance is stoichiometry, not a closure: it is not registered,
        # so no fitted relation can replace it, and it follows whatever relation
        # produces the aluminum.
        @self.Constraint(
            tb.time_index,
            doc="Alumina fed replaces what the reduction consumes: each mole of "
            "alumina yields two moles of aluminum.",
        )
        def alumina_feed_balance(b, t):
            return b.alumina_feed[t] == b.production_aluminum[t] * (
                pyo.value(MOLAR_MASS_ALUMINA / (2 * MOLAR_MASS_ALUMINUM))
            )

        # Products are registered as outputs, as Electrolyzer does for its gas
        # outlets, so FlexParameterize can pair the current with the aluminum made
        # (faradaic_efficiency_aluminum and faradaic_relation_aluminum are fitted
        # against it).
        self.register_io_variable(self.production_aluminum, role="output")
        self.register_io_variable(self.alumina_feed, role="output")
        self.register_relation(
            self.faradaic_relation_aluminum, self.production_aluminum
        )
        self.register_boundary_flow(
            self.alumina_feed, resource="alumina", kind=BoundaryKind.FEED
        )
        self.register_boundary_flow(
            self.production_aluminum, resource="aluminum", kind=BoundaryKind.PRODUCT
        )

    # ------------------------------------------------------------- bath states
    def _declare_bath_temperature(self, tb) -> None:
        """The bath temperature at the end of each step, inside its bounds.

        A fixed start measured outside the bounds is allowed, so the Vars start from
        the nearest bound, not from the start.
        """
        cfg = self.config
        low = _quantity(cfg.min_bath_temperature, pyunits.K)
        high = _quantity(cfg.max_bath_temperature, pyunits.K)
        start = _quantity(cfg.initial_bath_temperature, pyunits.K)
        self.bath_temperature = pyo.Var(
            tb.time_index,
            initialize=min(max(start, low), high),
            bounds=(low, high),
            units=pyunits.K,
            doc="Bath temperature at the end of the step.",
        )
        self.register_io_variable(self.bath_temperature, role="output")

    def _previous_bath_temperature(self, t):
        """The bath temperature at the end of the previous step."""
        return self.bath_temperature[t - 1] if t > 0 else self.initial_bath_temperature

    def _heat_capacity(self):
        """Heat capacity of the bath node: the bath plus the metal pad."""
        return self.bath_mass * self.bath_specific_heat + self.metal_heat_capacity

    def _step_over_capacity(self, tb):
        """``dt / C`` in K/kW for the bath plus the metal pad.

        Each balance is written as a temperature change equal to this factor times
        flows in kW, so the coefficients stay between about 0.005 and 1.07 for one cell
        at steps of 5 min to 1 h. Multiplying
        through by the capacity would put 5.6e7 next to 3e-3 in one row; the
        scaled form is better conditioned for the solver.
        """
        return pyunits.convert(tb.dt / self._heat_capacity(), pyunits.K / pyunits.kW)

    def _build_linear(self, tb) -> None:
        """Linear fidelity: the bath temperature follows the change in power.

        ``T[t] - T[t-1] = gain * (P[t] - P[t-1]) / n_cells`` with the gain
        ``linear_response_time / C`` in K/kW. It depends on the power, not on the
        step length, so a given power profile gives the same temperatures at every
        ``dt``. It is a quasi-steady map with no heat loss: a change in power
        stays in the temperature for as long as the power does.

        The power before step 0 is the Taylor power law at ``initial_current``,
        written with the live ``cell_emf`` and ``cell_voltage_slope``, so that a
        regression or ``update_parameters`` that changes them moves it too. The
        power relation is not registered for LINEAR, so it cannot be swapped: the
        map needs the power before the horizon from the same closure, and there
        is no way to evaluate a fitted curve at that point. A fitted power curve
        belongs with ETP, which has no pre-horizon power term.
        """
        cfg = self.config
        n_cells = cfg.n_cells
        self.declare_process_parameter(
            "linear_response_time",
            cfg.linear_response_time,
            pyunits.hr,
            "Time over which a change in power acts on the bath in the Linear "
            "model; the gain is this time over the heat capacity. A modeling "
            "choice, not a measured value; the only identifiable combination "
            "of it and the thermal masses is this time over their sum.",
            bounds=(0.0, None),
        )
        initial = (
            cfg.rated_current if cfg.initial_current is None else cfg.initial_current
        )
        self.declare_process_parameter(
            "initial_current",
            initial,
            pyunits.kA,
            "Cell current before step 0 (rated by default): the initial state "
            "that the power change at step 0 is taken from. Fixed and registered "
            "as rolling-horizon initial state by default; free when "
            "fix_initial_state=False.",
            bounds=(0.0, None),
            regressable=False,
        )
        self._register_initial_state(tb, self.initial_current)
        rated = _quantity(cfg.rated_current, pyunits.kA)
        self._bound_initial_state(
            self.initial_current,
            cfg.min_current_fraction * rated,
            cfg.max_current_fraction * rated,
        )
        gain = pyunits.convert(
            self.linear_response_time / self._heat_capacity(), pyunits.K / pyunits.kW
        )

        @self.Expression(doc="Potline power before step 0, from the Taylor law.")
        def initial_power_electrical(b):
            return n_cells * pyunits.convert(
                self._taylor_power(b.initial_current), pyunits.kW
            )

        @self.Constraint(
            tb.time_index,
            doc="linear: T[t] - T[t-1] = gain * (P[t] - P[t-1]) / n_cells, with the "
            "gain linear_response_time / heat capacity and the power before "
            "step 0 from the Taylor law at initial_current.",
        )
        def bath_temperature_balance(b, t):
            before = b.power_electrical[t - 1] if t > 0 else b.initial_power_electrical
            return (
                b.bath_temperature[t] - b._previous_bath_temperature(t)
                == gain * (b.power_electrical[t] - before) / n_cells
            )

    def _build_etp(self, tb) -> None:
        """ETP fidelity: backward-Euler bath balance at fixed bath mass and ledge.

        ``C (T[t] - T[t-1]) / dt = P[t] / n - losses(T[t]) - process heat[t]``, with
        the process heat ``w * production_aluminum[t] / n``.
        Losses go through the top gas, the side ledge (in series with its
        ledge-to-ambient resistance at the fixed ledge thickness) and the bottom
        (metal-to-lining in series with lining-to-ambient). The power and the
        process heat are rates held over step ``t``, and the losses are evaluated
        at the end-of-step temperature ``T[t]``, so the equation is linear in
        ``T[t]``.
        """
        n_cells = self.config.n_cells
        step_over_capacity = self._step_over_capacity(tb)
        ledge_to_ambient = (
            self.ledge_resistance_slope * self.initial_ledge_thickness
            + self.ledge_resistance_intercept
        )
        side_resistance = self.bath_ledge_resistance + ledge_to_ambient
        bottom_resistance = (
            self.metal_lining_resistance + self.lining_ambient_resistance
        )

        @self.Constraint(
            tb.time_index,
            doc="etp: backward-Euler bath energy balance with fixed bath mass and "
            "ledge; the process heat is proportional to production_aluminum, so it "
            "follows whatever relation produces the aluminum.",
        )
        def bath_temperature_balance(b, t):
            temperature = b.bath_temperature[t]
            losses = (
                (temperature - b.gas_temperature) / b.bath_gas_resistance
                + (temperature - b.ambient_temperature) / side_resistance
                + (temperature - b.ambient_temperature) / bottom_resistance
            )
            reaction = b.reaction_heat * pyunits.convert(
                b.production_aluminum[t] / n_cells, pyunits.kg / pyunits.hr
            )
            heat_in = b.power_electrical[t] / n_cells
            heat_out = pyunits.convert(losses, pyunits.kW) + pyunits.convert(
                reaction, pyunits.kW
            )
            return b.bath_temperature[t] - b._previous_bath_temperature(
                t
            ) == step_over_capacity * (heat_in - heat_out)
