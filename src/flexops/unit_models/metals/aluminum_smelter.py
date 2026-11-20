"""AluminumSmelter: a potline of aluminum reduction cells (Hall-Heroult).

The unit has no fluid ports and no property package: a smelter is an energy
load whose lever is the cell current ``current[t]`` (kA, the same in every cell
of the series circuit). Power, aluminum, alumina use and the bath temperature
follow from it. States are per cell; ``power_electrical``, ``alumina_feed`` and
``aluminum_output`` are for the whole potline (``n_cells`` cells).

Fidelity (``fidelity=``), simplest first:

* ``linear`` (default): the bath temperature moves with the change in power, with
  no heat loss. Linear in the variables (LP).
* ``etp``: equivalent thermal parameters, a one-node bath energy balance with
  heat loss through the top, side and bottom at a fixed bath mass and ledge.
  Linear in the variables (LP).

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
"""

import enum
import math

import pyomo.environ as pyo
from idaes.core import declare_process_block_class
from pyomo.common.config import ConfigValue
from pyomo.environ import units as pyunits

from flexcore import nomenclature as nm
from flexcore.exceptions import FlexConfigError
from flexops.core.ops_block import OpsBlockData
from flexops.core.registration import BoundaryKind
from flexops.unit_models.metals import correlations as corr

K = corr.KELVIN_OFFSET

# Reference cell: the potline of the paper's case study (Table II), also the
# default of every option below. The thermal resistances are not copied from the
# paper; they are the ones that make the reference cell's initial state a steady
# state (see ``correlations.steady_state_resistances``).
_RATED_CURRENT_KA = 500.0
_CELL_EMF_V = 2.16
_CELL_VOLTAGE_SLOPE_V_PER_KA = 3.58e-3
_CURRENT_EFFICIENCY = 0.93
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

_REFERENCE_RESISTANCES = corr.steady_state_resistances(
    heat_loss_w=corr.cell_heat_loss(
        current_ka=_RATED_CURRENT_KA,
        emf_v=_CELL_EMF_V,
        voltage_slope_v_per_ka=_CELL_VOLTAGE_SLOPE_V_PER_KA,
        current_efficiency=_CURRENT_EFFICIENCY,
        reaction_heat_kwh_per_kg=_REACTION_HEAT_KWH_PER_KG,
    ),
    bath_temperature=_BATH_TEMPERATURE_C + K,
    gas_temperature=_GAS_TEMPERATURE_C + K,
    ambient_temperature=_AMBIENT_TEMPERATURE_C + K,
    lining_temperature=_LINING_TEMPERATURE_C + K,
    liquidus_temperature=corr.reference_liquidus_temperature(),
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


def _n_cells_domain(value):
    """ConfigValue domain: a positive integer number of cells."""
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value
    raise FlexConfigError(
        f"n_cells must be a positive integer, got {value!r}.",
        field="n_cells",
        value=value,
    )


def _fraction_domain(field: str):
    """Return a domain for a positive float (a fraction of the rated current)."""

    def domain(value):
        if (
            isinstance(value, (int, float))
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
    """ConfigValue domain: current efficiency is a fraction in (0, 1]."""
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and 0 < value <= 1
    ):
        return float(value)
    raise FlexConfigError(
        f"current_efficiency must be a number in (0, 1], got {value!r}.",
        field="current_efficiency",
        value=value,
    )


def _quantity_domain(field: str, units, *, allow_zero: bool = False):
    """Return a domain for a positive quantity that converts to ``units``.

    A bare number is rejected: the value must carry units, so that a kilowatt
    cannot be mistaken for a watt.
    """

    def domain(value):
        try:
            magnitude = float(pyo.value(pyunits.convert(value, units)))
        except Exception:
            magnitude = None
        valid = magnitude is not None and math.isfinite(magnitude)
        if valid and (magnitude > 0 or (allow_zero and magnitude == 0)):
            return value
        raise FlexConfigError(
            f"{field} must be a positive quantity in units convertible to "
            f"{units}, such as 1.0 * {units!s}; got {value!r}.",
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
    allow_zero: bool = False,
):
    """Declare a config option holding a positive quantity."""
    config.declare(
        name,
        ConfigValue(
            default=default,
            domain=_quantity_domain(name, units, allow_zero=allow_zero),
            description=description,
        ),
    )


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
        )


@declare_process_block_class("AluminumSmelter")
class AluminumSmelterData(OpsBlockData):
    """A potline of aluminum reduction cells with bounds on its bath temperature.

    Config:
        ``fidelity`` (default ``"linear"``): ``"linear"`` or ``"etp"``.
        ``n_cells`` (default 1): identical cells in series. States are per cell;
        power and the boundary flows are for all cells.
        ``rated_current``, ``min_current_fraction``, ``max_current_fraction``:
        the current range, as bounds on ``current``.
        ``cell_emf``, ``cell_voltage_slope``: the cell voltage ``emf + slope * I``.
        ``current_efficiency``: share of the charge that makes aluminum.
        ``bath_mass``, ``bath_specific_heat``, ``metal_heat_capacity``: thermal
        mass of one cell.
        ``initial_bath_temperature``, ``min_bath_temperature``,
        ``max_bath_temperature``: the starting bath temperature and the model's
        bounds on ``bath_temperature``. They are not a safety certificate (no
        superheat or ledge is tracked).
        ``linear_response_time`` (``"linear"``): a modeling choice, see the model page.
        ``ambient_temperature``, ``gas_temperature``, ``initial_ledge_thickness``,
        ``reaction_heat``, ``bath_gas_resistance``, ``bath_ledge_resistance``,
        ``metal_lining_resistance``, ``lining_ambient_resistance``,
        ``ledge_resistance_slope``, ``ledge_resistance_intercept`` (``"etp"``):
        the heat-loss network of the cell.

    The unit never has a status. Its Taylor power law has a non-zero intercept,
    which ``CONTRIBUTING.md`` says to tie to a status, but a potline is not
    switched off in scheduling and ``current`` is bounded below by
    ``min_current_fraction * rated_current`` > 0, so the law is only evaluated
    where it is valid. ``allows_status_element = False`` refuses a spec ``status``
    element.

    Defaults describe one reference cell of the paper's case study (500 kA, about
    2 MW; ``n_cells=1``, where the paper's potline has 280). The resistances, heat
    capacities and the cell voltage law are fixed Vars that parameter estimation
    can regress.
    """

    allows_status_element = False

    CONFIG = OpsBlockData.CONFIG()
    CONFIG.declare(
        "fidelity",
        ConfigValue(
            default=SmelterFidelity.LINEAR,
            domain=_fidelity_domain,
            description="Model fidelity: 'linear' (bath temperature follows the "
            "change in power) or 'etp' (one-node bath energy balance).",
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
        "current_efficiency",
        ConfigValue(
            default=_CURRENT_EFFICIENCY,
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

    def _check_config(self) -> None:
        """Reject option combinations the individual domains cannot see."""
        cfg = self.config
        if cfg.min_current_fraction >= cfg.max_current_fraction:
            raise FlexConfigError(
                f"min_current_fraction ({cfg.min_current_fraction}) must be below "
                f"max_current_fraction ({cfg.max_current_fraction}).",
                field="min_current_fraction",
                value=cfg.min_current_fraction,
            )
        self._check_power_law_is_positive()
        low = _quantity(cfg.min_bath_temperature, pyunits.K)
        high = _quantity(cfg.max_bath_temperature, pyunits.K)
        start = _quantity(cfg.initial_bath_temperature, pyunits.K)
        if not low < high:
            raise FlexConfigError(
                f"min_bath_temperature ({low:g} K) must be below "
                f"max_bath_temperature ({high:g} K).",
                field="min_bath_temperature",
                value=cfg.min_bath_temperature,
            )
        if not low <= start <= high:
            raise FlexConfigError(
                f"initial_bath_temperature ({start:g} K) must lie inside the "
                f"bath-temperature window [{low:g}, {high:g}] K.",
                field="initial_bath_temperature",
                value=cfg.initial_bath_temperature,
            )

    def _check_power_law_is_positive(self) -> None:
        """Reject a current range in which the Taylor power law is not positive.

        The expansion ``E I + 2 r I_N I - r I_N^2`` has a negative intercept, so it
        goes negative at small current and would let the solver "generate" power.
        It is positive from ``r I_N^2 / (E + 2 r I_N)`` upward (about 156 kA for
        the reference cell). Being positive does not make it accurate: the error
        grows with the distance from the rated current (see the model page).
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
            "current_efficiency",
            cfg.current_efficiency,
            pyunits.dimensionless,
            "Share of the charge that makes aluminum.",
            bounds=(0.0, 1.0),
        )

    def _build_bath_parameters(self, tb) -> None:
        """Declare the thermal mass and the initial bath temperature."""
        cfg = self.config
        self.declare_process_parameter(
            "bath_mass",
            cfg.bath_mass,
            pyunits.kg,
            "Electrolyte mass in one cell.",
            bounds=(0.0, None),
        )
        self.declare_process_parameter(
            "bath_specific_heat",
            cfg.bath_specific_heat,
            pyunits.J / pyunits.kg / pyunits.K,
            "Specific heat of the electrolyte.",
            bounds=(0.0, None),
        )
        self.declare_process_parameter(
            "metal_heat_capacity",
            cfg.metal_heat_capacity,
            pyunits.J / pyunits.K,
            "Heat capacity of the aluminum pad in one cell.",
            bounds=(0.0, None),
        )
        self.declare_process_parameter(
            "initial_bath_temperature",
            cfg.initial_bath_temperature,
            pyunits.K,
            "Bath temperature before step 0. Fixed and registered as "
            "rolling-horizon initial state.",
            regressable=False,
        )
        tb.register_initial_state(self.initial_bath_temperature)

    def _build_etp_parameters(self) -> None:
        """Declare the heat-loss network of the ETP model."""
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
        )
        for name, doc in (
            ("bath_gas_resistance", "Thermal resistance, bath to the gas above it."),
            ("bath_ledge_resistance", "Thermal resistance, bath to the ledge surface."),
            (
                "metal_lining_resistance",
                "Thermal resistance, metal pad to the bottom lining.",
            ),
            ("lining_ambient_resistance", "Thermal resistance, lining to ambient."),
            (
                "ledge_resistance_intercept",
                "Intercept b of the ledge-to-ambient resistance k * L + b.",
            ),
        ):
            self.declare_process_parameter(
                name,
                cfg[name],
                pyunits.K / pyunits.W,
                doc,
                bounds=(0.0, None),
            )
        self.declare_process_parameter(
            "ledge_resistance_slope",
            cfg.ledge_resistance_slope,
            pyunits.K / pyunits.W / pyunits.m,
            "Slope k of the ledge-to-ambient resistance k * L + b in the "
            "ledge thickness L.",
            bounds=(0.0, None),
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
        self.register_io_variable(power, role="output")

        @self.Constraint(
            tb.time_index,
            doc="First-order Taylor expansion of P = (emf + slope * I) * I about "
            "the rated current, summed over the cells.",
        )
        def power_electrical_relation(b, t):
            expansion = (
                b.cell_emf * b.current[t]
                + 2 * b.cell_voltage_slope * b.rated_current * b.current[t]
                - b.cell_voltage_slope * b.rated_current**2
            )
            return b.power_electrical[t] == n_cells * pyunits.convert(
                expansion, pyunits.kW
            )

        self.register_relation(self.power_electrical_relation, power)

        faraday = corr.FARADAY * pyunits.C / pyunits.mol
        electrons = corr.ELECTRONS_PER_ALUMINUM
        aluminum_per_charge = corr.MOLAR_MASS_ALUMINUM * pyunits.kg / pyunits.mol

        self.alumina_feed = pyo.Var(
            tb.time_index,
            initialize=0.0,
            bounds=(0.0, None),
            units=pyunits.kg / pyunits.hr,
            doc="Alumina fed to all cells (boundary flow).",
        )
        self.aluminum_output = pyo.Var(
            tb.time_index,
            initialize=0.0,
            bounds=(0.0, None),
            units=pyunits.kg / pyunits.hr,
            doc="Aluminum produced by all cells (boundary flow).",
        )

        @self.Constraint(
            tb.time_index,
            doc="Faraday's law: aluminum made is proportional to the current "
            "that is efficient (current_efficiency), summed over the cells.",
        )
        def aluminum_output_relation(b, t):
            produced = (
                b.current[t]
                * b.current_efficiency
                * aluminum_per_charge
                / (electrons * faraday)
            )
            return b.aluminum_output[t] == n_cells * pyunits.convert(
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
            return b.alumina_feed[t] == b.aluminum_output[t] * (
                corr.MOLAR_MASS_ALUMINA / (2 * corr.MOLAR_MASS_ALUMINUM)
            )

        self.register_relation(self.aluminum_output_relation, self.aluminum_output)
        self.register_boundary_flow(
            self.alumina_feed, resource="alumina", kind=BoundaryKind.FEED
        )
        self.register_boundary_flow(
            self.aluminum_output, resource="aluminum", kind=BoundaryKind.PRODUCT
        )

    # ------------------------------------------------------------- bath states
    def _declare_bath_temperature(self, tb) -> None:
        """The bath temperature at the end of each step, inside its bounds."""
        cfg = self.config
        self.bath_temperature = pyo.Var(
            tb.time_index,
            initialize=_quantity(cfg.initial_bath_temperature, pyunits.K),
            bounds=(
                _quantity(cfg.min_bath_temperature, pyunits.K),
                _quantity(cfg.max_bath_temperature, pyunits.K),
            ),
            units=pyunits.K,
            doc="Bath temperature at the end of the step.",
        )
        self.register_io_variable(self.bath_temperature, role="output")

    def _previous_bath_temperature(self, t):
        """The bath temperature at the end of the previous step."""
        return self.bath_temperature[t - 1] if t > 0 else self.initial_bath_temperature

    def _step_over_capacity(self, tb):
        """``dt / C`` in K/kW for the bath plus the metal pad.

        Each balance is written as a temperature change equal to this factor times
        flows in kW, so every coefficient is of order 0.01 to 1. Multiplying
        through by the capacity would put 5e7 next to 3e-3 in one row, and HiGHS
        would report an optimum that fails its own feasibility check.
        """
        capacity = self.bath_mass * self.bath_specific_heat + self.metal_heat_capacity
        return pyunits.convert(tb.dt / capacity, pyunits.K / pyunits.kW)

    def _build_linear(self, tb) -> None:
        """Linear fidelity: the bath temperature follows the change in power.

        ``T[t] - T[t-1] = gain * (P[t] - P[t-1]) / n_cells`` with the gain
        ``linear_response_time / C`` in K/kW. It depends on the power, not on the
        step length, so a given power profile gives the same temperatures at every
        ``dt``. It is a quasi-steady map with no heat loss: a change in power
        stays in the temperature for as long as the power does.
        """
        cfg = self.config
        n_cells = cfg.n_cells
        self.declare_process_parameter(
            "linear_response_time",
            cfg.linear_response_time,
            pyunits.hr,
            "Time over which a change in power acts on the bath in the Linear "
            "model; the gain is this time over the heat capacity.",
            bounds=(0.0, None),
        )
        rated_ka = _quantity(cfg.rated_current, pyunits.kA)
        rated_power_kw = (
            _quantity(cfg.cell_emf, pyunits.V)
            + _quantity(cfg.cell_voltage_slope, pyunits.V / pyunits.kA) * rated_ka
        ) * rated_ka
        self.declare_process_parameter(
            "initial_power_electrical",
            n_cells * rated_power_kw,
            pyunits.kW,
            "Potline power before step 0 (rated by default). Fixed and "
            "registered as rolling-horizon initial state.",
            regressable=False,
        )
        tb.register_initial_state(self.initial_power_electrical)
        capacity = self.bath_mass * self.bath_specific_heat + self.metal_heat_capacity
        gain = pyunits.convert(
            self.linear_response_time / capacity, pyunits.K / pyunits.kW
        )

        @self.Constraint(
            tb.time_index,
            doc="T[t] - T[t-1] = gain * (P[t] - P[t-1]) / n_cells, with the "
            "gain linear_response_time / heat capacity.",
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
        the process heat ``w * aluminum_output[t] / n``.
        Losses go through the top gas, the side ledge (in series with its
        ledge-to-ambient resistance at the fixed ledge thickness) and the bottom
        (metal-to-lining in series with lining-to-ambient). Every term is at the
        end of the step, and the equation is linear in ``T[t]``.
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
            doc="Backward-Euler bath energy balance with fixed bath mass and "
            "ledge; the process heat is proportional to aluminum_output, so it "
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
                b.aluminum_output[t] / n_cells, pyunits.kg / pyunits.hr
            )
            heat_in = b.power_electrical[t] / n_cells
            heat_out = pyunits.convert(losses, pyunits.kW) + pyunits.convert(
                reaction, pyunits.kW
            )
            return b.bath_temperature[t] - b._previous_bath_temperature(
                t
            ) == step_over_capacity * (heat_in - heat_out)
