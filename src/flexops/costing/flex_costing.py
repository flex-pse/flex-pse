"""FlexCosting: the costing block that wraps EECO.

``FlexCosting`` subclasses IDAES :class:`FlowsheetCostingBlockData` for its
registration/CapEx machinery and organizes every cost into two sub-blocks it
owns:

* **``opex``** — all operating cost: **electricity** and **fuel** cost (both
  delegated to the external EECO package via the :mod:`flexops.costing.opex`
  bridge), a user-defined **fixed operating cost** (maintenance/labor/chemicals),
  and any **scalar operating cost** (non-energy flows/supplies/products priced
  natively in flex-pse, never through EECO), less any **demand-response
  revenue** (EECO's demand-response module). ``opex.total_operating_cost`` is
  that net and is re-exposed as :attr:`aggregate_operating_cost`.
* **``capex``** — capital cost. In v0 an **empty placeholder**
  (``total_capital_cost == 0``, re-exposed as :attr:`aggregate_capital_cost`);
  later milestones aggregate per-unit capital costs into it. Capital cost enters
  the objective **only in design mode** (:meth:`set_design_mode`); the
  operations-mode objective is :attr:`aggregate_operating_cost` alone.

Every quantity FlexCosting exposes is a decision-visible ``Var`` defined by an
equality ``Constraint`` (not a bare ``Expression``), so aggregate power, the
per-line-item costs, the annualized cost, and the totals are all first-class
model variables.

**Energy carriers.** FlexCosting aggregates every registered power draw into an
indexed kW series :attr:`aggregate_power` ``[t, carrier]``: ``"electrical"`` and
one carrier per distinct **thermal** temperature (``"thermal@<T>K"`` — heat duties
at different temperatures are never summed together). Electricity is billed
through EECO via ``add_electricity_cost``, unless ``energy_prices`` gives its
carrier a price — a carrier priced there is billed natively as
``Σ_t price[t] × quantity[t] × dt`` and never reaches EECO. That price may be one
value for the whole horizon, one per time point, or a Pyomo component indexed
over the horizon (so it can be a model Param or Var).

**Fuel is a volume, not a power.** A combustible fuel is metered and billed on
volume, so every fuel-usage flow a unit registered
(:meth:`~flexops.core.ops_block.OpsBlockData.register_fuel_usage`) is aggregated
separately into :attr:`aggregate_fuel_usage` ``[t, fuel]`` in EECO's m³/hr and
billed via ``add_fuel_cost`` against the same tariff. Fuels are discovered from
the model, so there is nothing to declare on this block. flex-pse assumes **no**
heating value: if a tariff prices gas on an energy basis, converting it is EECO's
job. FlexCosting writes **no** tariff cost math of its own (that is EECO's).

Construction-order invariant: FlexCosting may be constructed before any units
exist, because all aggregation and the EECO call are deferred to
:meth:`cost_process`, which **pulls** every unit's registered power and fuel usage
from the model (via :func:`~flexops.core.registration.iter_io_registry`).
"""

import dataclasses
from collections.abc import Mapping, Sequence, Sized
from typing import Any

import numpy as np
import pandas as pd
import pyomo.environ as pyo
from idaes.core import FlowsheetCostingBlockData, declare_process_block_class
from pyomo.common.config import ConfigValue, NonNegativeInt
from pyomo.core.base.units_container import UnitsError
from pyomo.environ import units as pyunits
from pyomo.util.check_units import assert_units_consistent, assert_units_equivalent

from flexcore import nomenclature as nm
from flexcore.config.schema import DRConfig
from flexcore.exceptions import FlexConfigError, FlexSolverError
from flexcore.logger import get_logger
from flexops.core.registration import iter_io_registry
from flexops.costing.demand_response import (
    add_dr_revenue,
    check_dr_history,
    check_dr_resolution,
    evaluate_dr_revenue,
    resolve_dr_program,
)
from flexops.costing.opex import (
    _ELECTRIC,
    _GAS,
    EECO_GAS_USAGE_UNITS,
    EECO_POWER_UNITS,
    _charge_dict,
    add_electricity_cost,
    add_fuel_cost,
    currency_units,
    evaluate_cost,
    evaluate_fuel_cost,
    load_tariff,
    measured_peaks,
    merge_tariffs,
    previous_demand_dict,
    tariff_currency_units,
)

_log = get_logger(__name__)


def capital_recovery_factor(rate: float, lifetime_years: float) -> float:
    """Return the annual capital recovery factor.

    Args:
        rate: Effective annual rate, as a fraction.
        lifetime_years: Asset lifetime in years, greater than 0.

    Returns:
        The fraction of overnight cost charged per year.
    """
    if rate == 0:
        return 1.0 / lifetime_years
    growth = (1 + rate) ** lifetime_years
    return rate * growth / (growth - 1)


def _is_multi_tariff_source(source) -> bool:
    """Whether a configured tariff source holds several tariffs to merge.

    Distinguishes the multi-tariff forms from the single-source forms
    :func:`~flexops.costing.opex.load_tariff` already accepts, which include a
    records ``list[dict]`` and a ``{"tariff_data": [...]}`` payload:

    * a mapping is multi-tariff unless it carries the ``"tariff_data"`` key;
    * a sequence is multi-tariff unless its entries are row records (dicts
      without a ``"tariff_data"`` key).

    Args:
        source: The configured ``tariff_file``/``tariff`` value.

    Returns:
        ``True`` if ``source`` should go to
        :func:`~flexops.costing.opex.merge_tariffs`.
    """
    if isinstance(source, Mapping):
        return "tariff_data" not in source
    if isinstance(source, (str, bytes)) or not isinstance(source, Sequence):
        return False
    # A list of {"tariff_data": ...} payloads is several tariffs, not row records.
    return len(source) > 0 and not all(
        isinstance(item, Mapping) and "tariff_data" not in item for item in source
    )


def _price_mapping_domain(field: str):
    """Return a ConfigValue domain validating a carrier name -> price mapping.

    Args:
        field: The config field the domain validates, named in errors.

    Returns:
        A domain taking the configured mapping (or ``None``) and returning it
        as a dict (``{}`` for ``None``).

    Raises:
        FlexConfigError: From the domain, if the value is not a mapping, a key
            is not a string, or a price is itself a mapping.
    """

    def domain(value):
        if value is None:
            return {}
        if not isinstance(value, Mapping):
            raise FlexConfigError(
                f"{field} must be a mapping of carrier or fuel name to a price; "
                f"got {type(value).__name__}.",
                field=field,
                value=value,
            )
        for name, price in value.items():
            if not isinstance(name, str):
                raise FlexConfigError(
                    f"{field} keys must be carrier or fuel names (strings); got "
                    f"{name!r}.",
                    field=field,
                    value=name,
                )
            if isinstance(price, Mapping):
                raise FlexConfigError(
                    f"{field}[{name!r}] is a mapping, which would be costed over "
                    "its keys. A price is a single value, an array-like with one "
                    "value per time point, or a Pyomo component indexed over the "
                    "horizon.",
                    field=field,
                    value=price,
                )
        return dict(value)

    return domain


def _price_terms(field: str, name: str, value, n_points: int):
    """Normalize one configured price to a scalar, or one value per time point.

    Recognizes the three price forms, in the order they must be tested: a Pyomo
    component (indexed over the horizon, or a scalar Param/expression), an
    array-like of per-period values, or a plain number. A Pyomo scalar component
    is ``Sized`` with length 1, so the component check has to come first.

    Args:
        field: The config field the price came from, for error messages.
        name: The carrier or fuel name, for error messages.
        value: The configured price.
        n_points: The number of time points a per-period price must cover.

    Returns:
        The price itself when scalar, or a ``list`` of ``n_points`` per-period
        prices (in index-set order for an indexed component).

    Raises:
        FlexConfigError: If a per-period price does not have exactly ``n_points``
            values.
    """
    is_indexed = getattr(value, "is_indexed", None)
    if callable(is_indexed):
        if not is_indexed():
            return value
        index = value.index_set()
        if len(index) != n_points:
            raise FlexConfigError(
                f"{field}[{name!r}] is indexed by {index.name!r}, which has "
                f"{len(index)} members, but the horizon has {n_points} time points. "
                "An indexed price needs exactly one value per time point.",
                field=field,
                value=name,
            )
        return [value[i] for i in index]
    if isinstance(value, Sized):
        if len(value) != n_points:
            raise FlexConfigError(
                f"{field}[{name!r}] has {len(value)} values, but the horizon "
                f"has {n_points} time points. A price is either a single value or "
                "an array-like with exactly one value per time point.",
                field=field,
                value=name,
            )
        return list(value)
    return value


def _price_in_units(price, per_quantity_units):
    """Give a dimensionless price the units of the quantity it is billed on.

    A price that already carries units is returned untouched, so a price whose
    units do not reconcile with its carrier still fails the unit-consistency
    check rather than being silently reinterpreted.

    Args:
        price: A price value, with or without Pyomo units.
        per_quantity_units: The units to assume when it has none, as currency over
            the metered quantity (e.g. ``USD/kWh`` for a power carrier).

    Returns:
        The units-carrying price.
    """
    try:
        assert_units_equivalent(price, pyunits.dimensionless)
    except UnitsError:
        return price
    return price * per_quantity_units


def _dr_config_domain(value):
    """Accept a demand-response program, or part of one, as a DRConfig or data.

    The program is validated when the block builds, once any ``dr_file`` part
    is merged in (see :func:`~flexops.costing.demand_response.resolve_dr_program`).

    Args:
        value: A :class:`~flexcore.config.schema.DRConfig`, a mapping of some or
            all of its fields, or ``None``.

    Returns:
        ``value``; a mapping is copied.

    Raises:
        FlexConfigError: If ``value`` is none of these.
    """
    if value is None or isinstance(value, DRConfig):
        return value
    if isinstance(value, Mapping):
        return dict(value)
    raise FlexConfigError(
        "demand_response must be a DRConfig or a mapping of its fields; got "
        f"{type(value).__name__}.",
        field="demand_response",
    )


def _optional_rate_domain(value):
    """Validate an optional annual rate (a fraction, or ``None`` for unset).

    Args:
        value: A float-like rate, or ``None``.

    Returns:
        The rate as a float, or ``None``.

    Raises:
        FlexConfigError: If ``value`` is not None and not float-convertible.
    """
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise FlexConfigError(
            f"interest_rate must be a fraction (e.g. 0.06) or None; got {value!r}.",
            field="interest_rate",
            value=value,
        ) from exc


@dataclasses.dataclass
class OperatingCostBreakdown:
    """Categorized operating cost from :meth:`FlexCostingData.report_cost`.

    Every value is a magnitude in the report's currency (:attr:`CostReport.currency`).

    Attributes:
        electricity: EECO post-hoc electricity bill on the realized aggregate
            power.
        fuel: EECO post-hoc fuel bill on the realized volumetric usage, summed
            over every fuel found in the model; ``0`` when none burns fuel.
        fixed: The configured fixed operating cost (a constant).
        scalar: Non-energy scalar operating cost summed over registered
            scalar-cost entries; ``0`` when none registered.
        dr_revenue: Demand-response revenue (subtracted), settled ex post on
            the realized power; ``0`` without a demand-response program.
        total: ``electricity + fuel + fixed + scalar - dr_revenue``.
        imports: Import cost per natively priced carrier, keyed like
            ``energy_prices``; ``None`` unless
            ``report_cost(..., split_imports_exports=True)``. Tariff-billed
            carriers are left out.
        exports: Export revenue per natively priced carrier, as a positive
            magnitude (net cost is ``imports[c] - exports[c]``); ``None`` unless
            ``split_imports_exports=True``.
    """

    electricity: float
    fuel: float
    fixed: float
    scalar: float
    dr_revenue: float
    total: float
    imports: dict[str, float] | None = None
    exports: dict[str, float] | None = None


@dataclasses.dataclass
class CapitalCostBreakdown:
    """Categorized capital cost from :meth:`FlexCostingData.report_cost`.

    Every value is a magnitude in the report's currency (:attr:`CostReport.currency`).

    Attributes:
        by_component: Per-unit capital cost keyed by unit block name; ``{}`` in
            v0 (the capex block is an empty placeholder).
        total: Sum over ``by_component``; ``0`` in v0.
    """

    by_component: dict[str, float]
    total: float


@dataclasses.dataclass
class CostReport:
    """The reported, categorized cost from :meth:`FlexCostingData.report_cost`.

    Attributes:
        operating: The :class:`OperatingCostBreakdown`.
        capital: The :class:`CapitalCostBreakdown`.
        total: ``operating.total + capital.total``.
        currency: The currency every value in this report is a magnitude in —
            the costing block's ``base_currency`` as a string (e.g. ``"USD"``),
            which is the tariff sheet's basis when a tariff is given and the
            configured ``currency`` otherwise.
    """

    operating: OperatingCostBreakdown
    capital: CapitalCostBreakdown
    total: float
    currency: str


@dataclasses.dataclass
class ScalarCostSpec:
    """A non-energy scalar cost registered on FlexCosting (never billed via EECO).

    Attributes:
        name: The cost's name (e.g. ``"water"``, ``"chemicals"``).
        quantity: The time-indexed ``Var``/``Expression`` being costed (a rate).
        price: The signed price per unit quantity (positive = cost, negative =
            revenue/credit).
        quantity_units: The Pyomo units ``quantity`` is converted to before
            costing (a rate, e.g. ``m**3/hr``); a quantity that does not convert
            raises, forcing unit consistency.
        unit: The unit block this cost is attributed to, or ``None`` for a
            facility-level cost; recorded for per-unit cost attribution.
    """

    name: str
    quantity: Any
    price: float
    quantity_units: Any
    unit: Any = None


@dataclasses.dataclass
class _SizingEntry:
    """A registered sizing Var and its (optional) capex-defining constraint.

    Attributes:
        var: The sizing ``Var`` (e.g. a battery/tank capacity) modes fix/unfix.
        capex_constraint: The constraint modes (de)activate, or ``None``.
    """

    var: Any
    capex_constraint: Any | None


@declare_process_block_class("FlexCosting")
class FlexCostingData(FlowsheetCostingBlockData):
    """EECO-backed costing block with ``opex``/``capex`` sub-blocks (module docstring).

    Example:
        >>> import pyomo.environ as pyo
        >>> from pyomo.environ import units as pyunits
        >>> import flexops as fo
        >>> m = pyo.ConcreteModel()
        >>> m.time_block = fo.TimeBlock(
        ...     start_date="2025-07-08", end_date="2025-07-09",
        ...     time_step=1 * pyunits.hr,
        ... )
        >>> m.costing = fo.FlexCosting(  # doctest: +SKIP
        ...     time_block=m.time_block, tariff_file="tariff.json",
        ... )
    """

    CONFIG = FlowsheetCostingBlockData.CONFIG()
    CONFIG.declare(
        "time_block",
        ConfigValue(
            default=None,
            description="The fo.TimeBlock instance whose time_index/dt/"
            "datetime_index this costing aggregates and bills against. Required.",
        ),
    )
    CONFIG.declare(
        "tariff_file",
        ConfigValue(
            default=None,
            description="Path to an EECO tariff file, or several to merge: a list "
            "of paths, or a mapping of EECO utility ('electric'/'gas') to path to "
            "also assign each file to a utility. At most one of tariff_file or "
            "tariff; omit both to price every carrier from energy_prices.",
        ),
    )
    CONFIG.declare(
        "tariff",
        ConfigValue(
            default=None,
            description="An already-loaded EECO tariff object (or a list/mapping "
            "of them to merge, as for tariff_file). At most one of tariff or "
            "tariff_file.",
        ),
    )
    CONFIG.declare(
        "energy_prices",
        ConfigValue(
            default=None,
            domain=_price_mapping_domain("energy_prices"),
            description="Optional native prices, as a mapping of carrier or fuel "
            "name to its price. Keys are 'electrical' or a registered fuel name. A "
            "price is a single value (flat over the horizon), an array-like with "
            "one value per time point, or a Pyomo component indexed over the "
            "horizon (so the price may itself be a model Param or Var); anything "
            "with the wrong number of values raises. A price may carry Pyomo units "
            "(0.12 * currency_units('USD') / pyunits.kWh) or be a bare number, "
            "which is read in the currency over the carrier's metered quantity — "
            "kWh for a power carrier, m**3 for a fuel. A carrier priced here is "
            "billed natively and is NOT sent to EECO, so it needs no tariff.",
        ),
    )
    CONFIG.declare(
        "export_prices",
        ConfigValue(
            default=None,
            domain=_price_mapping_domain("export_prices"),
            description="Optional prices paid for exports, as a mapping of carrier "
            "or fuel name to its price, in the same forms and units as "
            "energy_prices. Each key needs a native energy_prices entry, and its "
            "export price must not exceed that import price at any time point. A "
            "carrier priced here has its net series split into non-negative "
            "import_<carrier> and export_<carrier>, billed at the import and "
            "export prices; the model stays an LP because exporting is never more "
            "profitable than importing is costly. A carrier left out credits "
            "exports at its import price (net metering).",
        ),
    )
    CONFIG.declare(
        "decomposition_type",
        ConfigValue(
            default=None,
            description="Optional EECO decomposition of net electrical power and "
            "fuel usage into imports and exports on the tariff path, e.g. "
            "'linear', so "
            "the tariff's export charges apply to an exporting site. Passed "
            "straight to EECO, which owns the available types and whether they "
            "are linear. None skips the decomposition. Has no effect on native "
            "prices; use export_prices for those.",
        ),
    )
    CONFIG.declare(
        "currency",
        ConfigValue(
            default="USD",
            domain=str,
            description="Currency basis to use when no tariff is given (a "
            "tariff's own currency basis always wins). Registered as a Pyomo "
            "currency unit, so flat prices must be written in it.",
        ),
    )
    CONFIG.declare(
        "prorate_monthly_charges",
        ConfigValue(
            default=True,
            domain=bool,
            description="Prorate a tariff's monthly-assessed demand charge and "
            "fixed (customer) charge to the horizon length when the horizon is "
            "shorter than the calendar month it starts in. Set False to bill the "
            "full monthly charges regardless of horizon length.",
        ),
    )
    CONFIG.declare(
        "track_previous_demand",
        ConfigValue(
            default=False,
            domain=bool,
            description="Charge demand only above the peak already set this billing "
            "period. Adds opex.previous_demand, a Var fixed at 0 for each electric "
            "demand charge; set it with set_previous_demand. Needs a tariff whose "
            "electric demand charges have a single tier.",
        ),
    )
    CONFIG.declare(
        "consumption_estimate",
        ConfigValue(
            default=None,
            description="Estimated total consumption over the horizon, keyed by "
            "EECO utility ('electric'/'gas'; kWh / m**3). EECO needs it to price "
            "any tier other than a flat top tier.",
        ),
    )
    CONFIG.declare(
        "demand_response",
        ConfigValue(
            default=None,
            domain=_dr_config_domain,
            description="Optional demand-response program, as a "
            "flexcore.config.schema.DRConfig or the equivalent plain data, or the "
            "fields dr_file leaves out. Its revenue is built with EECO and "
            "subtracted from the operating cost. A payment schedule with regions "
            "adds binaries unless every event fixes region_x1.",
        ),
    )
    CONFIG.declare(
        "dr_binary_warning_threshold",
        ConfigValue(
            default=1000,
            domain=NonNegativeInt,
            description="Warn when demand-response payment regions add more "
            "than this many unfixed binary variables. Events with region_x1 "
            "set do not count. This only warns; the formulation is unchanged.",
        ),
    )
    CONFIG.declare(
        "dr_file",
        ConfigValue(
            default=None,
            description="Optional path to a demand-response JSON file: the whole "
            "program, some of its fields (with the rest in demand_response), or a "
            "list of its events. A field given in both is an error.",
        ),
    )
    CONFIG.declare(
        "fixed_operating_cost",
        ConfigValue(
            default=0.0,
            domain=float,
            description="Fixed operating cost in dollars over the horizon "
            "(non-tariff: maintenance, labor, chemicals). Distinct from the "
            "tariff's own fixed charge, which EECO folds into electricity cost.",
        ),
    )
    CONFIG.declare(
        "lifetime_years",
        ConfigValue(
            default=20.0,
            domain=float,
            description="Plant lifetime in years (> 0), used with the effective "
            "rate to form the capital recovery factor that annualizes capital "
            "cost.",
        ),
    )
    CONFIG.declare(
        "discount_rate",
        ConfigValue(
            default=0.08,
            domain=float,
            description="Annual discount rate (fraction, e.g. 0.08 = 8%). Used "
            "alone as the effective rate when interest_rate is unset; otherwise "
            "it deflates interest_rate into a real effective rate. An effective "
            "rate of 0 falls back to straight-line 1/lifetime.",
        ),
    )
    CONFIG.declare(
        "interest_rate",
        ConfigValue(
            default=None,
            domain=_optional_rate_domain,
            description="Optional annual cost of capital (fraction, e.g. 0.06). "
            "When given, the capital recovery factor uses the effective rate "
            "(1 + interest_rate) / (1 + discount_rate) - 1. Leave unset to use "
            "discount_rate alone.",
        ),
    )

    # -- required FlowsheetCostingBlockData overloads ---------------------

    def build_global_params(self) -> None:
        """Resolve the tariff (if any) and set the base currency.

        Called during :meth:`build`. When a tariff is given the base currency is
        the tariff sheet's currency basis (EECO tariffs are dollar-based → ``USD``,
        from the charge ``units`` column); otherwise it is the configured
        ``currency``. Every operating-cost expression FlexCosting builds is
        labeled with it. EECO's own cost expressions are dimensionless dollars,
        so FlexCosting casts them to this currency (:meth:`cost_process`).

        Also records which utilities the tariff prices, so :meth:`cost_process`
        can tell a carrier the tariff covers from one it does not.
        """
        self._tariff = self._resolve_tariff()
        if self._tariff is None:
            self._currency = currency_units(self.config.currency)
            self._tariff_utilities: set[str] = set()
        else:
            self._currency = tariff_currency_units(self._tariff)
            self._tariff_utilities = set(self._tariff["utility"].dropna().unique())
        self.base_currency = self._currency
        self.base_period = pyunits.year

    def _resolve_tariff(self):
        """Load the tariff from config, or ``None`` when pricing is all native.

        Accepts a single source, a sequence of sources to merge, or a mapping of
        EECO utility to source to merge *and* assign per utility — several files
        always collapse into one ``rate_data`` frame, whose ``utility`` column is
        what selects rows per leg.

        Returns:
            The loaded EECO tariff object, or ``None`` if no tariff was given.

        Raises:
            FlexConfigError: If both ``tariff_file`` and ``tariff`` are given, or
                if neither is and ``energy_prices`` is empty (nothing would price
                the model).
        """
        tariff_file = self.config.tariff_file
        tariff = self.config.tariff
        if tariff_file is not None and tariff is not None:
            raise FlexConfigError(
                "Provide at most one of tariff_file (a path, or several to merge) "
                "or tariff (an already-loaded EECO tariff object); got both.",
                field="tariff_file",
                value=tariff_file,
            )
        source = tariff_file if tariff_file is not None else tariff
        if source is None:
            if not self.config.energy_prices:
                raise FlexConfigError(
                    "Nothing prices this costing block: give a tariff "
                    "(tariff_file= or tariff=) or a native price per carrier "
                    "(energy_prices={'electrical': 0.12 * currency_units('USD') / "
                    "pyunits.kWh}).",
                    field="tariff_file",
                    value=None,
                )
            return None
        if _is_multi_tariff_source(source):
            return merge_tariffs(source)
        return load_tariff(source)

    def build_process_costs(self) -> None:
        """No-op: flex-native process costs are built in :meth:`cost_process`.
        Required override from IDAES `FlowsheetCostingBlockData`."""

    def initialize_build(self) -> None:
        """No-op: FlexCosting builds only Vars/Constraints/Params, nothing to init.
        Required override from IDAES `FlowsheetCostingBlockData`."""

    # -- build (construction time; no aggregation, no EECO call) ----------

    def build(self) -> None:
        """Validate config, load the tariff, init empty registries.

        Loads the tariff but builds **no** aggregation, **no**
        ``opex``/``capex`` sub-blocks, and **no** DR constraints here — everything
        is deferred to
        :meth:`cost_process` so the block may be constructed before any units
        exist (the construction-order invariant).

        Raises:
            FlexConfigError: If not exactly one of ``tariff_file``/``tariff`` is
                given, ``time_block`` is missing, an ``export_prices`` key has no
                ``energy_prices`` entry, a per-period price does not have one
                value per time point, or the demand-response program (from
                ``dr_file`` and ``demand_response``) cannot be read or is invalid.
        """
        # super().build() runs build_global_params, which resolves the tariff
        # (exclusivity check) and sets self._tariff, self._currency, base_currency.
        super().build()

        if self.config.time_block is None:
            raise FlexConfigError(
                "FlexCosting requires a time_block=fo.TimeBlock instance.",
                field="time_block",
                value=None,
            )

        # dr_program: the demand-response program as built (a DRConfig, or None),
        # assembled from dr_file and demand_response and validated as a whole.
        self.dr_program = resolve_dr_program(
            self.config.demand_response, self.config.dr_file
        )

        # Normalize every configured price to a scalar or one value per time point.
        # This is the earliest point the horizon length is known, so it is where a
        # misaligned price array fails.
        # Pyomo stores a ConfigValue default verbatim without running its domain,
        # so an unset energy_prices is None rather than the domain's {}.
        n_points = self.config.time_block.n_points
        self._prices: dict[str, Any] = {
            name: _price_terms("energy_prices", name, value, n_points)
            for name, value in (self.config.energy_prices or {}).items()
        }
        self._export_prices: dict[str, Any] = {
            name: _price_terms("export_prices", name, value, n_points)
            for name, value in (self.config.export_prices or {}).items()
        }

        for name in self._export_prices:
            if name not in self._prices:
                raise FlexConfigError(
                    f"export_prices[{name!r}] needs a native import price to compare "
                    f"against: give energy_prices={{{name!r}: ...}} as well.",
                    field="export_prices",
                    value=name,
                )

        # _registered_power: units that opted into this costing package. Power
        # AGGREGATION does not read this -- it pulls from the model in
        # cost_process so it is construction-order independent.
        self._registered_power: list[tuple[Any, Any, nm.PowerKind]] = []
        # _registered_sizing: sizing Vars + capex constraints the modes toggle.
        self._registered_sizing: list[_SizingEntry] = []
        # Non-energy scalar costs registered on this block. (Fuels need no
        # registration here -- cost_process discovers them from the model.)
        self._registered_scalar_costs: dict[str, ScalarCostSpec] = {}

    # -- registration ---------------

    def register_unit_power(self, unit, var, kind: nm.PowerKind) -> None:
        """Record that ``unit`` associated a power draw with this costing package.

        Called by :meth:`~flexops.core.ops_block.OpsBlockData.register_power` when
        a unit is built with ``costing_package=`` set. The record is the explicit
        unit↔costing association used for capex attribution; power aggregation in
        :meth:`cost_process` pulls from the model instead, so it
        does not depend on this being called.

        Args:
            unit: The unit block registering the draw.
            var: The unit's power-draw ``Var`` (kW).
            kind: The :class:`~flexcore.nomenclature.PowerKind` of the draw.
        """
        self._registered_power.append((unit, var, kind))

    def register_sizing_variable(self, var, capex_constraint=None) -> None:
        """Register a sizing Var (and its capex constraint) for the mode toggles.

        Args:
            var: A sizing ``Var`` (e.g. battery/tank capacity) that
                :meth:`set_operations_mode`/:meth:`set_design_mode` fix/unfix.
            capex_constraint: The capex-defining constraint the modes
                (de)activate, or ``None``.
        """
        self._registered_sizing.append(_SizingEntry(var, capex_constraint))

    def register_scalar_cost(
        self, name: str, quantity, price: float, quantity_units, *, unit=None
    ) -> ScalarCostSpec:
        """Register a non-energy scalar operating cost (never billed via EECO).

        Costs an arbitrary time-indexed rate as ``price × Σ_t quantity[t] × dt`` —
        e.g. water withdrawal per m³, chemical dosing per kg, or a product-revenue
        credit (a negative ``price``). Built entirely in flex-pse; EECO is not
        involved.

        Args:
            name: The cost's name.
            quantity: A time-indexed ``Var``/``Expression`` (a rate).
            price: The signed price per unit quantity, in the currency basis
                (positive = cost, negative = revenue/credit).
            quantity_units: The Pyomo units ``quantity`` is converted to before
                costing (a rate, e.g. ``m**3/hr``).
            unit: The unit block this cost is attributed to, or ``None`` for a
                facility-level cost; recorded for per-unit cost attribution.

        Returns:
            The stored :class:`ScalarCostSpec`.

        Raises:
            FlexConfigError: If ``name`` was already registered.
        """
        if name in self._registered_scalar_costs:
            raise FlexConfigError(
                f"Scalar cost {name!r} is already registered.",
                field="name",
                value=name,
            )
        spec = ScalarCostSpec(
            name=name,
            quantity=quantity,
            price=price,
            quantity_units=quantity_units,
            unit=unit,
        )
        self._registered_scalar_costs[name] = spec
        return spec

    # -- carrier helpers --------------------------------------------------

    @staticmethod
    def _carrier_key(record) -> str:
        """Return the aggregation carrier key for a power record.

        Electrical draws share one ``"electrical"`` carrier; thermal draws use a
        per-temperature label (``"thermal@<T>K"``) so duties at different
        temperatures never mix.

        Args:
            record: A :class:`~flexops.core.registration.PowerRecord`.

        Returns:
            The carrier key string.
        """
        if record.kind is nm.PowerKind.THERMAL:
            temp_k = pyo.value(pyunits.convert(record.temperature, pyunits.K))
            return f"thermal@{temp_k:.6g}K"
        return "electrical"

    # -- cost_process (all aggregation + the EECO call, deferred here) ----

    def cost_process(self) -> None:
        """Aggregate energy, build the ``opex``/``capex`` blocks, enter operations mode.

        Overrides the parent ``FlowsheetCostingBlockData.cost_process`` (whose
        ``aggregate_capital_cost`` Var would collide with the flex-native
        names): FlexCosting builds its own flex-native Vars/Constraints and does
        not invoke the parent aggregation machinery. Every derived quantity is a
        ``Var`` defined by an ``eq_<name>`` equality ``Constraint``.
        """
        tb = self.config.time_block
        cur = self._currency
        dt_hours = pyo.value(pyunits.convert(tb.dt, pyunits.hr))

        self._build_composition_aggregates()
        self._build_power_aggregation(tb)
        self._build_fuel_aggregation(tb)
        self._build_opex(tb, cur, dt_hours)
        self._build_capex(cur)
        self._build_totals_and_annualization(tb, cur)

        self.set_operations_mode()  # default final state (scheduling first)

    def _build_composition_aggregates(self) -> None:
        """Build every PlantBlock's/NetworkBlock's own aggregation Expressions.

        Those totals are deferred exactly as this block's are: a plant may be
        built before its units (the frozen api-freeze script does), so it cannot
        aggregate at its own construction. Costing is the natural trigger — it
        is the point at which the model is declared complete — so it drives
        them here. Duck-typed on ``_build_aggregates`` so this module needs no
        import of the composition layer; the call is idempotent.
        """
        for block in self.model().component_data_objects(pyo.Block, descend_into=True):
            build_aggregates = getattr(block, "_build_aggregates", None)
            if callable(build_aggregates):
                build_aggregates()

    def _build_power_aggregation(self, tb) -> None:
        """Build the indexed per-carrier kW aggregation (Var + Constraint).

        Defines ``aggregate_power[t, carrier]`` in kW, one carrier per
        ``"electrical"`` and ``"thermal@<T>K"``. ``pyunits.convert(v[t], kW)``
        loudly rejects any term that is not a power. Also exposes the API-freeze
        ``aggregate_electrical_power`` (a Reference) and a temperature-blind
        ``aggregate_thermal_power`` total.

        Electricity is a resource, and what the plant buys of it crosses the
        boundary at its ``GridConnection`` units. So the electrical carrier is the
        sum of their ``net_import``, not of the units' draws: power made and used on
        site, by a CHP, solar or a battery, never reaches the tariff. With no
        ``GridConnection`` the plant buys no electricity and the carrier is zero.
        Thermal carriers are still the sum of the units' registered thermal draws.

        Raises:
            FlexConfigError: If a unit draws electricity or a fuel without
                connecting its utility port to a resource.
        """
        from flexops.core.resources import (  # deferred: resources imports units
            check_draws_accounted,
        )

        check_draws_accounted(self.model())
        self._connections: dict[str, list] = {}
        for block, registry in iter_io_registry(self.model()):
            for carrier in {r.resource for r in registry.boundary} & set(
                nm.UtilityCarrier
            ):
                self._connections.setdefault(str(carrier), []).append(block)
        grid = self._connections.get(nm.UtilityCarrier.ELECTRICITY, [])
        vars_by_carrier: dict[str, list] = {"electrical": [c.net_import for c in grid]}
        for _block, registry in iter_io_registry(self.model()):
            for rec in registry.power:
                if rec.kind is not nm.PowerKind.ELECTRICAL:
                    vars_by_carrier.setdefault(self._carrier_key(rec), []).append(
                        rec.var
                    )

        carriers = sorted(vars_by_carrier)
        thermal_carriers = [c for c in carriers if c.startswith("thermal@")]

        self.aggregate_power = pyo.Var(
            tb.time_index,
            carriers,
            initialize=0.0,
            units=pyunits.kW,
            doc="Aggregate power by carrier (kW).",
        )

        def _agg_rule(_b, t, carrier):
            terms = vars_by_carrier[carrier]
            return self.aggregate_power[t, carrier] == (
                sum(pyunits.convert(v[t], pyunits.kW) for v in terms) + 0 * pyunits.kW
            )

        self.eq_aggregate_power = pyo.Constraint(
            tb.time_index, carriers, rule=_agg_rule
        )

        # API-freeze accessors: electrical (a Reference) + a temperature-blind
        # thermal total (its own Var + Constraint, 0 when no thermal draws).
        self.aggregate_electrical_power = pyo.Reference(
            self.aggregate_power[:, "electrical"]
        )
        self.aggregate_thermal_power = pyo.Var(
            tb.time_index,
            initialize=0.0,
            units=pyunits.kW,
            doc="Aggregate thermal duty across all temperatures (kW).",
        )

        def _therm_rule(_b, t):
            return self.aggregate_thermal_power[t] == (
                sum(self.aggregate_power[t, c] for c in thermal_carriers)
                + 0 * pyunits.kW
            )

        self.eq_aggregate_thermal_power = pyo.Constraint(
            tb.time_index, rule=_therm_rule
        )

    def _build_fuel_aggregation(self, tb) -> None:
        """Build the indexed per-fuel volumetric aggregation (Var + Constraint).

        A fuel is bought at its ``GasConnection`` units, so
        ``aggregate_fuel_usage[t, fuel]`` is the sum of their ``net_import``, in
        EECO's m³/hr, with no heating value applied. A fuel with no
        ``GasConnection`` is made and used on site, like biogas, so it isn't billed
        and needs no price. Runs after :meth:`_build_power_aggregation`, which finds
        the connections and checks every draw is connected.
        """
        vars_by_fuel = {
            name: [c.net_import for c in connections]
            for name, connections in self._connections.items()
            if name != nm.UtilityCarrier.ELECTRICITY
        }
        self._fuel_names = sorted(vars_by_fuel)
        self.aggregate_fuel_usage = pyo.Var(
            tb.time_index,
            self._fuel_names,
            initialize=0.0,
            units=EECO_GAS_USAGE_UNITS,
            doc=f"Aggregate fuel usage by fuel ({EECO_GAS_USAGE_UNITS}).",
        )

        def _agg_rule(_b, t, fuel):
            return self.aggregate_fuel_usage[t, fuel] == sum(
                pyunits.convert(v[t], EECO_GAS_USAGE_UNITS) for v in vars_by_fuel[fuel]
            )

        self.eq_aggregate_fuel_usage = pyo.Constraint(
            tb.time_index, self._fuel_names, rule=_agg_rule
        )

    def _price_for(self, carrier: str, per_quantity_units, *, export: bool = False):
        """Return the configured native price for ``carrier``, or ``None``.

        A carrier priced here is billed natively and never sent to EECO. The
        normalized price is read from the registry ``build`` validated, and any
        dimensionless value is given ``per_quantity_units`` — inference happens
        here, at the leg being billed, because only the caller knows what quantity
        the carrier is metered on.

        Args:
            carrier: A power carrier key (``"electrical"``) or a fuel name.
            per_quantity_units: Units to assume for a bare price, as currency over
                the metered quantity (e.g. ``USD/kWh``).
            export: Read the ``export_prices`` entry instead of ``energy_prices``.

        Returns:
            ``None`` if not priced, a units-carrying price for a flat price, or a
            ``{time point: units-carrying price}`` dict for a per-period price.
        """
        terms = (self._export_prices if export else self._prices).get(carrier)
        if terms is None:
            return None
        if isinstance(terms, list):
            return {
                t: _price_in_units(price, per_quantity_units)
                for t, price in zip(
                    self.config.time_block.time_index, terms, strict=True
                )
            }
        return _price_in_units(terms, per_quantity_units)

    def _require_metered(self) -> None:
        """Fail if a native price names a carrier that nothing meters.

        Only a ``GridConnection`` or a ``GasConnection`` brings electricity or
        natural gas into the plant, and only what crosses it is billed. A price for
        a carrier with no connection would bill ``0`` and look like a working model.

        Raises:
            FlexConfigError: If ``energy_prices`` or ``export_prices`` has a key,
                other than a thermal one, with no connection behind it.
        """
        metered = {"electrical": nm.UtilityCarrier.ELECTRICITY} | {
            str(c): c
            for c in nm.UtilityCarrier
            if c is not nm.UtilityCarrier.ELECTRICITY
        }
        for key in [*self._prices, *self._export_prices]:
            if key.startswith("thermal"):
                continue
            carrier = metered.get(key)
            if carrier is None or str(carrier) not in self._connections:
                raise FlexConfigError(
                    f"{key!r} is priced, but nothing meters it: add a "
                    f"{'GridConnection' if key == 'electrical' else 'GasConnection'} "
                    "to bring it into the plant, or drop the price. A price on a "
                    "carrier with no connection would bill 0.",
                    field="energy_prices",
                    value=key,
                )

    def _require_priced(self, carrier: str, utility: str) -> None:
        """Fail if nothing prices ``carrier`` — neither a flat price nor a tariff.

        Without this an unpriced carrier would silently contribute ``0`` to the
        bill, which looks like a working model rather than a missing tariff.

        Args:
            carrier: The carrier/fuel name, named in the error.
            utility: The EECO utility that would have to price it (``None``
                without EECO, when there can be no tariff either).

        Raises:
            FlexConfigError: If no native price covers ``carrier`` and the tariff
                does not cover ``utility``.
        """
        if carrier in self._prices:
            return
        if utility in self._tariff_utilities:
            return
        if self._tariff is None:
            raise FlexConfigError(
                f"Nothing prices the {carrier!r} carrier: there is no tariff and "
                f"energy_prices has no {carrier!r} entry. Give it a flat price: "
                f"energy_prices={{{carrier!r}: ...}}.",
                field="energy_prices",
                value=carrier,
            )
        raise FlexConfigError(
            f"Nothing prices the {carrier!r} carrier: the tariff has no "
            f"{utility!r} rows (it prices {sorted(self._tariff_utilities)}) and "
            f"energy_prices has no {carrier!r} entry. Add {utility!r} charges to "
            f"the tariff, or give it a flat price: energy_prices={{{carrier!r}: ...}}.",
            field="energy_prices",
            value=carrier,
        )

    def _check_export_price(
        self, carrier, import_price, export_price, per_quantity_units
    ) -> None:
        """Require ``export_price[t] <= import_price[t]`` wherever both have values.

        If an export price beat the import price, the LP would import and export
        in the same period to profit from the spread, bounded only by grid limits.
        A price that is a Pyomo component with no value yet cannot be checked.

        Raises:
            FlexConfigError: If the export price exceeds the import price at any
                time point.
        """

        def magnitude(price, t):
            price = price[t] if isinstance(price, Mapping) else price
            return pyo.value(
                pyunits.convert(price, per_quantity_units), exception=False
            )

        for t in self.config.time_block.time_index:
            imported, exported = magnitude(import_price, t), magnitude(export_price, t)
            if imported is not None and exported is not None and exported > imported:
                raise FlexConfigError(
                    f"export_prices[{carrier!r}] ({exported}) exceeds its import "
                    f"price ({imported}) at time point {t}; the model would import "
                    "and export at once to profit from the spread. Lower the export "
                    "price to at most the import price.",
                    field="export_prices",
                    value=carrier,
                )

    def _build_opex(self, tb, cur, dt_hours) -> None:
        """Build the ``opex`` block: electricity + fuel + fixed + scalar (Vars).

        Each energy carrier is billed one of two ways: a price from
        ``energy_prices`` is applied natively here (flat, or per time point), and
        anything else goes to the
        ``opex.py`` bridge so EECO owns the tariff cost math. Fuel legs are built
        on per-fuel sub-blocks so EECO's ``gas_*`` components never collide.
        Non-energy scalar costs are always native. A final unit-consistency check
        forces every operating-cost line item onto the base currency or errors
        loudly.
        """
        self.opex = pyo.Block(
            doc="All operating cost: electricity + fuel + fixed + scalar."
        )
        opex = self.opex

        # --- electricity: a native price, or EECO against the tariff --------
        opex.electricity_cost = pyo.Var(
            initialize=0.0, units=cur, doc="Electricity cost (base currency)."
        )
        # With no GridConnection the plant buys no electricity: no price needed.
        grid = self._connections.get(nm.UtilityCarrier.ELECTRICITY, [])
        if grid:
            self._require_priced("electrical", _ELECTRIC)
        if self.config.track_previous_demand and (
            not grid or "electrical" in self._prices
        ):
            raise FlexConfigError(
                "track_previous_demand is on, but no tariff bills this model's "
                "electricity, so there is no demand charge. Turn it off, or bill "
                "electricity through a tariff at a GridConnection.",
                field="track_previous_demand",
                value=True,
            )
        if not grid:
            opex.eq_electricity_cost = pyo.Constraint(
                expr=opex.electricity_cost == 0 * cur
            )
        elif "electrical" in self._prices:
            opex.eq_electricity_cost = pyo.Constraint(
                expr=opex.electricity_cost
                == self._native_cost(
                    pyo.Reference(self.aggregate_power[:, "electrical"]),
                    "electrical",
                    cur / pyunits.kWh,
                    tb,
                    dt_hours,
                    connections=grid,
                )
            )
        else:
            electric_charges = self._tariff[self._tariff["utility"] == "electric"]
            if (
                electric_charges["type"] == "export"
            ).any() and self.config.decomposition_type is None:
                raise FlexConfigError(
                    "The tariff has an electric 'export' charge, but "
                    "decomposition_type is None. EECO then bills the net power as "
                    "both imports and exports, which misprices any site that "
                    "exports. Set decomposition_type (e.g. 'linear'), or "
                    "price electricity natively with energy_prices and export_prices.",
                    field="decomposition_type",
                    value=None,
                )
            # EECO bills bare numbers, so hand it the magnitude in EECO's units
            # (convert, then divide the units out) rather than a units-carrying
            # expression, which would make EECO's own conversion constraints
            # dimensionally inconsistent.
            opex.eeco_aggregate_electrical_power = pyo.Var(
                tb.time_index,
                initialize=0.0,
                doc=f"Aggregate electrical power as a bare {EECO_POWER_UNITS} number.",
            )

            def _norm_elec(_b, t):
                return (
                    opex.eeco_aggregate_electrical_power[t]
                    == pyunits.convert(
                        self.aggregate_power[t, "electrical"], EECO_POWER_UNITS
                    )
                    / EECO_POWER_UNITS
                )

            opex.eq_eeco_aggregate_electrical_power = pyo.Constraint(
                tb.time_index, rule=_norm_elec
            )
            elec = add_electricity_cost(
                block=opex,
                electrical_power=opex.eeco_aggregate_electrical_power,
                time_index=tb.datetime_index,
                dt_hours=dt_hours,
                tariff=self._tariff,
                prorate=self.config.prorate_monthly_charges,
                decomposition_type=self.config.decomposition_type,
                consumption_estimate=self.config.consumption_estimate,
                track_previous_demand=self.config.track_previous_demand,
            )
            if self.config.track_previous_demand:
                tb.register_initial_state(opex.previous_demand)
            opex.eq_electricity_cost = pyo.Constraint(
                expr=opex.electricity_cost == elec.total_operating_cost * cur
            )

        # --- fuels: bill each discovered fuel on its own sub-block ---------
        self._require_metered()
        fuel_names = self._fuel_names
        for name in fuel_names:
            self._build_fuel_leg(tb, cur, dt_hours, name)

        opex.fuel_cost = pyo.Var(
            initialize=0.0, units=cur, doc="Total EECO fuel cost (base currency)."
        )
        opex.eq_fuel_cost = pyo.Constraint(
            expr=opex.fuel_cost
            == sum(getattr(opex, f"fuel_cost_{n}") for n in fuel_names) + 0 * cur
        )

        # --- fixed operating cost (a config constant) ---------------------
        opex.fixed_operating_cost = pyo.Param(
            initialize=self.config.fixed_operating_cost,
            mutable=True,
            units=cur,
            doc="Non-tariff fixed operating cost over the horizon (base currency).",
        )

        # --- non-energy scalar costs (native; never via EECO) -------------
        scalar_names = sorted(self._registered_scalar_costs)
        for name in scalar_names:
            self._build_scalar_leg(tb, cur, dt_hours, name)

        opex.scalar_cost = pyo.Var(
            initialize=0.0,
            units=cur,
            doc="Total non-energy scalar cost (base currency).",
        )
        opex.eq_scalar_cost = pyo.Constraint(
            expr=opex.scalar_cost
            == sum(getattr(opex, f"scalar_cost_{n}") for n in scalar_names) + 0 * cur
        )

        self._build_dr_revenue(tb, cur)

        # --- total operating cost -----------------------------------------
        # The grand total sums the category sub-totals, less DR revenue. Add a new
        # cost category by building its sub-total Var and appending its local name
        # here. (0 * cur seeds the currency and guards an empty list.)
        line_items = [
            "electricity_cost",
            "fuel_cost",
            "fixed_operating_cost",
            "scalar_cost",
        ]
        opex.total_operating_cost = pyo.Var(
            initialize=0.0,
            units=cur,
            doc="electricity + fuel + fixed + scalar - DR revenue (base currency).",
        )
        opex.eq_total_operating_cost = pyo.Constraint(
            expr=opex.total_operating_cost
            == sum((getattr(opex, n) for n in line_items), 0 * cur) - opex.dr_revenue
        )

        self._assert_cost_units_consistent(fuel_names, scalar_names)

    def _build_dr_revenue(self, tb, cur) -> None:
        """Build ``opex.dr_revenue``: EECO's DR revenue, or ``0`` without a program."""
        opex = self.opex
        opex.dr_revenue = pyo.Var(
            initialize=0.0, units=cur, doc="Demand-response revenue (base currency)."
        )
        program = self.dr_program
        if program is None:
            opex.eq_dr_revenue = pyo.Constraint(expr=opex.dr_revenue == 0 * cur)
            return

        dt_minutes = pyo.value(pyunits.convert(tb.dt, pyunits.min))
        check_dr_resolution(program, dt_minutes)
        check_dr_history(program, tb.datetime_index, dt_minutes)

        # EECO takes bare kW numbers, so normalize the net electrical power first.
        opex.dr = pyo.Block(doc="EECO demand-response baseline and payment.")
        opex.dr.power_kW = pyo.Var(
            tb.time_index, initialize=0.0, doc="Net electrical power as bare kW."
        )
        opex.dr.eq_power_kW = pyo.Constraint(
            tb.time_index,
            rule=lambda _b, t: (
                opex.dr.power_kW[t]
                == pyunits.convert(self.aggregate_power[t, "electrical"], pyunits.kW)
                / pyunits.kW
            ),
        )
        revenue = add_dr_revenue(opex.dr, opex.dr.power_kW, tb.datetime_index, program)
        n_binaries = sum(
            1
            for var in opex.dr.component_data_objects(pyo.Var)
            if var.is_binary() and not var.fixed
        )
        threshold = self.config.dr_binary_warning_threshold
        if n_binaries > threshold:
            _log.warning(
                "Demand-response payment regions on %s add %s unfixed binary "
                "variables, exceeding dr_binary_warning_threshold=%s. "
                "This MILP may be expensive to solve. Fix region_x1 for events "
                "whose payment region is known to reduce the binary count.",
                self.name,
                n_binaries,
                threshold,
            )
        opex.eq_dr_revenue = pyo.Constraint(expr=opex.dr_revenue == revenue * cur)

    def _native_cost(
        self, series, carrier, per_quantity_units, tb, dt_hours, *, connections=()
    ):
        """Return the native cost of one carrier's net series.

        With an ``export_prices`` entry, the series is split into non-negative
        ``opex.import_<carrier>`` and ``opex.export_<carrier>`` billed at the
        import and export prices; otherwise the net series is billed at the
        import price. When the carrier is bought through ``connections``, the
        split is their own imports and exports, so each connection's import and
        export are the ones billed.

        Args:
            series: The carrier's time-indexed net rate (positive is import).
            carrier: The carrier or fuel name, keyed as in ``energy_prices``.
            per_quantity_units: Units to assume for a bare price (currency over
                the metered quantity).
            tb: The TimeBlock.
            dt_hours: Timestep length in hours.
            connections: The ``UtilityConnection`` units the carrier is bought
                through, whose ``net_import`` sums to ``series``.

        Returns:
            The cost expression.

        Raises:
            FlexConfigError: If the export price exceeds the import price.
        """
        price = self._price_for(carrier, per_quantity_units)
        export_price = self._price_for(carrier, per_quantity_units, export=True)
        if export_price is None:
            return self._priced_integral(series, price, tb, dt_hours)

        self._check_export_price(carrier, price, export_price, per_quantity_units)
        units = pyunits.get_units(series[tb.time_index.first()])
        imported = pyo.Var(
            tb.time_index,
            domain=pyo.NonNegativeReals,
            initialize=0.0,
            units=units,
            doc=f"Imported {carrier} (the positive part of its net series).",
        )
        exported = pyo.Var(
            tb.time_index,
            domain=pyo.NonNegativeReals,
            initialize=0.0,
            units=units,
            doc=f"Exported {carrier} (the negative part, as a positive magnitude).",
        )
        self.opex.add_component(f"import_{carrier}", imported)
        self.opex.add_component(f"export_{carrier}", exported)
        if connections:

            def _side(t, var, name):
                parts = [c.component(f"{c.prefix}_{name}") for c in connections]
                return (
                    var[t]
                    == sum(pyunits.convert(p[t], units) for p in parts) + 0 * units
                )

            for name, var in (("import", imported), ("export", exported)):
                self.opex.add_component(
                    f"eq_{name}_{carrier}",
                    pyo.Constraint(
                        tb.time_index, rule=lambda _b, t, v=var, n=name: _side(t, v, n)
                    ),
                )
        else:
            self.opex.add_component(
                f"eq_import_export_{carrier}",
                pyo.Constraint(
                    tb.time_index,
                    rule=lambda _b, t: series[t] == imported[t] - exported[t],
                ),
            )
        return self._priced_integral(
            imported, price, tb, dt_hours
        ) - self._priced_integral(exported, export_price, tb, dt_hours)

    def _priced_integral(self, series, price, tb, dt_hours, *, convert_to=None):
        """Return ``Σ_t price[t] × series[t] × dt`` — the one native cost formula.

        Shared by every natively priced line item: a natively priced energy carrier
        or fuel, and any registered scalar cost. ``price`` carries Pyomo units, so
        the resulting constraint is dimensionally checked and a price whose units
        do not reconcile with the metered quantity raises rather than producing a
        silently wrong number. A flat price is factored out of the sum; a
        per-period price (a ``{t: price}`` mapping) multiplies term by term.

        The integration domain is the *series'* own index set rather than an
        assumed one, and the timestep is passed in — so this stays correct if a
        series is ever defined over a subset of time. It is still guarded to the
        model's single time index, because everything upstream (aggregation, the
        EECO ``block.t``, ``TimeBlock`` discovery) assumes one uniform grid;
        costing a batch or cyclic unit on its own time index needs those changed
        first, and until then a foreign index is an error, not a wrong bill.

        Args:
            series: A time-indexed rate (Var/Expression/Reference).
            price: A units-carrying price per unit of the integrated quantity, or a
                ``{time point: price}`` mapping of them.
            tb: The TimeBlock, whose ``time_index`` the series must be on.
            dt_hours: Timestep length in hours.
            convert_to: Optional units to convert each ``series[t]`` into first.

        Returns:
            The cost expression.

        Raises:
            FlexConfigError: If ``series`` is not indexed by the TimeBlock's
                ``time_index``.
        """
        index = series.index_set()
        if index is not tb.time_index:
            raise FlexConfigError(
                f"Cannot cost a series indexed by {index.name!r}: native pricing "
                f"integrates over the model's time index ({tb.time_index.name!r}). "
                "Costing a series on its own time index (a batch or cyclic unit) "
                "is not supported yet — the power/fuel aggregation and the EECO "
                "bridge are built on a single uniform grid.",
                field="energy_prices",
                value=index.name,
            )

        def quantity(t):
            if convert_to is None:
                return series[t]
            return pyunits.convert(series[t], convert_to)

        if isinstance(price, Mapping):
            total = sum(price[t] * quantity(t) for t in index)
        else:
            total = price * sum(quantity(t) for t in index)
        return total * dt_hours * pyunits.hr

    def _build_fuel_leg(self, tb, cur, dt_hours, name: str) -> None:
        """Bill one fuel: natively on its own price, or EECO's gas leg on the tariff.

        ``aggregate_fuel_usage`` is already in EECO's units, so the native path
        bills it directly through a ``Reference``. The tariff path normalizes it to
        a bare number first, as EECO bills magnitudes, not units-carrying
        expressions. No heating value is applied either way.
        """
        opex = self.opex
        self._require_priced(name, _GAS)
        usage = pyo.Reference(self.aggregate_fuel_usage[:, name])
        cost = pyo.Var(
            initialize=0.0, units=cur, doc=f"Cost of fuel {name} (base currency)."
        )
        opex.add_component(f"fuel_cost_{name}", cost)

        if name in self._prices:
            opex.add_component(
                f"eq_fuel_cost_{name}",
                pyo.Constraint(
                    expr=cost
                    == self._native_cost(
                        usage,
                        name,
                        cur / pyunits.m**3,
                        tb,
                        dt_hours,
                        connections=self._connections[name],
                    )
                ),
            )
            return

        gas_charges = self._tariff[self._tariff["utility"] == "gas"]
        if (
            gas_charges["type"] == "export"
        ).any() and self.config.decomposition_type is None:
            raise FlexConfigError(
                "The tariff has a gas 'export' charge, but decomposition_type is "
                f"None. EECO then bills the net {name!r} usage as both imports and "
                "exports, which misprices any site that sells it. Set "
                f"decomposition_type (e.g. 'linear'), or price {name!r} natively "
                "with energy_prices and export_prices.",
                field="decomposition_type",
                value=None,
            )

        # EECO namespaces its gas_* components by utility, not by fuel; give each
        # fuel its own sub-block so multiple fuels never collide.
        leg = pyo.Block()
        opex.add_component(f"fuel_{name}", leg)
        leg.eeco_aggregate_fuel_usage = pyo.Var(
            tb.time_index,
            initialize=0.0,
            doc=f"Aggregate {name} usage as a bare {EECO_GAS_USAGE_UNITS} number.",
        )

        def _norm_usage(_b, t):
            return (
                leg.eeco_aggregate_fuel_usage[t]
                == pyunits.convert(
                    self.aggregate_fuel_usage[t, name], EECO_GAS_USAGE_UNITS
                )
                / EECO_GAS_USAGE_UNITS
            )

        leg.eq_eeco_aggregate_fuel_usage = pyo.Constraint(
            tb.time_index, rule=_norm_usage
        )
        fuel = add_fuel_cost(
            block=leg,
            fuel_power=leg.eeco_aggregate_fuel_usage,
            time_index=tb.datetime_index,
            dt_hours=dt_hours,
            tariff=self._tariff,
            prorate=self.config.prorate_monthly_charges,
            decomposition_type=self.config.decomposition_type,
            consumption_estimate=self.config.consumption_estimate,
        )
        opex.add_component(
            f"eq_fuel_cost_{name}",
            pyo.Constraint(expr=cost == fuel.total_operating_cost * cur),
        )

    def _build_scalar_leg(self, tb, cur, dt_hours, name: str) -> None:
        """Build one native scalar-cost line item (price × Σ quantity × dt)."""
        opex = self.opex
        spec = self._registered_scalar_costs[name]
        # spec.price is a bare currency/quantity number; attach
        # cur/(quantity_units*hr) to
        # make it a units-carrying price, so a mis-unit quantity raises.
        price = spec.price * cur / (spec.quantity_units * pyunits.hr)
        cost = pyo.Var(
            initialize=0.0, units=cur, doc=f"Scalar cost {name} (base currency)."
        )
        opex.add_component(f"scalar_cost_{name}", cost)
        opex.add_component(
            f"eq_scalar_cost_{name}",
            pyo.Constraint(
                expr=cost
                == self._priced_integral(
                    spec.quantity,
                    price,
                    tb,
                    dt_hours,
                    convert_to=spec.quantity_units,
                )
            ),
        )

    def _assert_cost_units_consistent(self, fuel_names, scalar_names) -> None:
        """Force every operating-cost line item onto the tariff currency, or error.

        Runs Pyomo's unit-consistency check over the operating-cost equality
        constraints and re-raises any inconsistency as a :class:`FlexConfigError`
        (the "force consistency or loudly error" rule): the fixed operating cost
        and any scalar cost must reconcile with the tariff's currency.
        """
        opex = self.opex
        constraints = [
            opex.eq_total_operating_cost,
            opex.eq_electricity_cost,
            opex.eq_fuel_cost,
            opex.eq_scalar_cost,
            opex.eq_dr_revenue,
        ]
        constraints += [getattr(opex, f"eq_fuel_cost_{n}") for n in fuel_names]
        constraints += [getattr(opex, f"eq_scalar_cost_{n}") for n in scalar_names]
        try:
            for con in constraints:
                assert_units_consistent(con)
        except UnitsError as exc:
            raise FlexConfigError(
                "Operating-cost line items are not dimensionally consistent with "
                f"the tariff currency ({self._currency}); reconcile the units: "
                f"{exc}",
                field="fixed_operating_cost",
            ) from exc

    def _build_capex(self, cur) -> None:
        """Build the empty ``capex`` placeholder block (total_capital_cost == 0)."""
        self.capex = pyo.Block(doc="Capital cost (empty placeholder in v0).")
        self.capex.total_capital_cost = pyo.Var(
            initialize=0.0,
            units=cur,
            doc="Sum of registered units' capital cost; 0 in v0.",
        )
        self.capex.eq_total_capital_cost = pyo.Constraint(
            expr=self.capex.total_capital_cost == 0 * cur
        )

    def _effective_rate(self) -> float:
        """Return the single annual rate the capital recovery factor is built on.

        Two rates can be configured and they play different roles: ``interest_rate``
        is the nominal cost of capital, and ``discount_rate`` deflates it to a real
        rate. Combining them gives one effective rate,
        ``(1 + interest) / (1 + discount) - 1``. With ``interest_rate`` unset the
        effective rate is just ``discount_rate``, so a config that predates the
        second rate annualizes exactly as before.

        Returns:
            The effective annual rate (a fraction; may be negative).

        Raises:
            FlexConfigError: If the rates imply an effective rate ``<= -1``, where
                the capital recovery factor is undefined.
        """
        discount = self.config.discount_rate
        interest = self.config.interest_rate
        rate = discount if interest is None else (1 + interest) / (1 + discount) - 1
        if rate <= -1.0:
            raise FlexConfigError(
                f"interest_rate={interest!r} and discount_rate={discount!r} imply "
                f"an effective rate of {rate:.4g}, but the capital recovery factor "
                "is only defined for an effective rate > -1. Check both rates are "
                "fractions (0.08, not 8).",
                field="interest_rate",
                value=interest,
            )
        if rate < 0:
            _log.warning(
                "Annualizing %s at a negative effective rate (%.4g) from "
                "interest_rate=%r and discount_rate=%r.",
                self.name,
                rate,
                interest,
                discount,
            )
        return rate

    def _build_totals_and_annualization(self, tb, cur) -> None:
        """Build the aggregate cost Vars, the design-mode total, and annualized cost."""
        self.aggregate_operating_cost = pyo.Var(
            initialize=0.0,
            units=cur,
            doc="IDAES-aggregate name for the opex total (operations objective).",
        )
        self.eq_aggregate_operating_cost = pyo.Constraint(
            expr=self.aggregate_operating_cost == self.opex.total_operating_cost
        )

        self.aggregate_capital_cost = pyo.Var(
            initialize=0.0,
            units=cur,
            doc="IDAES-aggregate name for the capex total (0 in v0).",
        )
        self.eq_aggregate_capital_cost = pyo.Constraint(
            expr=self.aggregate_capital_cost == self.capex.total_capital_cost
        )

        self.total_cost = pyo.Var(
            initialize=0.0,
            units=cur,
            doc="Design-mode objective: operating + capital cost (base currency).",
        )
        self.eq_total_cost = pyo.Constraint(
            expr=self.total_cost
            == self.aggregate_operating_cost + self.aggregate_capital_cost
        )

        # Annualization: capital recovery factor + opex scaled horizon -> year.
        rate = self._effective_rate()
        n = self.config.lifetime_years
        if n <= 0:
            raise FlexConfigError(
                "lifetime_years must be > 0 (the capital recovery factor is "
                f"undefined otherwise); got {n}.",
                field="lifetime_years",
                value=n,
            )
        crf = capital_recovery_factor(rate, n)
        self.lifetime = pyo.Param(
            initialize=n,
            mutable=True,
            units=pyunits.year,
            doc="Plant lifetime (years).",
        )
        self.effective_rate = pyo.Param(
            initialize=rate,
            mutable=True,
            units=pyunits.dimensionless,
            doc="Effective annual rate behind the capital recovery factor.",
        )
        self.capital_recovery_factor = pyo.Param(
            initialize=crf,
            mutable=True,
            units=1 / pyunits.year,
            doc="Capital recovery factor (1/year).",
        )
        horizon_years = pyo.value(pyunits.convert(tb.horizon, pyunits.year))
        self.annualized_cost = pyo.Var(
            initialize=0.0,
            units=cur / pyunits.year,
            doc="Total cost on an annual basis (base currency per year).",
        )
        self.eq_annualized_cost = pyo.Constraint(
            expr=self.annualized_cost
            == self.aggregate_operating_cost / (horizon_years * pyunits.year)
            + self.aggregate_capital_cost * self.capital_recovery_factor
        )

    # -- design / operations modes --

    def set_operations_mode(self) -> None:
        """Fix every registered sizing Var and deactivate its capex constraint.

        The operations objective is ``aggregate_operating_cost`` alone. In the
        sizing registry is empty, so this is a no-op; it is the documented
        single-model toggle later milestones populate. Idempotent.
        """
        for entry in self._registered_sizing:
            entry.var.fix()
            if entry.capex_constraint is not None:
                entry.capex_constraint.deactivate()

    def set_design_mode(self) -> None:
        """Unfix every registered sizing Var and activate its capex constraint.

        The design objective is ``total_cost`` (operating + capital).
        """
        for entry in self._registered_sizing:
            entry.var.unfix()
            if entry.capex_constraint is not None:
                entry.capex_constraint.activate()

    # -- reported cost (post-solve; never the objective) ------------

    def _natively_priced_cost(
        self,
        realized,
        price,
        dt_hours: float,
        time_index,
        *,
        quantity_units=EECO_POWER_UNITS,
    ) -> float:
        """Recompute a natively priced carrier's realized cost, off the model.

        The reporting counterpart of :meth:`_priced_integral`: same
        ``Σ price × quantity × dt``, evaluated on the realized array rather than
        built as a constraint, so the reported cost is a genuine recomputation and
        never a read of the objective. Needs no EECO.

        Args:
            realized: The realized per-timestep rates, in ``time_index`` order.
            price: The units-carrying price, or a ``{time point: price}`` mapping.
            dt_hours: Timestep length in hours.
            time_index: The time points ``realized`` was sampled over, used to look
                up a per-period price.
            quantity_units: The units ``realized`` is in.

        Returns:
            The horizon-total cost in the base currency, as a float.
        """
        if isinstance(price, Mapping):
            priced = sum(
                price[t] * float(value)
                for t, value in zip(time_index, realized, strict=True)
            )
        else:
            priced = price * float(realized.sum())
        total = priced * quantity_units * dt_hours * pyunits.hr
        return float(pyo.value(pyunits.convert(total, self._currency)))

    def _native_split_cost(
        self,
        carrier: str,
        realized,
        per_quantity_units,
        dt_hours: float,
        *,
        quantity_units=EECO_POWER_UNITS,
    ) -> tuple[float, float]:
        """Return a natively priced carrier's realized import cost and export revenue.

        The split is the sign of the realized net series; exports are priced at
        the export price, or at the import price when there is none.

        Args:
            carrier: The carrier or fuel name, keyed as in ``energy_prices``.
            realized: The realized net rates, in time-index order.
            per_quantity_units: Units to assume for a bare price.
            dt_hours: Timestep length in hours.
            quantity_units: The units ``realized`` is in.

        Returns:
            ``(import cost, export revenue)`` in the base currency; the net cost is
            their difference.
        """
        time_index = self.config.time_block.time_index
        price = self._price_for(carrier, per_quantity_units)
        export_price = self._price_for(carrier, per_quantity_units, export=True)
        if export_price is None:
            export_price = price
        imported = np.clip(realized, 0.0, None)
        exported = np.clip(-realized, 0.0, None)
        import_cost = self._natively_priced_cost(
            imported, price, dt_hours, time_index, quantity_units=quantity_units
        )
        export_revenue = self._natively_priced_cost(
            exported, export_price, dt_hours, time_index, quantity_units=quantity_units
        )
        return import_cost, export_revenue

    def set_previous_demand(self, measured: "pd.Series | None") -> None:
        """Set the peak already reached under each electric demand charge.

        Demand is then charged only above it, in the objective and in
        :meth:`report_cost`, until this is called again. Nothing is rebuilt.

        A horizon that is one part of a billing month should bill the whole monthly
        rate for going above the earlier peak, so use this with
        ``prorate_monthly_charges=False``. A horizon that runs into the next
        billing period uses the earlier peak for all of its steps.

        Args:
            measured: Net power bought so far in the billing period, in kW, on an
                even, naive local datetime index that ends before the horizon
                starts. ``None`` or empty sets every peak to 0, for a new period.

        Raises:
            FlexConfigError: If ``track_previous_demand`` is off, or
                :meth:`cost_process` hasn't run.
            FlexDataError: If ``measured`` has gaps, missing values or a time zone,
                or reaches into the horizon.
        """
        previous = self.find_component("opex.previous_demand")
        if previous is None:
            raise FlexConfigError(
                "set_previous_demand needs FlexCosting(track_previous_demand=True) "
                "and a built cost: call cost_process() first.",
                field="track_previous_demand",
                value=self.config.track_previous_demand,
            )
        tb = self.config.time_block
        peaks = measured_peaks(
            self._tariff,
            measured,
            tb.datetime_index,
            pyo.value(pyunits.convert(tb.dt, pyunits.hr)),
        )
        for key, peak in peaks.items():
            previous[key].fix(max(0.0, peak))

    def _carried_demand(self) -> dict | None:
        """Return EECO's prior-demand carry for the peaks the model holds."""
        previous = self.find_component("opex.previous_demand")
        if previous is None:
            return None
        tb = self.config.time_block
        charges = _charge_dict(
            self._tariff,
            tb.datetime_index,
            pyo.value(pyunits.convert(tb.dt, pyunits.hr)),
        )
        return previous_demand_dict(
            charges, {key: pyo.value(data) for key, data in previous.items()}
        )

    def report_cost(
        self, model, *, prev_demand_dict=None, split_imports_exports: bool = False
    ) -> CostReport:
        """Return the reported, categorized cost, evaluated **post-solve**.

        The user-facing reported cost. Operating
        electricity/fuel are EECO **post-hoc** evaluations on the realized
        dispatch; fixed is the config constant; scalar costs are recomputed
        natively; DR revenue is EECO's ex-post settlement; capital is read off
        the (empty in v0) capex block. This is an independent recomputation —
        never ``value(model.objective)``, which is a relaxed/scalarized proxy.

        Args:
            model: The solved model (accepted for the documented API; the costing
                block reads its own components).
            prev_demand_dict: Optional prior-demand carry, so EECO bills only the
                demand incremental above the running peak, rather than recounting
                the peak in every window. ``None`` (default) uses the peaks in
                ``opex.previous_demand`` with ``track_previous_demand``, as the
                objective does, and otherwise bills the horizon standalone.
            split_imports_exports: If ``True``, also report each natively priced
                carrier's import cost and export revenue (``imports`` /
                ``exports`` on the operating breakdown), alongside the net
                ``electricity`` and ``fuel``. Tariff-billed carriers are left out,
                as EECO bills them only as a net figure.

        Returns:
            The :class:`CostReport` breakdown, whose ``currency`` names the basis
            every value in it is a magnitude in.
        """
        tb = self.config.time_block
        dt_hours = pyo.value(pyunits.convert(tb.dt, pyunits.hr))

        realized_power = np.array(
            [pyo.value(self.aggregate_electrical_power[t]) for t in tb.time_index]
        )
        imports: dict[str, float] = {}
        exports: dict[str, float] = {}
        if "electrical" in self._prices:
            imports["electrical"], exports["electrical"] = self._native_split_cost(
                "electrical", realized_power, self._currency / pyunits.kWh, dt_hours
            )
            electricity = imports["electrical"] - exports["electrical"]
        else:
            if prev_demand_dict is None:
                carried = self._carried_demand()
            else:
                carried = prev_demand_dict
            electricity = evaluate_cost(
                realized_power,
                self._tariff,
                dt_hours,
                time_index=tb.datetime_index,
                prorate=self.config.prorate_monthly_charges,
                prev_demand_dict=carried,
                decomposition_type=self.config.decomposition_type,
            )

        fuel = 0.0
        for name in self._fuel_names:
            realized_usage = np.array(
                [pyo.value(self.aggregate_fuel_usage[t, name]) for t in tb.time_index]
            )
            if name in self._prices:
                imports[name], exports[name] = self._native_split_cost(
                    name,
                    realized_usage,
                    self._currency / pyunits.m**3,
                    dt_hours,
                    quantity_units=EECO_GAS_USAGE_UNITS,
                )
                fuel += imports[name] - exports[name]
            else:
                fuel += evaluate_fuel_cost(
                    realized_usage,
                    self._tariff,
                    dt_hours,
                    time_index=tb.datetime_index,
                    prorate=self.config.prorate_monthly_charges,
                    prev_demand_dict=prev_demand_dict,
                    decomposition_type=self.config.decomposition_type,
                )

        fixed = float(pyo.value(self.opex.fixed_operating_cost))

        scalar = 0.0
        for spec in self._registered_scalar_costs.values():
            scalar += (
                spec.price
                * dt_hours
                * sum(
                    pyo.value(pyunits.convert(spec.quantity[t], spec.quantity_units))
                    for t in tb.time_index
                )
            )

        dr_revenue = 0.0
        if self.dr_program is not None:
            realized = pd.Series(realized_power, index=tb.datetime_index)
            _, dr_revenue = evaluate_dr_revenue(realized, self.dr_program)
        operating = OperatingCostBreakdown(
            electricity=electricity,
            fuel=fuel,
            fixed=fixed,
            scalar=scalar,
            dr_revenue=dr_revenue,
            total=electricity + fuel + fixed + scalar - dr_revenue,
            imports=imports if split_imports_exports else None,
            exports=exports if split_imports_exports else None,
        )
        # Capex is an empty placeholder in v0 -> no per-component capital costs.
        by_component: dict[str, float] = {}
        capital = CapitalCostBreakdown(
            by_component=by_component,
            total=float(pyo.value(self.aggregate_capital_cost)),
        )
        return CostReport(
            operating=operating,
            capital=capital,
            total=operating.total + capital.total,
            currency=str(self.base_currency),
        )

    def relaxation_gap(self, model, results, *, prev_demand_dict=None) -> float:
        """Return how much the in-objective proxy diverges from the reported bill.

        Positive means the objective understated the reported bill (EECO
        dropped a tiered charge); negative means it overstated it.

        Args:
            model: The solved model (see :meth:`report_cost`).
            results: The solver results returned by solving ``model``.
            prev_demand_dict: See :meth:`report_cost`.

        Returns:
            ``reported bill − in-objective proxy``, in the report's currency.

        Raises:
            FlexSolverError: If ``results`` is not an optimal solve.
        """
        if not pyo.check_optimal_termination(results):
            raise FlexSolverError(
                "relaxation_gap needs an optimally solved model; got termination "
                f"{results.solver.termination_condition}."
            )
        operating = self.report_cost(model, prev_demand_dict=prev_demand_dict).operating
        relaxed = pyo.value(self.opex.electricity_cost + self.opex.fuel_cost)
        return operating.electricity + operating.fuel - relaxed
