r"""BatteryModel: SOC dynamics + first-class DERMS dispatch.

No fluid ports (no ``property_package`` needed): a battery is an energy-only
unit with two dispatch-input actuators, ``power_charge[t]``/
``power_discharge[t]`` (kW), and a state of charge tracked in absolute energy
terms, ``charge[t]`` (kWh). ``energy_capacity`` (kWh) is the fixable energy sizing
``Var``:
fixed at the constructor value by default (operations mode); a
``costing_package=`` associates it with :meth:`FlexCostingData.set_design_mode`/
:meth:`~flexops.costing.flex_costing.FlexCostingData.set_operations_mode`.

* ``UnitCommitmentConfig.status`` defaults ``True`` project-wide, but
  ``BatteryModel`` overrides that default to ``False`` -- a bare
  ``BatteryModel(energy_capacity=...)`` builds as a plain LP, no on/off binary. A
  caller opts in with ``unit_commitment=UnitCommitmentConfig(status=True)``;
  when ``True``, :func:`~flexops.logic.status.add_status` is attached to
  ``power_charge`` and a symmetric ``discharge_exclusivity`` constraint bounds
  ``power_discharge`` by ``(1 - status)`` -- one binary gives
  mutually-exclusive charge/discharge. This requires both
  ``power_charge_max``/``power_discharge_max`` (the semicontinuous link needs a
  finite bound), which -- like the non-UC default case -- falls back to a 1C
  rate (the whole energy capacity in one hour) when neither is given.
* ``soc[t]`` is an Expression, ``charge[t] / energy_capacity``. ``soc_min``/``soc_max``
  bound ``charge[t]`` through the linear rows ``soc_lower_limit`` and
  ``soc_upper_limit``, so the unit stays linear when ``energy_capacity`` is free.
* ``power_capacity`` (kW) is the fixable power sizing ``Var``, sized independently
  of ``energy_capacity``. It is fixed at, and bounded above by, the larger of the
  two power limits.
* ``charge_init`` is a scalar ``Var``, not a ``Param``, so it can be swept or
  solved for in place. ``fix_initial_state=True`` fixes it and registers it as
  rolling-horizon initial state; ``False`` leaves it free and registers
  nothing. Either way ``charge_init_lower_limit``, ``charge_init_upper_limit``
  and ``charge_init_soh_limit`` hold
  it to the same SOC and state-of-health windows as ``charge[t]``.
  ``cyclic=True`` independently adds ``charge[N-1] >= charge_init``.
* ``charge_balance`` covers **every** ``t``, including ``t=0`` (referencing
  ``charge_init`` in place of ``charge[t-1]`` at the boundary), rather than
  a separate ``t=1..N-1`` difference equation plus an unrelated
  ``charge[0] == charge_init``/``soc[0] == soc_init`` initial condition.
  Leaving ``t=0`` governed only by a hard pin on ``charge[0]`` -- as
  ``Tank`` once did with ``volume[0]`` -- would leave
  ``power_charge[0]``/``power_discharge[0]`` completely free of any
  energy-conservation tie: the MIP arbitrage test caught this directly, with
  the solver "discharging" a free 50 kW at ``t=0`` for a cost rebate with no
  physical backing. Folding ``t=0`` into ``charge_balance`` closes that hole
  and drops the need for a separate, differently-named initial-condition
  constraint.
* ``soh`` (state of health) and ``soh_capacity_limit`` are **not** part of the
  base battery spec; added at explicit user request as a v0 placeholder ahead of any
  future degradation-modeling work. ``soh`` is fixed at the constructor
  value (default 0.85, mid-life) like ``energy_capacity``.
* ``eta_charge``/``eta_discharge`` are fixed **Vars** (registered
  ``regressable=True``), not plain floats read from config -- also added at
  explicit user request, matching :class:`~flexops.unit_models.general.pump.Pump`'s
  ``efficiency`` pattern. ``soh`` is registered the same way. FlexParameterize
  fits all three from SCADA data: ``power_charge``/``power_discharge`` in,
  ``charge`` (the SOC state, registered as the process output) out, ``energy_capacity``
  known.
* ``charge_leakage_rate`` (self-discharge) is **not** part of the base battery spec;
  added at explicit user request as a v0 self-discharge proxy. Like
  ``eta_charge``/``eta_discharge``/``soh``, it is a fixed **Var** (fraction of
  stored charge lost per day, default ``0.0005`` i.e. 0.05%/day) registered
  ``regressable=True``, so a future FlexParameterize regression may fit it
  from an observed ``charge`` decay trajectory alongside the efficiencies.

.. math::

    \text{charge}[t] = \text{charge}[t-1] \left(1 - \lambda \, \Delta t \right)
        + \Delta t \left(
        \eta_{charge} \, P_{charge}[t] - \frac{P_{discharge}[t]}{\eta_{discharge}}
    \right), \quad t = 0, \dots, N-1 \;\; (\text{charge}[-1] := \text{charge\_init})

    \lambda = \text{charge\_leakage\_rate (fraction lost per day)}

Usage::

    >>> from flexops.testing import dummy_time_block
    >>> from flexops.unit_models import BatteryModel
    >>> from pyomo.environ import units as pyunits
    >>> m = dummy_time_block(4)
    >>> m.battery = BatteryModel(energy_capacity=10 * pyunits.kWh)  # doctest: +SKIP

Config: see ``energy_capacity``, ``power_charge_max``/``power_discharge_max``,
``eta_charge``/``eta_discharge``, ``soc_min``/``soc_max``, ``initial_soc``, ``soh``,
``charge_leakage_rate``, ``fix_initial_state``, ``cyclic`` below, plus the inherited
``relaxation``/``unit_commitment``/``external_dispatch``/``costing_package``.

**Behind-the-meter assumption (v0).** ``power_electrical[t]`` may go negative
(discharge exports power); any facility-level "net draw >= 0" constraint
belongs at the plant/costing level, not here.
"""

import pyomo.environ as pyo
from idaes.core import declare_process_block_class
from pyomo.common.config import ConfigValue
from pyomo.environ import units as pyunits

from flexcore import nomenclature as nm
from flexcore.config.schema import UnitCommitmentConfig
from flexcore.exceptions import FlexConfigError
from flexops.core.ops_block import OpsBlockData
from flexops.logic._records import suppress_logic_records
from flexops.logic.status import add_status


def _fraction_domain(value):
    """ConfigValue domain: a fraction in [0, 1]."""
    if isinstance(value, (int, float)) and 0.0 <= value <= 1.0:
        return float(value)
    raise FlexConfigError(f"Expected a fraction in [0, 1], got {value!r}.", value=value)


def _efficiency_domain(value):
    """ConfigValue domain: an efficiency fraction in (0, 1]."""
    if isinstance(value, (int, float)) and 0.0 < value <= 1.0:
        return float(value)
    raise FlexConfigError(
        f"Expected an efficiency fraction in (0, 1], got {value!r}.", value=value
    )


def _power_max_kw(configured, fallback_kw: float | None) -> float | None:
    """Resolve a configured power limit to kW, or fall back.

    Args:
        configured: The units-carrying configured limit, or ``None``.
        fallback_kw: The kW value to use when none was configured (``None``
            leaves the actuator unbounded above).

    Returns:
        The limit in kW, or ``None`` for unbounded.
    """
    if configured is None:
        return fallback_kw
    return pyo.value(pyunits.convert(abs(configured), pyunits.kW))


@declare_process_block_class("BatteryModel")
class BatteryModelData(OpsBlockData):
    """A battery: SOC dynamics, fixable sizes, DERMS dispatch (module docstring)."""

    allows_status_element = False
    supplies_power = True
    CONFIG = OpsBlockData.CONFIG()
    CONFIG.get("unit_commitment").set_default_value(UnitCommitmentConfig(status=False))
    CONFIG.declare(
        "energy_capacity",
        ConfigValue(
            description="Initial battery energy capacity, kWh -- the fixed "
            "design Var value at construction. Required."
        ),
    )
    CONFIG.declare(
        "power_charge_max",
        ConfigValue(
            default=None,
            description="Maximum charging power, kW. None (default) falls back "
            "to a 1C rate (the whole energy capacity in one hour) -- with "
            "unit_commitment.status enabled, its semicontinuous link needs a "
            "finite bound; the fallback applies either way so a bare battery "
            "is never unbounded. Give it and power_discharge_max together or "
            "not at all.",
        ),
    )
    CONFIG.declare(
        "power_discharge_max",
        ConfigValue(
            default=None,
            description="Maximum discharging power, kW. Same rule as "
            "power_charge_max, including the 1C fallback.",
        ),
    )
    CONFIG.declare(
        "eta_charge",
        ConfigValue(
            default=1.0,
            domain=_efficiency_domain,
            description="Charging efficiency, a fraction in (0, 1].",
        ),
    )
    CONFIG.declare(
        "eta_discharge",
        ConfigValue(
            default=1.0,
            domain=_efficiency_domain,
            description="Discharging efficiency, a fraction in (0, 1].",
        ),
    )
    CONFIG.declare(
        "soc_min",
        ConfigValue(
            default=0.0,
            domain=_fraction_domain,
            description="Minimum state of charge, a fraction of energy capacity "
            "in [0, 1].",
        ),
    )
    CONFIG.declare(
        "soc_max",
        ConfigValue(
            default=1.0,
            domain=_fraction_domain,
            description="Maximum state of charge, a fraction of energy capacity "
            "in [0, 1].",
        ),
    )
    CONFIG.declare(
        "initial_soc",
        ConfigValue(
            default=0.5,
            domain=_fraction_domain,
            description="Initial state of charge, a fraction of energy capacity in "
            "[0, 1], before step 0's flows; sets the charge_init Var "
            "(rolling-horizon state).",
        ),
    )
    CONFIG.declare(
        "fix_initial_state",
        ConfigValue(
            default=True,
            domain=bool,
            description="Fix the charge_init Var and register it as "
            "rolling-horizon initial state; False leaves it free, so the "
            "solve chooses the starting charge.",
        ),
    )
    CONFIG.declare(
        "cyclic",
        ConfigValue(
            default=False,
            domain=bool,
            description="Require the final charge to be at least the starting "
            "charge.",
        ),
    )
    CONFIG.declare(
        "soh",
        ConfigValue(
            default=0.85,
            domain=_fraction_domain,
            description="State of health, a fraction of nameplate energy capacity "
            "still available due to degradation; fixes soh at construction. "
            "Default 0.85 represents a mid-life battery.",
        ),
    )
    CONFIG.declare(
        "charge_leakage_rate",
        ConfigValue(
            default=0.0005 / pyunits.day,
            description="Self-discharge (charge leakage) rate: fraction of "
            "stored charge lost per day, fixing charge_leakage_rate at "
            "construction. Default 0.0005/day (0.05%/day).",
        ),
    )

    def build(self) -> None:
        """Build energy capacity, power/charge dynamics, SOC bounds, and UC status."""
        super().build()
        tb = self._find_time_block()

        given = (
            self.config.power_charge_max is not None,
            self.config.power_discharge_max is not None,
        )
        if self.config.unit_commitment.status and any(given) and not all(given):
            raise FlexConfigError(
                "BatteryModel needs power_charge_max and power_discharge_max "
                "together when unit_commitment.status is enabled: the "
                "mutually-exclusive charge/discharge link needs a finite "
                "bound on each side. Pass both, or pass neither (both then "
                "default to a 1C rate, energy capacity per hour).",
                field="power_discharge_max" if given[0] else "power_charge_max",
                value=None,
            )

        energy_capacity_val = pyo.value(
            pyunits.convert(self.config.energy_capacity, pyunits.kWh)
        )
        self.energy_capacity = pyo.Var(
            initialize=energy_capacity_val,
            bounds=(0.0, None),
            units=pyunits.kWh,
            doc="Chosen battery energy capacity (design Var); fixed at "
            "the constructor value by default (operations mode); "
            "costing.set_design_mode() unfixes it.",
        )
        self.energy_capacity.fix(energy_capacity_val)
        self.register_process_parameter(self.energy_capacity, regressable=False)
        costing_package = self.config.costing_package
        if costing_package is not None:
            costing_package.register_sizing_variable(self.energy_capacity)

        soh_val = self.config.soh
        self.soh = pyo.Var(
            initialize=soh_val,
            bounds=(0.0, 1.0),
            units=pyunits.dimensionless,
            doc="State of health: fraction of nameplate energy capacity still "
            "available due to degradation. Fixed at the constructor value "
            "(v0 has no degradation dynamics); default 0.85 is mid-life.",
        )
        self.soh.fix(soh_val)
        self.register_process_parameter(self.soh, regressable=True)

        # A battery with no explicit power rating falls back to a 1C bound --
        # its whole energy capacity in one hour, the textbook default -- regardless
        # of unit_commitment.status, so a bare battery is never unbounded.
        one_c = energy_capacity_val
        charge_max_val = _power_max_kw(self.config.power_charge_max, one_c)
        discharge_max_val = _power_max_kw(self.config.power_discharge_max, one_c)

        self.power_charge = pyo.Var(
            tb.time_index,
            initialize=0.0,
            bounds=(0.0, charge_max_val),
            units=pyunits.kW,
            doc="Charging power draw (dispatch input).",
        )
        self.power_discharge = pyo.Var(
            tb.time_index,
            initialize=0.0,
            bounds=(0.0, discharge_max_val),
            units=pyunits.kW,
            doc="Discharging power output (dispatch input).",
        )
        power_rating = max(charge_max_val, discharge_max_val)
        self.power_capacity = pyo.Var(
            initialize=power_rating,
            bounds=(0.0, power_rating),
            units=pyunits.kW,
            doc="Power rating (design Var); fixed at the larger power limit by "
            "default.",
        )
        self.power_capacity.fix(power_rating)
        self.register_process_parameter(self.power_capacity, regressable=False)
        if costing_package is not None:
            costing_package.register_sizing_variable(self.power_capacity)

        @self.Constraint(tb.time_index, doc="power_charge[t] <= power_capacity.")
        def power_charge_limit(b, t):
            return b.power_charge[t] <= b.power_capacity

        @self.Constraint(tb.time_index, doc="power_discharge[t] <= power_capacity.")
        def power_discharge_limit(b, t):
            return b.power_discharge[t] <= b.power_capacity

        self.register_io_variable(self.power_charge, role="input")
        self.register_io_variable(self.power_discharge, role="input")

        # declare_power builds power_electrical with no domain kwarg, so it
        # defaults to Reals (Pitfall 3) -- discharge must export power as a
        # negative draw.
        power = self.declare_power(nm.PowerKind.ELECTRICAL)
        self.register_io_variable(power, role="output")

        @self.Constraint(
            tb.time_index,
            doc="power_electrical == power_charge - power_discharge "
            "(discharge is a negative/export draw; v0 is behind-the-meter).",
        )
        def net_electrical(b, t):
            return power[t] == b.power_charge[t] - b.power_discharge[t]

        self.charge = pyo.Var(
            tb.time_index,
            bounds=(0.0, None),
            units=pyunits.kWh,
            doc="Stored energy content.",
        )

        initial_charge_val = self.config.initial_soc * energy_capacity_val
        # A fixed Var, not a Param, so a sweep can set it and a scenario can
        # unfix it and solve for the start in place.
        start = self.declare_process_parameter(
            "charge_init",
            initial_charge_val,
            pyunits.kWh,
            "Stored energy at the start of the horizon, before step 0's flows. "
            "Fixed and registered as rolling-horizon initial state by default; "
            "free when fix_initial_state=False.",
            bounds=(0.0, None),
            regressable=False,
        )
        if self.config.fix_initial_state:
            tb.register_initial_state(self.charge_init)
        else:
            self.charge_init.unfix()

        if self.config.cyclic:

            @self.Constraint(doc="Final charge is at least the starting charge.")
            def cyclic_charge(b):
                return b.charge[tb.n_points - 1] >= start

        self.eta_charge = pyo.Var(
            initialize=self.config.eta_charge,
            bounds=(0.0, 1.0),
            units=pyunits.dimensionless,
            doc="Charging efficiency. Fixed at the configured value by "
            "default; a future FlexParameterize regression may estimate it "
            "from SCADA data (power_charge/power_discharge in, charge/soc "
            "out, energy capacity known).",
        )
        self.eta_charge.fix(self.config.eta_charge)
        self.register_process_parameter(self.eta_charge, regressable=True)

        self.eta_discharge = pyo.Var(
            initialize=self.config.eta_discharge,
            bounds=(0.0, 1.0),
            units=pyunits.dimensionless,
            doc="Discharging efficiency. Fixed at the configured value by "
            "default; a future FlexParameterize regression may estimate it "
            "the same way as eta_charge.",
        )
        self.eta_discharge.fix(self.config.eta_discharge)
        self.register_process_parameter(self.eta_discharge, regressable=True)

        leakage_rate_val = pyo.value(
            pyunits.convert(self.config.charge_leakage_rate, pyunits.day**-1)
        )
        self.charge_leakage_rate = pyo.Var(
            initialize=leakage_rate_val,
            bounds=(0.0, 0.001),  # 0.1%/day is an upper bound for a Li-ion battery
            units=pyunits.day**-1,
            doc="Self-discharge rate: fraction of stored charge lost per day "
            "(applied to charge[t-1] each step in charge_balance). Fixed at "
            "the configured value by default; a future FlexParameterize "
            "regression may estimate it from an observed charge decay "
            "trajectory, the same way as eta_charge/eta_discharge.",
        )
        self.charge_leakage_rate.fix(leakage_rate_val)
        self.register_process_parameter(self.charge_leakage_rate, regressable=True)

        @self.Constraint(
            tb.time_index,
            doc="Charge holdup (backward difference): "
            "charge[t] == charge[t-1]*(1 - charge_leakage_rate*dt) + "
            "dt*(eta_charge*power_charge[t] - "
            "power_discharge[t]/eta_discharge); t=0 references charge_init "
            "in place of charge[-1], so "
            "power_charge[0]/power_discharge[0] are "
            "energy-conserving too (a separate, unconstrained-at-t=0 initial "
            "condition would let power_charge[0]/power_discharge[0] move for "
            "free, manufacturing energy from nothing).",
        )
        def charge_balance(b, t):
            previous = b.charge[t - 1] if t > 0 else start
            delta_charge = pyunits.convert(
                tb.dt
                * (
                    b.eta_charge * b.power_charge[t]
                    - b.power_discharge[t] / b.eta_discharge
                ),
                to_units=pyunits.kWh,
            )
            leakage = pyunits.convert(
                previous * b.charge_leakage_rate * tb.dt, to_units=pyunits.kWh
            )
            return b.charge[t] == previous + delta_charge - leakage

        soc_min = self.config.soc_min
        soc_max = self.config.soc_max

        @self.Expression(
            tb.time_index, doc="State of charge, charge[t] / energy_capacity."
        )
        def soc(b, t):
            return b.charge[t] / b.energy_capacity

        @self.Constraint(tb.time_index, doc="charge[t] >= soc_min * energy_capacity.")
        def soc_lower_limit(b, t):
            return b.charge[t] >= soc_min * b.energy_capacity

        @self.Constraint(tb.time_index, doc="charge[t] <= soc_max * energy_capacity.")
        def soc_upper_limit(b, t):
            return b.charge[t] <= soc_max * b.energy_capacity

        # The start obeys the same windows as charge[t]. Built whether or not
        # charge_init is fixed: once it is unfixed, a start above the chosen
        # capacity would otherwise be free energy when cyclic is off.
        # Two rows, not one ranged inequality: energy_capacity is a Var, and
        # a ranged row with Var bounds cannot be sent to a solver once the
        # design mode unfixes it.
        @self.Constraint(doc="charge_init >= soc_min * energy_capacity.")
        def charge_init_lower_limit(b):
            return b.charge_init >= soc_min * b.energy_capacity

        @self.Constraint(doc="charge_init <= soc_max * energy_capacity.")
        def charge_init_upper_limit(b):
            return b.charge_init <= soc_max * b.energy_capacity

        @self.Constraint(doc="charge_init <= soh * energy_capacity.")
        def charge_init_soh_limit(b):
            return b.charge_init <= b.soh * b.energy_capacity

        @self.Constraint(
            tb.time_index,
            doc="State-of-health limit: charge[t] <= soh * "
            "energy_capacity. Independent of soc_max -- soh models capacity fade "
            "from degradation, while soc_max is an operational headroom "
            "fraction of nameplate energy capacity.",
        )
        def soh_capacity_limit(b, t):
            return b.charge[t] <= b.soh * b.energy_capacity

        if self.config.unit_commitment.status:
            # unit_commitment.status rebuilds this status; it is not a spec element.
            with suppress_logic_records():
                status = add_status(
                    self,
                    self.power_charge,
                    0.0 * pyunits.kW,
                    charge_max_val * pyunits.kW,
                )

            @self.Constraint(
                tb.time_index,
                doc="Mutually-exclusive discharge link: power_discharge[t] <= "
                "power_discharge_max * (1 - status[t]) (a battery may not "
                "charge and discharge in the same step).",
            )
            def discharge_exclusivity(b, t):
                return b.power_discharge[t] <= discharge_max_val * (1 - status[t])

        # charge (SOC state) is the regression target for eta_charge/
        # eta_discharge/soh: FlexParameterize fits them from SCADA power
        # in/out against the observed charge trajectory, using energy capacity.
        self.register_io_variable(self.charge, role="output")

    def set_dispatch(self, series) -> None:
        """Fix net battery dispatch from an external (DERMS) command series.

        Splits ``series[t]`` (signed net kW, positive = charging, negative =
        discharging) into the ``power_charge``/``power_discharge`` actuators
        and fixes both via
        :meth:`~flexops.core.ops_block.OpsBlockData.set_external_dispatch`,
        removing the dispatch degree of freedom while leaving ``energy_capacity``
        free. Fixing only the net ``power_electrical`` would
        leave the charge/discharge split underdetermined -- their
        efficiencies differ, so the split affects the SOC trajectory -- so
        both actuators are pinned directly instead.

        Args:
            series: A mapping or pandas Series of signed net dispatch power
                (kW), aligned to the time set (see
                :meth:`~flexops.core.ops_block.OpsBlockData.set_external_dispatch`).
        """
        tb = self._find_time_block()
        resolved = self._resolve_dispatch_series(series, tb)
        charge_series = {t: max(v, 0.0) for t, v in resolved.items()}
        discharge_series = {t: max(-v, 0.0) for t, v in resolved.items()}
        self.set_external_dispatch(self.power_charge, charge_series)
        self.set_external_dispatch(self.power_discharge, discharge_series)
