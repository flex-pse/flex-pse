"""Tank(SISOBlock): holdup dynamics with logic disabled.

A tank has no on/off status, so it forces ``unit_commitment.status`` to
``False`` regardless of what a caller passes -- the canonical example of a
physical subclass turning off a base capability.
"""

import pyomo.environ as pyo
from idaes.core import declare_process_block_class
from pyomo.common.config import ConfigValue
from pyomo.environ import units as pyunits

from flexops.unit_models.base.siso import SISOBlockData


@declare_process_block_class("Tank")
class TankData(SISOBlockData):
    r"""A storage tank: holdup difference equation, no on/off status.

    Inherits inlet/outlet ports from
    :class:`~flexops.unit_models.base.siso.SISOBlockData` but *replaces* the
    SISO pass-through mass balance with a holdup difference equation (a
    pump's inlet equals its outlet; a tank stores the difference). Per the
    project's backward-differencing convention for rate/difference equations,
    the volume *ending* period ``t`` is written in terms of the flows sampled
    *at* ``t``:

    .. math::

        \text{volume}[t] = \text{volume}[t-1]
            + \Delta t \cdot (\dot{V}_{in}[t] - \dot{V}_{out}[t]),
        \quad t = 0, \dots, N-1

    where ``volume[-1]`` is ``initial_volume``, the level at the start of the
    horizon, before step 0's flows. ``initial_volume`` is a scalar ``Var``,
    not a ``Param``, so it can be swept or solved for in place: fixed and
    registered as rolling-horizon initial state when ``fix_initial_state=True``,
    left free when it is ``False``. ``holdup`` covers **every** ``t``, including
    ``t = 0``, as :class:`~flexops.unit_models.general.battery.BatteryModel`'s
    ``charge_balance`` does. Pinning ``volume[0]`` instead and writing the
    balance only for ``t = 1, ..., N-1`` would leave ``flow_in[0]`` and
    ``flow_out[0]`` in no balance at all, so the first step's water would
    enter or leave the tank for free. ``volume[0]`` is therefore the level
    *after* the first step, not the starting level.

    Both flows are dispatch inputs (a tank has no natural "output" flow), so
    the outlet ``flow_vol_phase`` is re-registered as ``role="input"``;
    ``volume`` is the registered output. No ``declare_power``/``register_power``
    call -- the tank draws nothing.

    **``max_volume`` vs. ``capacity``.** ``max_volume`` is the maximum
    *possible* tank volume -- fixed by prior investment in an existing tank,
    or by space constraints on a potential build. It is a static config
    constant and the upper bound on ``capacity``. ``capacity`` is the
    *chosen* tank volume (a design ``Var``), which may be ``<= max_volume``;
    it is fixed at ``max_volume`` by default (operations mode) and unfixed,
    subject to that same upper bound, in the design mode.

    **``level``: bounded fractional fill.** ``level[t] = volume[t] /
    capacity`` is the tank's fill fraction relative to its *chosen* size,
    bounded by ``(level_min, level_max)`` so the tank neither drains all the
    way down nor overfills. Because ``capacity`` is itself a ``Var``, the
    defining equation ``volume[t] == level[t] * capacity`` is a product of
    two variables: linear (and LP) when ``capacity`` is fixed (operations
    mode), but bilinear (NLP) when ``capacity`` is free (design mode /
    multi-period sizing) -- a deliberate, documented tradeoff. Design-mode
    solves of a model containing a tank therefore need an NLP solver (pounce or
    IPOPT), or :func:`flexops.reformulate.solve`, which rewrites the product so
    HiGHS can solve it.

    ``level_definition`` is registered as a swappable relation (see
    :meth:`~flexops.core.ops_block.OpsBlockData.register_relation`) — a
    non-prismatic tank geometry can replace it in place via
    :meth:`~flexops.core.ops_block.OpsBlockData.swap_relation`. The holdup
    difference equation is deliberately **not** registered and so can never be
    swapped.

    Config:
        Inherits the SISO/OpsBlock config; adds ``min_volume`` (default
        0 m^3), ``max_volume`` (default 1000 m^3), ``initial_volume``
        (default 500 m^3, half of the default ``max_volume``),
        ``fix_initial_state`` (default True), ``cyclic`` (default False),
        ``level_min`` (default 0.0), and ``level_max`` (default 1.0).
        Both volumes have defaults only so an unsized ``Tank(...)`` builds;
        a real tank is always given its own.

    Example:
        >>> from flexops.testing import dummy_time_block
        >>> from flexops.unit_models import Tank
        >>> from pyomo.environ import units as pyunits
        >>> m = dummy_time_block(4)
        >>> m.tank = Tank(  # doctest: +SKIP
        ...     property_package=m.properties,
        ...     max_volume=1000 * pyunits.m**3,
        ...     initial_volume=200 * pyunits.m**3,
        ... )
    """

    allows_status_element = False
    CONFIG = SISOBlockData.CONFIG()
    CONFIG.declare(
        "min_volume",
        ConfigValue(
            default=0 * pyunits.m**3,
            description="Minimum tank volume, a lower bound on volume[t] "
            "(and on capacity).",
        ),
    )
    CONFIG.declare(
        "max_volume",
        ConfigValue(
            default=1000 * pyunits.m**3,
            description="Maximum POSSIBLE tank volume -- fixed by prior "
            "investment in an existing tank or by space constraints on a "
            "potential build. The upper bound on capacity (the chosen "
            "volume) and the default value of the fixable capacity design "
            "variable.",
        ),
    )
    CONFIG.declare(
        "initial_volume",
        ConfigValue(
            default=500 * pyunits.m**3,
            description="Tank volume at the start of the horizon, before "
            "step 0's flows (volume[0] is the level after step 0): the value "
            "of the initial_volume Var, fixed by default and a rolling-horizon "
            "initial-state hook. Defaults to half of "
            "the default max_volume, so a tank built with no sizing at all "
            "starts half full; give it explicitly whenever max_volume is.",
        ),
    )
    CONFIG.declare(
        "fix_initial_state",
        ConfigValue(
            default=True,
            domain=bool,
            description="Fix the initial_volume Var and register it as "
            "rolling-horizon initial state; False leaves it free, so the "
            "solve chooses the starting volume.",
        ),
    )
    CONFIG.declare(
        "cyclic",
        ConfigValue(
            default=False,
            domain=bool,
            description="Require the final volume to be at least the starting "
            "volume, initial_volume.",
        ),
    )
    CONFIG.declare(
        "level_min",
        ConfigValue(
            default=0.0,
            domain=float,
            description="Minimum fractional fill (level = volume/capacity), "
            "in [0, 1]. Prevents the tank from draining all the way down.",
        ),
    )
    CONFIG.declare(
        "level_max",
        ConfigValue(
            default=1.0,
            domain=float,
            description="Maximum fractional fill (level = volume/capacity), "
            "in [0, 1]. Prevents the tank from overfilling.",
        ),
    )

    def build(self) -> None:
        """Build the SISO ports/holdup, then capacity, level, and registration
        fixups."""
        super().build()
        tb = self._find_time_block()

        # A tank has no on/off status; force it off even if a caller asked.
        self.config.unit_commitment.status = False

        min_volume = pyo.value(pyunits.convert(self.config.min_volume, pyunits.m**3))
        max_volume = pyo.value(pyunits.convert(self.config.max_volume, pyunits.m**3))
        self.capacity = pyo.Var(
            initialize=max_volume,
            bounds=(min_volume, max_volume),
            units=pyunits.m**3,
            doc="Chosen tank volume (<= max_volume). Fixed at max_volume by "
            "default; the design mode unfixes it, subject to this bound.",
        )
        self.capacity.fix(max_volume)

        @self.Constraint(tb.time_index, doc="Tank volume never exceeds capacity.")
        def capacity_limit(b, t):
            return b.volume[t] <= b.capacity

        # The start obeys the same fill window as volume[t]. Built whether or
        # not initial_volume is fixed: once it is unfixed (fix_initial_state=
        # False, a sweep, a scenario solving for it), a start above the chosen
        # capacity would otherwise be free water when cyclic is off.
        # Two rows, not one ranged inequality: capacity is a Var, and a ranged
        # row with Var bounds cannot be sent to a solver once the design mode
        # unfixes it.
        @self.Constraint(doc="initial_volume >= level_min * capacity.")
        def initial_volume_lower_limit(b):
            return b.initial_volume >= self.config.level_min * b.capacity

        @self.Constraint(doc="initial_volume <= level_max * capacity.")
        def initial_volume_upper_limit(b):
            return b.initial_volume <= self.config.level_max * b.capacity

        self.level = pyo.Var(
            tb.time_index,
            bounds=(self.config.level_min, self.config.level_max),
            initialize=pyo.value(self.initial_volume) / max_volume,
            units=pyunits.dimensionless,
            doc="Fractional fill relative to the chosen capacity: "
            "volume[t] / capacity, bounded by (level_min, level_max) so the "
            "tank neither drains all the way down nor overfills.",
        )

        @self.Constraint(
            tb.time_index,
            doc="Defines level as volume relative to the chosen capacity: "
            "volume[t] == level[t] * capacity. Linear (LP) when capacity is "
            "fixed (operations mode); bilinear (NLP) when capacity is free "
            "(design mode / multi-period sizing) -- a deliberate tradeoff.",
        )
        def level_definition(b, t):
            return b.volume[t] == b.level[t] * b.capacity

        self.register_relation(self.level_definition, target=self.level)

        # Both flows are dispatch inputs for a tank; the inherited
        # add_stream_ports() registered the outlet as an output, so correct it.
        self._io_registry.io_variables = [
            rec
            for rec in self._io_registry.io_variables
            if rec.var is not self.outlet_state.flow_vol_phase
        ]
        self.register_io_variable(self.outlet_state.flow_vol_phase, role="input")
        self.register_io_variable(self.volume, role="output")

    def _build_mass_balance(self) -> None:
        """Replace the SISO pass-through balance with the holdup difference equation."""
        tb = self._find_time_block()
        pkg = self.config.property_package

        min_volume = pyo.value(pyunits.convert(self.config.min_volume, pyunits.m**3))
        max_volume = pyo.value(pyunits.convert(self.config.max_volume, pyunits.m**3))
        initial_volume = pyo.value(
            pyunits.convert(self.config.initial_volume, pyunits.m**3)
        )

        self.volume = pyo.Var(
            tb.time_index,
            bounds=(min_volume, max_volume),
            initialize=initial_volume,
            units=pyunits.m**3,
            doc="Tank holdup volume.",
        )

        self.flow_in = pyo.Reference(self.inlet_state.flow_vol_phase[:, "Liq"])
        self.flow_out = pyo.Reference(self.outlet_state.flow_vol_phase[:, "Liq"])

        # A fixed Var, not a Param, so a sweep can set it and a scenario can
        # unfix it and solve for the start in place.
        start = self.declare_process_parameter(
            "initial_volume",
            initial_volume,
            pyunits.m**3,
            "Tank volume at the start of the horizon, before step 0's flows. "
            "Fixed and registered as rolling-horizon initial state by default; "
            "free when fix_initial_state=False.",
            bounds=(min_volume, max_volume),
            regressable=False,
        )
        if self.config.fix_initial_state:
            tb.register_initial_state(self.initial_volume)
        else:
            self.initial_volume.unfix()

        if self.config.cyclic:

            @self.Constraint(doc="Final volume is at least the starting volume.")
            def cyclic_volume(b):
                return b.volume[tb.n_points - 1] >= start

        @self.Constraint(
            tb.time_index,
            doc="Holdup difference equation (backward): volume[t] = "
            "volume[t-1] + dt*(in[t] - out[t]), with volume[-1] the starting "
            "volume, so step 0's flows are in the balance. Uses pyunits.convert on the "
            "whole right-hand side rather than assuming the flow basis's "
            "units, so it stays correct regardless of the property "
            "package's flow units (m^3/hr, m^3/s, ...).",
        )
        def holdup(b, t):
            delta_volume = pyunits.convert(
                tb.dt * (b.flow_in[t] - b.flow_out[t]), to_units=pyunits.m**3
            )
            previous = b.volume[t - 1] if t > 0 else start
            return b.volume[t] == previous + delta_volume

        # A tank governs flow itself (via the holdup equation above), so
        # pass every OTHER state variable straight through inlet->outlet
        # (e.g. pressure/temperature, when a richer property package enables
        # them); flow is excluded here and re-registered as a dispatch input
        # below (in build()).
        #
        # TODO: if a future property package exposes a variable
        # flow_mass_phase_comp (mass/TDS basis) alongside flow_vol_phase,
        # composition mixing at the tank is not modeled -- either assume TDS
        # is constant or add real mixing constraints then. Detect that case
        # by checking for flow_mass_phase_comp on the port.
        self.add_pass_through_constraints(
            self.inlet, self.outlet, exclude_vars=[pkg.get_flow_basis_var_name()]
        )
