"""SimpleUtility: the property block of a utility resource, like electricity or fuel.

A utility is a stream with one state, its flow, held in flex-pse's fixed units for its
kind (:data:`~flexcore.nomenclature.UTILITY_UNITS`): electrical power in kW as
``power``, a fuel in m³/hr as ``fuel_volume_flow``. The units are global rather than
chosen per package, so every unit's utility port carries the same name in the same
units, and an ``Arc`` to a utility never needs a conversion.

Because it is an ordinary single-phase package, a utility works where any stream does:
a :class:`~flexops.core.resources.Resource` on it has ``inlet`` and ``outlet`` ports,
and a :class:`~flexops.unit_models.feed.Feed` or
:class:`~flexops.unit_models.product.Product` on it supplies or takes it at a limit or
a price.
"""

from idaes.core import (
    Component,
    Phase,
    PhysicalParameterBlock,
    StateBlock,
    StateBlockData,
    declare_process_block_class,
)
from idaes.core.util.initialization import fix_state_vars, revert_state_vars
from pyomo.common.config import ConfigValue
from pyomo.environ import NonNegativeReals, Reals, Var
from pyomo.environ import units as pyunits

from flexcore import nomenclature as nm
from flexcore.exceptions import FlexConfigError
from flexops.core.units import parse_units


class UtilityUnits:
    """flex-pse's units for utility flows, for building a variable that connects.

    Attributes:
        power: Electrical power, kW.
        fuel_volume_flow: A fuel's volumetric flow, m³/hr.
    """

    power = parse_units(nm.UTILITY_UNITS[nm.UtilityKind.POWER])
    fuel_volume_flow = parse_units(nm.UTILITY_UNITS[nm.UtilityKind.FUEL])


def utility_kind_for(resource: str) -> nm.UtilityKind:
    """Return the kind a utility named ``resource`` has unless told otherwise.

    Args:
        resource: The utility's name.

    Returns:
        ``POWER`` for electricity, ``FUEL`` for any other name.
    """
    if resource == nm.ELECTRICITY_RESOURCE:
        return nm.UtilityKind.POWER
    return nm.UtilityKind.FUEL


@declare_process_block_class("SimpleUtility")
class SimpleUtilityData(PhysicalParameterBlock):
    """Parameter block naming a utility resource; its kind fixes the flow's units.

    Example:
        >>> import pyomo.environ as pyo
        >>> import flexops as fo
        >>> m = pyo.ConcreteModel()
        >>> m.power = fo.SimpleUtility(resource="electricity")
        >>> m.power.flow_name
        'power'
    """

    CONFIG = PhysicalParameterBlock.CONFIG()
    CONFIG.declare(
        "resource",
        ConfigValue(
            default=None,
            domain=str,
            description="Name of the utility, e.g. 'electricity' or 'natural_gas'. "
            "A unit's port for it is named 'utility_<resource>'.",
        ),
    )
    CONFIG.declare(
        "kind",
        ConfigValue(
            default=None,
            domain=lambda value: None if value is None else nm.UtilityKind(value),
            description="'power' or 'fuel'. Defaults to 'power' for electricity and "
            "'fuel' otherwise.",
        ),
    )
    CONFIG.declare(
        "units",
        ConfigValue(
            default=None,
            domain=str,
            description="Optional check: if given, must be the fixed units of the "
            "kind ('kW' for power, 'm^3/hr' for fuel).",
        ),
    )

    def build(self) -> None:
        """Set the kind, check the units and declare the single utility phase.

        Raises:
            FlexConfigError: If the resource is missing, or the units given aren't
                the kind's fixed units.
        """
        super().build()
        resource = self.config.resource
        if not resource:
            raise FlexConfigError(
                f"SimpleUtility {self.name!r} needs a resource name, like "
                "'electricity' or 'natural_gas'.",
                field="resource",
                value=resource,
            )
        self.kind = self.config.kind or utility_kind_for(resource)
        fixed = nm.UTILITY_UNITS[self.kind]
        given = self.config.units
        if given is not None and str(parse_units(given)) != str(parse_units(fixed)):
            raise FlexConfigError(
                f"SimpleUtility {self.name!r}: a {self.kind.value} utility is held in "
                f"{fixed!r} everywhere in flex-pse, got {given!r}. Leave units out, "
                "and convert on the unit side if a unit's variable uses other units.",
                field="units",
                value=given,
            )
        self._state_block_class = SimpleUtilityStateBlock
        self.add_component(nm.UTILITY_PHASE, Phase())
        self.utility = Component()

    @property
    def flow_name(self) -> str:
        """Name of the utility's flow, ``'power'`` or ``'fuel_volume_flow'``."""
        return nm.UTILITY_FLOWS[self.kind]

    @property
    def flow_units(self):
        """Pyomo units of the utility's flow."""
        return parse_units(nm.UTILITY_UNITS[self.kind])

    def get_flow_basis_var_name(self) -> str:
        """Return the name of the extensive flow state variable.

        Returns:
            ``'power'`` or ``'fuel_volume_flow'``.
        """
        return self.flow_name

    @classmethod
    def define_metadata(cls, obj) -> None:
        """Declare the utility flows and the five default units IDAES requires."""
        obj.define_custom_properties(
            {
                nm.UTILITY_POWER: {
                    "method": None,
                    "units": nm.UTILITY_UNITS[nm.UtilityKind.POWER],
                },
                nm.UTILITY_FUEL: {
                    "method": None,
                    "units": nm.UTILITY_UNITS[nm.UtilityKind.FUEL],
                },
            }
        )
        obj.add_default_units(
            {
                "time": pyunits.hr,
                "length": pyunits.m,
                "mass": pyunits.kg,
                "amount": pyunits.mol,
                "temperature": pyunits.K,
            }
        )


class _SimpleUtilityStateBlock(StateBlock):
    """Whole-set methods for utility state blocks (fix/unfix hooks)."""

    def fix_initialization_states(self) -> None:
        """Fix all state variables for initialization."""
        fix_state_vars(self)

    def initialize(self, *args, hold_state: bool = False, **kwargs):
        """Fix state vars for initialization; optionally hold them fixed.

        Args:
            hold_state: If True, leave the state vars fixed and return the flags
                needed to release them later.

        Returns:
            The fix flags if ``hold_state`` is True, else None.
        """
        flags = fix_state_vars(self)
        if hold_state:
            return flags
        self.release_state(flags)
        return None

    def release_state(self, flags, **kwargs) -> None:
        """Unfix state vars fixed during initialization.

        Args:
            flags: The fix flags returned by :meth:`initialize`.
        """
        if flags is not None:
            revert_state_vars(self, flags)


@declare_process_block_class(
    "SimpleUtilityStateBlock", block_class=_SimpleUtilityStateBlock
)
class SimpleUtilityStateBlockData(StateBlockData):
    """State block carrying a utility's flow over time and its one phase.

    Power is signed, since a unit that supplies power draws a negative amount. A
    fuel's flow is non-negative.
    """

    CONFIG = StateBlockData.CONFIG()
    CONFIG.declare(
        "time_index",
        ConfigValue(
            default=None,
            description="Ordered Pyomo time Set the state variables are indexed "
            "over (the owning unit passes TimeBlock.time_index).",
        ),
    )

    def build(self) -> None:
        """Create the time-indexed flow, named and held in units by the kind."""
        super().build()
        time = self.config.time_index
        if time is None:
            raise FlexConfigError(
                "SimpleUtilityStateBlock requires a time_index; build it with "
                "build_state_block(time_index=tb.time_index).",
                field="time_index",
                value=None,
            )
        kind = self.params.kind
        self.add_component(
            self.params.flow_name,
            Var(
                time,
                self.params.phase_list,
                initialize=0.0,
                domain=Reals if kind is nm.UtilityKind.POWER else NonNegativeReals,
                units=self.params.flow_units,
                doc=f"Utility flow ({nm.UTILITY_UNITS[kind]}) by time and phase",
            ),
        )

    def define_state_vars(self) -> dict:
        """Return the utility's one state variable, its flow."""
        name = self.params.flow_name
        return {name: self.find_component(name)}


# declare_process_block_class added this name to the module; bind it for linters
SimpleUtilityStateBlock = globals()["SimpleUtilityStateBlock"]
