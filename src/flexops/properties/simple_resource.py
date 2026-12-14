"""SimpleResource: the property block of a resource with one flow.

A resource whose only state is its flow, in units its config names: on-site biogas,
steam or any carrier that needs arcs and unit matching but has no pressure,
temperature or composition to carry. A :class:`~flexops.core.resources.Resource`
on it has ``inlet`` and ``outlet`` ports. A package named ``electricity`` or
``natural_gas`` makes the resource a utility, held in kW or m^3/hr.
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
from pyomo.environ import Reals, Var
from pyomo.environ import units as pyunits
from pyomo.util.check_units import check_units_equivalent

from flexcore import nomenclature as nm
from flexcore.exceptions import FlexConfigError
from flexops.core.units import parse_units


@declare_process_block_class("SimpleResource")
class SimpleResourceData(PhysicalParameterBlock):
    """Parameter block naming a stream and the units of its one flow.

    Example:
        >>> import pyomo.environ as pyo
        >>> import flexops as fo
        >>> m = pyo.ConcreteModel()
        >>> m.biogas = fo.SimpleResource(resource="biogas", units="m^3/hr")
        >>> m.biogas.get_flow_basis_var_name()
        'flow'
    """

    CONFIG = PhysicalParameterBlock.CONFIG()
    CONFIG.declare(
        "resource",
        ConfigValue(
            default=None,
            domain=str,
            description="Name of the stream, e.g. 'biogas'.",
        ),
    )
    CONFIG.declare(
        "units",
        ConfigValue(
            default=None,
            domain=str,
            description="Units of the flow, e.g. 'm^3/hr' or 'kg/hr'.",
        ),
    )

    def build(self) -> None:
        """Parse the units and declare the single phase.

        Raises:
            FlexConfigError: If the resource name or the units are missing, or a
                metered utility's units are not the ones it is held in.
        """
        super().build()
        for field in ("resource", "units"):
            if not self.config[field]:
                raise FlexConfigError(
                    f"SimpleResource {self.name!r} needs {field!r}, e.g. "
                    "resource='biogas', units='m^3/hr'.",
                    field=field,
                    value=self.config[field],
                )
        self.flow_units = parse_units(self.config.units)
        carrier = self.utility
        if carrier is not None:
            fixed = nm.UTILITY_CARRIERS[carrier][1]
            if not check_units_equivalent(self.flow_units, parse_units(fixed)):
                raise FlexConfigError(
                    f"SimpleResource {self.name!r} is the utility {carrier.value!r}, "
                    f"held in {fixed!r}, not {self.config.units!r}.",
                    field="units",
                    value=self.config.units,
                )
        self._state_block_class = SimpleResourceStateBlock
        self.add_component("Stream", Phase())
        self.stream = Component()

    @property
    def utility(self) -> nm.UtilityCarrier | None:
        """The metered utility this package names, or ``None`` for a stream."""
        name = self.config.resource
        return nm.UtilityCarrier(name) if name in set(nm.UtilityCarrier) else None

    def get_flow_basis_var_name(self) -> str:
        """Return the name of the extensive flow state variable.

        Returns:
            ``'flow'``.
        """
        return "flow"

    @classmethod
    def define_metadata(cls, obj) -> None:
        """Declare the flow and the five default units IDAES requires."""
        # the flow's real units are the config's; metadata is fixed per class
        obj.define_custom_properties({"flow": {"method": None, "units": "m^3/hr"}})
        obj.add_default_units(
            {
                "time": pyunits.hr,
                "length": pyunits.m,
                "mass": pyunits.kg,
                "amount": pyunits.mol,
                "temperature": pyunits.K,
            }
        )


class _SimpleResourceStateBlock(StateBlock):
    """Whole-set methods for stream state blocks (fix/unfix hooks)."""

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
    "SimpleResourceStateBlock", block_class=_SimpleResourceStateBlock
)
class SimpleResourceStateBlockData(StateBlockData):
    """State block carrying a stream's flow over time and its one phase."""

    CONFIG = StateBlockData.CONFIG()
    CONFIG.declare(
        "time_index",
        ConfigValue(
            default=None,
            description="Ordered Pyomo time Set the flow is indexed over (the "
            "owning unit passes TimeBlock.time_index).",
        ),
    )

    def build(self) -> None:
        """Create the time-indexed flow.

        Raises:
            FlexConfigError: If no time index was given.
        """
        super().build()
        time = self.config.time_index
        if time is None:
            raise FlexConfigError(
                "SimpleResourceStateBlock requires a time_index; build it with "
                "build_state_block(time_index=tb.time_index).",
                field="time_index",
                value=None,
            )
        self.flow = Var(
            time,
            self.params.phase_list,
            initialize=0.0,
            domain=Reals,
            units=self.params.flow_units,
            doc=f"Flow ({self.params.config.units}) by time and phase",
        )

    def define_state_vars(self) -> dict:
        """Return the stream's one state variable, its flow."""
        return {"flow": self.flow}


# declare_process_block_class added this name to the module; bind it for linters
SimpleResourceStateBlock = globals()["SimpleResourceStateBlock"]
