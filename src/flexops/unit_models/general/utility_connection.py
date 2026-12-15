"""UtilityConnection: where a utility crosses the plant boundary, and what is billed.

A plant buys electricity from the grid and fuel from the gas main. Both are outside
the plant, so each crossing is a task on the plant's utility resource, like a
``Feed`` on a material stream: a :class:`GridConnection` on the electricity
resource and a :class:`GasConnection` on a fuel resource. FlexCosting bills the
utility on what its connections import, less what they export.
"""

from typing import ClassVar

import pyomo.environ as pyo
from idaes.core import declare_process_block_class
from pyomo.common.config import ConfigValue

from flexcore import nomenclature as nm
from flexcore.config.schema import UnitCommitmentConfig
from flexcore.exceptions import FlexConfigError
from flexops.core.ops_block import OpsBlockData
from flexops.core.registration import BoundaryKind
from flexops.core.units import parse_units
from flexops.unit_models.base._boundary import add_time_limits


def _fuel_carrier(value) -> nm.UtilityCarrier:
    """Return ``value`` as a fuel carrier, or raise naming the ones flex-pse meters."""
    metered = nm.carriers_of_kind(nm.UtilityKind.FUEL)
    if value not in metered:
        raise FlexConfigError(
            f"GasConnection can only buy {', '.join(repr(str(c)) for c in metered)}, "
            f"got {value!r}. A fuel made on site is a material stream, not a "
            "metered utility.",
            field="fuel",
            value=value,
        )
    return nm.UtilityCarrier(value)


def _limit_config(sense: str, quantity: str, hint: str) -> ConfigValue:
    """Return the config entry for one per-period limit."""
    return ConfigValue(
        default=None,
        description=f"Per-period {sense} limit on {quantity}{hint}: a scalar, a "
        "length-T series, or a time-indexed Pyomo component, in the utility's "
        "units or convertible to them. None means no limit.",
    )


class UtilityConnectionData(OpsBlockData):
    """Base class of a unit that trades one utility with the outside.

    The unit has an import and an export variable, named by ``prefix``
    (``grid_import`` and ``grid_export``, ``gas_import`` and ``gas_export``), each
    with optional per-period limits from ``min_import``, ``max_import``,
    ``min_export`` and ``max_export``. ``net_import[t]`` is import less export. The
    unit supplies ``net_import`` to the utility's resource through its
    ``utility_<name>`` port, so it connects to that resource like any other unit
    on it. A subclass sets ``kind`` and ``prefix``, and says which utility
    it carries in :attr:`utility_name`.
    """

    allows_status_element = False

    #: Prefix of the import and export variables' names.
    prefix: ClassVar[str]

    CONFIG = OpsBlockData.CONFIG()
    CONFIG.get("unit_commitment").set_default_value(UnitCommitmentConfig(status=False))
    CONFIG.declare(
        "min_import",
        _limit_config("lower", "the import", " (e.g. a contracted minimum take)"),
    )
    CONFIG.declare(
        "max_import",
        _limit_config("upper", "the import", " (the connection's capacity)"),
    )
    CONFIG.declare("min_export", _limit_config("lower", "the export", ""))
    CONFIG.declare(
        "max_export",
        _limit_config("upper", "the export", " (the most the outside will take)"),
    )

    @property
    def utility_name(self) -> nm.UtilityCarrier:
        """The carrier this unit trades."""
        raise NotImplementedError

    def build(self) -> None:
        """Build the import and export, their limits, and the utility port."""
        super().build()
        tb = self._find_time_block()
        name = self.utility_name
        kind, carrier_units = nm.UTILITY_CARRIERS[name]
        units = parse_units(carrier_units)
        imported = pyo.Var(
            tb.time_index,
            bounds=(0.0, None),
            initialize=0.0,
            units=units,
            doc=f"What the plant buys of {name.value!r} ({carrier_units}).",
        )
        self.add_component(f"{self.prefix}_import", imported)
        self.register_io_variable(imported, role="output")
        self.register_boundary_flow(imported, resource=name, kind=BoundaryKind.FEED)
        add_time_limits(
            self,
            imported,
            f"{self.prefix}_import",
            lower=self.config.min_import,
            upper=self.config.max_import,
            fields=("min_import", "max_import"),
        )
        exported = pyo.Var(
            tb.time_index,
            bounds=(0.0, None),
            initialize=0.0,
            units=units,
            doc=f"What the plant sells of {name.value!r} ({carrier_units}).",
        )
        self.add_component(f"{self.prefix}_export", exported)
        self.register_io_variable(exported, role="output")
        self.register_boundary_flow(exported, resource=name, kind=BoundaryKind.PRODUCT)
        add_time_limits(
            self,
            exported,
            f"{self.prefix}_export",
            lower=self.config.min_export,
            upper=self.config.max_export,
            fields=("min_export", "max_export"),
        )
        self.net_import = pyo.Expression(
            tb.time_index,
            rule=lambda _, t: imported[t] - exported[t],
            doc="What the plant buys less what it sells; what FlexCosting bills.",
        )
        # The unit supplies the resource, so its draw on the port is negative.
        self.utility_draw = pyo.Expression(
            tb.time_index,
            rule=lambda b, t: -b.net_import[t],
            doc=f"This unit's draw on its {name.value!r} port: minus its net import.",
        )
        self._add_utility_draw(name, self.utility_draw)

    @property
    def imported(self):
        """The import variable."""
        return self.component(f"{self.prefix}_import")

    @property
    def exported(self):
        """The export variable."""
        return self.component(f"{self.prefix}_export")


@declare_process_block_class("GridConnection")
class GridConnectionData(UtilityConnectionData):
    """The plant's connection to the electricity grid.

    Its ``utility_electricity`` port connects to the plant's electricity resource,
    which it supplies ``grid_import - grid_export`` in kW. FlexCosting bills the
    electricity tariff on the sum of every ``GridConnection``'s ``net_import``.

    Config:
        ``min_import`` / ``max_import`` / ``min_export`` / ``max_export``
        (default ``None``, unlimited): per-period limits in power units, each a
        scalar, a length-T sequence, or a time-indexed Pyomo component.

    Example:
        >>> import flexops as fo
        >>> from pyomo.environ import units as pyunits
        >>> from flexops.testing import dummy_time_block
        >>> m = dummy_time_block(3)
        >>> m.plant = fo.PlantBlock(time_block=m.time_block)
        >>> m.plant.grid = fo.GridConnection(  # doctest: +SKIP
        ...     max_import=5 * pyunits.MW,
        ...     max_export=[1 * pyunits.MW, 2 * pyunits.MW, 0 * pyunits.MW],
        ... )
    """

    prefix = "grid"
    supplies_power = True
    utility_name = nm.UtilityCarrier.ELECTRICITY


@declare_process_block_class("GasConnection")
class GasConnectionData(UtilityConnectionData):
    """The plant's connection to a gas main, which sells it one fuel.

    Its ``utility_<fuel>`` port connects to the plant's resource for that fuel,
    which it supplies ``gas_import - gas_export`` in m³/hr. A plant that makes the fuel,
    like biogas, can sell it back through ``gas_export``; set ``max_export`` to 0
    where the main takes nothing. FlexCosting bills each fuel on the sum of its
    ``GasConnection`` units' ``net_import``.

    Config:
        ``fuel`` (default ``"natural_gas"``): the fuel's name, which names the
        resource and the units' ports. ``min_import`` / ``max_import`` /
        ``min_export`` / ``max_export`` (default ``None``, unlimited): per-period
        limits in volumetric flow units.

    Example:
        >>> import flexops as fo
        >>> from pyomo.environ import units as pyunits
        >>> from flexops.testing import dummy_time_block
        >>> m = dummy_time_block(3)
        >>> m.plant = fo.PlantBlock(time_block=m.time_block)
        >>> m.plant.gas = fo.GasConnection(  # doctest: +SKIP
        ...     max_import=500 * pyunits.m**3 / pyunits.hr
        ... )
    """

    prefix = "gas"

    CONFIG = UtilityConnectionData.CONFIG()
    CONFIG.get("max_export").set_default_value(0 * parse_units("m^3/hr"))
    CONFIG.declare(
        "fuel",
        ConfigValue(
            default=nm.UtilityCarrier.NATURAL_GAS,
            domain=str,
            description="Name of the fuel bought: a metered fuel carrier, today "
            "'natural_gas'. It names the fuel's resource and the units' "
            "utility_<fuel> ports, and is the key the fuel is priced under in "
            "FlexCosting.",
        ),
    )

    @property
    def utility_name(self) -> nm.UtilityCarrier:
        """The fuel this unit buys.

        Raises:
            FlexConfigError: If ``fuel`` is not a fuel flex-pse meters.
        """
        return _fuel_carrier(self.config.fuel)
