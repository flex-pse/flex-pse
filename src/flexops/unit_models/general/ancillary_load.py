"""AncillaryLoad(OpsBlockData): a given electrical draw, such as HVAC or computers."""

from collections.abc import Sized
from numbers import Real

import pyomo.environ as pyo
from idaes.core import declare_process_block_class
from pyomo.common.config import ConfigValue
from pyomo.environ import units as pyunits

from flexcore import nomenclature as nm
from flexcore.config.schema import UnitCommitmentConfig
from flexcore.exceptions import FlexConfigError
from flexops.core.ops_block import OpsBlockData
from flexops.unit_models.base._boundary import _period_limit_values


def _in_kw(value):
    """Return ``value`` with units, taking a plain number as kW."""
    return value * pyunits.kW if isinstance(value, Real) else value


@declare_process_block_class("AncillaryLoad")
class AncillaryLoadData(OpsBlockData):
    """Electricity the plant uses whatever its schedule: HVAC, lighting, computers.

    ``power_electrical[t]`` equals the fixed input ``load[t]``, so the unit adds to the
    plant's power, demand charges and bill but gives the scheduler nothing to decide.
    It has no ports but its electricity one. Change a step in place with
    ``unit.load[t].fix(value)``. For cooling that follows a heat load, use
    :class:`~flexops.unit_models.thermalmanagement.space_cooling.SpaceCooling`.

    Config:
        ``load`` (required): the draw, at least 0. One value for every step, a
        length-T series, or a time-indexed Pyomo component, whose values are copied
        when the unit is built. Plain numbers are kW.

    Example:
        >>> from pyomo.environ import units as pyunits
        >>> from flexops.testing import dummy_time_block
        >>> from flexops.unit_models import AncillaryLoad
        >>> m = dummy_time_block(3)
        >>> m.computers = AncillaryLoad(load=15 * pyunits.kW)  # doctest: +SKIP
        >>> m.hvac = AncillaryLoad(load=[20, 35, 30])  # doctest: +SKIP
    """

    allows_status_element = False

    CONFIG = OpsBlockData.CONFIG()
    CONFIG.get("unit_commitment").set_default_value(UnitCommitmentConfig(status=False))
    CONFIG.declare(
        "load",
        ConfigValue(
            description="Electrical draw: a scalar, a length-T series, or a "
            "time-indexed Pyomo component, in power units. Plain numbers are kW. "
            "Required.",
        ),
    )

    def build(self) -> None:
        """Build the fixed load input and the draw equal to it."""
        super().build()
        load = self.config.load
        if load is None:
            raise FlexConfigError(
                "AncillaryLoad requires load (its electrical draw).", field="load"
            )
        if isinstance(load, Sized) and not hasattr(load, "is_indexed"):
            load = [_in_kw(value) for value in load]
        time = self._find_time_block().time_index
        values = _period_limit_values(_in_kw(load), pyunits.kW, "load", time)
        self.load = pyo.Var(
            time, bounds=(0, None), units=pyunits.kW, doc="Given electrical load."
        )
        for t in time:
            value = values[t] if isinstance(values, dict) else values
            if not value >= 0:  # also catches a gap (NaN) in metered data
                raise FlexConfigError(
                    f"load is {value} kW at step {t}; it must be a number, at least 0.",
                    field="load",
                    value=value,
                )
            self.load[t].fix(value)
        self.register_io_variable(self.load, role="input")
        power = self.declare_power(nm.PowerKind.ELECTRICAL)
        self.register_io_variable(power, role="output")
        self.power_electrical_relation = pyo.Constraint(
            time,
            rule=lambda b, t: power[t] == b.load[t],
            doc="The electrical draw is the given load.",
        )
        self.register_relation(self.power_electrical_relation, target=power)
