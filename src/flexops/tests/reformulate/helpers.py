"""Models shared by the reformulator tests."""

import pyomo.environ as pyo
from pyomo.environ import units as pyunits

from flexops import Tank
from flexops.testing import dummy_time_block


def design_tank(n: int = 4, inflow: float = 100.0):
    """A tank whose capacity is free, with a fixed inflow, minimizing capacity.

    ``level_definition`` (``volume == level * capacity``) is bilinear because
    ``capacity`` is free.
    """
    m = dummy_time_block(n)
    m.unit = Tank(
        property_package=m.properties,
        max_volume=1000 * pyunits.m**3,
        initial_volume=200 * pyunits.m**3,
    )
    m.unit.capacity.unfix()
    for t in m.time_block.time_index:
        m.unit.inlet_state.flow_vol_phase[t, "Liq"].fix(inflow)
        m.unit.outlet_state.flow_vol_phase[t, "Liq"].setub(20.0)
    m.objective = pyo.Objective(expr=m.unit.capacity)
    return m


def product_model(partner_lb: float = 1.0):
    """A plain model with ``a == b * c``, where ``b`` appears nowhere else.

    Nothing is registered, so ``define`` is protected unless opted in.
    """
    m = pyo.ConcreteModel()
    m.a = pyo.Var(bounds=(0, 100))
    m.b = pyo.Var(bounds=(0.2, 0.8))
    m.c = pyo.Var(bounds=(partner_lb, 50))
    m.define = pyo.Constraint(expr=m.a == m.b * m.c)
    m.demand = pyo.Constraint(expr=m.a >= 12)
    m.objective = pyo.Objective(expr=m.c)
    return m
