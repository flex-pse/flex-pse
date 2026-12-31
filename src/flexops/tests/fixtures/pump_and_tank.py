"""A pump that fills a tank with a steady outflow, shared by the trigger tests."""

import datetime

import pyomo.environ as pyo
from pyomo.environ import units as pyunits

import flexops as fo
from flexcore.solvers import get_solver
from flexops.logic import add_control, add_status

M3H = pyunits.m**3 / pyunits.hr
RATED = 40.0
DEMAND = 10.0


def pump_and_tank(
    n: int = 24, step_min: int = 60, start_level: float = 0.5, demand: float = DEMAND
):
    """Return feed -> pump -> 100 m3 tank -> product, with a status on the pump."""
    m = pyo.ConcreteModel()
    m.time_block = fo.TimeBlock(
        start_date="2025-01-01",
        end_date=horizon_end(n, step_min),
        time_step=step_min * pyunits.min,
    )
    m.water = fo.SimpleAqueousFlow()
    p = m.plant = fo.PlantBlock(time_block=m.time_block)
    p.source = fo.Feed(property_package=m.water)
    p.pump = fo.Pump(property_package=m.water)
    p.tank = fo.Tank(
        property_package=m.water,
        max_volume=100 * pyunits.m**3,
        initial_volume=100 * start_level * pyunits.m**3,
    )
    p.town = fo.Product(
        property_package=m.water, min_demand=demand * M3H, max_demand=demand * M3H
    )
    p.source.outlet_a.connect_to(p.pump.inlet)
    p.pump.outlet.connect_to(p.tank.inlet)
    p.tank.outlet.connect_to(p.town.inlet_a)
    add_status(p.pump, p.pump.flow_in, 0 * M3H, RATED * M3H)
    return m


def horizon_end(n: int, step_min: int) -> str:
    """Return the horizon's end, ``n`` steps after the start of 2025."""
    length = datetime.timedelta(minutes=n * step_min)
    return (datetime.datetime(2025, 1, 1) + length).isoformat()


def expand(m):
    """Expand the model's arcs, as every solve needs."""
    pyo.TransformationFactory("network.expand_arcs").apply_to(m)
    return m


def simulate(m, **options):
    """Simulate the model with the solver the facade picks for it."""
    return get_solver(model=m).simulate(m, m.time_block, **options)


def run_pump(m, when="tank", **options):
    """Control the pump's status by ``when``, at its rated flow while on."""
    add_control(m, target="plant.pump.status", when=when, **options)
    add_control(
        m, target="plant.pump.flow_in", when="plant.pump.status", set_point=RATED
    )


def statuses(m) -> list[int]:
    """Return the pump's solved status at every step."""
    return [round(pyo.value(x)) for x in m.plant.pump.status.values()]


def replay(n, step_hr, level, start, stop, demand=DEMAND, volume=100.0) -> list[int]:
    """Run the same pump and tank in plain Python, as an independent reference."""
    on, out = False, []
    for _ in range(n):
        on = True if level <= start else False if level >= stop else on
        out.append(int(on))
        level += step_hr * (RATED * on - demand) / volume
    return out
