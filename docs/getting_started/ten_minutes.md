# flex-pse in ten minutes

Here is the frozen public API, start to finish. You'll build a facility with a
storage tank, a treatment plant modeled as one energy intensity surrogate, and
a battery on site. You'll schedule it against a tariff that
changes through the day, for one month at 15 minute steps. The script below is the
frozen script, line for line. A component test runs it unpatched on every pull
request, so this page cannot drift from the library.

## 1. Install

```bash
pip install "flex-pse[solvers]"
```

See [Installation](installation.md) for the IPOPT solver setup step.

## 2. Build the model

Run this from a directory holding `tariff.json`, the time of use price sheet
it loads by name.

```python
import pyomo.environ as pyo
from pyomo.environ import units as pyunits
import flexops as fo

m = pyo.ConcreteModel()
m.time_block = fo.TimeBlock(
    start_date="2025-01-01", end_date="2025-01-30", time_step=15 * pyunits.min
)
m.properties = fo.SimpleAqueousFlow()
m.costing = fo.FlexCosting(
    time_block=m.time_block,
    tariff_file="tariff.json",
)
m.waterfacility = fo.PlantBlock(time_block=m.time_block)
m.waterfacility.tank = fo.Tank(property_package=m.properties)
m.waterfacility.plant = fo.ConstantEnergyIntensityModel(
    property_package=m.properties,
    energy_intensity=0.5 * pyunits.kWh / pyunits.m**3,
    costing_package=m.costing,
)
m.waterfacility.tank.outlet.connect_to(m.waterfacility.plant.inlet)
m.waterfacility.battery = fo.BatteryModel(
    energy_capacity=1 * pyunits.kWh, costing_package=m.costing
)
m.electricity_utility = fo.SimpleUtility(resource="electricity")
m.waterfacility.electricity = fo.Resource(property_package=m.electricity_utility)
m.waterfacility.grid = fo.GridConnection()
fo.connect_utilities(m.waterfacility)
m.costing.cost_process()
m.objective = pyo.Objective(expr=m.costing.aggregate_operating_cost)
```

Seven things are worth noticing in that script.

- **The `TimeBlock` is the substrate.** 29 days at 15 minutes gives you 2 784
  discrete time points, an ordered integer set. It's not a DAE. See
  [why](../explanation/time_and_dynamics.md).
- **Costing is built before the plant.** `FlexCosting` defers all aggregation
  to `cost_process()`, so you can hand it units that don't exist yet.
- **`PlantBlock` composes units.** If you have several facilities, compose
  *plants* in a `NetworkBlock` instead. See [how](../how_to/build_a_plant.md).
- **The plant buys electricity at its grid connection.** Electricity is a
  resource, the `GridConnection` is where it crosses the plant boundary, and
  `connect_utilities` connects every unit that draws power. Without that wiring,
  `cost_process()` raises. The tariff bills the
  connection's net import, so the battery's discharge offsets what the plant
  buys. See [resources](../explanation/resources.md).
- **`connect_to` builds the arc.** `tank.outlet.connect_to(plant.inlet)` adds
  the Pyomo `Arc` to the plant and names it `tank_outlet_to_plant_inlet`, so you
  never build one by hand. See [build a plant](../how_to/build_a_plant.md).
- **Units carry units.** Every physical quantity is a `pyunits` carrying
  expression. Get the dimensions wrong and it fails loudly instead of
  silently rescaling.
- **The objective is the relaxed proxy, not the answer.** Read the real cost
  back from `report_cost` in step 4.

## 3. Solve

Arc expansion is explicit. No library code does it for you.

```python
from flexcore.solvers import get_solver

pyo.TransformationFactory("network.expand_arcs").apply_to(m)
results = get_solver(model=m).solve(m)
```

`get_solver` classifies the model and picks a capable installed solver, or
raises with install instructions. It never relaxes or transforms the model
behind your back.

## 4. Read the result

```python
report = m.costing.report_cost(m)
print(report.operating.electricity)
```

The raw solver objective is a convex relaxed, possibly scalarized internal
quantity. It's never the number you want. `report_cost` re-evaluates the
realized power trajectory after the solve, through EECO, to get the true
bill.

## 5. Or build the same model from a config

None of this has to live in Python. You can describe the same model with a
JSON config file, `api_freeze_config.json`, and it solves to the same
objective.

```python
m = fo.build_model("api_freeze_config.json")
```

## Where next

- [Build a plant](../how_to/build_a_plant.md). The build order in detail, the
  config conventions, and multi plant networks.
- [Time and dynamics](../explanation/time_and_dynamics.md). Why discrete
  time.
- [Energy nomenclature](../explanation/energy_nomenclature.md).
  `power_electrical` / `power_thermal`, and why fuel is a volume.
- [Examples](../examples/index.md). Solved, interactive walkthroughs built on
  this API.
