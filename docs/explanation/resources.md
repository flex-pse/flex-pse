# Resources, tasks and utilities

flex-pse can describe a plant as a resource-task network (RTN), a graph with two
kinds of node. A **resource** is anything the plant exchanges: water, biogas,
electricity. A **task** is an operation that takes resources in and puts resources
out. In a pure network, tasks meet only at resources, so adding a task means
connecting it to the resources it uses, with no edits to any other unit.

The network is a description that modularizes the plant. It marks where each
resource and task begins and ends, and later it will be used to swap units and
connections for design optimization. A `Task` and its ports add only linear
equalities, so the solved model is the same; it is a different view. Resources are
the physical nodes, and they carry the balance.

A pump, for example, takes raw water from one resource, puts treated water into
another, and draws kW from the electricity resource. Where the plant meets the grid
is a task too. Costing bills the `GridConnection` and `GasConnection` units there
and never reads tasks.

Nothing forces a model into this shape. Units can still connect straight to each
other, and {ref}`a later section <resources-make-rtn>` shows how to give tasks
ports and check a model for the pure form.

## Where to start

- To see a whole plant built in Python, read {ref}`the Python example <resources-python-example>`.
- To see the same plant as a spec, read {ref}`the spec example <resources-spec-example>`.
- To give tasks ports and check for a pure resource-task network, read
  {ref}`the resource-task view <resources-make-rtn>`.
- To move a spec written before schema 0.3.0, read {ref}`migrating an older spec <resources-migrating>`.

## Resources: streams and utilities

A {class}`~flexops.core.resources.Resource` is a block on a property package, with
ports that `Arc`s reach. What enters a resource equals what leaves it at every time
step. Every utility is a resource, but not every resource is a utility. There are two
kinds, told apart by the package:

| Kind | Package | What it carries | Units |
| --- | --- | --- | --- |
| **Stream**, with `inlet` and `outlet` ports | any package with a flow, such as {class}`~flexops.properties.simple_aqueous.SimpleAqueousFlow` or a {class}`~flexops.properties.simple_resource.SimpleResource` with another name | Material that moves between units: raw water, treated water, biogas, steam, hydrogen | the package's own |
| **Utility**, with one `connection` port | a {class}`~flexops.properties.simple_resource.SimpleResource` named for a {class}`~flexcore.nomenclature.UtilityCarrier` | A metered utility, bought at a connection: electricity or natural gas | fixed: kW for electricity, m³/hr for natural gas |

```python
m.water = fo.SimpleAqueousFlow()
m.biogas = fo.SimpleResource(resource="biogas", units="m^3/hr")
m.power = fo.SimpleResource(resource="electricity", units="kW")
m.gas = fo.SimpleResource(resource="natural_gas", units="m^3/hr")

m.plant.raw = fo.Resource(property_package=m.water)
m.plant.biogas = fo.Resource(property_package=m.biogas)
m.plant.electricity = fo.Resource(property_package=m.power)
m.plant.gas = fo.Resource(property_package=m.gas)
```

A utility's name picks its units ({data}`~flexcore.nomenclature.UTILITY_CARRIERS`), and
a `SimpleResource` with one of these names and other units raises. A utility
carries a single flow. The utility names are a closed list, `electricity` and
`natural_gas`. Anything else a plant makes or moves, even a fuel such as biogas, is
a stream. Natural gas is a volume with no heating value applied; see
{doc}`energy_nomenclature`.

Only the plant boundary is billed, and only at four kinds of unit: a `Feed`, a
`Product`, a `GridConnection` and a `GasConnection`. A stream a unit makes from a
feed is never billed again, and neither is a unit's own draw.

A resource holds nothing and has no limits or price of its own. Storage is a task,
a `Tank` or a battery, whose ports connect to resources. Limits and prices belong
to the tasks at the edge of the plant.

## Two kinds of arc

- A **direct arc** joins two units.
- A **resource arc** joins a task and a resource.

Both are ordinary Pyomo `Arc`s, built with `connect_to`, or a spec's `connections`.
You don't mark either
kind; it is read from what the arc's ends are.

## Tasks

A **task** is a unit, or a group of units, whose connections to the rest of the
plant go through resources.

- A unit in no task is a task by itself: a `Pump`, a `Tank`, a `Feed`, a
  `Product`, a `GridConnection`.
- A {class}`~flexops.core.task_block.Task` groups several units of one plant that act
  and swap as one, and the arcs between them are the task's own. A task gets its
  units in two ways, and one task may use both.

A task can **list** units that already exist. They stay where they are, so their
names don't change:

```python
p.pretreat = fo.Task(units=[p.floc, p.filter])
p.floc.outlet.connect_to(p.filter.inlet)
```

Or units can be **built on** the task. A nested unit's name is
`plant.task.unit`, and it joins the task without being listed:

```python
p.pretreat = fo.Task()
p.pretreat.floc = fo.Pump(property_package=m.water, energy_intensity=0.5 * kWh / m**3)
p.pretreat.filter = fo.Pump(property_package=m.water, energy_intensity=0.2 * kWh / m**3)
p.pretreat.link = Arc(source=p.pretreat.floc.outlet, destination=p.pretreat.filter.inlet)
```

A `Task` is built directly on a `PlantBlock`, and every unit in it must be on that
plant. A unit is in at most one task, so a unit built on one task can't be listed in
another. {func}`~flexops.core.task_block.task_of` takes a unit, or any block inside
one, and returns its `Task`, or the block it was given if the unit is in none.
`task.units` lists both kinds. The plant's totals count each unit once.

A task's place in the network is the set of resource connections it presents,
which `resource_graph(block).connections(task)` returns. Another task with the same
set can replace it, whatever units it holds.

In a spec, a `task` element lists the units, or a `unit` element is named under the
task (`plant.pretreat.floc`), or both. A task needs at least one unit of either kind:

```json
{"kind": "task", "name": "plant.pretreat", "units": ["plant.floc", "plant.filter"]}
```

```json
{"kind": "task", "name": "plant.pretreat"},
{"kind": "unit", "name": "plant.pretreat.floc", "unit_model_class": "Pump"}
```

The element is optional. A spec with no `task` element is as valid as before, and
`emit_model` writes every `Task` back as one.

## How units connect

### Stream ports and arcs

Units connect to a stream with Pyomo `Arc`s. Build them with `connect_to`, which
names and places each arc (see {doc}`../how_to/build_a_plant`): `p.pump.inlet.
connect_to(p.raw)` connects the resource `raw` to the pump. A resource's `inlet` is
an arc's destination and its `outlet` an arc's source, and `connect_to` picks the
side from the unit's port: an inlet connects from the resource's `outlet`, an outlet
to its `inlet`. An arc writes an equality with
no conversion, so every state on the resource's port must exist on the far port in
the same units; anything else is an error when arcs are expanded.

Many arcs can share a port. Each gets its own flow variable and the port's flow is
their sum, so the split between arcs is free at every step. That works only for a
flow, which can be summed. A port with several arcs and no summed state raises.

A resource holds one value of every other state, such as pressure, temperature or
composition: the inlet and outlet are held equal, and every connected port equals
them. A resource does not mix or split those states. To mix streams at different
states, use a `Mixer`.

A side with no arcs carries zero flow, so a resource can't appear from nothing or
vanish into nothing. A stream with arcs on one side only is an error at arc
expansion; pass `error_type="warn"` to {func}`~flexops.core.resources.verify_resources`
while a model is being assembled. Feeds and products are the tasks that do that work: a `Feed`
supplies a resource through its `outlet_<name>` port, and a `Product` takes one
through `inlet_<name>`. Leave `resource_name` unset on both. The resource they
connect to names what they supply or take.

### Utility ports and signed draws

A unit that uses electricity or burns natural gas gets a **utility port** for each,
built from what it registers:

| Registered with | Port | Carries |
| --- | --- | --- |
| `register_power(var, kind=ELECTRICAL)` | `utility_electricity` | the unit's draw, in kW |
| `register_fuel_usage(var, fuel_name)` | `utility_natural_gas` | the unit's draw, in m³/hr |

The port carries the unit's **draw**: positive when the unit takes the utility,
negative when it supplies it. A pump draws +40 kW. A CHP, solar array or discharging
battery draws a negative amount. Several registered variables on one unit sum on one
port, converted to the fixed units. `register_fuel_usage` accepts only a metered
fuel, today `natural_gas`; a fuel made on site goes through a stream's material
ports. Thermal power has no port, because a heat duty
carries a temperature and summing heat at different temperatures needs its own
treatment.

A utility port always connects **from the `connection` port** of a utility resource, whether
the unit takes or supplies:

```python
m.plant.pump.utility_electricity.connect_to(m.plant.electricity)
```

That builds the arc from `m.plant.electricity.connection` to the pump's utility port,
named `pump_utility_electricity_to_electricity`.

Because every draw leaves through the outlet and nothing enters the inlet, the
resource's balance says the draws sum to zero at every step:

```
blower + pumps + ... + CHP + battery + connection = 0
```

The unit that closes the sum is the connection, described next. Its draw is minus
its net import, so when the plant imports 150 kW the connection's term is -150. A utility port
refuses an arc into an `inlet`, an arc to another unit, and an arc to a material
stream. A utility resource refuses a unit's material port, a port for another
utility, and a `Feed` or `Product`.

## Utility connections: the plant boundary

Electricity from the grid and natural gas from the gas main come from outside the
plant. Each crossing is a task on the utility's resource, like a `Feed` on a stream,
and registers its import as a feed and its export as a product. This
**connection** is a {class}`~flexops.unit_models.general.utility_connection.UtilityConnectionData`
unit with two non-negative variables, an import and an export, both with optional
per-period limits:

| Unit | Utility | Variables (all time-indexed) | Units |
| --- | --- | --- | --- |
| {class}`~flexops.unit_models.general.utility_connection.GridConnection` | electricity | `grid_import`, `grid_export` | kW |
| {class}`~flexops.unit_models.general.utility_connection.GasConnection` | natural gas | `gas_import`, `gas_export` | m³/hr |

Both take `min_import`, `max_import`, `min_export` and `max_export`, each a scalar, a
length-T series or a time-indexed Pyomo component, and `None` for no limit. The
connection's **net import** is `net_import[t] = import[t] - export[t]`. It supplies
that to the resource, so its draw on its utility port is `-net_import[t]`.

Put the limits on the connection: `max_import=0` makes an island, where on-site units
must cover every kW, and `max_export=0` stops the plant selling. A `GasConnection`
defaults to `max_export=0`. A plant can have several utility resources for one
carrier, such as two electrical buses, each with its own connection; costing sums the
net imports of every connection for a carrier into one series.

### What costing bills

{class}`~flexops.costing.flex_costing.FlexCosting` bills each utility on the **net import** of its
connections, and on nothing else. A unit's own draw is never billed. What the plant
makes and uses on site balances inside the resource and never reaches the tariff.

| Unit | kW |
| --- | --- |
| blower | +300 |
| pumps | +200 |
| CHP | -350 |
| **grid net import, billed** | **150** |

In one hour the plant uses 300 + 200 = 500 kW and the CHP makes 350 kW, so it buys
300 + 200 - 350 = 150 kW.

- **Electricity:** `aggregate_power[t, "electrical"]` is the sum of every
  `GridConnection`'s `net_import`. With a `GridConnection`, a price or tariff is
  required.
- **Natural gas:** `aggregate_fuel_usage[t, "natural_gas"]` is the sum of every
  `GasConnection`'s net import.
- **A price with no connection raises.** A price in `energy_prices` for electricity
  or natural gas with no connection to buy it would bill 0, so costing raises
  `FlexConfigError`. A tariff alone is not checked.
- **Plant totals** read the meter. `total_electrical_power` and `total_fuel_usage` are
  the connections' net imports, so a plant's total and its bill can't disagree, and
  what the units draw is not reported at plant level.
- **Export prices:** with `export_prices`, costing's `opex.import_<carrier>` and
  `opex.export_<carrier>` are tied to the connections' own import and export
  (`eq_import_<carrier>`, `eq_export_<carrier>`), not a split the solver chooses freely.
- **Thermal power** is unchanged: it still sums what units register.

A power purchase agreement (PPA) or any other contract on the plant's grid exchange belongs in the tariff,
since it prices the same net import.

### Default wiring

Connecting every unit by hand is tedious, so
{func}`~flexops.core.resources.connect_utilities` does it. For each unit in a plant
that draws a utility and whose port has no arc yet, it adds an arc from the connection
of the plant's one resource for that utility. Given the model instead of a plant, it
wires the units and resources that sit in no plant.

- It raises when a unit it would connect draws a utility the plant has two
  resources for, because which one is meant is ambiguous. Connect those units'
  ports yourself, such as `p.pump.utility_electricity.connect_to(p.east)`.
- It skips a unit whose draw is fixed at zero, and a unit that draws nothing.
- Arcs you added yourself are left alone, so explicit wiring wins.
- Each arc goes on the plant (or the model), named
  `<unit>_<port>_to_<resource>`, such as `pump_utility_electricity_to_electricity`.
  An indexed unit gets one indexed arc.

`build_model` runs it for every plant and for the model root, after the spec's own
connections. So in a spec, a plant with one electricity resource needs no
`utility_electricity` connection on any unit.

(resources-python-example)=
### Example in Python

A well feeds a pump, the pump fills a treated-water resource, and a product takes it.
The pump's electricity comes from the grid.

```python
import pyomo.environ as pyo
from pyomo.environ import units as pyunits
import flexops as fo
from flexops.costing import currency_units

m = pyo.ConcreteModel()
m.time_block = fo.TimeBlock(
    start_date="2025-01-01", end_date="2025-01-02", time_step=1 * pyunits.hr
)
m.water = fo.SimpleAqueousFlow()
m.power = fo.SimpleResource(resource="electricity", units="kW")
m.costing = fo.FlexCosting(
    time_block=m.time_block,
    energy_prices={"electrical": 0.12 * currency_units("USD") / pyunits.kWh},
)
p = m.plant = fo.PlantBlock(time_block=m.time_block)

# resources: two streams and electricity
p.raw = fo.Resource(property_package=m.water)
p.treated = fo.Resource(property_package=m.water)
p.electricity = fo.Resource(property_package=m.power)

# tasks: a feed, a pump, a product and the grid connection
p.well = fo.Feed(property_package=m.water, max_withdrawal=100 * pyunits.m**3 / pyunits.hr)
p.pump = fo.Pump(
    property_package=m.water,
    energy_intensity=0.4 * pyunits.kWh / pyunits.m**3,
    costing_package=m.costing,
)
p.sink = fo.Product(property_package=m.water, min_demand=50 * pyunits.m**3 / pyunits.hr)
p.grid = fo.GridConnection(max_import=500 * pyunits.kW)

p.well.outlet_a.connect_to(p.raw)
p.pump.inlet.connect_to(p.raw)
p.pump.outlet.connect_to(p.treated)
p.sink.inlet_a.connect_to(p.treated)
fo.connect_utilities(p)  # pump and grid to the electricity connection

fo.validate_rtn(m)
pyo.TransformationFactory("network.expand_arcs").apply_to(m)
m.costing.cost_process()
m.objective = pyo.Objective(expr=m.costing.aggregate_operating_cost)
```

At the 50 m³/hr minimum the pump draws 0.4 × 50 = 20 kW and the grid imports 20 kW.
Over 24 hours that is 20 × 24 = 480 kWh, which costs 480 × 0.12 = 57.60 USD. Without the `GridConnection`
the electricity price has nothing to bill: `cost_process` raises `FlexConfigError`.

(resources-spec-example)=
### Example as a spec

The same plant as a spec (schema 0.3.0). The units that have no stream package set
`"property_package": null` and `"costing_package": null`. Nothing connects the pump
or the grid to `plant.electricity`, because default wiring does it. It builds the
same plant and the same 57.60 USD bill as the Python example; its arcs are named
after their ends, such as `plant.pump_inlet_to_raw`. A unit's `"auto"` package skips
a utility's package, so `power` doesn't make the pump's `"auto"` ambiguous.

```json
{
  "schema_version": "0.3.0",
  "name": "site",
  "elements": [
    {"kind": "time", "start_date": "2025-01-01", "end_date": "2025-01-02",
     "time_step": "1 h"},
    {"kind": "property_package", "name": "water", "property_class": "SimpleAqueousFlow"},
    {"kind": "property_package", "name": "power", "property_class": "SimpleResource",
     "options": {"resource": "electricity", "units": "kW"}},
    {"kind": "costing", "name": "costing", "currency": "USD",
     "energy_prices": {"electrical": {"value": 0.12, "units": "USD/kWh"}}},
    {"kind": "plant", "name": "plant"},
    {"kind": "resource", "name": "plant.raw", "property_package": "water"},
    {"kind": "resource", "name": "plant.treated", "property_package": "water"},
    {"kind": "resource", "name": "plant.electricity", "property_package": "power"},
    {"kind": "unit", "name": "plant.well", "unit_model_class": "Feed",
     "construction_options": {"max_withdrawal": {"value": 100, "units": "m^3/h"}},
     "connections": [{"port": "outlet_a", "to": "plant.raw"}]},
    {"kind": "unit", "name": "plant.pump", "unit_model_class": "Pump",
     "construction_options": {"energy_intensity": {"value": 0.4, "units": "kWh/m^3"}},
     "connections": [{"port": "inlet", "to": "plant.raw"},
                     {"port": "outlet", "to": "plant.treated"}]},
    {"kind": "unit", "name": "plant.sink", "unit_model_class": "Product",
     "construction_options": {"min_demand": {"value": 50, "units": "m^3/h"}},
     "connections": [{"port": "inlet_a", "to": "plant.treated"}]},
    {"kind": "unit", "name": "plant.grid", "unit_model_class": "GridConnection",
     "property_package": null, "costing_package": null,
     "construction_options": {"max_import": {"value": 500, "units": "kW"}}},
    {"kind": "objective", "name": "objective"}
  ]
}
```

The `to` of an entry in a unit's `connections` list can name a resource. An inlet
takes from it and an outlet supplies it, and every member of an indexed unit connects. With two electricity
resources in one plant, name the one each unit uses:
`{"port": "utility_electricity", "to": "plant.electricity_a"}`.

## Checks

### At arc expansion

The checks run once per resource when arcs are expanded, after every arc exists, and
not at solve. Expanding raises `FlexConfigError` when:

- An arc to a resource runs the wrong way, or joins a port on another package class
  or with different units.
- An arc joins a deactivated unit.
- A utility port's arc doesn't come from a utility resource's `connection`, or the two
  ends carry different utilities.
- A `Feed` or `Product` connects to a utility resource.
- A stream has arcs on one side only, and nothing supplies or takes it.

Expand arcs once, after every arc exists. A second expansion on a port that already
has expanded arcs raises. `build_model` checks every arc on a resource before expanding
({func}`~flexops.core.resources.check_stream_arcs`), and also raises on a port with several arcs and no state summed over them
({func}`~flexops.core.resources.check_shared_ports`). Every unit and resource port
sums its flow, so this only catches a port you built yourself.

To switch a unit off, fix its flow to zero rather than deactivating it.
Deactivating removes the unit's equations but leaves its flow on the arc, free to
take any value, so a resource could appear from nothing.

### verify_resources

{func}`~flexops.core.resources.verify_resources` runs each resource's checks on
demand, plus one more: **every unit whose draw isn't fixed at zero must have its utility port
connected**. An unconnected draw would be neither supplied nor billed. The error
names each unit and the resource to connect it from.
{meth}`~flexops.costing.flex_costing.FlexCostingData.cost_process` makes this check too, so a model
that never costs can still be built with an unconnected draw, but it can't be costed.
A unit that draws nothing, such as a tank, a splitter or a `Product`, has no port to
connect.

A stream with arcs on one side only, or a utility nothing can supply, is an error by
default, since its flows are forced to zero. `error_type="warn"` reports it as a
{class}`~flexcore.exceptions.FlexResourceWarning` instead, which suits a model being
assembled. A utility has a supply when a connection or, for electricity, a unit with
`supplies_power = True` (`BatteryModel`, `GenericRenewables`, `Combustor`) connects
to it. It has a taker when at least two units share it, since one unit can't balance
itself. A `Feed` is an infinite source and a `Product` an infinite sink, so they
satisfy the check without a flag.

The check is not raised for a resource with no arcs at all, or a utility whose only
arcs reach connections.

### validate_rtn

{func}`~flexops.core.resources.validate_rtn` checks that a model is a pure
resource-task network. It raises `FlexConfigError`, listing every problem, when:

- An `Arc` joins two resources. Represent a bypass between resources as a task.
- An `Arc` joins two units that aren't in one `Task`, a `Feed` or `Product`
  included.
- A `Feed` or `Product` sets `resource_name`.

{func}`~flexops.core.resources.task_problems`
runs the per-task part on one unit or `Task`. `validate_rtn` records the outcome in
`model.rtn_validated`: `True` when it passes, `False` when it raises. It checks the
model as it is when called and nothing checks again at solve, so call it again
after changing the model. A model that isn't a pure network is still valid for
building, expanding arcs and costing; only `validate_rtn` complains.

### resource_graph

{func}`~flexops.core.resources.resource_graph` returns a
{class}`~flexops.core.resources.ResourceGraph`: its `tasks` (`Task` blocks and lone
units) and its `resources`, by name. Each entry is a
{class}`~flexops.core.resources.GraphResource` with a
{class}`~flexops.core.resources.ResourceKind`, `stream`, `utility` or `arc`, and its
edges. For an `Arc` between two tasks, such as `plant.pump_outlet_to_tank_inlet`, the graph holds a
private resource named after the arc, with one edge for each task. An arc inside one
`Task` is left out, and so is a task port's link to its unit. A `Task` with task
ports is one entry of `tasks`, and the edge of each of its resource arcs has the
`Task` itself as its unit.

Each edge is a {class}`~flexops.core.resources.ResourceEdge` with the resource name,
the variable carrying the arc's flow (`None` before arcs are expanded when the arc
shares a port), a `coeff` and the unit at the task's end. On a stream, `coeff` is +1
for a task that supplies the resource and -1 for one that takes it. On a utility,
every arc leaves the outlet, so every edge has `coeff` -1, a connection's included,
and the sign of the draw is in the variable: a connection's variable is its draw,
`-net_import`. On every resource, stream or utility, the edges' `coeff * var` sum to
the balance. Because `coeff` no longer says which side a utility task is on,
`ResourceGraph.connections(task)` reports a `UtilityConnection` as supplying its
utility (`True`) and every other unit on a utility as taking it.

(resources-make-rtn)=
## The resource-task view

Two choices are independent. `rtn` validates the model as a pure resource-task
network, and a task's `ports` gives that task a port for each of its units' resource
ports. Either, both or neither can be on.

A spec sets `"rtn": true` at the top level, or `build_model(spec, rtn=True)` asks for
it. `rtn=None`, the default, uses the spec, and `rtn=False` turns it off. The spec
must hold at least one `task` element: a spec with `"rtn": true` and none raises
`FlexConfigError` when it loads, and `build_model(spec, rtn=True)` raises it when it
builds. After the connections and default utility wiring, and before arcs are
expanded, `build_model` runs {func}`~flexops.core.resources.add_task_ports` for the
tasks whose element has `"ports": true`, then, with `rtn`,
{func}`~flexops.core.resources.validate_rtn`. `rtn` adds no ports.

`add_task_ports(model, tasks=None)` gives each task given (every task if `tasks` is
omitted) a port for every member-unit port that has arcs to
a resource, utility ports included. The task port is named `<unit>_<port>`, with the
unit's path taken relative to the plant for a listed unit and to the task for a unit
built on it, and each run of non-word characters changed
to one `_` (`pumps[1]` gives `pumps_1_inlet`; a pump built on `treatment` gives
`pump_inlet`). It has its own state block,
`<name>_state`, on the resource's property package. Each resource arc on the unit
port is replaced by two: resource outlet to task port, then task port to unit port
(or unit outlet to task port, then task port to resource inlet). The second arc is
`<name>_link` on the task. The first sits on the plant, named
`<task>_<name>_to_<resource>`, with a `_` added if that name is taken.
`task.port_units[name]` returns the unit port behind a task port. An arc that is
already expanded can't be moved, so it raises `FlexConfigError`.

- A unit in no task is its own task, with no wrapper and no task ports.
- Arcs between units of one task stay as they are. A direct arc between units of
  different tasks is an error in `validate_rtn`.
- `emit_model` writes `"ports": true` on each task that has ports, `"rtn": true`
  when the model passed `validate_rtn`, and the units' own resource connections, not
  the task-port links. The emitted spec rebuilds the same ports.

In a spec:

```json
{"rtn": true, "elements": [
  {"kind": "task", "name": "plant.treatment", "ports": true,
   "units": ["plant.pump", "plant.tank"]}
]}
```

In Python, take {ref}`the example above <resources-python-example>` up to, but not
including, `fo.connect_utilities(p)`, and put a tank between the pump and `plant.treated` in
place of `p.pump.outlet.connect_to(p.treated)`. The pump and the tank are one task,
`treatment`:

```python
p.tank = fo.Tank(property_package=m.water)
p.pump.outlet.connect_to(p.tank.inlet)  # inside the task
p.tank.outlet.connect_to(p.treated)
p.treatment = fo.Task(units=[p.pump, p.tank])
fo.connect_utilities(p)

fo.add_task_ports(m, tasks=[p.treatment])  # ports pump_inlet, pump_utility_electricity, tank_outlet
fo.validate_rtn(m)       # raises FlexConfigError unless the model is a pure network

sorted(fo.resource_graph(p).connections(p.treatment))
# [('plant.electricity', False), ('plant.raw', False), ('plant.treated', True)]
```

`connections` returns a set; `sorted` gives the order shown. `add_task_ports`
replaces `p.pump_inlet_to_raw` and `p.tank_outlet_to_treated` with
`p.treatment_pump_inlet_to_raw` and `p.treatment_tank_outlet_to_treated`, and the
pump's default utility arc with `p.treatment_pump_utility_electricity_to_electricity`.

The last line is the task's boundary: it takes from `plant.raw` and
`plant.electricity` and supplies `plant.treated`, whatever units sit inside. The
`pump_outlet_to_tank_inlet` arc is inside the task and isn't part of the boundary.

The ports add only linear equalities. The model that solves, the objective and the
bill are the same with and without them.

Without ports, the same plant keeps its resource arcs straight on the unit ports,
and `validate_rtn` accepts it, since it maps each unit to its task:

```python
fo.validate_rtn(m)       # no add_task_ports: p.raw_to_pump and p.tank_to_treated stay
```

Ports are per task. With `tasks=[p.treatment]`, any other task keeps its resource
arcs on its units.

### Helpers

| Function | What it does |
| --- | --- |
| {func}`~flexops.core.resources.validate_rtn` | Raises, listing the problems, unless the model is a pure network. |
| {func}`~flexops.core.resources.direct_arcs` | Returns the direct arcs that sit between tasks, grouped by the units they join. Empty for a pure network. |
| {func}`~flexops.core.resources.group_tasks` | Puts each group's units into one `Task`, then runs `validate_rtn`. Returns the tasks made or extended. |

`build_model` does not call `group_tasks`. It is for a model assembled in Python
whose units are joined directly. For a feed, a pump, a tank and a product joined by
arcs with no resource between them:

```python
fo.validate_rtn(m)   # raises FlexConfigError: each unit connects straight to another
fo.direct_arcs(m)    # one group: [[p.feed_to_pump, p.pump_to_tank, p.tank_to_product]]
fo.group_tasks(m)    # [p.feed_product_pump_tank], a new Task
```

The chain is one group, so the four units become one task. Its name is the units'
names, sorted and joined by `_`, on their plant; a `_` is added at the end if that
name is taken. Arcs and unit names don't change, and `task_of(p.pump)` returns the
new task. `group_tasks` adds no task ports; call `add_task_ports` after it for those. A unit already in a `Task` pulls the units it connects to into that task.
It raises before changing anything when a group spans two plants, has a unit in no
plant, or touches two existing tasks; connect those units through a `Resource`
instead. After grouping it runs `validate_rtn`, which still raises on a problem
grouping can't fix, such as an `Arc` joining two resources.

(resources-migrating)=
## Migrating an older spec

Schema 0.3.0 moves electricity and fuel onto resources. A 0.2.1 spec loads and is
migrated by {data}`~flexcore.config.io.MIGRATIONS`. It adds one `SimpleResource`
package element for each utility used, named `<utility>_utility` (such as
`electricity_utility`) unless the spec already has one, and, per plant and on the
model root when a unit sits there:

- an `electricity` resource on it, and a `GridConnection` named `<plant>.grid` unless the
  plant already has one;
- when `costing.energy_prices` prices `natural_gas`, a `natural_gas` resource
  `<plant>.natural_gas` on its package, and a `GasConnection` `<plant>.natural_gas_main`.

On the root the names drop the `<plant>.` prefix: `electricity`, `grid`, `natural_gas` and
`natural_gas_main`. A plant that already has a resource for a utility gets neither the
resource nor the connection for it, and a name already taken gets a trailing `_`.
Default wiring connects every unit to them, so the migrated spec builds the same
model and the same bill. When the migration adds anything, the load emits a
`FlexMigrationWarning`. Units with no stream package need `"property_package": null`
and `"costing_package": null` in the spec.

Three things need a hand edit. A fuel billed only through a tariff, with no
`energy_prices` entry, gets no resource or `GasConnection`, so add them. A priced fuel
other than `natural_gas` is no longer a utility, so model it as a stream. And a unit
on a network but in no plant gets nothing, so it needs its own utility resource and
connection.

## Costing across the model

One `FlexCosting` block bills every utility connection and every unit in the model.
Tariffs and demand response apply to utility connections; maintenance and other
operating costs apply to units and tasks. Costing separate networks in one model is a
later design.

## Things to watch for

Some balances repeat what other equations already say. Such a model has a redundant
equation, and its constraint Jacobian is rank deficient. LP and MILP presolve drop
the extra row, but IPOPT has no presolve and has to regularize around it. A closed recycle with no free
boundary, like two pumps feeding each other, is the worst case: it has as many
equalities as variables, so IPOPT can treat it as a square system and report an
optimal solve for a point that doesn't minimize the objective. Break a recycle with a
task that has a real degree of freedom, like a `Tank`.

Parallel units on a package that carries pressure or temperature do the same thing.
If two units pass pressure straight through between the same two resources, each one
ties those states together, so one of the two equalities is redundant.

`UnitModelTestHarness` skips these checks, since it tests a unit alone with no plant
around it. A resource only adds a block, its constraints and the state and arc
variables it needs. It never changes a unit's equations.
