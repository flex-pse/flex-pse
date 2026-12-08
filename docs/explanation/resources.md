# Resources and tasks

flex-pse can describe a process as a resource-task network, a graph with two kinds
of node. A **resource** is anything the process exchanges, like water, fuel or
electricity. A **task** is an operation that converts or moves resources. Tasks reach
each other through the resources they share.

A {class}`~flexops.core.resources.Resource` block adds a resource node. A task is
either one unit connected to resources, or a {class}`~flexops.core.task_block.Task`
block grouping several connected units.

An ordinary flowsheet with `Arc`s directly between units still works. Resources and
tasks are something you opt in to, and {func}`~flexops.core.resources.validate_rtn`
checks a model that means to be pure.

## Tasks

Units and tasks don't map one to one. Flocculation and filtration can form a single
pretreatment task:

```python
m.site.pretreat = Task()
m.site.pretreat.floc = Pump(property_package=m.properties, energy_intensity=low)
m.site.pretreat.filter = Pump(property_package=m.properties, energy_intensity=high)
m.site.pretreat.link = Arc(
    source=m.site.pretreat.floc.outlet, destination=m.site.pretreat.filter.inlet
)
m.site.into = Arc(source=m.site.raw.outlet, destination=m.site.pretreat.floc.inlet)
m.site.out = Arc(source=m.site.pretreat.filter.outlet, destination=m.site.clean.inlet)
```

A `Task` sits directly on a `PlantBlock`, and the plant's totals include the units
inside it. A task's place in the network is its set of resource connections, which
`resource_graph(block).connections(task)` returns as `(resource, supplies)` pairs.
Another task with the same set can replace it, whatever units it holds inside.

## Feeds and products are tasks

A resource is a node: by default what enters it equals what leaves it at every
step, and with a holdup it keeps a level (see Holdup, below). Where a resource comes from or goes to is a task beside it. A
{class}`~flexops.unit_models.feed.Feed` supplies a resource, and a
{class}`~flexops.unit_models.product.Product` takes one out, so a process boundary is
a task plus a resource node:

```python
m.site.well = Feed(property_package=m.properties)
m.site.raw = Resource(property_package=m.properties)
m.site.into_raw = Arc(source=m.site.well.outlet_a, destination=m.site.raw.inlet)
```

The resource it connects to names what a `Feed` supplies, so leave its
`resource_name` unset in a resource-task network. `validate_rtn` flags one that sets
it. A `Feed` carries the boundary's limits and price, a `Product` its demand.

## Property blocks

A resource takes a property block, which sets its units and what can connect to it:

| Property block | Example | Connects to |
| --- | --- | --- |
| **Stream**, any package with a flow | {class}`~flexops.properties.simple_aqueous.SimpleAqueousFlow` | Units' material ports on the same package class |
| **Utility**, a {class}`~flexops.properties.simple_utility.SimpleUtility` | electricity, natural gas | Units' `utility_<name>` ports; the outside through its meter |

```python
m.properties = SimpleAqueousFlow()
m.power = SimpleUtility(resource="electricity")
m.fuel = SimpleUtility(resource="natural_gas")

m.site.raw = Resource(property_package=m.properties)
m.site.electricity = Resource(property_package=m.power)
m.site.gas = Resource(property_package=m.fuel)
```

Both kinds have `inlet` and `outlet` ports and connect only through `Arc`s. An `Arc`
writes an equality with no conversion, so every state on the resource's port must
exist on the far port in the same units, and anything else is an error.

## Streams

Units connect to a stream with ordinary Arcs:

```python
m.site.pump = Pump(property_package=m.properties, energy_intensity=intensity)
m.site.treated = Resource(property_package=m.properties)
m.site.into_pump = Arc(source=m.site.raw.outlet, destination=m.site.pump.inlet)
m.site.out_of_pump = Arc(source=m.site.pump.outlet, destination=m.site.treated.inlet)
m.site.sink = Product(property_package=m.properties)
m.site.to_sink = Arc(source=m.site.treated.outlet, destination=m.site.sink.inlet_a)
pyo.TransformationFactory("network.expand_arcs").apply_to(m)
```

In a spec, a connection's `to` can name the resource. An inlet takes from it and an
outlet supplies it, and every member of an indexed unit connects:

```json
{"kind": "unit", "name": "site.well", "unit_model_class": "Feed",
 "connections": [{"port": "outlet_a", "to": "site.raw"}]},
{"kind": "unit", "name": "site.pump", "unit_model_class": "Pump",
 "connections": [{"port": "inlet", "to": "site.raw"},
                 {"port": "outlet", "to": "site.treated"}]},
{"kind": "unit", "name": "site.sink", "unit_model_class": "Product",
 "connections": [{"port": "inlet_a", "to": "site.treated"}]},
{"kind": "resource", "name": "site.raw", "property_package": "properties"},
{"kind": "resource", "name": "site.treated", "property_package": "properties"}
```

Many arcs can share a port. Each arc on a shared port gets its own flow variable,
and the node's inflow is the sum of the arcs entering it. The split between arcs is
free at every step. Sharing a port only works for an extensive state, a flow, that
can be summed over arcs. The build raises if a port with several arcs carries no
state summed over them.

A side with no arcs carries zero flow, so a resource can't appear from nothing or
vanish into nothing. A stream with a supplier and no consumer forces that supply to
zero.

A node has one state. If the property package carries pressure, temperature or a
composition, like a methane fraction, the inlet and outlet states are held equal, and
every connected port equals them. A node doesn't mix or split those states. To mix
streams at different states, use a {class}`~flexops.unit_models.mixer.Mixer`, which
is a task with its own mixing rule.

## Utilities

A utility's flow has one name and one set of units across flex-pse, fixed by its
kind ({data}`~flexcore.nomenclature.UTILITY_UNITS`):

| Kind | Flow | Units |
| --- | --- | --- |
| `power`, the default for `"electricity"` | `power` | kW |
| `fuel`, the default for any other name | `fuel_volume_flow` | m³/hr |

`SimpleUtility(units=...)` is only a check: anything other than the kind's units
raises. {class}`~flexops.properties.simple_utility.UtilityUnits` holds them for a
variable that connects.

Every unit gets a port for each utility it draws, built from what it registers:

| Registered with | Port | Carries |
| --- | --- | --- |
| `register_power(var, kind=ELECTRICAL)` | `utility_electricity` | the draw, in kW |
| `register_fuel_usage(var, fuel_name)` | `utility_<fuel_name>` | the burn, in m³/hr |

The port carries the unit's draw converted to the fixed units, and several
registered variables sum on one port. A unit that supplies power, like a CHP, solar
or a discharging battery, draws a negative amount. Every utility port connects from
a utility resource's `outlet`, whichever way the power flows, so the resource's
balance is what the plant imports equals the sum of what its units draw:

```python
m.site.electricity = Resource(property_package=m.power, meter=True)
m.site.pump_power = Arc(
    source=m.site.electricity.outlet, destination=m.site.pump.utility_electricity
)
m.site.battery_power = Arc(
    source=m.site.electricity.outlet, destination=m.site.battery.utility_electricity
)
```

In a spec, the connection is on the unit's port and names the resource:
`{"port": "utility_electricity", "to": "site.electricity"}`.

A utility port refuses an arc into a resource's `inlet`, an arc to another unit, and
an arc to a material stream. A utility resource refuses a unit's material port, a
utility port for another utility, and a `Feed` or `Product`: the grid and the gas
main aren't tasks of the plant, they're what its meter reaches.

Once a model has a resource for a utility, every unit that draws that utility has
to connect its `utility_<name>` port to one. A draw left unconnected would be
neither supplied by the resource nor billed at its meter, so `verify_resources`
and `FlexCosting.cost_process` raise on it.

Only units that draw are checked. A tank, a splitter, a `Feed` or a `Product`
registers no draw, so it has no `utility_electricity` port and nothing to connect,
and a draw fixed at zero is skipped too. In a `Task`, each unit that draws connects
its own port and the rest don't, and a task whose units draw nothing needs no
connection at all.

### Meters: where a utility crosses the plant boundary

`meter=True` connects a utility resource to the grid or gas main outside the plant.
The balance gains `meter_import[t]` on the supply side and `meter_export[t]` on the
consuming side:

```
meter_import[t] - meter_export[t] == Σ unit draws[t]
                                     (blower + pumps + … − CHP − solar − battery)
```

`meter={"max_import": ..., "max_export": ...}` limits them, as quantities or plain
numbers in the utility's units. `max_import` defaults to no limit, and
`max_export` to 0, no export; `None` lifts the export limit. A fuel can't be
exported. `max_import=0` makes an island, where on-site units cover every kW.

A resource with no meter is internal: only units on site can supply it, like a
microgrid of solar and a battery, or a gas bag with a holdup.

### What the tariff bills

{class}`~flexops.costing.FlexCosting` bills a tariff on totals, the energy over the
horizon and the peak, so what matters is which total. With no utility resource in
the model, it bills the sum of every unit's registered draw, as before. As soon as
the model has a resource for a utility, it bills that utility's meters instead:
`aggregate_power[t, "electrical"]` is the sum of `meter_net[t]` over every
electricity resource, and `aggregate_fuel_usage[t, fuel]` the same for a fuel.
Power made and used on site never reaches the tariff. An on-site plant is costed
through its own inputs instead: a CHP on natural gas draws from a metered gas
resource billed on the gas tariff, and a CHP on digester biogas, a material stream,
has no tariff at all, only its O&M as a scalar cost. A fuel whose resources have no
meter isn't billed and needs no price, and neither does electricity when no
electricity resource has a meter: an island buys nothing from the grid.

| Hour | kW |
| --- | --- |
| blower | +300 |
| pumps | +200 |
| CHP on biogas | −350 |
| **meter_import, billed** | **150** |

A PPA or any other contract on the plant's grid exchange belongs in the tariff,
since it prices the same metered total. Thermal power isn't mapped to a port, because a heat
duty carries a temperature and summing heat at different temperatures needs its own
treatment.

## Checks

The checks run once per resource when arcs are expanded, after every arc exists, and
not at solve. Expanding raises `FlexConfigError` when:

- An arc to a resource runs the wrong way, or joins a port on another package class
  or with different units.
- An arc joins a deactivated unit.
- A utility port's arc doesn't come from a utility resource's `outlet`, or the two
  ends carry different utilities.
- A `Feed` or `Product` connects to a utility; give the resource a meter instead.
- An electricity resource sits beside a `GridConnection`.
- A port with several arcs carries no state summed over them.

`verify_resources`, which `build_model` runs, and `FlexCosting.cost_process` also
raise when a unit draws a utility that has a resource without connecting to it.

A one-sided balance forces its flows to zero: a resource with arcs on one side only,
or an electricity resource with no meter that can import and no unit that can
supply power. That's normal while
a model is being put together, so expanding warns with
{class}`~flexcore.exceptions.FlexResourceWarning`.
{func}`~flexops.core.resources.verify_resources` checks the same things on demand;
`build_model` runs it, and `error_type="error"` turns the warnings into errors. A
stream with no arcs at all forces nothing and is left alone.

To switch a unit off, fix its flow to zero rather than deactivating it. Deactivating
removes the unit's equations but leaves its flow on the arc, free to take any value,
so a resource could appear from nothing.

Expand arcs once, after every arc exists. A second expansion on a port with
expanded arcs raises, since the first expansion's equations can't take a new arc.

## Electricity and gas

A model that only prices its power needs no electricity `Resource`. `FlexCosting`
sums what units register across the model and bills that total, and an unconnected
utility port is unconstrained. Adding an electricity `Resource` changes that: the
tariff then bills its meters, and every unit drawing electricity has to connect.

A {class}`~flexops.unit_models.grid_connection.GridConnection` constrains a plant's
total. Its `eq_net_power` equation sets import minus export equal to the plant's net
draw, which is already that plant's power balance. An electricity `Resource` beside
one raises, because it would repeat the balance without the grid's terms; a metered
resource replaces it.

Whether an electricity resource has a supply can't be read from the arcs alone,
since a battery and a pump both connect from the outlet. So it has a supply if its
meter can import or a connected unit is marked `supplies_power` (`BatteryModel`,
`GenericRenewables`, `Combustor`). A custom unit that can supply power sets the class
attribute `supplies_power = True`.

## Adding a candidate unit

Because units meet at resources, a new unit joins a process by connecting to the
streams it uses, with no edits to any other element. Add a second pump connected to
`site.raw` and `site.treated`, and the solver can share or move the flow between the
pumps. With a direct connection, the same change needs a splitter, a mixer and new
arcs.

## Arcs between units

A direct connection between two units is still an `Arc`, with the same equality as
before. Outside a task it's a resource with exactly two edges, so the math doesn't
change when a stream moves to a named resource. An undirected arc only works between
two ports that have no other arcs.

{func}`~flexops.core.resources.resource_graph` walks the resources and arcs to return
the whole graph. Its tasks are `Task` blocks and lone units, and an arc inside a `Task`
is left out, since it's internal to that task. Each resource is marked as one of:

- `stream`: a `Resource` on a stream package, under its block's name. Asked about a
  plant, it includes a stream outside the plant that the plant's units connect to.
- `utility`: a `Resource` on a `SimpleUtility`, under its block's name. Its edges
  are the arcs to it, utility ports included.
- `arc`: a private two-edge resource, named after an `Arc` between tasks.
- `open`: terms units register that no arc conserves, under the registered name, like
  a draw on an unconnected utility port. Electricity is usually open in a plant
  costed through a tariff, where the bill stands in for the supply.

An edge on a shared port has no variable of its own until arcs are expanded, so its
`var` is `None` before then.

## Validating a pure network

There's no special arc type for a resource-task network, and nothing enforces one
unless you ask. {func}`~flexops.core.resources.validate_rtn` walks the model's arcs and
raises `FlexConfigError`, listing every problem, when:

- An `Arc` joins two resources. Represent a bypass between resources as a task.
- An `Arc` joins two tasks, or a task and a lone unit.
- An `Arc` joins two units that aren't grouped in one `Task`, a `Feed` or `Product`
  included.
- A `Resource` sits inside a `Task`.
- A `Feed` or `Product` sets `resource_name`.

{func}`~flexops.core.resources.task_problems` runs the per-task part on one unit or
`Task`. `validate_rtn` sets `model.rtn_validated` to the outcome, which RTN-specific
features can require. It checks the model as it is when called, and nothing checks
again at solve, so call it again after changing the model.

## Limits and storage

A strict resource has no bounds and always balances, so it can only appear or vanish
through a task. Limits belong on the tasks at the edge of the process:

- A `Feed` supplies a resource, and `max_withdrawal` caps it per period or over
  the horizon.
- A `Product` takes a resource out, and `min_demand` sets an obligation.
- A {class}`~flexops.unit_models.grid_connection.GridConnection`'s `max_import`
  caps grid import.

### Holdup

In a schedule a resource can be held over from one step to the next: water in a
pond, sludge in a holding tank, gas in a bag. `holdup` gives a node a level in place
of the strict balance. This is the RTN balance with excess resource (Pérez et al.,
2021): the level is the last one plus what entered minus what left.

```python
m.site.pond = Resource(
    property_package=m.properties,
    holdup={"initial": 2 * pyunits.m**3, "upper": 50 * pyunits.m**3, "end": "cyclic"},
)
```

The node then has:

| Component | What it is |
| --- | --- |
| `level[t]` | Level at the end of step `t`, at least `lower` (default 0). |
| `level_init` | Level before the first step, a mutable `Param` registered as rolling-horizon initial state. |
| `balance[t]` | `level[t] == level[t-1] + dt * (in[t] - out[t])`, with `level_init` before the first step. |
| `capacity` | Fixed `Var` at `upper`. `level_capacity[t]` keeps `level[t] <= capacity`. Unfix it to size the store. |
| `level_end` | With `end="cyclic"`, the last level equals `level_init`; with `"at_least_initial"`, it is at least `level_init`. The default `"free"` adds nothing. |

#### Charging a holdup

A held level can be charged as operating cost, which a schedule weighs against
everything else it can do with the store:

```python
m.site.pond = Resource(
    property_package=m.properties,
    holdup={"upper": 50 * pyunits.m**3, "holding_price": 0.02, "throughput_price": 0.3},
    costing_package=m.costing,
)
```

| Price | Charged on | Per |
| --- | --- | --- |
| `holding_price` | `Σ_t level[t] * dt` | level unit per hour, e.g. USD per m³·h |
| `throughput_price` | `Σ_t (inflow[t] + meter import) * dt` | unit of flow times hours, e.g. USD per m³ |

Both are scalar costs on the `costing_package`, in its currency, named
`<node>_holding` and `<node>_throughput`. A holding price pushes the store to fill
as late as it can, and a throughput price charges each unit that passes through,
like pumping or handling. A price without a `costing_package` raises. The capacity
can't be priced yet, because `FlexCosting`'s capital cost is still a placeholder.

Levels are in flow units times time. The units of the first level you give with units
are kept (`500 * pyunits.L` keeps litres); a plain number, or no level with units, is
in flow units times hours, e.g. m³ for a flow in m³/hr, or kW·h for power. A holdup
needs one flow value per step, so a package with several phases is refused. A node
with a holdup may have only one side, as a store can fill with nothing taking from it,
so it doesn't warn about a one-sided balance. In a spec, the element's `holdup` field
takes the same keys, with `{"value": ..., "units": ...}` quantities, and its
`meter` and `costing_package` fields match the block's options.

Plain inventory belongs on the node. A store with its own physics, like losses,
efficiencies or a rate limit, stays a task: a
{class}`~flexops.unit_models.storage.tank.Tank` or
{class}`~flexops.unit_models.storage.battery.BatteryModel` sits between nodes, and
its capacity can be a design variable too.

## Things to watch for

A balance that another equation implies makes the constraint Jacobian rank
deficient. LP and MILP presolve can drop such a row, but IPOPT has to regularize
around it. A closed recycle with no free boundary, like two pumps feeding each
other, is the worst case: it has as many equalities as variables, so IPOPT can treat
it as a square system. It can then report an optimal solve for a point that doesn't
minimize the objective, and how close that point lands depends on the starting
values. Break a recycle with a task that has a real degree of freedom, like a `Tank`.

Parallel units on a package that carries pressure or temperature do the same
thing. If two units pass pressure straight through between the same two streams,
each one ties those streams' pressures together, so one of the equalities is
implied. The same process built with Arcs, a `Splitter` and a `Mixer` has this
too.

`UnitModelTestHarness` skips these checks, since it tests a unit alone with no plant
around it.

A resource only adds a block, its constraints and, for a stream, the state and arc
variables it needs. It never changes a unit's equations.

A `GridConnection` on a plant whose units all draw through an electricity resource
sees the same net import as the resource's meter, since every draw reaches the
resource. Put import and export limits on one of them, the meter's `max_import` and
`max_export` or the `GridConnection`'s limits, not both.
