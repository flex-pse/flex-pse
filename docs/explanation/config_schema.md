# The config schema

flex-pse is **config-driven**. A whole model, its time horizon, property
packages, costing, plants, units, operating logic and fixed variables, can be
written as one version-controlled JSON file, the **spec**, and built from it.
Building in Python stays fully supported, and the two meet in a loop:

```text
code ──emit_model──► spec (JSON) ──build_model──► model
  ▲                                                 │
  └──────────── same model, compared ───────────────┘
```

{func}`~flexops.core.emit.emit_model` reads the spec a live model was, or
could have been, built from. {func}`~flexops.core.build.build_model` turns a
spec back into a model. A model that survives the loop unchanged is fully
described by its file: it can be reviewed, diffed, rebuilt somewhere else and
changed without touching code. {doc}`../how_to/round_trip_a_model` walks
through the loop end to end.

## The spec

A spec ({class}`~flexcore.config.spec.FlowsheetSpec`) is a header (the
`schema_version`, the model `name`, the fix policy described below and the `rtn`
flag) and one
**flat list of elements**. Each element has a `kind`. The rules:

- **Names are full component paths.** A unit named `"waterfacility.tank"` is
  built as `model.waterfacility.tank`, so its parent, the plant
  `"waterfacility"`, must be an element too.
- **Elements refer to each other by name.** A connection goes to
  `"waterfacility.plant.inlet"`; a `status` element names the unit
  `"plant.ro"` (every member of an indexed unit) or `"plant.ro[0]"` (one).
- **File order is irrelevant.** The build sorts elements by kind, depth and
  name. Shuffling the list builds the same model, component for component.

So this scrambled spec is valid. It is the frozen API example, with the
objective listed before the units it optimizes and the plant after the units
inside it. The plant buys its electricity through `waterfacility.grid`, and
no connection names `waterfacility.electricity`, because default wiring connects
the plant's units to it:

```json
{
  "schema_version": "0.3.1",
  "name": "waterfacility",
  "elements": [
    {"kind": "unit", "name": "waterfacility.plant",
     "unit_model_class": "ConstantEnergyIntensityModel",
     "construction_options": {"energy_intensity": {"value": 0.5, "units": "kWh/m^3"}}},
    {"kind": "objective", "name": "objective", "expression": "cost"},
    {"kind": "unit", "name": "waterfacility.tank", "unit_model_class": "Tank",
     "connections": [{"port": "outlet", "to": "waterfacility.plant.inlet"}]},
    {"kind": "unit", "name": "waterfacility.grid", "unit_model_class": "GridConnection",
     "property_package": null, "costing_package": null},
    {"kind": "property_package", "name": "electricity", "property_class": "SimpleResource",
     "options": {"resource": "electricity", "units": "kW"}},
    {"kind": "resource", "name": "waterfacility.electricity",
     "property_package": "electricity"},
    {"kind": "costing", "name": "costing", "tariff_source": "tariff.json"},
    {"kind": "plant", "name": "waterfacility"},
    {"kind": "time", "start_date": "2025-01-01", "end_date": "2025-01-30",
     "time_step": "15 min"},
    {"kind": "property_package", "name": "properties",
     "property_class": "SimpleAqueousFlow"}
  ]
}
```

A quantity with units is data, not code: `{"value": 0.5, "units": "kWh/m^3"}`,
or the string `"15 min"` for the time step. Units are written as Pyomo prints
them, with `**` changed to `^`.

## Assembly order

`build_model` runs nine stages in a fixed order
({data}`~flexops.core.stages.STAGES`): declare, topology, degradation, surrogates,
ramping, logic, state, extensions, costing. Each kind belongs to one
stage, and is either **mutable** (it can be changed on a built model) or not:

| Kind | Stage | Mutable |
| --- | --- | --- |
| `time` | declare | no |
| `property_package` | declare | no |
| `costing` | declare | no |
| `network` | topology | no |
| `plant` | topology | no |
| `set` | topology | no |
| `task` | topology | no |
| `unit` | topology | no |
| `degradation` | degradation | no |
| `surrogate` | surrogates | yes |
| `ramp` | ramping | no |
| `status` | logic | no |
| `startup_shutdown` | logic | no |
| `dwell` | logic | no |
| `bypass` | logic | no |
| `startup_delay` | logic | no |
| `conditional` | logic | no |
| `parallel_group` | logic | no |
| `resource` | topology | no |
| `dispatch` | state | yes |
| `fix` | state | yes |
| `unfix` | state | yes |
| `extension` | extensions | no |
| `objective` | costing | no |

Within the logic stage, kinds build in {data}`~flexops.core.stages.LOGIC_ORDER`:
status first, because startup, conditional and parallel logic hang off a
status binary, and logic between units last. Resources build with the topology,
utilities included, because connections need their ports: a unit's draw of a
utility reaches its resource through the unit's `utility_<name>` port. After the
connections a spec lists, each unit's unconnected utility port is connected to its
plant's one resource for that utility, so a unit only needs a `utility_<name>`
connection when a plant has more than one. Degradation builds
before surrogates, so a `surrogate` element can replace the wear relations it
registers. **Costing is processed last because `cost_process` aggregates
whatever is registered when it runs**: every power term a unit, a surrogate or
an extension registers has to exist by then.

## Mutable and immutable kinds

A kind is mutable when changing it on a solved, costed model leaves the
costing and the objective valid. Swapping a surrogate replaces a relation in
place, and fixing, unfixing or dispatching a variable changes only its value or
fixed flag. {func}`~flexops.core.stages.apply_spec` applies mutable elements to a
built model, and refuses an immutable one before changing anything.

Everything else changes the model's structure, so it is changed in the spec and
rebuilt. Swapping a unit, for example, means editing its `unit_model_class` and
calling `build_model` again. flex-pse never deletes a component from a built
model, since anything that captured it would keep a stale reference.

A new element kind is classified the same way: it gets a stage and a mutability
flag in {data}`~flexcore.config.spec.KINDS`.

## Data

Short lists sit inline. A long one, such as a year of prices, a dispatch series
or a fixed demand profile, can live beside the spec:

```json
{"kind": "fix", "variable": "plant.product.outlet_state.flow_vol_phase[*,Liq]",
 "value": {"$source": "data/demand.json.gz"}}
```

A `$source` also works anywhere in a unit's `construction_options`. A `$source` path is relative to the spec file and names a `.json`, gzipped
`.json.gz` or `.csv` file. A time series can carry the time points it was made
for, with the fields of the `time` element:

```json
{"time": {"start_date": "2025-06-01", "end_date": "2025-06-15", "time_step": "15 min"},
 "values": [0.0, 0.0, 0.07]}
```

Building then refuses a series made for other dates or another step. A plain list
is only checked for length.

A CSV holds one column of numbers, which is read as a plain list, or
`timestamp,value` rows, which are read as a dated series like the one above.
Either may start with a header row. Timestamps are naive local ISO-8601 times,
evenly spaced:

```text
timestamp,kW
2025-06-16T00:00,812.5
2025-06-16T01:00,790.0
```

`load_spec` checks that tariff files exist, including those in lists and utility
mappings. It reads price and DR `$source` files to check file existence, CSV
shape and the combined program's `DRConfig` validity. A field given in both a
DR file and the spec is an error. Errors name the spec field and the source
file. Time alignment, including dated meter history against
`historical_power.start` and `time_step_minutes`, stays a build-time check.
Tariff contents are also checked at build time by EECO; inline tariffs get only
a structural check when loaded.

### Everything in one file, or split across files

A spec can carry all of its data, or point to files that hold some of it. The
tariff and the demand-response program each work both ways.

`tariff_source` names a tariff file (`.json` or `.csv`), or holds the tariff's
data inline, in the form a tariff JSON file has:

```json
{"kind": "costing", "name": "costing",
 "tariff_source": {"tariff_data": [{"utility": "electric", "type": "energy",
   "name": "flat", "month_start": 1, "month_end": 12,
   "weekday_start": 0, "weekday_end": 6, "hour_start": 0, "hour_end": 24,
   "charge (metric)": 0.12, "units": "$/kWh"}]}}
```

A list of tariffs to merge, or a mapping of utility to tariff, can mix files and
inline tariffs. `emit_model` writes a tariff passed to `FlexCosting(tariff=...)`
as data inline; a loaded rate_data `DataFrame` has no spec form.

`costing.dr` holds the program inline, or names a DR JSON file with `$source`. The
file holds the whole program or only some of its fields (a JSON list in the file
is its events), and the fields it leaves out are written beside `$source`:

```json
"dr": {"$source": "price/dr_events.json",
       "historical_power": {"start": "2025-06-16T00:00", "time_step_minutes": 60,
                            "values_kW": {"$source": "price/meter.csv"}},
       "baseline": {"method": "fixed_level", "firm_level_kW": 150},
       "payment": {"kind": "capacity"}}
```

A field given in both places is an error. A `$source` inside the DR file
resolves against the file's own folder. See {doc}`demand_response`.

`emit_model(sources={"plant.pv.capacity_factor": "raw/solar.json"})` references
the file an option was read from instead of copying its values into the spec.
`emit_model(data_dir=..., inline_limit=2000)` writes every list
longer than `inline_limit` this way, and `relative_to=` writes paths relative to
where the spec will be saved.

### Signals

The optional top-level field `signals` keeps where the model's input data comes from
beside the model itself. It is meant to hold two things:

- `pipeline`: a flex-signal pipeline, which turns raw data into columns.
- `targets`: each model value to set, and the column it comes from.

```json
{
  "schema_version": "0.3.1",
  "name": "waterfacility",
  "elements": [],
  "signals": {
    "pipeline": {
      "schema_version": "0.1.0",
      "name": "waterfacility_signals",
      "inputs": [{"kind": "csv", "name": "site", "path": "opsdata/signals.csv"}]
    },
    "targets": {"waterfacility.solar.capacity_factor": {"column": "solar_cf"}}
  }
}
```

It must be a JSON object. flex-pse doesn't check what is inside or use it to build
the model, so the values in `elements` still apply; the tool that runs the pipeline
sets the targets. `emit_model` copies `signals` from the spec a model was built from,
so it survives a round trip. Paths inside it are copied as written, so check them
when you save to another folder.

### The config folder

A model with long data is saved as a folder. The spec sits at the top as
`config.json`, and each kind of `$source` file has its own subfolder:

```text
config/
  config.json   the spec, fix, unfix and dispatch values included
  README.md     a guide to the folder, written with the spec
  price/        energy and export price series, tariff files, DR events
  opsdata/      historian series and tag maps
  sweep/        parameter sweep results
  surrogate/    surrogate fit configs, and fitted data config.json uses
```

`emit_model(config_dir="config")` writes long lists into this layout by element
kind (`flexcore.config.layout.EMIT_CATEGORIES`): costing prices go to `price/`
and surrogate data to `surrogate/`. Kinds with no subfolder keep their values in
`config.json`. `dump_spec(spec, "config")` writes `config/config.json` and a
`config/README.md` that describes each subfolder, and `load_spec("config")` and
`build_model("config")` read it. Delete the README's first line to keep your own
edits to it; otherwise it is rewritten each time the spec is saved.

`load_spec("model.zip")` and `build_model("model.zip")` accept a ZIP containing
`config.json` at its root or inside a single top-level folder. ZIP loading
rejects unsafe entry paths, symlinks and duplicate names. Archives are limited
to 10,000 entries and 256 MiB unpacked, with the byte limit also enforced while
extracting. File references, including nested `$source` references, must resolve
inside the unpacked archive.

The temporary folder stays attached to the loaded spec, which a built model
also retains, and is cleaned up when its last owner is released. References
remain references, preserving the file/inline split. To save a ZIP-loaded model
as a normal config folder:

```python
from flexcore.config.io import dump_spec
from flexops import build_model, emit_model

model = build_model("model.zip")
spec = emit_model(model, config_dir="saved")
dump_spec(spec, "saved")
```

`sweep/` and `opsdata/` hold the data surrogates are fitted to: sweep results
and measured plant data. `surrogate/` holds the fit configs, each a
`flexparameterize.config.ParameterizeConfig` saved as JSON that names the
inputs and outputs to fit. `flexparameterize.sweep.fit_sweep(config, data)` fits
one to rows from `sweep/` or `opsdata/`, and the surrogate specs it returns go
into `config.json` as surrogate elements. Long fitted data written by
`emit_model` stays in `surrogate/` beside the config that produced it.

The layout is a convention, not a rule. A `$source` path is still relative to
`config.json`, so a spec whose files sit elsewhere loads the same way.

A module that brings a new kind of data registers its own subfolder, and can
name the element kinds whose long lists `emit_model` writes there:

```python
from flexcore.config.layout import register_data_category

# "dr_program" stands for an element kind the module adds to KINDS.
register_data_category("dr", "Demand-response programs.", kinds=("dr_program",))
```

A unit that takes several property packages receives them as
`{"$package": "biogas"}` construction options, which name a `property_package`
element.

## Fixing variables

A `fix` element names **any** variable by its path from the model root and
gives its values. An `unfix` element frees one, such as a parameter a unit
fixes by default:

```json
{"kind": "fix", "variable": "plant.battery.charge[0]", "value": 5.0},
{"kind": "fix", "variable": "plant.pretreatment[*].status", "value": 1},
{"kind": "fix", "variable": "plant.intake.flow_in", "value": [120, 120, 95, 80], "units": "m^3/hr"},
{"kind": "unfix", "variable": "plant.ro[*].recovery"}
```

**Paths** are Pyomo `ComponentUID` strings. `plant.x` is a whole variable,
`plant.x[3]` one point, `plant.ro[*].x` the variable on every member of `ro`,
and `plant.u.flow_vol_phase[*,Liq]` every time point of the `Liq` phase. A
path that matches nothing is an error that suggests the closest variable names;
a path that matches a `Param` is an error too, since parameters are set, not
fixed.

**Values** come in four forms: one number for every matched point; a list with
one number per time point (or per entry of `at`); a `{time index: value}`
mapping; or a `$source` file holding a list or mapping. `at` restricts the fix
to some time indices. `units` converts the values into each variable's own
units. The time index is the variable's first index, when that is the
TimeBlock's.

**Conflicts are errors.** Since file order is irrelevant, there is no "the later
fix wins". Two `fix` or `dispatch` elements that set one point to different
values, or a `fix` and an `unfix` of the same point, stop the build and name the
elements involved. Two elements writing the same value are fine.

**Bounds and domain.** Pyomo itself only logs a warning when a variable is fixed
outside its bounds, or a binary to 0.5. The state stage checks every value
first, and what happens next is the **policy**: the element's `on_violation`,
or the spec's `fix_on_violation` when the element sets none.

| Policy | Outside bounds | Outside domain (e.g. a binary to 0.5) | Valid points |
| --- | --- | --- | --- |
| `"error"` (default) | Error | Error | Not fixed: nothing in the stage is applied |
| `"warn"` | Fixed anyway, with a `FlexFixWarning` | Error | Fixed |
| `"skip"` | Left free, with a `FlexFixWarning` | Left free, with a `FlexFixWarning` | Fixed |

A bound check passes within an absolute tolerance: the element's `tolerance`,
or the spec's `fix_tolerance` (`1e-9`). A skipped point is left free for the
solver, never clamped to its bound, since a clamped value is one nobody wrote.
The state stage is all or nothing: every fix, unfix and dispatch is planned and
checked before any of them changes the model. Every warned or skipped point is
also logged at `WARNING`, and listed in the model's `_flex_fix_report`
({class}`~flexops.core.fixing.FixReport`).

`"warn"` and `"skip"` let a run go on with commands that differ from what the
spec says. A spec that drives equipment with nobody reading the log should keep
the default `"error"`, or escalate the warning so it stops the run:
`warnings.simplefilter("error", FlexFixWarning)`.

`emit_model` writes `.fix()` and `.unfix()` calls made in code as these
elements. A variable fixed to one value over the whole horizon becomes one
number, the same fix on every member of an indexed unit becomes one `[*]`
element, and a fix on some time points uses `at`. Bounds changed in code
(`setlb`, `setub`) can't be written yet and raise a `FlexEmitWarning`.

## Logic, ramps and extensions

Each `flexops.logic` helper (except `relax` and `unrelax`, which are solve
strategy) has one element kind: `status`, `startup_shutdown`, `dwell`, `bypass`,
`ramp`, `startup_delay`, `conditional`, `parallel_group` and `degradation`. An element names
its unit and never sits inside it. The spec checks that every unit named exists
and that nothing is set twice on the same unit. Two status rules are checked
when the model is built, since only the unit knows them: logic needing an on/off
status must find one on the unit (a battery with `unit_commitment.status` builds
its own), and a `status` element may not target a unit whose
`allows_status_element` is `False` (`Tank`, `BatteryModel`).

An `extension` element names a user function, as `"package.module:function"` or
an entry point in the `flexpse.extensions` group, with JSON options. Decorating a
function with `@flexops.extension` makes calling it record the element. Logic
helpers called inside an extension record nothing, because rebuilding re-runs
the extension. An objective with `"expression": "extension"` means an extension
adds the objective. A spec that uses an extension builds only where its package
is installed.

## What emit_model checks

`emit_model` rebuilds the spec it wrote and compares the two models. Anything the
spec can't express yet, such as a constraint added by hand, an objective no
extension made, or a surrogate object built without a spec, raises a
`FlexEmitWarning` that names it. Nothing is dropped silently. Things that would
change the model if left out (an option with no spec form, indexed members
configured differently, an arc no `{i}` template fits) raise a
`FlexConfigError`.

## Surrogates

A {class}`~flexcore.config.schema.SurrogateSpec`, carried by a `surrogate`
element, names a **predefined surrogate class**, one of
{class}`~flexcore.config.schema.SurrogateType`'s members, and an opaque `data`
mapping in the shape that class defines. The class (`flexops.surrogates`)
validates `data` and builds the Pyomo relationship. A type not yet implemented
raises `NotImplementedError` when the model is built (`quadratic`,
`exponential` and `neural_network` are reserved names, see
{doc}`../reference/flexops/surrogates`).

`arima` is implemented by {class}`~flexops.surrogates.arima.ArimaSurrogate`
and fitted by {class}`~flexparameterize.regression.arima.ArimaRegressor`.

Every surrogate element carries the same envelope, whichever type it is and
whether a fit, a live model or a person wrote it:

- `surrogate_type` picks the class that defines and validates the rest.
- `config` holds everything the surrogate needs besides its fitted values:
  variables and units, structure, options, and any state. Its shape belongs to
  the class (see {doc}`../reference/flexops/surrogates`).
- `config_version` is the version of that type's config format. A class
  migrates older versions of its own config when the surrogate is built.
- `parameters` maps each fitted value, by the name the built block registers,
  to `{"value": ..., "fixed": true|false}`. A value is a number or a list
  (nested lists for a matrix). `fixed` covers the whole parameter, defaults to
  `true`, and is always written on emit. A free parameter may leave out
  `value` to start from the class's documented initial guess. The names must
  match the class's parameters exactly, so a typo is an error rather than a
  silently fixed coefficient.
- `provenance` is free-form fit metadata.

The `multilinear` class
({class}`~flexops.surrogates.multilinear.MultilinearSurrogate`) is a constant
plus a sum of `coefficient * (product of distinct declared inputs)`. Each entry
of `terms` is a `*`-separated product of names from `input_variables`, each at
most once. The parameters are `intercept`, the constant term, plus one per
term, named by the term.

```json
{
  "kind": "surrogate",
  "unit": "plant.pump",
  "surrogate_type": "multilinear",
  "config_version": 1,
  "config": {
    "input_variables": {"flow_out": "m^3/hr", "outlet_state.pressure": "Pa"},
    "output_variables": {"power_electrical": "kW"},
    "terms": ["flow_out", "outlet_state.pressure", "flow_out*outlet_state.pressure"]
  },
  "parameters": {
    "intercept": {"value": 5.0, "fixed": true},
    "flow_out": {"value": 0.42, "fixed": true},
    "outlet_state.pressure": {"value": 1.1e-5, "fixed": true},
    "flow_out*outlet_state.pressure": {"value": 2.3e-6, "fixed": true}
  }
}
```

An `arima` surrogate puts its order, deterministic term, options and
pre-horizon history in `config`, and names its coefficients `intercept` (or
`drift`), `ar.L1`, `ma.L1` and `exog.<input>`. Naming each exogenous
coefficient after its input keeps the pair together even if a JSON tool
reorders `input_variables`. Here one coefficient is left free for estimation:

```json
{
  "kind": "surrogate",
  "unit": "plant.ro",
  "relation": "power_electrical_relation",
  "surrogate_type": "arima",
  "config_version": 1,
  "config": {
    "order": [1, 0, 1],
    "deterministic": "intercept",
    "input_variables": {"permeate": "m^3/hr"},
    "output_variables": {"power_electrical": "kW"},
    "history": {
      "start_date": "2025-01-01T00:00:00",
      "time_step_seconds": 3600.0,
      "eta_values": [1.0],
      "eps_values": [0.0]
    }
  },
  "parameters": {
    "intercept": {"value": 2.0, "fixed": true},
    "ar.L1": {"value": 0.5, "fixed": false},
    "ma.L1": {"value": 0.2, "fixed": true},
    "exog.permeate": {"value": 0.8, "fixed": true}
  }
}
```

A `constant_intensity` surrogate swaps no relation. It sets the unit's own
`energy_intensity`, its one parameter:

```json
{
  "kind": "surrogate",
  "unit": "plant.pump",
  "surrogate_type": "constant_intensity",
  "parameters": {"energy_intensity": {"value": 0.9, "fixed": true}}
}
```

A unit can carry several surrogates, one element per relation. An RO skid can
have one on `split_definition` and another on `power_electrical_relation`.
Building, applying or emitting a surrogate logs which of its parameters are
free, at INFO when any are and at DEBUG when all are fixed.

The declared units are the basis the relationship was fitted in. Each input
converts from the model's units into its declared ones before the coefficient
multiplies it, and the result converts into the target's units. A dimensionally
incompatible declaration raises a `FlexConfigError` instead of silently
rescaling.

Only relationships a unit registered with
{meth}`~flexops.core.ops_block.OpsBlockData.register_relation` can be swapped:
every constant-intensity energy relation, an RO skid's `split_definition`, a
tank's `level_definition`. Conservation constraints are never registered, so
they can never be swapped. {func}`~flexops.core.registration.iter_swapped_relations`
reports which registered relations have been swapped.

## Versioning

Every spec carries a mandatory `schema_version`, a semantic version string
({data}`~flexcore.config.spec.SCHEMA_VERSION`). On load, a missing, malformed
or too-new version raises a `FlexConfigError`, and an older one steps through
{data}`~flexcore.config.io.MIGRATIONS` before validation. Pydantic models in
`flexcore.config.spec` are the schema authority and reject undocumented keys.

Schema 0.2.0 replaced each surrogate element's `data` with `config` and
`parameters`. A 0.1.1 file still loads: every coefficient the old build
created becomes a fixed parameter at the value the old build gave it, so the
migrated spec builds the same model. A saved standalone surrogate spec can be
upgraded with {func}`~flexcore.config.surrogate_migration.migrate_surrogate_spec`.
Changes to one surrogate type's `config` don't change the schema version; that
type bumps its own `config_version` instead.
Their exported JSON Schema is checked in under `src/flexcore/config/schemas/`,
so schema changes show up in review and other tools can validate against it.
Changing the default fix policy is a breaking change and needs a new version.
Version 0.1.1 renames the `BatteryModel` `capacity` option and Var to
`energy_capacity`; a 0.1.0 spec is rewritten on load, except for extension
functions, which are user code. Version 0.2.1 replaces the `costing.dr`
placeholder `{"events_source": ...}` with a full demand-response program (see
{doc}`demand_response`). An empty placeholder is dropped on load, but one that
names an events file cannot be translated, so loading it raises a
`FlexConfigError` that says to write the program.

Version 0.3.0 makes electricity and fuels resources that are billed where they
cross the plant boundary (see {doc}`resources`). A 0.2.1 spec still loads: each
plant gets an `electricity` resource and a `GridConnection` named `<plant>.grid`,
and each fuel in `costing.energy_prices` gets a resource and a `GasConnection`
named `<plant>.<fuel>_main`. Units on the model root get the same, named
`electricity`, `grid`, `<fuel>` and `<fuel>_main`. A unit's utility port connects to its plant's one
resource for that utility by default, so the migrated spec builds the same model
and the same bill. Loading it emits a `FlexMigrationWarning`.

Version 0.3.1 adds the optional `signals` field. A 0.3.0 spec loads unchanged.

## The FlexParameterize and FlexOps seam

The spec is also the contract between FlexParameterize and FlexOps.
FlexParameterize changes a live FlexOps model in place, and
{func}`~flexops.core.emit.emit_model` writes that model out as a spec that
rebuilds it.

## Field reference

```{eval-rst}
.. flexops-config-table:: flexcore.config.spec.FlowsheetSpec
```

```{eval-rst}
.. flexops-config-table:: flexcore.config.spec.TimeElement
```

```{eval-rst}
.. flexops-config-table:: flexcore.config.spec.PropertyPackageElement
```

```{eval-rst}
.. flexops-config-table:: flexcore.config.spec.CostingElement
```

```{eval-rst}
.. flexops-config-table:: flexcore.config.spec.NetworkElement
```

```{eval-rst}
.. flexops-config-table:: flexcore.config.spec.PlantElement
```

```{eval-rst}
.. flexops-config-table:: flexcore.config.spec.TaskElement
```

A `task` element groups units on one plant. `units` lists existing units (element
names, or members such as `"p.pump[0]"`), which keep their names, and a `unit`
element named `<task>.<unit>` joins the task without being listed. A task needs at
least one unit of either kind. It is optional: a unit in no task is a task
by itself, so a spec written without one stays valid. With `ports: true`, the task
gets a port for every unit port that reaches a resource (`add_task_ports`). See
{doc}`resources`.

The top-level `rtn` field (default `false`) validates the flowsheet as a pure
resource-task network: after the connections and default utility wiring,
`build_model` runs `validate_rtn`, which raises unless tasks meet only at resources.
It adds no ports. `build_model(spec, rtn=True)` or `rtn=False` overrides the field. The rule: `rtn: true`
needs at least one `task` element. A spec with `rtn: true` and none raises
`FlexConfigError` when it loads, and `build_model(spec, rtn=True)` raises it when it
builds a spec with no `task` element. `build_model` never groups units into tasks itself. The
ports add only linear equalities, so the solved model is the same; see
{doc}`resources`.

```{eval-rst}
.. flexops-config-table:: flexcore.config.spec.SetElement
```

```{eval-rst}
.. flexops-config-table:: flexcore.config.spec.UnitElement
```

```{eval-rst}
.. flexops-config-table:: flexcore.config.spec.Connection
```

```{eval-rst}
.. flexops-config-table:: flexcore.config.spec.SurrogateElement
```

```{eval-rst}
.. flexops-config-table:: flexcore.config.spec.RampElement
```

```{eval-rst}
.. flexops-config-table:: flexcore.config.spec.StatusElement
```

```{eval-rst}
.. flexops-config-table:: flexcore.config.spec.StartupShutdownElement
```

```{eval-rst}
.. flexops-config-table:: flexcore.config.spec.DwellElement
```

```{eval-rst}
.. flexops-config-table:: flexcore.config.spec.BypassElement
```

```{eval-rst}
.. flexops-config-table:: flexcore.config.spec.StartupDelayElement
```

```{eval-rst}
.. flexops-config-table:: flexcore.config.spec.ConditionalElement
```

```{eval-rst}
.. flexops-config-table:: flexcore.config.spec.ParallelGroupElement
```

```{eval-rst}
.. flexops-config-table:: flexcore.config.spec.ResourceElement
```

```{eval-rst}
.. flexops-config-table:: flexcore.config.spec.DispatchElement
```

```{eval-rst}
.. flexops-config-table:: flexcore.config.spec.FixElement
```

```{eval-rst}
.. flexops-config-table:: flexcore.config.spec.UnfixElement
```

```{eval-rst}
.. flexops-config-table:: flexcore.config.spec.ExtensionElement
```

```{eval-rst}
.. flexops-config-table:: flexcore.config.spec.ObjectiveElement
```

```{eval-rst}
.. flexops-config-table:: flexcore.config.schema.SurrogateSpec
```
