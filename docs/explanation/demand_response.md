# How demand-response revenue enters the cost

An incentive-based demand-response (DR) program pays a site for using less
power than it otherwise would have during an event the utility calls. flex-pse
models that payment with EECO's demand-response module and subtracts it from the
operating cost. When the plant decides when to run, it then weighs the energy
and demand charges it saves against the DR payment it can earn.

## Two questions every program answers

Every DR program answers two independent questions, and the spec configures them
separately.

1. **What would the site have drawn?** This is the *baseline*, the
   counterfactual load. The payment is based on the *reduction*, which is
   baseline minus actual power, averaged over each settlement interval of the
   event.
   - `similar_days` averages the event window over the most recent eligible
     days. It skips weekends and holidays by default, and it can scale the
     result by a day-of adjustment computed from the hours just before the
     event. Its defaults follow PG&E's Capacity Bidding Program.
   - `top_usage_days` is the same average, taken over the days with the highest
     use instead of the most recent ones.
   - `fixed_level` is a contracted firm service level in kW.
   - `unilateral_interruption` covers programs where the utility, not the site,
     cuts load. It caps site power at the interruption level for the whole
     event, as a hard constraint. Pair it with a payout-only payment.
2. **How is the reduction paid?** This is the *payment*.
   - `capacity` maps the *delivered ratio* (reduction divided by bid capacity)
     through a piecewise-linear schedule of regions to a fraction of
     `capacity_price × bid_capacity_kW`.
   - `capacity_energy` adds a flat payment per kWh curtailed.

   Either kind can also pay a flat participation `payout` per kW of bid.
   `payment_basis` sets whether the capacity price is paid per event, per event
   hour, or as a share of a monthly payment.

The baseline needs meter history from before the horizon. The spec carries it in
`historical_power` as a start time, a time step and a list of kW values. That
list is usually long, so it is normally kept in a `$source` file beside the
spec: JSON, or a CSV of one value column or of `timestamp,value` rows. A dated
file (a CSV with timestamps, or a JSON series with a `time`) must start at
`start` and step by `time_step_minutes`. Baseline days that fall inside the optimization horizon are taken from the
model's own power instead of the history. With EECO 0.5.0 that lets the plan
raise its load on those days to inflate the baseline, so keep baseline days
before the horizon. FlexCosting warns when a baseline day's event window
overlaps the modelling horizon, even if meter history also covers that window.

The history's time step has to fit the settlement interval. With no
`baseline.resolution`, EECO settles at the model's time step, so
`time_step_minutes` must equal it. With `resolution` set, such as `"1h"`, both the
history step and the model step must divide it evenly. A program can list at most
one event per date, because a plant can't join two events in one day.

## Where the revenue appears

`FlexCosting` builds the revenue on `opex.dr` from the plant's net electrical
import, which is the sum of its `GridConnection` units' `net_import`. The tariff
bills the same quantity (see {doc}`resources`). It exposes the revenue as `opex.dr_revenue`, in the costing block's currency.
`opex.total_operating_cost` is electricity + fuel + fixed + scalar cost minus
`dr_revenue`. The annualized and design-mode totals pick it up from there.

Like the tariff bill, the revenue in a report is recomputed after the solve.
`report_cost` settles every event from scratch with EECO on the realized power
plus the meter history. It never reads `opex.dr_revenue`.

## Payment regions make the model a MILP

The payment schedule usually isn't concave. For example, a program may pay
nothing below 60 % delivery, jump at 60 %, and jump again at 75 %. To capture
those jumps exactly, EECO picks the active region with one binary variable per
region, for every settlement interval of every event. Any program with a regions
schedule therefore turns the operating model into a MILP.

When you already know which region an event will land in, for instance full
delivery, set that event's `region_x1` to the region's lower bound. EECO then
fixes the region's binaries and the model stays an LP. The trade-off is that a
fixed region is a constraint: the plan must deliver within that region, and it
becomes infeasible if it can't.

`FlexCosting` warns when DR payment regions add more than 1,000 unfixed binary
variables. Override this threshold with
`FlexCosting(..., dr_binary_warning_threshold=2000)`. The count uses the resolved
events and settlement intervals and excludes binaries fixed by `region_x1`.
The warning does not change the formulation.

## A minimal program

```json
"dr": {
  "events": [{"event_date": "2025-07-08", "start_hour": 16, "duration_hours": 3,
              "baseline_days": ["2025-07-07"], "bid_capacity_kW": 100,
              "capacity_price": 10}],
  "historical_power": {"start": "2025-06-16T00:00", "time_step_minutes": 60,
                       "values_kW": {"$source": "data/meter.json.gz"}},
  "baseline": {"method": "fixed_level", "firm_level_kW": 150},
  "payment": {"kind": "capacity",
              "regions": [{"x1": 0, "x2": 1, "y1": 0, "y2": 1},
                          {"x1": 1, "x2": null, "y1": 1, "y2": 1}]}
}
```

The program, or any of its four fields, can also live in a DR JSON file the spec
names with `"dr": {"$source": "price/dr_events.json", ...}`, with the remaining
fields written beside `$source`. In Python, `FlexCosting(dr_file=...)` takes the
file and `demand_response=` the rest; the assembled program is
`costing.dr_program`. See {doc}`config_schema`.

A region bound of `null` is unbounded, since JSON has no infinity. A region
with an unbounded `x1` and a finite `x2` pays a flat `y2`; one with an unbounded
`x2` pays a flat `y1`. Between two finite bounds, the payment interpolates
linearly from `y1` to `y2` and is flat only when they are equal. In the example
above, delivering more than the bid earns nothing extra.
