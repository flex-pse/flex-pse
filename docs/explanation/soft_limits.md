# Soft limits

Every bound and constraint in a model is hard unless you say otherwise: the
optimizer never breaks it, and a model that can't keep it is infeasible. A
**soft limit** may be broken, up to a point, at a price. Use one for a limit the
plant prefers to keep, such as a comfortable minimum tank level.
{func}`~flexops.logic.soft_limit.add_soft_limit` turns an existing limit into one:

```python
m.objective = pyo.Objective(expr=m.costing.aggregate_operating_cost)
add_soft_limit(m.plant.tank.level, side="lower", max_violation=0.1, cost=20.0)
```

In a spec it is an element. The target is a path from the model root:

```json
{
  "kind": "soft_limit",
  "target": "plant.tank.level",
  "side": "lower",
  "max_violation": 0.1,
  "cost": 20.0
}
```

With `level_min` at 0.4, the level may now fall to 0.3 and no further.

## What can be soft

The target is a variable, or a constraint that holds inequalities, indexed by
time alone. Name all of it, not one step. A balance (an equality) can't be soft,
and neither can a whole-number variable. A variable's lower bound of zero stays
hard, because a negative flow is not a broken limit.

Softening a limit changes that limit only. Another constraint that holds the same
quantity stays hard. For example, `Tank` also keeps its `initial_volume` above
`level_min`.

## What it costs

For a limit {math}`\underline{g}` on {math}`g[t]`, the slack {math}`s[t]` and the
price {math}`P` are

```{math}
g[t] + s[t] \ge \underline{g}, \qquad 0 \le s[t] \le s_\text{max},
\qquad P = \sum_t c\, s[t]\,\Delta t .
```

An upper limit is the mirror image. {math}`s_\text{max}` is `max_violation` and
{math}`c` is `cost`: the price of breaking the limit by one unit for one hour,
whatever the time step. Everything is linear, so an LP stays an LP.

{math}`P` is added to the objective, or subtracted from one that is maximized. It
is **not** added to `aggregate_operating_cost` or to the bill from `report_cost`,
because nobody pays it. This is the difference from an `exceedance` term of
{doc}`degradation`, which bills wear as a real cost.

The price joins the model's one active objective. Code that replaces that
objective later loses the price, and breaking the limits is then free. A design
study builds its own objective, so a `DesignSpec` refuses a base spec with
`soft_limit` elements.

## Reading the breaks

After a solve, {func}`~flexops.logic.soft_limit.report_soft_limits` says how far
each limit was broken:

```python
for use in report_soft_limits(m):
    print(use.target, use.largest, use.hours, use.price)
```

Breaks are measured from the model's variables against the original limit, so
they don't depend on how tightly the solver closed the slack.
