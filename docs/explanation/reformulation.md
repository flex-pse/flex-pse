# Reformulating a model before a solve

Some flex-pse models are nonlinear only because of how one relation is
written. A tank's `volume[t] == level[t] * capacity` is linear while the
capacity is fixed, but in a design study the capacity is free and every time
step gains a product of two variables. The model then needs a nonlinear
solver, even though an equivalent linear form exists.

`flexops.reformulate` finds those relations, rewrites them on a copy of the
model, solves the copy, and loads the solution back into your model:

```python
import flexops.reformulate as fr

print(fr.explain(m))       # what is nonlinear, and what would change
result = fr.solve(m)       # solve a reformulated clone
print(result.verification.ok)
```

`fr.explain` changes nothing. It prints each nonlinear constraint
component, the kind of terms it holds, whether it may be changed, and the
plan:

```text
Problem class NLP: 4 nonlinear constraint(s) in 1 component(s).
  unit.level_definition: 4 point(s), continuous x continuous; eligible
Preset 'exact':
  eliminate_definitional_products on unit.level_definition (4 point(s), exact): level appears only here and capacity >= 0, so it is replaced by linear limits from its bounds.
```

## What may change

A constraint may be changed only if it is **eligible**. Eligible means it is
the current form of a relation a unit registered with `register_relation`
(the relations a surrogate can replace), or a constraint you pass as
`eligible=`. Everything else is **protected** and is never modified,
deactivated or relaxed.

Mass, volume, energy and power balances are never registered, so they are
protected by construction: they always hold as equalities, exactly as built.
Only pass a constraint as `eligible=` if it is not a conservation law.

## Your model is not changed

The reformulator works on a clone. Your model keeps its constraints and
objective. After a successful solve, its free variables take the clone's
values, including any variable a transformation removed, which is computed
back from the solution. `result.verification` then checks every active
constraint of your model at that point, so you can see that the rewrite was
faithful.

## Presets

A preset sets how far the clone may move from the model as built. Each
transformation says what it guarantees:

| Preset | Transformations | Guarantee |
|---|---|---|
| `exact` | `eliminate_definitional_products` | The same optimum as the original model |

`fr.plan(m, preset)` returns the plan without applying it. Turn off an
action with `plan.skip("unit.level_definition")` or a whole transformation
with `plan.skip("eliminate_definitional_products")`, then pass it on:
`fr.solve(m, plan=plan)`.

## Eliminating a defined variable

`eliminate_definitional_products` handles an equality with one product of
two continuous variables, `rest + q * x * y == rhs`, where:

- `x` appears in no other active constraint or the objective, so it only
  carries its own bounds, and
- `y` cannot be negative: either `y > 0`, or `y >= 0` and `x` has both bounds.

Then the equality and `x`'s bounds are together equivalent to the linear
limits `x.lb * y <= (rhs - rest) / q <= x.ub * y`. For the tank this is
`level_min * capacity <= volume[t] <= level_max * capacity`. The equality is
deactivated on the clone, the limits are added, and after the solve
`x = (rhs - rest) / (q * y)`. When `y` is zero any `x` in its bounds is
feasible, and `x` keeps its value.

## Which solver runs

`fr.solve` asks `get_solver` for a solver for the reformulated clone, not the
original. A design-mode tank whose only nonlinear relation was its level
definition becomes a linear program and solves with HiGHS.
