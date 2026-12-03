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
| `safe` (default) | adds `relax_equalities` | A solution that satisfies the original model; any relaxation that was not tight is repaired |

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

## Relaxing an equality

A relation `target == f(x)` is often written as an equality only because
that is what the physics says, while the optimizer would never want the
target off the relation anyway. An electrolyzer's power draw is an example:
drawing more power than the stack needs only adds cost. With `ohmic_loss`
on, `f` is a convex quadratic in current density, and the equality makes the
model nonconvex. The inequality `power >= f(current density)` is convex, so a
local NLP solver finds its global optimum and SCIP needs no spatial branching
on it.

`relax_equalities` relaxes a relation only when all of these hold:

- the unit declared a direction when it registered the relation
  (`register_relation(..., relax=RelaxDirection.GE)`), or you passed one:
  `fr.plan(m, relax={m.unit.some_relation: "ge"})`;
- the target appears in the relation only linearly;
- `f` provably has the matching curvature: convex for `GE`
  (`target >= f(x)`), concave for `LE` (`target <= f(x)`). The check proves
  it for a quadratic, from its Hessian, and for a function whose nonlinear
  part has one bounded variable, from bounds on its second derivative.
  Anything else is left as an equality, with a note in the plan.

On the clone, Pyomo's `core.add_slack_variables` adds a non-negative slack
on each side of the equality, and the slack the direction forbids is fixed at
zero. The remaining slack is how far the target moved off the relation.

### Checking and repairing after the solve

A declared direction describes the usual case, not every case. With a
negative electricity price, drawing extra power earns money, and the
relaxed electrolyzer would waste power. So after each solve, `fr.solve`
looks at every remaining slack:

1. If a point's slack is above the tolerance, that point is restored to an
   equality (its slack is fixed at zero) and the clone is solved again.
   `result.repaired` lists the restored constraints, one list per round.
2. After `max_repair_rounds` rounds (default 3), any relaxed point still
   loose and every other relaxed point is restored, and the clone is solved
   once more.
3. If the relaxed clone is unbounded, every relaxed point is restored first.

The final solution therefore satisfies the original relations, which
`result.verification` confirms.

A unit should only declare a direction for a relation where moving the target
off it is never useful in normal operation. Declaring one where it often is
useful costs extra solves, though the answer stays correct.

## Which solver runs

`fr.solve` asks `get_solver` for a solver for the reformulated clone, not the
original. A design-mode tank whose only nonlinear relation was its level
definition becomes a linear program and solves with HiGHS.
