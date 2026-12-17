# Solve strategies

A scheduling model with on/off decisions is a mixed-integer program. A month
of 15-minute steps across a handful of units holds tens of thousands of binary
variables, and solving that exactly can take hours. Most of those binaries are
not real choices, though. A unit that runs flat out through every off-peak
night is not "deciding" anything at 03:00. The decisions that matter cluster
around tariff boundaries and demand swings.

A **solve strategy** is how flex-pse exploits that structure without asking
you to rewrite the model. You choose one when you get the solver:

```python
from flexcore.solvers import RelaxAndFix, get_solver

solver = get_solver(model=m, strategy=RelaxAndFix())
results = solver.solve(m, mip_gap=0.002, time_limit=1800)
print(solver.last_report.gap)
```

If you pass no strategy, `get_solver` picks one from the problem class. An LP,
MILP or NLP gets `Direct`, which solves the model once, exactly as built. A
MINLP gets `ExactThenRelaxAndFix` when a MINLP solver such as SCIP is installed
(described below), and relax and fix in rounds when only an NLP solver is (see
[Fixing in rounds](#fixing-in-rounds)). Pass `strategy=Direct()` to solve a
MINLP once with no fallback.

## Exact first, then the heuristic (the MINLP default)

`ExactThenRelaxAndFix(exact_time_limit=300.0, fix_tol=0.1)` hands the MINLP to
SCIP as built, with a time limit of `exact_time_limit` seconds (`None` for no
limit beyond the solve's own `time_limit`).

- **SCIP proves an optimum.** It stops there. `last_report.heuristic` is `False`
  and `last_report.message` says the model was solved to optimality.
- **SCIP proves the model infeasible.** It stops there too, and the message says
  so. That is a proof, so the heuristic is not tried.
- **SCIP hits the time limit, or stops without a proof.** The model goes to
  `RelaxAndFix`. If SCIP had found an incumbent, the better of the incumbent and
  the heuristic's answer is kept, and the message says it isn't proven optimal.

When the answer comes from the heuristic, `last_report.heuristic` is `True`, a
warning is logged, and `last_report.message` starts with `HEURISTIC_SOLVED`:
the result is feasible but may not be optimal, plus the gap to the relaxation's
bound when one is known. When the heuristic finds nothing, the message is
`HEURISTIC_INFEASIBLE`: the heuristic says the model is infeasible, but it may
be feasible. Fixing binaries can cut off every feasible point, so this is not a
proof. Try tighter variable bounds, fewer or better-scaled binaries, a
reformulated nonlinear term, or a longer `exact_time_limit`.

`RelaxAndFix` used on its own, in rounds or not, sets the same two fields.

## Relax and fix

`RelaxAndFix` runs in three stages.

1. **Relax.** Every binary that isn't already fixed may take any value between
   0 and 1, and the model is solved. This is a linear program (or a nonlinear
   one if the model has nonlinear constraints) and it solves quickly. Its cost
   is a **lower bound** on the true cost, because it optimizes over a superset of
   the real schedules.
2. **Fix.** A binary that the relaxation put within `fix_tol` of 0 or 1 is
   treated as decided and fixed there. Those are the long flat runs.
3. **Re-solve.** Integrality is restored and the much smaller mixed-integer
   program is solved over the binaries that came back fractional. Those are the
   steps where the plant is genuinely trading a unit's output against the tariff.

When the solve finishes, the model is left as you built it: every binary is
binary again and nothing the strategy fixed stays fixed. Only the solution
values remain.

### The fixing ladder

Fixing can rule out every feasible schedule. For example, pinning a unit on at
one step can forbid the restart that was the only way to meet demand. An
infeasible re-solve is therefore not accepted as the answer. The strategy
retries with tolerances `fix_tol`, `fix_tol/2` and `fix_tol/4`, then `0`. Each
retry starts from the same relaxed values and hands more decisions back to the
solver. The last rung fixes nothing, so it is the exact problem. Every rung is
recorded in `solver.last_report.steps`.

### Fixing in rounds

The last stage above needs a solver for the mixed-integer class. An on/off unit
next to any bilinear term makes a model a MINLP, and IPOPT can't take that. With
`RelaxAndFix(rounds=True)` no stage is mixed-integer. After the relaxation, the
strategy fixes the binaries within `fix_tol` of 0 or 1 (or the most decided 5% if
none are), re-solves the relaxation so the rest can adapt, and repeats until all
are fixed. A round with no solution is undone and retried with half as many.

It can fail where a schedule exists: if a single binary can't be fixed, the
failing step's results are returned and the model keeps its starting values.
Models with integer variables that aren't binary are refused. The relaxation
only counts as a bound when it is an LP.
An infeasible LP relaxation proves the model infeasible, so that outcome is
reported as a proof and not a heuristic's verdict. An NLP relaxation solved by a
local solver proves nothing either way.

`get_solver` uses this on its own for a MINLP when no MINLP solver is installed,
with a warning (see [Relaxation policies](relaxation_policies.md)).

### How good is the answer?

Relax and fix is a heuristic. The schedule it returns satisfies every
constraint, but it is not proven optimal. Use `last_report.gap` to judge it:
the distance between the returned cost and the relaxation's lower bound. The
true optimum lies somewhere between the two. The solver's own MIP gap from the
final stage measures something different. It only covers the decisions left
free after fixing, and says nothing about the ones that were fixed.

`fix_tol` trades speed against quality. With a larger tolerance the relaxation
decides more of the schedule, so the final solve is faster, but it can lock in
choices a fractional schedule liked and a real one would not. The default of
`0.1` is a reasonable starting point for unit commitment.

If the relaxation is nonlinear and solved by a local solver such as IPOPT, its
cost is a local optimum and **not** a guaranteed lower bound, so the reported
gap is only indicative. Global solvers such as Gurobi do not have this
problem.

## Warm starting

`solve(m, warmstart=True)` gives the solver the model's current values as a
starting incumbent. It pays off when the previous solution is nearly right
for the new problem: after retargeting a demand parameter, moving a slider, or
stepping a rolling horizon. It does nothing for a first solve, which has no
previous solution to start from. A solver that can't warm start logs a warning
and solves cold. A warm start only speeds up the search; the problem being
solved is the same, so falling back never changes the answer.

SCIP is the exception to the flag: Pyomo passes the model's current values to
SCIP in the `.nl` file it writes, and SCIP tries them as a starting solution on
every solve. With SCIP, a re-solve starts from the last solution whether or not
`warmstart=True` is passed.

`RelaxAndFix` does not warm start. Its final stage starts from relaxed,
fractional values, which make a poor starting incumbent.

## Adding a strategy

A strategy is a small frozen dataclass whose `solve` method receives the model,
its problem class and a `run_step` function. `run_step` solves the model once as
a given problem class, using the facade's solver, settings and options. The
strategy decides what to change between steps and returns the final results
together with a `SolveReport`. Strategies never choose solvers or options
themselves, which keeps new ones (rolling horizon, decomposition) short.
