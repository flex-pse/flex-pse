# Aluminum smelter model

This page sets out what the `AluminumSmelter` unit represents, every symbol and
the model quantity it corresponds to, the equations of each fidelity, the
problem class each produces, how accurate its schedules are, the limits of the
model, and a worked operating point you can check by hand. The unit follows Shen
et al., "Thermal-Mass Coupled Modeling and Optimal Scheduling of Aluminum
Smelting Loads for Safe Demand Response Participation", *IEEE Trans. Smart
Grid*, 2026, DOI [10.1109/TSG.2026.3736640](https://doi.org/10.1109/TSG.2026.3736640).
"Paper eq. (n)" below is that paper's numbering. The paper's third model, which
couples the bath to the lining, the side ledge and the alumina inventory, is not
part of the unit yet.

```{warning}
The unit's bath-temperature bounds are the model's bounds, not a safety
certificate, and a schedule that rides them can leave them in a real cell. Replayed
in the Python port of the paper's reference cell model, an `etp` day-ahead schedule with the default
bounds ends 4 to 6 K above the upper bound for some hours, and a `linear` schedule
falls up to 27 K below the lower bound, far past what the paper's audit counts as a
freeze-out. See "How accurate are the schedules" for the numbers and for
what to do about them.
```

## What the unit represents

A potline of `n_cells` identical aluminum reduction cells in series. The unit
boundary is the electrical connection of the potline plus two material flows:

| Boundary | Direction | Carries | Model name |
|---|---|---|---|
| electrical connection | in | potline power | `power_electrical[t]` (kW) |
| alumina feed | in | alumina to the bath, all cells | `alumina_feed[t]` (kg/h), a `FEED` boundary flow |
| aluminum | out | metal produced, all cells | `production_aluminum[t]` (kg/h), a `PRODUCT` boundary flow |

A Hall-Héroult cell is an electrolyzer, and the unit shares its physics with
{class}`~flexops.unit_models.watertreatment.electrolyzer.Electrolyzer` (see
[the electrolyzer page](electrolyzer_model.md)): Faraday's law sets the metal made
from the charge, and the power is voltage times current. The unit follows its
naming: `electron_flow`, `production_aluminum`, `faradaic_relation_aluminum` and
`faradaic_efficiency_aluminum` (the config option is `faradaic_efficiency`).
`faradaic_efficiency` is what smelter engineers call the current efficiency. Two
names differ on purpose. `production_aluminum` is a mass rate in kg/h, because the
boundary flow is priced per kg, where `Electrolyzer`'s `production_*` are molar. And
`cell_emf` is not renamed to Electrolyzer's `cell_voltage`, which is only the
constant part of the voltage: smelter engineers mean the whole voltage (about 4.1 V)
by "cell voltage", so the name would mislead. It is a separate unit because
`Electrolyzer` is built around aqueous and gas streams at a fixed
`operating_temperature`, while a smelter has no streams and needs a bath
temperature that evolves in time. The two do not share a base class.

The unit has no fluid ports and no property package, and it sets
`allows_status_element = False`: a cell is never switched off, it is modulated.
The operator's lever is the **cell current** {math}`I[t]`, the same in every
cell of the series circuit. Power, metal and alumina follow from it, and
through the heat balance so does the bath temperature, which carries the
temperature bound. States are per cell. Power and the boundary flows are for the
whole potline.

The reason to model the temperature at all is that a smelter can follow price
and demand-response signals by changing its line current, and the cell's heat
balance limits how far. The unit bounds the bath temperature (950 to 970 °C by
default). These are the model's temperature bounds, and **they do not certify a
safe cell**. Freezing and loss of the side ledge depend on the superheat (the
bath temperature above its liquidus) and on the ledge thickness, and neither
`linear` nor `etp` tracks them. The default lower bound of 950 °C is the paper's
baseline window and lies below the 953.67 °C liquidus of the reference bath, so a
schedule inside the bounds can still sit below the liquidus. Tracking the
superheat and the ledge is the job of the paper's thermal-mass coupled
fidelity, which the unit does not have yet and which is planned to address the
errors described below. A constant energy intensity cannot express even the bound
on the temperature.

### Why there is no status

The Taylor expansion of the power law below has a non-zero intercept,
{math}`-n_c \, r I_N^2` (about -895 kW per cell). `CONTRIBUTING.md` asks that an
affine law be written as {math}`P = a Q + b \cdot status` and that a unit with an
intercept require a status, so that the intercept switches off with the unit.
That rule does not apply here, for two reasons:

- A potline is not switched off in scheduling. Letting a cell freeze is not a
  dispatch decision.
- `current` is bounded below by `min_current_fraction` times `rated_current`
  (350 kA by default), and the build raises `FlexConfigError` unless the law is
  strictly positive at that lowest current. So the law is only ever evaluated
  where it is positive, and there is no off state for the intercept to leak into.
  Positive is not the same as accurate (see "Power and production").

`allows_status_element = False` makes `build_model` reject a spec `status` element
aimed at the unit.

## Fidelities

| `fidelity` | What it keeps | Problem class |
|---|---|---|
| `etp` (default) | One bath node (equivalent thermal parameters) with heat loss through the top, side and bottom, at a fixed bath mass and a fixed ledge | LP |
| `linear` | A screening baseline: bath temperature moves with the change in power. Algebraic, no heat loss, no time constant | LP |

Both are LPs with the process parameters fixed and the registered relations
unswapped. Fitted or unfixed coefficients can change the class (unfixing a
resistance makes the ETP balance bilinear, for example).

These are the "ETP" and "Linear" baselines of the paper's model comparison. The
default is `etp` because `linear` is not credible for scheduling: it has no heat
loss, and in the replay below its schedules fall up to 27 K below the 950 °C lower
limit with the paper's prices (21 K when re-solved every hour from the measured
temperature) and about 6 K under the generic tariff, past the 5 °C·h that the
paper's audit counts as a freeze-out event in every case. The paper reports
violations of the temperature limits for its Linear model too. `linear` remains for screening and for comparison with the
paper.

## Nomenclature

Names in `monospace` are components of the unit. Temperatures are in K in the
model (Pyomo has no offset units); this page quotes them in °C where that reads
better.

| Symbol | Meaning | Units | Type | Model name |
|---|---|---|---|---|
| {math}`\Delta t` | time step | the unit of `dt` (the user's, e.g. min) | time grid | `time_block.dt` |
| {math}`n_c` | cells in the potline | – | config | `n_cells` |
| {math}`I[t]` | cell current in step {math}`t` | kA | decision variable | `current[t]` |
| {math}`I_N` | rated cell current | kA | parameter | `rated_current` |
| {math}`E` | back EMF of the cell voltage | V | parameter | `cell_emf` |
| {math}`r` | ohmic slope, {math}`V = E + r I` | V/kA | parameter | `cell_voltage_slope` |
| {math}`P[t]` | electrical power of the whole potline | kW | derived | `power_electrical[t]` |
| {math}`F`, {math}`z` | Faraday constant, electrons per aluminum atom | C/mol, – | constants | – |
| {math}`M_{Al}`, {math}`M_{Al_2O_3}` | molar masses | g/mol | constants | – |
| {math}`\eta` | Faradaic efficiency (the current efficiency) | – | parameter | `faradaic_efficiency_aluminum` (option `faradaic_efficiency`) |
| {math}`\dot n_e[t]` | electron flow through the potline, {math}`n_c I[t] / F` | mol/s | derived | `electron_flow[t]` |
| {math}`\dot m_{Al}[t]` | aluminum production, whole potline (a mass rate) | kg/h | derived | `production_aluminum[t]` |
| {math}`\dot m_{feed}[t]` | alumina fed, whole potline | kg/h | derived | `alumina_feed[t]` |
| {math}`T_E[t]` | bath temperature at the end of step {math}`t` | K | state, bounded | `bath_temperature[t]` |
| {math}`T_E[-1]` | bath temperature before step 0 | K | initial state | `initial_bath_temperature` |
| {math}`m_E` | bath mass in one cell | kg | parameter | `bath_mass` |
| {math}`c_E` | specific heat of the bath | J/(kg K) | parameter | `bath_specific_heat` |
| {math}`m_M c_M` | heat capacity of the aluminum pad | J/K | parameter | `metal_heat_capacity` |
| {math}`C` | heat capacity of the bath node, {math}`m_E c_E + m_M c_M` | J/K | derived | – |
| {math}`\tau` | time over which a change in power acts (`linear`) | h | parameter | `linear_response_time` |
| {math}`I[-1]` | cell current before step 0 (`linear`) | kA | initial state | `initial_current` |
| {math}`T_{gas}`, {math}`T_{amb}` | gas and ambient temperature (`etp`) | K | parameters | `gas_temperature`, `ambient_temperature` |
| {math}`R_{E\text{-}gas}` | bath to the gas above it (`etp`) | K/W | parameter | `bath_gas_resistance` |
| {math}`R_{E\text{-}ledge}` | bath to the ledge surface (`etp`) | K/W | parameter | `bath_ledge_resistance` |
| {math}`R_{M\text{-}lin}`, {math}`R_{lin\text{-}amb}` | metal to lining, lining to ambient (`etp`) | K/W | parameters | `metal_lining_resistance`, `lining_ambient_resistance` |
| {math}`k_L`, {math}`b_L` | ledge-to-ambient resistance {math}`R_{ledge}(L) = k_L L + b_L` (`etp`) | K/(W m), K/W | parameters | `ledge_resistance_slope`, `ledge_resistance_intercept` |
| {math}`L_0` | ledge thickness, held fixed (`etp`) | m | parameter | `initial_ledge_thickness` |
| {math}`w` | heat absorbed per kg of aluminum made (`etp`) | kWh/kg | parameter | `reaction_heat` |

"Parameter" means a fixed scalar Var, not a `Param`. Not every parameter is
regressable, because the balances cannot tell some of them apart:

- **`etp`** depends on the resistances only through the top conductance
  {math}`g_{gas}` and the sum {math}`g_{side} + g_{bot}`, and on the masses only
  through {math}`C`. The regressable parameters are `bath_gas_resistance` (the top
  path), `ledge_resistance_intercept` (it carries the side path, and so the side and
  bottom paths together) and `metal_heat_capacity` (it stands for {math}`C`), plus
  `cell_emf`, `cell_voltage_slope` and `faradaic_efficiency_aluminum`. Fitting the other
  resistances, the mass and the specific heat separately is not identifiable from
  bath-temperature data, so they are not regressable.

  The side-path parameter is the intercept and not `bath_ledge_resistance`, because
  the latter is only 4.35e-5 K/W, 1.3 % of the 3.3e-3 K/W side resistance (the rest
  is {math}`k_L L_0 + b_L`): even at its lower bound of 0 it would raise
  {math}`g_{side} + g_{bot}` only from 454.4 to 458.5 W/K (+0.9 %). The intercept
  can take the combined conductance from 151.5 W/K (the bottom path alone, as
  {math}`b_L \to \infty`) to many times the nominal value, and a -50 % or +50 %
  change of the combined conductance needs {math}`b_L` of 1.0e-2 or -1.1e-3 K/W,
  both inside its bounds (its lower bound keeps the side resistance at or above
  1 % of {math}`R_{E\text{-}ledge} + k_L L_0`).

  Bath-temperature data identify the **total** loss conductance
  {math}`G = g_{gas} + g_{side} + g_{bot}` (the coefficient of {math}`T_E`) and
  {math}`C` well. They separate the top path from the side and bottom paths only
  through the difference between the gas and the ambient temperature (50 and 30 °C,
  which is about 11 kW of loss next to about 1 000 kW of process heat), so that
  split is only weakly identified: a 1 kW bias in the balance moves
  {math}`g_{gas}` by about 9 %. Regressing both parameters is legitimate, but fit
  the total first and treat the split with care.
- **`linear`** depends on {math}`\tau / C` only, so `linear_response_time` is
  regressable and the thermal masses are not.
- The rated current, the reaction heat, the ambient and gas temperatures, the
  ledge thickness and the initial states are not regressable.

The ledge thickness, slope and intercept are not only defaults: in `etp` the side
resistance is {math}`R_{E\text{-}ledge} + k_L L_0 + b_L`, so they enter the dynamics
directly (a thicker ledge with the same resistances loses less heat through the
side). The liquidus correlation, the bath composition, the loss split and the
lining temperature only set the *default* values of the resistances (see "The
reference cell"); once the resistances are given they do not change the ETP
dynamics.

The initial bath temperature (and, for `linear`, the initial current) are
registered as rolling-horizon initial state. As for `Tank` and `BatteryModel`,
`fix_initial_state=False` leaves them free, which is what a `flexdesign` study needs,
and `cyclic=True` requires the final bath temperature to be at least the starting
one (it is rejected for a fixed start above `max_bath_temperature`, which no
schedule can meet).

The window of the start is on the initial-state Vars as bounds. A solver treats a
fixed Var as a constant and ignores its bounds, so a start measured on a real cell
outside the window can be fixed (at build, or by a rolling-horizon driver) and
re-solved from, and a Var that is unfixed later, at build or afterwards, is held to
the window. Setting a measured value outside the bounds makes Pyomo log a warning.
A free start is chosen by the solve, so the configured start has to lie inside the
window. The build only checks a fixed start against the plausibility range of a
molten bath, 900 to 1100 °C (a guard against units slips, not a physical limit).

**A fixed start outside the window is only feasible if the window is reachable in the
first step.** The bounds on `bath_temperature[t]` hold from the end of step 0, and
the bath can only warm or cool so fast. With the defaults and a 4 h horizon, the
lowest start from which a schedule exists is 948.9 °C at a 5 min step (1.1 K below
the 950 °C bound), 946.8 °C at 15 min (3.2 K below) and 937.1 °C at 1 h (12.9 K
below), the limit being the heat the cell can add at the top of the current range.
On the hot side the highest start is 3.0 K above 970 °C at 5 min and 9.0 K above at
15 min; at 1 h it is more than 30 K above. A start beyond that has no feasible
schedule, and the model is infeasible, not relaxed. If the bath is farther out,
widen the bounds for the first steps, or solve from a less extreme window (for
example one that contains the measured start); the unit has no soft-bound mode.

## The reference cell

Every option defaults to the reference cell of the paper's case study, which is
also what you get from `AluminumSmelter()`. The defaults describe **one cell**
(`n_cells=1`, about 2 MW); the paper's potline has 280 of them. Each default has a
source. "Table II" is the paper's parameter table; `Setup_base.m` is
[`matlab/Setup_base.m`](https://github.com/ruikelyu/thermal-mass-coupled-aluminum-smelting/blob/v1.1.0/matlab/Setup_base.m)
at tag `v1.1.0` of the public reproduction repository, with the line numbers of
that file. A value with no source is a modeling choice of this unit.

| Quantity | Default | Source |
|---|---|---|
| rated current {math}`I_N` | 500 kA | Table II; `Setup_base.m` line 178 |
| current range | 0.7 to 1.1 of rated | Table II (350 to 550 kA); lines 179 to 180 |
| back EMF {math}`E` | 2.16 V | Table II; line 153 |
| ohmic slope {math}`r` | 3.58e-3 V/kA | Table II; line 154 |
| Faradaic efficiency {math}`\eta` (option `faradaic_efficiency`) | 0.93 | Table II; line 203 |
| Faraday constant, electrons per Al, molar masses | 96 485.33 C/mol, 3, 26.98 and 101.96 g/mol | CODATA (the reference code uses 96 485); lines 150 to 152 |
| bath mass | 9 324 kg | Table II; density and volume at lines 108 to 109, 117 |
| bath specific heat | 1 200 J/(kg K) | line 110 |
| pad heat capacity | 4.4528e7 J/K | line 119 (Table II rounds it to 4.45e7) |
| initial bath temperature | 966 °C | Table II; line 161 |
| bath-temperature bounds | 950 and 970 °C | Table II; lines 184 to 185 |
| ambient, gas temperature | 30 °C, 50 °C | Table II; lines 157 to 158 |
| lining temperature (tuning only) | 680 °C | line 162; not in Table II |
| ledge thickness {math}`L_0` | 0.09 m | Table II; line 168 |
| ledge slope {math}`k_L` | 0.033069 K/(W m) | Table II; `1 / (1.5 A_ledge)`, lines 85 and 135 (`A_ledge` = 20.16 m² from lines 73 to 77) |
| reaction heat {math}`w` | 6.6 kWh/kg | line 238: 1.126 + 5.474; not in Table II |
| heat-loss split at steady state | 55 % top, 30 % side, 15 % bottom | lines 244 to 246; a modeling choice of the authors' code, not a measurement |
| `linear_response_time` {math}`\tau` | 1 h | modeling choice: one paper time step; not measured |
| rated cell power | 1 975 kW | derived: {math}`(E + r I_N) I_N` |

The five thermal resistances of the ETP model are not copied from the paper. They
are computed so that the reference cell's initial state is a steady state, as
the paper's own parameters are (`Setup_base.m` lines 235 to 258). At the rated
current the cell loses the electrical input minus the reaction heat, 945 kW, and
it loses it in the shares above. Each resistance is the temperature drop along its
path over its share of the loss
(`flexops.unit_models.metals.aluminum_smelter.steady_state_resistances`). The side
path uses the liquidus temperature of the reference bath (3.0 wt.% Al₂O₃, 11.0
AlF₃, 6.0 CaF₂, 1.5 LiF, 1.0 MgF₂; lines 163 to 167), 953.67 °C, from the
correlation at `Setup_base.m` lines 223 to 227. That correlation has no LiF term:
LiF is in the reference composition but enters only the paper's current-efficiency
fit. The results agree with the paper's Table II to four digits: 1.762e-3,
4.350e-5, 2.017e-3 and 4.585e-3 K/W, and {math}`b_L` = 2.813e-4 K/W. If you
change the rating, `cell_emf`, `cell_voltage_slope`, `faradaic_efficiency`,
`reaction_heat`, the initial or gas or ambient temperature or the ledge, the
defaults no longer describe a steady state; call `steady_state_resistances` for
the new cell and pass the results in. The ledge-to-ambient intercept
{math}`b_L` may then be negative (it is, for a ledge thicker than about 0.0985 m);
only {math}`k_L L_0 + b_L` has to be positive.

## Equations

### Power and production

The cell voltage is {math}`V = E + r I` (paper eq. (20)), so the cell power is
quadratic in the current. The unit uses the first-order Taylor expansion about
the rated current (paper eqs. (39), (40)), summed over the potline:

```{math}
P[t] = n_c \left( E \, I[t] + 2 r I_N \, I[t] - r I_N^2 \right)
```

In `etp` this is registered as the relation `power_electrical_relation`, so a
fitted polarization curve can replace it
(see {meth}`~flexops.core.ops_block.OpsBlockData.swap_relation`). In `linear` it is
not registered and cannot be swapped (see "Linear fidelity"). In both, the sign is
kept outside the relation: `power_electrical` has a lower bound of 0 on the Var
itself, so a parameter update (a lower `cell_emf`) or a swapped curve that would
need a negative draw makes the model infeasible instead of letting the unit
generate power.

The law has a negative intercept and is only a local approximation. It is
{math}`P_{exact} - P_{Taylor} = n_c \, r (I - I_N)^2` away from the exact power,
so it is exact at the rated current and under-estimates the power on both sides.
For the reference cell (relative error {math}`(P_{exact} - P_{Taylor}) / P_{exact}`):

| current, share of rated | 0.3 | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 | 1.0 | 1.1 |
|---|---|---|---|---|---|---|---|---|---|
| error | negative power | 56 % | 29 % | 15 % | **6.74 %** | 2.5 % | 0.5 % | 0 | 0.39 % |

The law is positive only above {math}`r I_N^2 / (E + 2 r I_N)` (155.9 kA, 0.312 of
the rated current, for the reference cell), and the build raises `FlexConfigError`
for a `min_current_fraction` below that threshold, computed from the configured
EMF, slope and rated current. The paper audits the expansion over 0.7 to 1.1
of the rated current, with a maximum error of 6.74 % at 0.7 (its Table VII).
Positivity does not mean the approximation is accurate: below 0.7 the error grows
quickly, and a range wider than the paper's is your responsibility to justify or
to replace with a fitted curve. The error also enters the heat balance: in `etp`
the heat input is the Taylor power, so at 350 kA the bath receives about 80 kW per
cell less Joule heat than the exact law gives.

Aluminum follows Faraday's law (paper eq. (21)) through the electron flow, as in
`Electrolyzer`, registered as the relation `faradaic_relation_aluminum`. The alumina
fed is a stoichiometric balance on the aluminum made, since each mole of alumina
yields two moles of aluminum:

```{math}
\dot n_e[t] = \frac{n_c \, I[t]}{F}
\qquad
\dot m_{Al}[t] = \eta \, \frac{\dot n_e[t]}{z} \, M_{Al}
\qquad
\dot m_{feed}[t] = \dot m_{Al}[t] \, \frac{M_{Al_2O_3}}{2 M_{Al}}
```

Only the second, Faraday's law, is a closure that may be fitted; the electron flow
is an Expression. The third (`alumina_feed_balance`) is a conservation law, never registered, so it cannot be swapped, and it follows
whatever relation produces `production_aluminum`. The ETP process heat does the same
(below). The two flows are registered as boundary flows, so a plant sums them
into `total_feed["alumina", t]` and `total_product["aluminum", t]` and
`FlexCosting` can price them. The alumina feed follows the current; it is not a
decision, and cell-level feed control is outside the model.

### ETP fidelity

One bath node at constant bath mass and ledge. With the thermal conductances
{math}`g_{gas} = 1/R_{E\text{-}gas}`,
{math}`g_{side} = 1/(R_{E\text{-}ledge} + R_{ledge}(L_0))` and
{math}`g_{bot} = 1/(R_{M\text{-}lin} + R_{lin\text{-}amb})`, and the process heat
{math}`Q_{proc} = w \, \dot m_{Al}/n_c`, where {math}`\dot m_{Al}` is
`production_aluminum` (paper eqs. (23), (24)):

```{math}
C \, \frac{T_E[t] - T_E[t-1]}{\Delta t} = \frac{P[t]}{n_c} - g_{gas}(T_E[t] - T_{gas})
 - (g_{side} + g_{bot})(T_E[t] - T_{amb}) - Q_{proc}[t]
```

ETP is discretized by backward Euler, with the time alignment of
[Time points, periods, and measured data](time_alignment.md): the power
{math}`P[t]` and the process heat are rates held over step {math}`t`, and the
temperature {math}`T_E[t]` is the state at the end of that step. The heat losses
are evaluated at that end-of-step temperature {math}`T_E[t]`, which keeps the
equation linear in {math}`T_E[t]` and stable at any {math}`\Delta t`. The unit
writes it as {math}`T_E[t] - T_E[t-1] = (\Delta t / C) \cdot (\text{flows in kW})`
so that the coefficients are of order one or a few hundredths (see "Scaling").

The ETP model holds the ledge at {math}`L_0` and the bath mass at its nominal
value. The paper's thermal-mass coupled model releases both.

### Linear fidelity

The paper's Linear model maps the power change to a temperature change with no
heat loss. The unit writes it with a gain that does not depend on the step:

```{math}
T_E[t] - T_E[t-1] = \frac{\tau}{C} \cdot \frac{P[t] - P[t-1]}{n_c},
\qquad P[-1] = n_c \left( E \, I[-1] + 2 r I_N \, I[-1] - r I_N^2 \right)
```

Summed over the steps this is a static map from power to temperature: the
temperature is flat once the power is, and a power cut stays in the bath for as
long as the cut lasts. A given power profile therefore gives the same
temperatures at every time step. `linear` is a direct map, not a time integration,
so backward Euler does not apply to it. {math}`\tau` defaults to one hour and is a
modeling choice that sets how many kelvin a kilowatt moves the bath.

The power before step 0 is the Taylor law at the initial current `initial_current`
(rated by default), written with the live `cell_emf` and `cell_voltage_slope`, so
changing them after the build moves it too. The initial current may lie outside the
current range, but it must give a positive power. The power law is not registered
for `linear`, so it cannot be swapped: the map needs the power before the horizon
from the same closure, and there is no way to evaluate a fitted curve at that
point. A fitted power curve belongs with `etp`, which has no pre-horizon power
term.

Because `linear` is a static band on the power, with the default bounds the
temperature bounds allow a power between 247.6 kW below and 61.9 kW above the rated
power per cell, that is currents from 456.9 to 510.8 kA. The 0.7 to 1.1 current
bounds never bind.

### Differences from the paper's MATLAB baselines

The baselines in the reproduction repository (tag `v1.1.0`) differ from the unit in
how they step in time, and the unit follows flex-pse's convention:

- **`etp`.** [`Optimize_DAPBDR_ETP.m`](https://github.com/ruikelyu/thermal-mass-coupled-aluminum-smelting/blob/v1.1.0/matlab/Optimize_DAPBDR_ETP.m)
  (lines 53 to 60) is forward Euler: the heat losses use the temperature at the
  start of the hour, `T_E(1:T)`, and the gain is `3600 * delta_t / C`. The unit uses
  backward Euler, with the losses at the end-of-step temperature. Both hold the
  ledge at its initial thickness and take the process heat at the rated current
  efficiency.
- **`linear`.** [`Optimize_DAPBDR_Linear.m`](https://github.com/ruikelyu/thermal-mass-coupled-aluminum-smelting/blob/v1.1.0/matlab/Optimize_DAPBDR_Linear.m)
  (lines 42 to 44) pairs each temperature change with the power change of the
  *next* hour, `P(2:T) - P(1:T-1)`, has no explicit first step, and scales the gain
  with the step (`3600 * delta_t / C`). [`Optimize_RTIBDR_Linear.m`](https://github.com/ruikelyu/thermal-mass-coupled-aluminum-smelting/blob/v1.1.0/matlab/Optimize_RTIBDR_Linear.m)
  (lines 82 to 89) has an explicit first step from the rated power,
  `T_E(2) - T_E(1) = coeff * (P(1) - P_N)`, and then uses the same-hour power
  change. The unit's `linear` has that explicit first step, taken from
  `initial_current`, and a gain {math}`\tau / C` with a fixed {math}`\tau` (one hour
  by default), so it agrees with the real-time script at a one-hour step and does
  not scale the gain with the step.

## Problem class

`flexcore.solvers.classify` returns **LP** for both fidelities with the process
parameters fixed and the registered relations unswapped: every equation is linear
in the variables, and the unit has no binaries. Fitted or unfixed coefficients
(parameter estimation unfixes the resistances) and a nonlinear fitted relation
can change the class. Solve it with HiGHS or any other LP solver that
`get_solver` finds.

## Time step

The unit accepts any `time_step`. ETP uses backward Euler, which has no
coefficient that is a decay factor and can change sign, so it is stable at any
step; what changes with the step is accuracy. `linear` is a direct map from the
change in power to the change in temperature, with no time integration, so it
does not depend on the step at all. The ETP bath of the reference cell relaxes
slowly, with a time constant {math}`C / (g_{gas} + g_{side} + g_{bot})` of about
15 h, so backward Euler at one hour is already close. The same current profile at
5 min, 15 min and 1 h gives the same energy, aluminum and alumina exactly, and
final states that agree within the discretization error
(`test_same_profile_gives_the_same_totals_at_every_time_step`):

| Fidelity | quantity | 1 h | 15 min | 5 min |
|---|---|---|---|---|
| both | energy over 8 h (kWh per cell) | 15 484.3 | 15 484.3 | 15 484.3 |
| both | aluminum over 8 h (kg per cell) | 1 231.1 | 1 231.1 | 1 231.1 |
| `linear` | final bath temperature (°C) | 966.000 | 966.000 | 966.000 |
| `etp` | final bath temperature (°C) | 956.497 | 956.334 | 956.297 |

The profile is 500, 500, 485, 480, 480, 495, 505, 500 kA, held within each hour.
The ETP error against the 5 min result is 0.20 K at one hour and 0.04 K at 15 min.
Against the exact solution of the piecewise-constant ODE (956.278 °C) the discretization
errors are 0.22 K at one hour, 0.06 K at 15 min and 0.02 K at 5 min.

## How accurate are the schedules

The model is a scheduling model, and the question that matters is how a schedule
it chooses behaves in a real cell. The reference for this is the minute-level
nonlinear cell model of the paper's case study. The replays here ran in its Python
port, [`src/eal_flex/reference/tmc.py`](https://github.com/ruikelyu/thermal-mass-coupled-aluminum-smelting/blob/v1.1.0/src/eal_flex/reference/tmc.py)
at tag `v1.1.0` of the reproduction repository, which also takes sub-hourly
schedules. It is a port of
[`matlab/f_simulate_TMC.m`](https://github.com/ruikelyu/thermal-mass-coupled-aluminum-smelting/blob/v1.1.0/matlab/f_simulate_TMC.m),
which takes hourly inputs. The schedules of this unit were replayed for one cell, a
24 h day-ahead schedule at 1 h and 15 min steps and no ramp or regulation limits,
under two price profiles: the paper's time-of-use prices with its alumina cost and
aluminum value and a daily output between 0.8 and 1.2 times rated, and a generic
three-level tariff with a daily output of at least rated. The rows with a margin or
with re-solving use the paper's prices only. The results are from **one day** and
are not a guarantee for another:

- **`etp`, open loop, default bounds (950 to 970 °C).** The replayed bath never
  goes below 950 °C, but it rises up to 4.1 to 6.1 K above 970 °C and stays above
  for 1 to 5 h of the day. The prediction error over the day is 10 to 12 K. The
  superheat peaks at 15.6 to 16.5 °C, above the 15 °C that the paper treats as its
  limit, and the ledge thins to 77 mm, below its 80 mm limit (paper prices).
- **`etp`, bounds tightened by 6 K (956 to 964 °C).** At a 1 h step the replayed bath
  peaks at 969.6 °C, inside 950 to 970 °C, and the superheat is at most 14.4 °C. At
  a 15 min step it peaks at 970.3 °C and is above 970 °C for 12 min, and the
  superheat peaks at 15.2 °C, so 6 K was not quite enough there. The tightened
  schedule keeps about half of the savings of the unmargined one.
- **`etp`, re-solved every hour from the measured bath temperature.** With no margin
  the replay stays inside at a 1 h step (peak 969.7 °C). At 15 min it does not: with
  no margin it peaks at 971.8 °C and stays above 970 °C for about half an hour, and
  with a 3 K margin it stays inside (peak 969.4 °C). The hourly power deviates from
  the day-ahead plan by up to 7 to 9 % of the rated power.
- **`linear`.** With the paper's prices and open loop, the replayed bath falls up to
  27 K below 950 °C (277 °C·h); re-solved every hour it still falls 21 K below
  (91 °C·h; one of those hourly starts was out of reach and was clipped into the
  window). Under the generic tariff it falls only 5.7 to 6.4 K (6.3 to 7.9 °C·h)
  and overshoots 970 °C by 2.8 K. The paper's audit rule,
  [`compute_violation_penalty.m`](https://github.com/ruikelyu/thermal-mass-coupled-aluminum-smelting/blob/v1.1.0/matlab/compute_violation_penalty.m)
  (lines 6 to 18), counts 5 °C·h or more below the lower limit as a freeze-out event
  (a 3 M CNY penalty), so the paper-price cases are far past it and the generic-tariff
  cases just past it. The simulated superheat stays
  positive, though (its minimum is 5.9 °C re-solved hourly, and 7.3 °C open loop at
  15 min), so the bath does not physically freeze in the simulation; the audit's
  threshold is what is exceeded.

On this day, then, tightening the bounds by 6 K (`min_bath_temperature` and
`max_bath_temperature`) was enough at a 1 h step and not quite at 15 min, and
re-solving every hour from measured bath temperatures stayed inside with no margin
at 1 h and with a 3 K margin at 15 min, but not at 15 min with no margin. So for
an open-loop day-ahead schedule use a margin of about 6 K or more, or re-solve from
measured temperatures, and treat both as results for the tested day, not a
guarantee. Re-solving from a measured start only works while the start is within
reach of the window in the first step (see the initial-state paragraph under
"Nomenclature"); a start farther out is infeasible. Do not schedule with `linear`.
`etp` does not track the superheat or the ledge, and the thermal-mass coupled
fidelity, which does, is planned to address
this.

## Scaling

Written as {math}`C \, \Delta T = \Delta t \cdot (\text{flows in W})` the ETP
balance has a coefficient of 5.6e7 next to ones of 3e-3. The unit writes the
balance as the state change equal to {math}`\Delta t / C` times flows in kW, which
is better conditioned for the solver. For one cell and the default parameters the
coefficients of the variables in the row range from 0.0054 (the power, at a 5 min
step) to 1.0055, from 0.016 to 1.017 at 15 min, and from 0.065 to 1.066 at 1 h. The
smallest is the power coefficient {math}`\Delta t / (C \, n_c)`, so it shrinks with
more cells. Any further heat balance added to the unit should do the same.

## Assumptions and limits

- **Representative cell.** All cells are identical and share the current;
  dispersion in parameters and states between cells is not represented. The paper
  notes that such dispersion affects the safety margin, so a schedule for a real
  line should keep one.
- **Valid operating window.** Current 0.7 to 1.1 times rated (350 to 550 kA);
  bath temperature 950 to 970 °C. These are Var bounds, not a certificate of
  safety (see "What the unit represents" and "How accurate are the schedules"). The
  Taylor expansion of the power law is validated only over the current range,
  where its error is 6.74 % at 350 kA, the largest, and 0.39 % at 550 kA (paper
  Table VII reports 6.743 % for the same range). The build rejects a range where
  the law is not positive, which is a lower limit on the power, not a statement of
  accuracy. As a configuration plausibility guard, not a physical claim, it also
  rejects bath temperatures outside 900 to 1100 °C and gas or ambient temperatures
  at or above the lower bath bound: the usual cause is a `delta_degC` value, which
  converts to kelvin without the 273.15 K offset.
- **No ledge buffering (`etp`).** The ledge is fixed, so its latent heat does not
  buffer the bath temperature. The paper finds that, under a load reduction, the
  bath reaches the lower limit later with the ledge than without it, so ETP
  predicts the cooling faster than the thermal-mass coupled model does.
- **Neglected phenomena.** Bath composition and alumina concentration are not
  tracked, additions are neglected, alumina dissolves instantly, there is no
  spatial structure and no anode effect. Ambient and gas temperatures are
  constants. The Faradaic (current) efficiency is a constant.
- **No limit on the rate of change.** The current can change from any value in
  its range to any other between steps. Industrial practice limits it: add
  that with `add_ramp_rate` (`flexops.logic`), or with a rule on the plant.
- **Defaults and modeling choices.** The defaults describe one reference cell
  from the paper's case study; they are not measurements of a particular plant,
  and the unit is one cell, not the paper's 280-cell potline. Two defaults are
  modeling choices and not measured values: the 55/30/15 split of the heat loss
  that fixes the default resistances, and the one-hour `linear_response_time`.
  Regress the thermal parameters from your own data before relying on the absolute
  temperatures.

## Worked example: one hour at 475 kA

One cell, ETP fidelity, a one-hour time step, 5 % below the rated 500 kA, from
the initial state of 966 °C. The model values are from the solved unit (HiGHS).

| Quantity | Hand calculation | Model value |
|---|---|---|
| power | {math}`2.16 \cdot 475 + 2 \cdot 3.58\!\times\!10^{-3} \cdot 500 \cdot 475 - 3.58\!\times\!10^{-3} \cdot 500^2` | `power_electrical` = **1831.5 kW** (exact {math}`(E + rI)I`: 1833.7 kW) |
| electron flow | {math}`475 \times 10^3 / 96485.33` | `electron_flow` = 4.9230 mol/s |
| aluminum | {math}`0.93 \cdot 4.9230 / 3 \cdot 0.02698 \cdot 3600` | `production_aluminum` = **148.23 kg/h** |
| process heat | {math}`6.6 \text{ kWh/kg} \times 148.23 \text{ kg/h}` | 978.3 kW |
| heat capacity | {math}`9324 \cdot 1200 + 4.4528 \times 10^7` | 55.717 MJ/K, {math}`\Delta t / C` = 0.06461 K/kW |
| conductances | top 0.5675, side 0.3029, bottom 0.1515 | {math}`G` = 1.0219 kW/K |
| bath temperature | {math}`T_E[0] = \dfrac{966 + 0.06461\,(1831.5 - 978.3 + \sum g_i T_i)}{1 + 0.06461 \cdot 1.0219}` | `bath_temperature[0]` = **960.423 °C** |

where {math}`\sum g_i T_i` = 0.5675 · 50 + (0.3029 + 0.1515) · 30 = 42.0 kW, the
loss terms written in °C. The 5 % cut in current is a 7.3 % cut in modeled power
(1975 to 1831.5 kW per cell) and cools the bath by 5.6 K in the first hour. At the
rated current the heat balance of the initial state is 1975 kW input, 1030 kW
process heat and 945 kW of losses.

## Reading a solved schedule

Every symbol of the nomenclature table is available at each time point of a
solved model. These are the views that answer the usual questions:

| Question | Plot against time | Model names |
|---|---|---|
| When does the potline run hard, and when is it cut? | current next to the energy price | `current[t]`, tariff |
| What does it cost? | potline power | `power_electrical[t]` (sent to costing) |
| Is the bath inside the model's temperature bounds? | bath temperature against its bounds | `bath_temperature[t]` and its bounds |
| How much metal is made, and how much alumina does it take? | production against rated | `production_aluminum[t]`, `alumina_feed[t]` |

A schedule that rides a bound in the model can leave it in the real cell, because
the model is an approximation, and a bath inside the bounds can still be below its
liquidus. Treat the bath-temperature bounds as the model's limits, not a
guarantee, and tighten them or re-solve from measurements before using a schedule
on a real line (see "How accurate are the schedules").

## References

- Shen et al., *IEEE Trans. Smart Grid*, 2026, DOI 10.1109/TSG.2026.3736640:
  cell voltage and Faraday's law, eqs. (20), (21); bath energy balance,
  eqs. (23) to (25); power Taylor expansion, eqs. (39), (40); the Linear and ETP
  baselines of the model comparison; case-study parameters, Table II; the
  approximation audit, Table VII.
- Defaults, the liquidus correlation, the MATLAB baselines and the reference model
  are from the public reproduction repository `ruikelyu/thermal-mass-coupled-aluminum-smelting`,
  tag `v1.1.0`:
  [`matlab/Setup_base.m`](https://github.com/ruikelyu/thermal-mass-coupled-aluminum-smelting/blob/v1.1.0/matlab/Setup_base.m)
  for the parameters, and for the liquidus expression in
  [lines 223 to 227](https://github.com/ruikelyu/thermal-mass-coupled-aluminum-smelting/blob/v1.1.0/matlab/Setup_base.m#L223-L227)
  (it has no LiF term; no other source is cited for it), and
  [`src/eal_flex/reference/tmc.py`](https://github.com/ruikelyu/thermal-mass-coupled-aluminum-smelting/blob/v1.1.0/src/eal_flex/reference/tmc.py),
  the Python port in which the schedules were replayed, of
  [`matlab/f_simulate_TMC.m`](https://github.com/ruikelyu/thermal-mass-coupled-aluminum-smelting/blob/v1.1.0/matlab/f_simulate_TMC.m),
  the minute-level reference model, and the `Optimize_*_ETP.m` and
  `Optimize_*_Linear.m` scripts of "Differences from the paper's MATLAB baselines".
- `docs/explanation/time_and_dynamics.md`, for the backward-Euler convention, and
  `docs/explanation/time_alignment.md`, for what a value at a time point means.
