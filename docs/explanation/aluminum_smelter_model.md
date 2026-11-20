# Aluminum smelter model

This page sets out what the `AluminumSmelter` unit represents, every symbol and
the model quantity it corresponds to, the equations of each fidelity, the
problem class each produces, the limits of the model, and a worked operating
point you can check by hand. The unit follows Shen et al., "Thermal-Mass
Coupled Modeling and Optimal Scheduling of Aluminum Smelting Loads for Safe
Demand Response Participation", *IEEE Trans. Smart Grid*, 2026,
DOI [10.1109/TSG.2026.3736640](https://doi.org/10.1109/TSG.2026.3736640).
"Paper eq. (n)" below is that paper's numbering. The paper's third model, which
couples the bath to the lining, the side ledge and the alumina inventory, is not
part of the unit yet.

## What the unit represents

A potline of `n_cells` identical aluminum reduction cells in series. The unit
boundary is the electrical connection of the potline plus two material flows:

| Boundary | Direction | Carries | Model name |
|---|---|---|---|
| electrical connection | in | potline power | `power_electrical[t]` (kW) |
| alumina feed | in | alumina to the bath, all cells | `alumina_feed[t]` (kg/h), a `FEED` boundary flow |
| aluminum | out | metal produced, all cells | `aluminum_output[t]` (kg/h), a `PRODUCT` boundary flow |

A Hall-Héroult cell is an electrolyzer, and the unit shares its physics with
{class}`~flexops.unit_models.electrolyzer.Electrolyzer` (see
[the electrolyzer page](electrolyzer_model.md)): Faraday's law sets the metal made
from the charge, and the power is voltage times current. `current_efficiency`
here plays the role of `ElectrochemicalProduct.faradaic_efficiency` there;
"current efficiency" is the term smelting uses. It is a separate unit because
`Electrolyzer` is built around aqueous and gas streams at a fixed
`operating_temperature`, while a smelter has no streams and needs a bath
temperature that evolves in time.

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
fidelity, which the unit does not have yet. A constant energy intensity cannot
express even the bound on the temperature.

### Why there is no status

The Taylor expansion of the power law below has a non-zero intercept,
{math}`-n_c \, r I_N^2` (about -895 kW per cell). `CONTRIBUTING.md` asks that an
affine law be written as {math}`P = a Q + b \cdot status` and that a unit with an
intercept require a status, so that the intercept switches off with the unit.
That rule does not apply here, for two reasons:

- A potline is not switched off in scheduling. Letting a cell freeze is not a
  dispatch decision; it takes weeks to restart.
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
| `linear` (default) | Bath temperature moves with the change in power. Algebraic, no heat loss, no time constant | LP |
| `etp` | One bath node (equivalent thermal parameters) with heat loss through the top, side and bottom, at a fixed bath mass and a fixed ledge | LP |

Both are LPs with the process parameters fixed and the registered relations
unswapped. Fitted or unfixed coefficients can change the class (unfixing a
resistance makes the ETP balance bilinear, for example).

These are the "Linear" and "ETP" baselines of the paper's model comparison. The
paper shows that the Linear model, which ignores heat dissipation, can schedule
the cell into freeze-out.

## Nomenclature

Names in `monospace` are components of the unit. Temperatures are in K in the
model (Pyomo has no offset units); this page quotes them in °C where that reads
better.

| Symbol | Meaning | Units | Type | Model name |
|---|---|---|---|---|
| {math}`\Delta t` | time step | h | time grid | `time_block.dt` |
| {math}`n_c` | cells in the potline | – | config | `n_cells` |
| {math}`I[t]` | cell current in step {math}`t` | kA | decision variable | `current[t]` |
| {math}`I_N` | rated cell current | kA | parameter | `rated_current` |
| {math}`E` | back EMF of the cell voltage | V | parameter | `cell_emf` |
| {math}`r` | ohmic slope, {math}`V = E + r I` | V/kA | parameter | `cell_voltage_slope` |
| {math}`P[t]` | electrical power of the whole potline | kW | derived | `power_electrical[t]` |
| {math}`F`, {math}`z` | Faraday constant, electrons per aluminum atom | C/mol, – | constants | – |
| {math}`M_{Al}`, {math}`M_{Al_2O_3}` | molar masses | kg/mol | constants | – |
| {math}`\eta` | current efficiency | – | parameter | `current_efficiency` |
| {math}`\dot m_{Al}[t]` | aluminum production, whole potline | kg/h | derived | `aluminum_output[t]` |
| {math}`\dot m_{feed}[t]` | alumina fed, whole potline | kg/h | derived | `alumina_feed[t]` |
| {math}`T_E[t]` | bath temperature at the end of step {math}`t` | K | state, bounded | `bath_temperature[t]` |
| {math}`T_E[-1]` | bath temperature before step 0 | K | initial state | `initial_bath_temperature` |
| {math}`m_E` | bath mass in one cell | kg | parameter | `bath_mass` |
| {math}`c_E` | specific heat of the bath | J/(kg K) | parameter | `bath_specific_heat` |
| {math}`m_M c_M` | heat capacity of the aluminum pad | J/K | parameter | `metal_heat_capacity` |
| {math}`C` | heat capacity of the bath node, {math}`m_E c_E + m_M c_M` | J/K | derived | – |
| {math}`\tau` | time over which a change in power acts (`linear`) | h | parameter | `linear_response_time` |
| {math}`P[-1]` | potline power before step 0 (`linear`) | kW | initial state | `initial_power_electrical` |
| {math}`T_{gas}`, {math}`T_{amb}` | gas and ambient temperature (`etp`) | K | parameters | `gas_temperature`, `ambient_temperature` |
| {math}`R_{E\text{-}gas}` | bath to the gas above it (`etp`) | K/W | parameter | `bath_gas_resistance` |
| {math}`R_{E\text{-}ledge}` | bath to the ledge surface (`etp`) | K/W | parameter | `bath_ledge_resistance` |
| {math}`R_{M\text{-}lin}`, {math}`R_{lin\text{-}amb}` | metal to lining, lining to ambient (`etp`) | K/W | parameters | `metal_lining_resistance`, `lining_ambient_resistance` |
| {math}`k_L`, {math}`b_L` | ledge-to-ambient resistance {math}`R_{ledge}(L) = k_L L + b_L` (`etp`) | K/(W m), K/W | parameters | `ledge_resistance_slope`, `ledge_resistance_intercept` |
| {math}`L_0` | ledge thickness, held fixed (`etp`) | m | parameter | `initial_ledge_thickness` |
| {math}`w` | heat absorbed per kg of aluminum made (`etp`) | kWh/kg | parameter | `reaction_heat` |

"Parameter" means a fixed scalar Var, not a `Param`: parameter estimation can
regress the thermal ones from plant data by unfixing them. The rated current,
the initial states and the ambient and gas temperatures are registered as not
regressable. The initial bath temperature (and, for `linear`, the initial power)
are registered as rolling-horizon initial state.

## The reference cell

Every option defaults to the reference cell of the paper's case study, which is
also what you get from `AluminumSmelter()`. The defaults describe **one cell**
(`n_cells=1`, about 2 MW); the paper's potline has 280 of them. Table II rounds
some values (the pad heat capacity, for one), and the defaults below that Table II
does not list are implementation choices of this unit:

| Quantity | Default | Quantity | Default |
|---|---|---|---|
| rated current | 500 kA | bath mass | 9 324 kg |
| current range | 0.7 to 1.1 of rated | bath specific heat | 1 200 J/(kg K) |
| back EMF {math}`E` | 2.16 V | pad heat capacity | 4.4528e7 J/K |
| ohmic slope {math}`r` | 3.58e-3 V/kA | initial bath temperature | 966 °C |
| current efficiency | 0.93 | bath window | 950 to 970 °C |
| rated cell power | 1 975 kW | ambient, gas temperature | 30 °C, 50 °C |

The five thermal resistances of the ETP model are not copied from the paper. They
are computed so that the reference cell's initial state is a steady state, as
the paper's own parameters are. At the rated current the cell loses the
electrical input minus the reaction heat, 945 kW, and it loses it in the shares
55 % through the top, 30 % through the side ledge and 15 % through the bottom.
Each resistance is the temperature drop along its path over its share of the loss
(`flexops.unit_models.metals.correlations.steady_state_resistances`). The side
path uses the liquidus temperature of the reference bath (3.0 wt.% Al₂O₃, 11.0
AlF₃, 6.0 CaF₂, 1.5 LiF, 1.0 MgF₂), 953.67 °C, from the empirical correlation
in the authors' public reference code (see the references). That correlation
has no LiF term: LiF is in the reference composition but enters only the paper's
current-efficiency fit. The 55/30/15 split is a modeling choice, the one in the
authors' reference code, and not a measured value. The results agree with the paper's Table II
to four digits: 1.762e-3, 4.350e-5, 2.017e-3 and 4.585e-3 K/W, and
{math}`b_L` = 2.813e-4 K/W. If you change the rating, the initial temperature or
the ambient, the defaults no longer describe a steady state; call
`steady_state_resistances` for the new cell and pass the results in.

## Equations

### Power and production

The cell voltage is {math}`V = E + r I` (paper eq. (20)), so the cell power is
quadratic in the current. The unit uses the first-order Taylor expansion about
the rated current (paper eqs. (39), (40)), summed over the potline:

```{math}
P[t] = n_c \left( E \, I[t] + 2 r I_N \, I[t] - r I_N^2 \right)
```

This is registered as the relation `power_electrical_relation`, so a fitted
polarization curve can replace it
(see {meth}`~flexops.core.ops_block.OpsBlockData.swap_relation`).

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
to replace with a fitted curve.

Aluminum follows Faraday's law (paper eq. (21)), registered as the relation
`aluminum_output_relation`. The alumina fed is a stoichiometric balance on the
aluminum made, since each mole of alumina yields two moles of aluminum:

```{math}
\dot m_{Al}[t] = n_c \, \frac{M_{Al}}{z F} \, \eta \, I[t]
\qquad
\dot m_{feed}[t] = \dot m_{Al}[t] \, \frac{M_{Al_2O_3}}{2 M_{Al}}
```

Only the first is a closure that may be fitted. The second (`alumina_feed_balance`)
is a conservation law, never registered, so it cannot be swapped, and it follows
whatever relation produces `aluminum_output`. The ETP process heat does the same
(below). The two flows are registered as boundary flows, so a plant sums them
into `total_feed["alumina", t]` and `total_product["aluminum", t]` and
`FlexCosting` can price them. The alumina feed follows the current; it is not a
decision, and cell-level feed control is outside the model.

### Linear fidelity

The paper's Linear model maps the power change to a temperature change with no
heat loss. The unit writes it with a gain that does not depend on the step:

```{math}
T_E[t] - T_E[t-1] = \frac{\tau}{C} \cdot \frac{P[t] - P[t-1]}{n_c},
\qquad P[-1] = P_{N}\, n_c
```

Summed over the steps this is a static map from power to temperature: the
temperature is flat once the power is, and a power cut stays in the bath for as
long as the cut lasts. A given power profile therefore gives the same
temperatures at every time step. {math}`\tau` defaults to one hour and is a
parameter; it is a modeling choice that sets how many kelvin a kilowatt moves the
bath.

### ETP fidelity

One bath node at constant bath mass and ledge. With the thermal conductances
{math}`g_{gas} = 1/R_{E\text{-}gas}`,
{math}`g_{side} = 1/(R_{E\text{-}ledge} + R_{ledge}(L_0))` and
{math}`g_{bot} = 1/(R_{M\text{-}lin} + R_{lin\text{-}amb})`, and the process heat
{math}`Q_{proc} = w \, \dot m_{Al}/n_c`, where {math}`\dot m_{Al}` is `aluminum_output` (paper eqs. (23),
(24)):

```{math}
C \, \frac{T_E[t] - T_E[t-1]}{\Delta t} = \frac{P[t]}{n_c} - g_{gas}(T_E[t] - T_{gas})
 - (g_{side} + g_{bot})(T_E[t] - T_{amb}) - Q_{proc}[t]
```

ETP is discretized by backward Euler: every rate is at the end of the step, so the equation
is linear in {math}`T_E[t]` and stable at any {math}`\Delta t`. The unit writes it
as {math}`T_E[t] - T_E[t-1] = (\Delta t / C) \cdot (\text{flows in kW})` so that
every coefficient is of order 0.01 to 1 (see "Scaling").

The ETP model holds the ledge at {math}`L_0` and the bath mass at its nominal
value. The paper's thermal-mass coupled model releases both.

## Problem class

`flexcore.solvers.classify` returns **LP** for both fidelities with the process
parameters fixed and the registered relations unswapped: every equation is linear
in the variables, and the unit has no binaries. Fitted or unfixed coefficients
(parameter estimation unfixes the resistances) and a nonlinear fitted relation
can change the class. Solve it with HiGHS, SCIP or any other LP solver that
`get_solver` finds.

## Time step

The unit accepts any `time_step`. ETP uses backward Euler, which has no
coefficient that is a decay factor and can change sign, so it is stable at any
step; what changes with the step is accuracy. `linear` is a direct map from the
change in power to the change in temperature, with no time integration, so it
does not depend on the step at all. The ETP bath of the reference cell relaxes slowly, with a
time constant {math}`C / (g_{gas} + g_{side} + g_{bot})` of about 15 h, so backward
Euler at one hour is already close. The same current profile at 5 min, 15 min and 1 h gives the same
energy, aluminum and alumina exactly, and final states that agree within the
discretization error
(`test_same_profile_gives_the_same_totals_at_every_time_step`):

| Fidelity | quantity | 1 h | 15 min | 5 min |
|---|---|---|---|---|
| both | energy over 8 h (kWh per cell) | 15 484.3 | 15 484.3 | 15 484.3 |
| both | aluminum over 8 h (kg per cell) | 1 231.1 | 1 231.1 | 1 231.1 |
| `linear` | final bath temperature (°C) | 966.000 | 966.000 | 966.000 |
| `etp` | final bath temperature (°C) | 956.497 | 956.334 | 956.297 |

The profile is 500, 500, 485, 480, 480, 495, 505, 500 kA, held within each hour.
The ETP error against the 5 min result is 0.20 K at one hour and 0.04 K at 15 min.

## Scaling

Written as {math}`C \, \Delta T = \Delta t \cdot (\text{flows in W})` the ETP
balance has a coefficient of 5.6e7 next to ones of 3e-3, and HiGHS can then
declare an optimum that fails its own unscaled feasibility check. The unit
therefore writes the balance as the state change equal to
{math}`\Delta t / C` times flows in kW. Any further heat balance added to the unit
should do the same.

## Assumptions and limits

- **Representative cell.** All cells are identical and share the current;
  dispersion in parameters and states between cells is not represented. The paper
  notes that such dispersion affects the safety margin, so a schedule for a real
  line should keep one.
- **Valid operating window.** Current 0.7 to 1.1 times rated (350 to 550 kA);
  bath temperature 950 to 970 °C. These are Var bounds, not a certificate of
  safety (see "What the unit represents"). The Taylor expansion of the power law
  is validated only over the current range, where its error is 6.74 % at 350 kA,
  the largest, and 0.39 % at 550 kA (paper Table VII reports 6.743 % for the
  same range). The build rejects a range where the law is not positive, which is
  a lower limit on the power, not a statement of accuracy.
- **No ledge buffering (`etp`).** The ledge is fixed, so its latent heat does not
  buffer the bath temperature. The paper finds that, under a load reduction, the
  bath reaches the lower limit later with the ledge than without it, so ETP
  predicts the cooling faster than the thermal-mass coupled model does. The
  Linear model has no heat loss at all, and in the paper's case studies it
  schedules the cell into freeze-out.
- **Neglected phenomena.** Bath composition and alumina concentration are not
  tracked, additions are neglected, alumina dissolves instantly, there is no
  spatial structure and no anode effect. Ambient and gas temperatures are
  constants. The current efficiency is a constant.
- **No limit on the rate of change.** The current can change from any value in
  its range to any other between steps. Industrial practice limits it: add
  that with `add_ramp_rate` (`flexops.logic`), or with a rule on the plant.
- **Rated operation is a steady state of the ETP defaults only.** A cell held at
  its rated current keeps its initial bath temperature at the default
  parameters. With a different rating or initial temperature it does not,
  unless the resistances are recomputed (see "The reference cell").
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
| aluminum | {math}`475 \cdot 0.93 \cdot 0.02698 \cdot 3600 \cdot 1000 / (3 \cdot 96485)` | `aluminum_output` = **148.23 kg/h** |
| process heat | {math}`6.6 \text{ kWh/kg} \times 148.23 \text{ kg/h}` | 978.3 kW |
| heat capacity | {math}`9324 \cdot 1200 + 4.4528 \times 10^7` | 55.717 MJ/K, {math}`\Delta t / C` = 0.06461 K/kW |
| conductances | top 0.5675, side 0.3029, bottom 0.1515 | {math}`G` = 1.0219 kW/K |
| bath temperature | {math}`T_E[0] = \dfrac{966 + 0.06461\,(1831.5 - 978.3 + \sum g_i T_i)}{1 + 0.06461 \cdot 1.0219}` | `bath_temperature[0]` = **960.423 °C** |

where {math}`\sum g_i T_i` = 0.5675 · 50 + (0.3029 + 0.1515) · 30 = 42.0 kW, the
loss terms written in °C. The 5 % cut in power cools the bath by 5.6 K in the first
hour. At the rated current the heat balance of the initial state is 1975 kW
input, 1030 kW process heat and 945 kW of losses.

## Reading a solved schedule

Every symbol of the nomenclature table is available at each time point of a
solved model. These are the views that answer the usual questions:

| Question | Plot against time | Model names |
|---|---|---|
| When does the potline run hard, and when is it cut? | current next to the energy price | `current[t]`, tariff |
| What does it cost? | potline power | `power_electrical[t]` (sent to costing) |
| Is the bath inside the model's temperature bounds? | bath temperature against its bounds | `bath_temperature[t]` and its bounds |
| How much metal is made, and how much alumina does it take? | production against rated | `aluminum_output[t]`, `alumina_feed[t]` |

A schedule that rides a bound in the model can leave it in the real cell, because
the model is an approximation, and a bath inside the bounds can still be below its
liquidus. Treat the bath-temperature bounds as the model's limits, not a
guarantee, and keep a margin if the schedule will be used on a real line.

## References

- Shen et al., *IEEE Trans. Smart Grid*, 2026, DOI 10.1109/TSG.2026.3736640:
  cell voltage and Faraday's law, eqs. (20), (21); bath energy balance,
  eqs. (23) to (25); power Taylor expansion, eqs. (39), (40); the Linear and ETP
  baselines of the model comparison; case-study parameters, Table II; the
  approximation audit, Table VII.
- The liquidus correlation in `flexops.unit_models.metals.correlations`, used to
  set the default side-ledge resistance, is the expression in
  [`matlab/Setup_base.m`](https://github.com/ruikelyu/thermal-mass-coupled-aluminum-smelting/blob/v1.1.0/matlab/Setup_base.m)
  (lines 222 to 226) of the public reproduction repository
  `ruikelyu/thermal-mass-coupled-aluminum-smelting`, tag `v1.1.0`. It has no LiF
  term. No other source is cited for it.
- `docs/explanation/time_and_dynamics.md`, for the backward-Euler convention.
