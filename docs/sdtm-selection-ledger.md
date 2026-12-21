# SDTM-1's selection ledger

Every number SDTM-1 quotes up to the baseline in `docs/sdtm1-baseline.json` is a **validation** number.
The mission-family folds that report it also chose the form it reports it for, and a held-out family
still saw the storms and the driver history of the families that fitted it, because the missions overlap
in time. There is no test number yet. This ledger says what was chosen on what, so that a later test can
be read for what it is. `tools/check-sdtm-freeze.py` fails on a change to the field, the form or the data
that does not come with a new row here and a new baseline.

A row is a choice of form or of what ships. A parameter fitted inside each fold is not a choice, and the
ledger says so where a scan could have made it one.

| # | Choice | Section, commit | Read on | Rejected on the same data | What it quotes |
|---|---|---|---|---|---|
| 1 | Folds by mission family, the eight satellites in five families | §10.21, `16fb332` | The twins: GRACE A/B and Swarm A/C fly the same orbit, so holding out one scores its twin. No error was read to choose this | Folds by satellite | The bar: 25.5 % pooled |
| 2 | USGS `Dst` does not drive the storm kernel | `08cedc3` | Family folds, the corpus storms | `Dst`-driven kernel | Refuted, nothing ships |
| 3 | Heating with nitric-oxide cooling as the storm state | §10.24, §10.25, `6f160b9`, `98c9739` | Family folds, both thinning phases, the 630 storm comparisons. The sign was read on §10.22's per-phase O/C first | The two-constant kernel | 23.1 % pooled; 22.4 % on the rows NRLMSISE-00 answers since its refusal (2026-11-25, §10.24) |
| 4 | The daily flux excess saturates as `D tanh(d/D)`, `D` fitted in each fold | §10.26, `f5d2437` | Family folds. A scan of fixed `D` kept improving, so `D` was left free to keep the scan from choosing it. The *form* was still chosen here | Linear; fixed `D` = 1, 0.5, 0.35, 0.25 | 21.5 % pooled |
| 5 | The storm drive gains `(F10.7a/150)^κ` inside `a`, with a linear `s` (`storm-log1-lin`) | §10.27, §10.28, `3432ce6`, `9cf925d` | Family folds, both phases, the 630 and the 16 comparisons | `lean`, `storm-log1-geo`; `+ a·f`, `× exp(κf)`, `D·exp(κf)`, the power gain without linear `s`; a fitted knee, `[a, a²]`, a capped cooling; row weights 5 and 20 | 20.8 % pooled, 23.9 % at `Ap ≥ 50`, 357 peaks within ±25 % |
| 6 | The 3-hourly `ap` stays the default drive, `ap60` is measured and not shipped | §10.30, `20b9cfc`, D-26 | Family folds and storms, then what a forecast can supply | `mix`, `fast`, `ap60` | 0.635 → 0.707 at the largest storms |
| 7 | An opt-in solar-wind field: half the drive from the wind, the share fitted | §10.31, §10.32, `3c70317`, `e06f607`, D-27 | The same folds and storms. Four drives were fitted there: the share from one start, fixed at 1, fixed at ½, and from two starts. The optimiser's start was chosen by the training cost | `s = 1`, and shipping it as the default | 20.45 % pooled, 0.941 at the largest storms |
| 8 | Inside the envelope SDTM-1, outside NRLMSISE-00 | §10.28, §10.29, `3dbad7b`, D-5′ | Family folds, by flux and storm bin | NRLMSISE-00 everywhere | 20.8 % against 50.1 %; against 45.7 % since NRLMSISE-00's refusal (2026-11-25, §10.28) |

**What the table adds up to.** At least 25 forms were read on one set of five folds, and the number in the
last column is each time the best of what was tried at that step. Each row was a real gain and the steps
are not independent of what went before, so no correction has been applied to them; the honest statement
is that the optimism is unmeasured until out-of-time and leave-one-storm-out folds exist (`plans/17` Ф30.B).

**Known leaks in the baseline, kept as they are.** The `CouplingMap` of row 7 is a quantile table built over
the whole span, so each fold's map saw later storms. The scales and `DensityUncertainty` cells are also
built over the whole span. These stay in the frozen field; the harness rebuilds them inside each fold.

**Read but not chosen on.** §10.33's storm phases and §10.34's named storms chose nothing, so they are not
rows. They have been seen, though: a later change designed on them is selected on them and enters here. The
same holds for §10.36, which runs the frozen field and chooses nothing either.

## After the baseline

Each change to the form, the coefficients, the corpus or a driver after 2026-11-01 adds a row and a new
baseline. It names the harness split that decided it, and that split is then no longer a test for that row.

| # | Choice | Commit | Decided on | Rejected | What it quotes |
|---|---|---|---|---|---|
| 9 | In a decay, SDTM-1 is read from its 120 km boundary up to its fitted upper limit (`lifetime_drivers::decay_envelope`), NRLMSISE-00 outside; the density at a point keeps row 8 | the Ф23.F commit, `docs/verification.md` §10.37 | The lifetime campaign's calibration part: the earlier 60 % of launches, 165 objects at leads of 7–90 days and 53 at 365–1095 days, paired by launch. **The hypothesis was formed on a pre-fetch `score` whose objects included some of the later test part.** No harness split is involved: the density field is unchanged | NRLMSISE-00 below 225 km, the shipped recommendation (mean \|ln T/T_true\| +0.022 [+0.010, +0.035] worse); the field read up to 3 000 km (no gain at ≤ 90 days, +0.015 [−0.006, +0.037] at 365–1095); no flux limit (+0.004 [0.000, +0.009]); the centred flux mean (+0.006 [−0.002, +0.015], and it needs 40 days of the future) | §10.37's test part, opened once after this row |
| 10 | R1: the nitric oxide's time is `τ_NO (F̄81/150)^-kn`, with `kn` = ln 3.5 / ln(200/70) held at Wang et al.'s ratio, and each 3-hour interval is taken in two frozen steps (`nitric_flux_wang_k2`). The solar-wind field keeps the baseline's form; its re-emit reproduced every number and both fixtures bit for bit | the Ф30.Q commit, §10.65 | Ф30.P's batch rule (ledger R3, R5, R6), written before the batch was fitted, on the five family folds, the eleven storm-out folds and `frozen-2020` (§10.63). Those splits are no longer a test for this row; A9's B1′–B6 are | The other ten forms of R4's batch, by §10.63's two clauses; among them `flux_memory_k2` (storm folds, storm level, upper end +0.09) and `nitric_wang_memory_k2` (against R1, upper end +0.14) | −0.06 [−0.06, −0.05] points of MAPE on the family folds and −0.45 [−0.83, −0.04] on the storm folds against the baseline (§10.63); held out by family 20.8 % pooled as before, 23.3 % at `Ap` ≥ 50 against 23.9 % (§10.65) |
| 11 | D-36: a continuous σ, ln σ linear in eleven terms of flux, storm, altitude, latitude and local time, fitted on the held-out residuals, ships opt-in beside the six cells as `coefficients::UNCERTAINTY_CONTINUOUS`; the six cells stay the default | the Ф30.Q commit, §10.65 | The family folds, by `tools/uncertainty-scores.py` (§10.50). Refitted on R1's held-out residuals at the emit | Shipping it as the default: short of the coverage target (§10.50); the other rivals of `METHODS` | On R1's family folds, log score −0.0194 [−0.0272, −0.0110] and CRPS ×100 −0.060 [−0.082, −0.038] against `bins6`; worst family 78.1 % in regime 4 (§10.65) |

## Every form the harness has read

The harness reads a form only by its name. `tools/evaluate-sdtm.py run --field` takes a key of its `FIELDS`
and nothing else, and `tools/uncertainty-scores.py` scores the methods of its `METHODS`. These two registries
are the harness's log of forms: a form scored on the harness's folds is a key in one of them. No key has left
`FIELDS` since the harness began on 2026-11-01 (its git history, read 2026-12-05). The run directories under
`data/validation/sdtm-eval/` hold one directory per key that was run; they are not committed.
`tools/check-sdtm-ledger.py` (in `just gates`) holds the table below to the registries. A key with no row, a
row with no key, or a count in the next line that differs from the rows makes it red. Where the run
directories are on disk, each one must name a key.

**61 forms in the harness's registries, 53 of them read since 2026-11-11.** Before 2026-11-11 the harness read
eight forms. Six are rows 3–7 above or their limits, read again by §10.36. `centred` is §10.36's window of the
flux, which row 9 also rejects, and `bins6` is the shipped uncertainty. Since then it has read 42 fields of the
density and 11 rival uncertainties. Two ablation rungs, `two_constant` and `nitric`, restate the two sides of row 3.
The harness read them on the eleven storm-out folds as well, which row 3 never had, so they count again here. The
table adds to rows 1–8's "at least 25", and so the paper's statement of the forks is at least 25 + 53 = 78 forms
read on the same five families. Eleven of them are Ф23.AA's batch (R4), first read on 2026-12-06 (§10.63); until
then the statement was 25 + 23 = 48. Three more are Ф23.AD's batch (R10), first read on 2026-12-20 (§10.69);
until then it was 25 + 35 = 60. Seven more are R2 W3's six interval candidates and its reference row (R11),
first read on 2026-12-21 (§10.70); until then it was 25 + 38 = 63. Two more are R2 W2's batch (R12), first
read on 2026-12-21 (§10.71); until then it was 25 + 45 = 70. Three more are R2 W4's batch (R13), first read on
2026-12-21 (§10.72); until then it was 25 + 47 = 72. Three more are R2 W5's batch (R14), first read on
2026-12-21 (§10.73); until then it was 25 + 50 = 75.

| form | registry | first read | where | read on | what it chose |
|---|---|---|---|---|---|
| `default` | `evaluate-sdtm.py` | 2026-11-01 | §10.36, `8ffefba` | every kind | The baseline (rows 1–8) |
| `solar_wind` | `evaluate-sdtm.py` | 2026-11-01 | §10.36, §10.44, `8ffefba` | family, frozen, storm | Row 7: opt-in, not the default |
| `ap60` | `evaluate-sdtm.py` | 2026-11-01 | §10.36, §10.52, `a79939e` | family | Row 6: measured, not shipped |
| `no_gain` | `evaluate-sdtm.py` | 2026-11-01 | §10.36, §10.44, `a79939e` | family, storm | Nothing: the shipped form without row 5's gain |
| `no_saturation` | `evaluate-sdtm.py` | 2026-11-01 | §10.36, `a79939e` | family | Nothing: without row 4's saturation |
| `no_cooling` | `evaluate-sdtm.py` | 2026-11-01 | §10.36, `a79939e` | family | Nothing: without row 3's cooling |
| `centred` | `evaluate-sdtm.py` | 2026-11-03 | §10.36, `fc4a9ab` | family, origin | Nothing: the trailing mean stays, as the centred one needs 40 days of the future |
| `bins6` | `uncertainty-scores.py` | 2026-09-14 | §10.32, §10.50, `5e3d333` | family | The shipped six cells |
| `bates` | `evaluate-sdtm.py` | 2026-11-11 | §10.44, `19e9a1f` | family, storm | Nothing: an ablation rung, the shipped form in a limit |
| `harmonics` | `evaluate-sdtm.py` | 2026-11-11 | §10.44, `19e9a1f` | family, storm | Nothing: an ablation rung |
| `instant` | `evaluate-sdtm.py` | 2026-11-11 | §10.44, `19e9a1f` | family, storm | Nothing: an ablation rung |
| `first_order` | `evaluate-sdtm.py` | 2026-11-11 | §10.44, `19e9a1f` | family, storm | Nothing: an ablation rung |
| `two_constant` | `evaluate-sdtm.py` | 2026-11-11 | §10.44, `19e9a1f` | family, storm | Confirms row 3: the kernel's second constant buys nothing |
| `nitric` | `evaluate-sdtm.py` | 2026-11-11 | §10.44, `19e9a1f` | family, storm | Confirms row 3: cooling gains in every column |
| `no_scales` | `evaluate-sdtm.py` | 2026-11-11 | §10.45, `17a2c06` | family | The satellite scales stay |
| `gc_v02` | `evaluate-sdtm.py` | 2026-11-11 | §10.45, `e360d2a` | family | GRACE-FO C stays on v02c |
| `composition` | `evaluate-sdtm.py` | 2026-11-11 | §10.46, `17a2c06` | family, storm, storm protocol | Out: unstable, biases the large storms |
| `delta` | `evaluate-sdtm.py` | 2026-11-11 | §10.46, `17a2c06` | family | Out: δ fits to 0 |
| `linear` | `evaluate-sdtm.py` | 2026-11-11 | §10.46, `17a2c06` | family | Out: +3.07 in main and recovery |
| `nitric_flux` | `evaluate-sdtm.py` | 2026-11-11 | §10.46, `e04f328` | family, storm, storm protocol | Out: `kn` at its bound |
| `nitric_flux_wang` | `evaluate-sdtm.py` | 2026-11-11 | §10.46, `e1a9ef4` | family, storm, storm protocol | A candidate of Ф23.AA's batch (D-35), in two sub-steps as `nitric_flux_wang_k2` (R4) |
| `flux_memory` | `evaluate-sdtm.py` | 2026-11-11 | §10.48, `04ad815` | family, storm | A candidate of Ф23.AA's batch, in two sub-steps as `flux_memory_k2` (R4) |
| `flux_memory_fit` | `evaluate-sdtm.py` | 2026-11-11 | §10.48, `04ad815` | family, storm | Nothing: its interval spans 0 |
| `degree3` | `evaluate-sdtm.py` | 2026-11-12 | §10.49, `0b3ffac` | family | Fails the contrast rule written before its folds ran |
| `boundary_latitude` | `evaluate-sdtm.py` | 2026-11-12 | §10.49, `0b3ffac` | family | Fails the contrast rule written before its folds ran |
| `flux_latitude` | `evaluate-sdtm.py` | 2026-11-12 | §10.49, `0b3ffac` | family | Nothing: read after the data, descriptive |
| `flux_boundary_latitude` | `evaluate-sdtm.py` | 2026-11-12 | §10.49, `0b3ffac` | family, storm | Read after the data: it goes to the blind test as B5, and becomes a choice here only if B5 holds |
| `no_swarm` | `evaluate-sdtm.py` | 2026-11-12 | §10.49, `0b3ffac` | family | Read after the data: Swarm stays in training |
| `continuous` | `uncertainty-scores.py` | 2026-11-12 | §10.50, `9c77a80` | family | The better forecast by log score and CRPS, short of the target; Ф30.Q ships it opt-in (D-36), so it is chosen on these folds |
| `conformal_bins` | `uncertainty-scores.py` | 2026-11-12 | §10.50, `9c77a80` | family | Nothing: buys nothing |
| `conformal_continuous` | `uncertainty-scores.py` | 2026-11-12 | §10.50, `9c77a80` | family | Nothing: buys nothing |
| `nitric_flux_wang_k2` | `evaluate-sdtm.py` | 2026-12-06 | §10.63 | family, storm, storm protocol, spheres | Selected by the batch rule among m = 11 (B7); its confirmation is a blind row; Ф30.Q ports it |
| `flux_memory_k2` | `evaluate-sdtm.py` | 2026-12-06 | §10.63 | family, storm, storm protocol, spheres | Nothing: fails (1) against `default` (B3) |
| `nitric_wang_memory_k2` | `evaluate-sdtm.py` | 2026-12-06 | §10.63 | family, storm, storm protocol, spheres | Nothing: passes against `default`, fails (1) against the two forms it nests (B6) |
| `excess_two_scales` | `evaluate-sdtm.py` | 2026-12-06 | §10.63 | family, storm, storm protocol, spheres | Nothing: fails (1) (B3) |
| `storm_kelvin` | `evaluate-sdtm.py` | 2026-12-06 | §10.63 | family, storm, storm protocol, spheres | Nothing: fails (1) (B3) |
| `storm_kelvin_weimer` | `evaluate-sdtm.py` | 2026-12-06 | §10.63 | family, storm, storm protocol, spheres | Nothing: fails (1) and (2) (B3, B4) |
| `season_flux` | `evaluate-sdtm.py` | 2026-12-06 | §10.63 | family, storm, storm protocol, spheres | Nothing: fails (1) and (2) (B3, B4) |
| `sigma_flux` | `evaluate-sdtm.py` | 2026-12-06 | §10.63 | family, storm, storm protocol, spheres | Nothing: fails (1) and (2) (B3, B4) |
| `level_reference` | `evaluate-sdtm.py` | 2026-12-06 | §10.63 | family, storm, storm protocol, spheres | Nothing: fails (1) (B3); fits nothing, reads `default`'s folds |
| `goce_zero` | `evaluate-sdtm.py` | 2026-12-06 | §10.63 | family, storm, storm protocol, spheres | Nothing: fails (1) (B3) |
| `lyman_alpha` | `evaluate-sdtm.py` | 2026-12-06 | §10.63 | family, storm, storm protocol, spheres | Nothing: fails (1) and (2) (B3, B4); Ф23.AF's target not met |
| `location` | `uncertainty-scores.py` | 2026-12-12 | §10.67 | family | Nothing: R9 reads scale-led for R1 and the solar-wind field; the form buys nothing |
| `r1_oxygen_quiet` | `evaluate-sdtm.py` | 2026-12-20 | §10.69 | family, storm, frozen, storm protocol | Ф23.AD's batch (R10), m = 3: fails clause (1) against R1, does not enter; nothing selected (§10.69) |
| `r1_oxygen_depletion` | `evaluate-sdtm.py` | 2026-12-20 | §10.69 | family, storm, frozen, storm protocol | Ф23.AD's batch (R10), m = 3: fails clause (1) against R1, does not enter; nothing selected (§10.69) |
| `r1_oxygen_two_part` | `evaluate-sdtm.py` | 2026-12-20 | §10.69 | family, storm, frozen, storm protocol | Ф23.AD's batch (R10), m = 3: fails clause (1) against R1, does not enter; nothing selected (§10.69) |
| `bins6_q95` | `uncertainty-scores.py` | 2026-12-21 | §10.70 | family | R11's reference row: meets the target (V5); by V8 a statement in `docs/limitations.md`, no code |
| `tolerance_cells_90` | `uncertainty-scores.py` | 2026-12-21 | §10.70 | family | R2 W3's batch (R11), m = 6: meets the target, fails the price against `bins6_q95` (V7); not admitted, nothing selected |
| `tolerance_cells_95` | `uncertainty-scores.py` | 2026-12-21 | §10.70 | family | R2 W3's batch (R11), m = 6: meets the target, fails the price against `bins6_q95` (V7); not admitted, nothing selected |
| `tolerance_cells_99` | `uncertainty-scores.py` | 2026-12-21 | §10.70 | family | R2 W3's batch (R11), m = 6: meets the target, fails the price against `bins6_q95` (V7); not admitted, nothing selected |
| `tolerance_continuous_90` | `uncertainty-scores.py` | 2026-12-21 | §10.70 | family | R2 W3's batch (R11), m = 6: meets the target, fails the price against `bins6_q95` (V7); not admitted, nothing selected |
| `tolerance_continuous_95` | `uncertainty-scores.py` | 2026-12-21 | §10.70 | family | R2 W3's batch (R11), m = 6: meets the target, fails the price against `bins6_q95` (V7); not admitted, nothing selected |
| `tolerance_continuous_99` | `uncertainty-scores.py` | 2026-12-21 | §10.70 | family | R2 W3's batch (R11), m = 6: meets the target, fails the price against `bins6_q95` (V7); not admitted, nothing selected |
| `r1_boundary_free` | `evaluate-sdtm.py` | 2026-12-21 | §10.71 | family, storm, frozen, storm protocol, lifetimes | R2 W2's batch (R12), m = 2: fails G and L against R1 and against `r1_goce_zero`, does not enter; nothing selected (§10.71) |
| `r1_goce_zero` | `evaluate-sdtm.py` | 2026-12-21 | §10.71 | family, storm, frozen, storm protocol, lifetimes | R2 W2's batch (R12), m = 2: fails G and L against R1, does not enter; nothing selected (§10.71) |
| `r1_helium` | `evaluate-sdtm.py` | 2026-12-21 | §10.72 | family, storm, frozen, storm protocol | R2 W4's batch (R13), m = 3: fails D against R1 and `r1_boundary_free`, and A (`σ₀` at its bound in all 17 fits); does not enter; nothing selected (§10.72) |
| `r1_sigma_temperature` | `evaluate-sdtm.py` | 2026-12-21 | §10.72 | family, storm, frozen, storm protocol | R2 W4's batch (R13), m = 3: fails G against R1 and `r1_boundary_free`, B4 and A; does not enter; nothing selected (§10.72) |
| `r1_helium_sigma` | `evaluate-sdtm.py` | 2026-12-21 | §10.72 | family, storm, frozen, storm protocol | R2 W4's batch (R13), m = 3: fails D against R1, `r1_boundary_free` and `r1_sigma_temperature`, G against `r1_helium`, B4 and A; does not enter; nothing selected (§10.72) |
| `r1_gradient` | `evaluate-sdtm.py` | 2026-12-21 | §10.73 | family, storm, frozen, storm protocol | R2 W5's batch (R14), m = 3: fails G against R1 and `r1_boundary_free`; passes A and B4's peak ratio; does not enter; nothing selected (§10.73) |
| `r1_gradient_composition` | `evaluate-sdtm.py` | 2026-12-21 | §10.73 | family, storm, frozen, storm protocol | R2 W5's batch (R14), m = 3: fails D against R1, `r1_boundary_free` and `r1_gradient`, A (`c_O` at −1 in 15 fits) and B4; does not enter; nothing selected (§10.73) |
| `r1_gradient_composition_helium` | `evaluate-sdtm.py` | 2026-12-21 | §10.73 | family, storm, frozen, storm protocol | R2 W5's batch (R14), m = 3: fails D against R1, `r1_boundary_free`, `r1_gradient_composition` and `r1_gradient`, A (`c_O` at −1 in 15 fits) and B4; does not enter; nothing selected (§10.73) |

**Read on the folds, but not a form.** `default-legacy` is the shipped form under the fit tool's penalty, a
reproduction of rows 1–8 (§10.36). §10.47's thinnings fit the shipped form on every 5th and every 15th row; the
training grid changes and the form does not, and the 2 h grid stays. §10.51 scores `default` on another
benchmark's cases; §10.52 reads `ap60` again; §10.53 reruns `frozen-2020`. §10.54 compares two Jacobians of an
orbit fit, by a rule fixed before its run, on no harness fold. §10.55–§10.58 score the shipped field or
`frozen-2020`. §10.59, §10.60 and §10.61 read `default`'s and `frozen-2020`'s held-out residuals and choose
nothing; §10.61 is read by row R2. They have been seen, though. Ф23.AE's season rival and Ф23.AB's profile
rivals were designed on §10.59 and §10.60, so the folds that judge them are not a test for them.

## Registered before the read

Rule 24 of `plans/18`: a rule that decides between rival forms, or decides what a statistic may be used for,
is written here before the numbers it reads exist. Each row below entered in a commit of its own, before any
run that computes its statistic; that commit's place in the history is the proof of the order. A row is
printed whatever it shows, and it is never edited after its read: its outcome goes to the section it names.

| # | Ticket | Hypothesis | Statistic, and where it is read | Predicate | Read in |
|---|---|---|---|---|---|
| R1 | Ф23.AB | §10.55's post-hoc lead is a profile error: at F10.7a ≥ 153 SDTM-1's own mean `ln(B_below/B_above)` is +0.063 [+0.015, +0.110] on 24 objects, the field too thin below 225 km at high flux. A profile rival that fixes it moves that ratio toward zero | `tools/lifetime-campaign.py halves`' SDTM-1 ratio `ln(B_below/B_above)`, read on the same 24 objects (the rows of `halves.tsv` whose `f107a_split` is at or above the median of its 48, printed 153), once under the frozen baseline and once under the winning profile rival, each through the field file of Ф30.O's lifetime kind (the shipped field written by `lifetime_campaign --write-field`, the rival as `evaluate-sdtm.py export` writes it). Paired by object; 95 % percentile interval from 4 000 draws over objects, §10.55's bootstrap | The lead falls toward zero when the paired difference rival minus baseline has a 95 % interval below zero, and the rival's own mean is above −0.063, so that it has not crossed to the other side by more than the lead it removes. "The winning rival" is the profile rival of Ф23.AB step 2 that enters by Ф30.P's rule; if none enters, the row is printed for each of the three rivals and decides nothing. `halves` reads no field file today: the step that runs this row gives it the `--field` of the lifetime kind first, and shows the baseline through the file equal to the compiled-in run | Ф23.AB step 2, `docs/verification.md` |
| R2 | Ф23.AH | The drag-weighted statistic `J` tracks the propagated arcs: the first-order drift `δs(T) = −(3/2) n ∫₀ᵀ (T − τ) ȧ₀(τ) ε̃(τ) dτ` (`derivations/drag_weighted_drift.mac`), taken on the harness residuals with no propagation, orders §10.57's arcs as their propagation does. If it does, `J` can score satellites and years that have no propagated arc, GOCE and low CHAMP included | **Arcs:** the 149 of §10.57's calibrated table, by `tools/orbit-pilot.py`'s rules (40 GRACE-FO C, 34 Swarm A, 40 Swarm B, 35 Swarm C). An arc enters when the field's scored rows hold at least 9 in its fit span `[t_e − 24 h, t_e)` and at least 27 in `[t_e, t_e + 72 h]`, with no gap above 6 h; GRACE-FO C, Swarm A and Swarm C of 2020-01-01 have their fit span in 2019, before the field's cut, and leave, so 146 are read. **Propagated error `s`:** `along_m` of `sdtm`, mode `observed`, 72 h, in `results.tsv` (predicted minus true, positive ahead). The observed mode, because the harness residuals read the measured indices as it does; the forecast mode adds the held indices' error, which `J` cannot see. **`J`:** `r` the residual of `default/frozen-2020.npz`, the field the pilot propagated; `ε = eʳ − 1`; `ε̃ = ε − ε̄`, `ε̄` the mean of `ε` over the fit-span rows, the level a fitted drag scale absorbs; `ȧ₀ = −B ρ_measured √(μ a)` with `B` = 0.004 m²/kg (the pilot's nominal `C_d A/m`), `a` = 6 378 137 m plus the row's altitude, `μ` = 3.986004418e14 m³/s² (WGS 84); `n = √(μ/ā³)`, `ā` the mean `a` over the prediction rows; `J = −(3/2) n Σᵢ (T − τᵢ) ȧ₀,ᵢ ε̃ᵢ wᵢ` over the prediction rows, `T` = 72 h, `wᵢ` the length of the part of `[0, T]` nearer to `τᵢ` than to any other row. **Statistic:** Spearman's rank correlation of `J` with `s` over the arcs; 95 % percentile interval from 4 000 draws of epochs, the arcs of one epoch drawn together (§10.57's cluster), seed 20261205 | `J` tracks the propagated arcs when the interval's lower end is above **0.5**. Why 0.5 and the lower end: the ledger decides on the far end of a 95 % cluster interval, never on a point (rule 13: a sampled estimate never accepts); and `J` is to stand in for the propagation as a printed row of Ф30.P's rule, so a correlation merely clear of zero would not let it rank arcs as the propagation does. 0.5 is the conventional edge of a large association (Cohen's `r` = 0.5). If it holds, `J` at 72 h is computed on the family folds' residuals (`default`) for every satellite and year, on arcs at 00:00 UTC every 14 days from 2000-01-01 under the same row rule, and printed as the median `\|J\|` by satellite and year with its interval over epochs. If it fails, `J` scores nothing and the row says so. Description only, deciding nothing: `\|J\|` against `\|s\|`, the forecast mode, each satellite, Pearson's `r` | Ф23.AH, `docs/verification.md` |
| R3 | Ф30.P, for Ф23.AA | Ф23.AA's batch holds a form that is better than the frozen baseline on held-out data. The rule chooses among the batch's m candidates: it is a selection, not a test. The folds chose the winner, so its numbers stay validation numbers; its confirmation is a blind row (`docs/sdtm1-blind-protocol.md` A5), not a fold | The printed numbers that "The batch rule" below names, and no other: `tools/cluster-intervals.py`'s paired differences on two fold sets at two levels; the peak ratio at first-peak `ap` ≥ 300; the `C_d` each sphere arm needs. `tools/batch-rule.py` reads them | Clauses B1–B7 of "The batch rule" below | Ф23.AA, `docs/verification.md` |
| R4 | Ф23.AA | B1's list: the batch of Ф23.AA is the eleven candidates of "Ф23.AA's batch" below, each a key of `tools/evaluate-sdtm.py`'s `FIELDS`, with the nesting that table fixes. m = 11 | Every number B2–B4 name, for each of the eleven, as R3 reads them; and, deciding nothing, the rows the table names as printed | B1–B7 of R3, on this list and this nesting, with nothing added | Ф23.AA, `docs/verification.md` |
| R5 | Ф23.AA, for B4 | How B4's two baseline intervals are drawn, and the candidate value each is read against. Written before any fit of R4's batch, as B4 asks | See "B4's two quantities, drawn (row R5)" below | B4 as written, on these numbers | Ф23.AA, `docs/verification.md` |
| R6 | Ф23.AA, for B4 and R1 | The fields of R4's batch and the baseline are read in the sphere and lifetime arms on drivers built one way, so that a difference between two fields is the fields' and not their histories'. Written before any fit of R4's batch, on the user's decision of 2026-12-06 | See "The storm state's history in the arms (row R6)" below | Every field those arms read for B4 and R1, `default` included, runs its storm state once over the whole feed | Ф23.AA, `docs/verification.md` |
| R7 | Ф23.N, for Ф30.Q | The solar-wind field's coupling map holds its last knot's `ap60` above the sample (§10.31). A saturating tail above the last knot lifts the largest storms where the drive outruns the sample (Love et al. 2026) and shrinks the field's February 2022 overshoot (§10.34). Written on 2026-12-07, before any fit with the tail | See "The coupling map's tail (row R7)" below | The tail ships with the solar-wind field's re-emit when (i) and (ii) are not larger with it than without and (iii) is smaller with it on each of the four satellites. Otherwise the field is re-emitted without it | Ф23.N, Ф30.Q, `docs/verification.md` |
| R8 | Ф23.AC | The post-storm change of the density is a change of the exospheric temperature: two satellites at two heights see log changes in the ratio SDTM-1's profile gives for one change of `T∞` (F127: Halloween 2003 fits it, May 2024 does not) | The height ratio `R = Δ_upper/Δ_lower` of orbit-mean log densities, P4 against P1 of §10.14's storms, CHAMP with GRACE and Swarm A/C with Swarm B, with its Fieller 95 % interval; `tools/post-storm-anatomy.py`, by C1–C9 of `docs/verification.md` §10.66 | A decisive change is thermal when the interval meets the band of a pure temperature change over the storm's temperature bracket (C7, C8, C10). The share of thermal drops, with its Clopper–Pearson 95 % interval, per pairing and pooled (C11), is printed whatever it shows. It chooses no form: it routes the remedy as evidence (C12, C13) | Ф23.AC, `docs/verification.md` §10.66 |
| R9 | Ф23.AG | F76's shortfall of the 90 % interval in the worst family per cell is a location (a satellite's level off the reference a new satellite gets, §10.45) rather than a scale (a wider spread). If it is, a between-satellite variance with a Student quantile covers a new satellite at its level | The between-satellite share `ρ = τ²/(τ² + σ_w²)` of the held-out standardised residual `z = r/σ_c⁽⁻ᶠ⁾`, pooled over the cells, eight satellites equally weighted, `τ²` by the method of moments less the 27-day-block noise of each satellite's mean, with its exact χ²₇ 95 % interval; read for R1 (`nitric_flux_wang_k2`) and the solar-wind field on their family folds by `tools/interval-location-scale.py`, by L1–L11 of `docs/verification.md` §10.67 | Location-led if the interval's lower end is above 1/4; scale-led if its upper end is below 1/4; otherwise undecided, which resolves to scale-led (L5). The chosen form's coverage per family is then printed whatever it shows (L8). It ships nothing: a location-led R1 is a recommendation for a D-30 ledger row (L11) | Ф23.AG, `docs/verification.md` §10.67 |
| R10 | Ф23.AD | §10.42's gate: no `T∞` term reaches the column O/N₂, so a storm's composition change needs the boundary's oxygen to vary: a quiet level, and a depletion with latitude that outlasts the heating (§10.42, §10.66: May 2024's drop is regional). A boundary oxygen in two parts, on top of R1, is better than R1 on held-out density, at the largest storms first | The numbers "Ф23.AD's batch (row R10)" below names, and no other: `tools/cluster-intervals.py`'s paired differences of each candidate against R1 (`nitric_flux_wang_k2`) and against the candidates it nests, on the five family folds and the eleven storm-out folds, at the family and the storm level; the peak ratio at first-peak `ap` ≥ 300 of R5, R1 as the baseline; and the `C_d` of R5's sphere arms for a candidate that passes (1). `tools/batch-rule.py decide --baseline nitric_flux_wang_k2` reads them | B1–B7 of R3 on this list and this nesting, with R1 in the place of `default` as the baseline, and with nothing added. A candidate that enters is an R2 candidate (`plans/20` §5.11); it changes no shipped field and no frozen file. GOLD, TianMu-1 and GUVI are validation rows: never fitted, printed whatever they show, deciding nothing | Ф23.AD, `docs/verification.md` §10.69 |
| R11 | R2 W3 (`plans/20` §5.11) | R1's 90 % interval misses the worst family per cell (82.2–87.8 %, §10.65) because a held-out family can be wider than the families that calibrate it (§10.67: scale-led). A scale per cell that bounds a new family's log scale by Student's predictive interval on the other families' log scales covers every family and cell at 90 %, and is a better forecast than the shipped table read at 95 % | Six candidates, `tolerance_cells_{90,95,99}` and `tolerance_continuous_{90,95,99}`, and the reference rows `bins6` and `bins6_q95`, each built for a held-out family from the other four only (V2, V3); the coverage of every (family, cell) and campaign cell with at least 50 rows, with its 27-day block sandwich interval, Bonferroni over the `K` sets (V4, V5); the mean log score against `bins6_q95`, paired, 4 000 draws of 27-day blocks, seed 20261101 (V7); read on R1's family folds by `tools/uncertainty-scores.py --rule r11`, by V1–V11 of `docs/verification.md` §10.70 | A candidate is admitted when `bins6` fails the target (V6), every gated set is consistent with 90 % (`p̂ ≥ 0.90`, or `B ≥ 10` and `p̂ + z_K se ≥ 0.90`) and its log-score difference against `bins6_q95` has its upper end below 0. The admitted one with the lowest mean log score is selected among m = 6 (V8). It is an R2 interval candidate: its change is prepared, not applied, and its test is a blind row (V10); the point field does not change | R2 W3, `docs/verification.md` §10.70 |
| R12 | R2 W2 (`plans/20` §5.11) | SDTM-1's lifetime gap to NRLMSISE-00 with a fitted `B` is a shape in height: its own signed error depends on the start's height (§10.71, step 1), because R1's boundary scale sits on its bound and `σ` and `T∞` carry the level the fit wants (§10.60). A form with the boundary scale free, or with the low heights anchored to GOCE's own level, removes the dependence and closes the gap without a worse density | The numbers "R2 W2's batch (row R12)" below names, and no other: `tools/cluster-intervals.py`'s paired MAPE differences of each candidate against R1 and against the candidate it nests; the paired, launch-clustered differences in median and mean `\|ln T/T_true\|` against R1 on §10.37's calibration part and on the new set N; B4's peak ratio and sphere `C_d` with R1 as the baseline | A candidate enters when it passes G, L and B4 against R1 and G and L against the candidate it nests; B7 selects; the selection holds only if it passes C on N. A selected form is an R2 candidate (`plans/20` §5.11): it changes no shipped field and no frozen file | R2 W2, `docs/verification.md` §10.71 |
| R13 | R2 W4 (`plans/20` §5.11) | What R1 lacks on GRACE-FO and Swarm at 450–550 km is helium's boundary density with latitude and season, which R1 holds at Jacchia's one global value (§10.72, step 1); and what its profile lacks is a shape that lets the boundary scale and `σ` both rest off their bounds (§10.71). A helium boundary with a zonal and annual structure is better than R1 on held-out density without a worse lifetime; a shape `σ` that follows `T∞` closes lifetime without a worse density; their union does both | The numbers "R2 W4's batch (row R13)" below names, and no other: `tools/cluster-intervals.py`'s paired MAPE differences of each candidate against R1, against `r1_boundary_free` and against the candidates it nests; the paired, launch-clustered differences in median and mean `\|ln T/T_true\|` on §10.37's calibration part; B4's peak ratio and sphere `C_d` with R1 as the baseline; and each candidate's 17 fitted parameter vectors against their bounds | A candidate enters when it passes the clauses its row below names against each form named there, B4 against R1, and A (no bound active in any of its 17 fits); B7 selects. A selected form is an R2 candidate (`plans/20` §5.11): it changes no shipped field and no frozen file, and its `frozen-2020` score is printed once, deciding nothing | R2 W4, `docs/verification.md` §10.72 |
| R14 | R2 W5 (`plans/20` §5.11) | `σ` on its upper bound is not a profile the data choose: at 225–550 km it is a mass-proportional boundary composition (§10.73, step 1), and R1 holds N₂, O and He in Jacchia's fixed ratios. A boundary with its own oxygen and helium levels, and the 120 km gradient `T′₁₂₀` of MSIS's form held inside its published range of 10–50 K/km, rests off every bound and is better than R1 on held-out density without a worse lifetime; with no composition term `T′₁₂₀` sits on 50 K/km | The numbers "R2 W5's batch (row R14)" below names, and no other: `tools/cluster-intervals.py`'s paired MAPE differences of each candidate against R1, against `r1_boundary_free` and against the candidates it nests; the paired, launch-clustered differences in median and mean `\|ln T/T_true\|` on §10.37's calibration part; B4's peak ratio and sphere `C_d` with R1 as the baseline; and each candidate's 17 fitted parameter vectors against their bounds | R13's clauses D, G, L, L′, B4 and A, per candidate as its row below names; B7 selects. A selected form is an R2 candidate (`plans/20` §5.11): it changes no shipped field and no frozen file, and its `frozen-2020` score is printed once, deciding nothing | R2 W5, `docs/verification.md` §10.73 |

## The coupling map's tail (row R7)

Row R7 registers this on 2026-12-07, before any fit with the tail and in a commit of its own (rule 24). It is
`plans/18` Ф23.N, which rides with Ф30.Q's re-emit of the solar-wind field.

- *The form.* Above the last knot `(x_K, y_K)` of the coupling map, whose last segment has the slope `s_K > 0`,
  the map reads `t(x) = y_K + A (1 − exp(−s_K (x − x_K)/A))`. Its value and slope are continuous at the knot; it
  rises, is concave and stays below `y_K + A`; at `A → 0` it is today's hold of `y_K`, and at `A → ∞` the last
  segment carried on. Below the last knot the map is unchanged. `A` is fitted in each fold, in [0, 1000] in
  `ap60`'s units, every other parameter as the shipped solar-wind field's emit fits it. Its derivation and
  gradient go into `derivations/` with a second engine before the first fit.
- *The fits.* The solar-wind field with the tail and without it, both on the current code: the five family
  folds and §10.33's storm protocol held out by family, as §10.31 and §10.34 ran it.
- *The statistics.* (i) The mean `|peak M/O − 1|` on §10.14's 16 comparisons, as §10.31 prints it. (ii) The mean
  `|ln M/O|` in §10.31's bin of first-day mean `ap` ≥ 180. (iii) §10.34's case "February 2022 Starlink", on each
  of its four satellites, GRACE-FO C and Swarm A, B and C: `|c_model − c_measured|`, `c` the case's change.
- *The predicate.* The tail ships when (i) and (ii), each printed at three decimals, are not larger with the
  tail than without, and (iii), printed at one decimal of a percentage point, is smaller with the tail on all
  four satellites. A tie in (iii) is not smaller (rule 13). Otherwise the solar-wind field is re-emitted
  without the tail. Either way the outcome and its numbers go to `docs/verification.md`.
- *What it can show.* The tail moves only an hour whose coupling lies above its fold's last knot. If no hour
  that the case's reference, window or storm-state history reads lies there, (iii) cannot move and the tail
  cannot ship; that is printed as the reason.

## The batch rule (Ф30.P)

Row R3 registers this rule on 2026-12-05, before any joint fit of Ф23.AA's batch (rule 24). It reads printed
numbers only. `tools/batch-rule.py` runs it; that code enters in a later commit than this text.

- **B1. The batch and m.** Each candidate is a key of `tools/evaluate-sdtm.py`'s `FIELDS` and has a row in
  "Every form the harness has read" above. The candidates, and for each the candidates it nests, are fixed
  before the batch's first number is read. The baseline is the frozen field, `default`. m is the number of
  candidates whose numbers are read, winners and losers. A candidate added after a read joins the batch and
  m; m never falls. m is printed beside every number of the selected form.
- **B2. The paired difference.** For a candidate c against a form b, the rule reads
  `tools/cluster-intervals.py --field c --against b --kind K` for K = `family` (the five family folds) and
  K = `storm` (the eleven storm-out folds). In the group "all rows", it reads the lines of level `family` and
  of level `storm`, and in them the cell `c - b`: c's held-out MAPE minus b's, in percentage points, paired
  on the same rows and the same draws, with its 95 % percentile interval. That gives four cells: two fold sets
  by two levels.
- **B3. Clause (1).** c passes (1) against b when the upper end of each of the four cells, as printed, is
  below zero. A printed upper end of `-0.00` is zero, so it does not pass: two printed decimals then round
  toward refusal and never toward entry (rule 13). A cell that is not printed does not pass.
- **B4. Clause (2).** The rule reads two quantities. For the baseline it reads each with its own 95 %
  interval `[lo, hi]`; for c it reads the printed value `x` of the same statistic.
  - The peak ratio at first-peak `ap` ≥ 300: the model's peak enhancement over the measured one (rule 22),
    on §10.33's storm protocol held out by family (§10.22), as Ф23.AA prints it. Its target is 1.
  - The `C_d` each sphere arm needs (Ф30.O's `spheres` kind), for each arm of §10.43 that prints a
    smooth-sphere value: GFZ-1, ODERACS, Starshine 3 and ANDE. Its target is that printed band
    `[t_lo, t_hi]` (Moe & Bowman 2005).

  The distance of a value `v` from its target is `d(v) = max(t_lo − v, 0, v − t_hi)`. For the peak ratio
  this is `|v − 1|`, the peak error §10.47 prints. Let `D = max(d(lo), d(hi))`, the farthest from the target
  that the baseline's interval reaches. c lies on the worse side of that interval when `d(x) > 0` and
  `d(x) ≥ D`. On the interval's own side of the target this means at or beyond its far end. A tie counts as
  the worse side because the numbers are rounded as printed (rule 13); at `D = 0` a value on the target is
  not worse. c passes (2) when no quantity lies on the worse side. A quantity does not pass when the
  baseline's interval or c's value is not printed. Today the harness prints neither interval: §10.22 prints
  the peak ratio's median, and §10.43 says that no interval can be put on four launches. Ф23.AA registers how
  each interval is drawn, as a ledger row of its own, before its first fit. Until then, clause (2) passes no
  candidate.
- **B5. Entry.** c enters when it passes (1) and (2) against the baseline.
- **B6. Nesting.** c nests a smaller candidate s when c is s with terms added, so that s is a limit of c.
  Then c enters only if it also passes (1) against s. Nesting is transitive: c is compared with every
  candidate it nests, the smallest first. Whether s enters does not depend on c.
- **B7. The selection.** The selected form is the one entrant that no other entrant nests. If no candidate
  enters, nothing is selected, and R1 changes no form (D-39). If two or more entrants are nested in no other
  entrant, this batch selects none of them. Their union is then a new candidate that nests each of them. It
  is fitted and read by this rule in a second batch, and m counts both batches. Every candidate is printed,
  entrant or not, with every number the rule read.

## Ф23.AA's batch (row R4)

Row R4 registers this list on 2026-12-05, before any of its fits, and in a commit of its own (rule 24). Each
candidate is the frozen form, `default`, with the change its row names and nothing else: the 3-hourly `ap`, the
caps `storm-log1-lin`, the cooling, the fitted saturation of the excess and the gain `(F10.7a/150)^κ`, unless the
row takes one of them out. Each is fitted on the family folds, the storm-out folds and `frozen-2020`, and run
through §10.33's storm protocol held out by family.

| # | candidate | the change to `default` | new parameters | nests | from |
|---|---|---|---|---|---|
| 1 | `nitric_flux_wang_k2` | The nitric oxide's time `τ_NO (F10.7a/150)^(−kn)`, `kn` held at 1.1933 (`nitric_flux_wang`, §10.46), and the storm state's step taken in two sub-steps of 1.5 h, the drive and `τ_NO` held over the 3 h interval | 0 | — | D-35, Ф23.Q |
| 2 | `flux_memory_k2` | The daily F10.7 through `dG/dt = (F − G)/τ`, `τ` the fitted heating time (`flux_memory`, §10.48), and the two sub-steps | 0 | — | Ф23.L, Ф23.Q |
| 3 | `nitric_wang_memory_k2` | 1 and 2 together | 0 | 1, 2 | — |
| 4 | `excess_two_scales` | The excess `D tanh(d_f/D) + d_s`, `d_f = (F − F̄_W)/100`, `d_s = (F̄_W − F̄₈₁)/100`, `F̄_W = F̄₈₁ + M_W − M₈₁`. `M_W` is the mean of the daily F10.7 over the `W` days that end on the row's day, the oldest day weighted `W − ⌊W⌋` when `W` is not whole; `F̄₈₁` is the shipped 81-day mean, `F` the shipped day before's F10.7. `W` fitted in [1, 81] days from 7. At `W` = 81, `d_s` = 0 and the form is `default` | 1 (`ln W`) | — | I3 I3 |
| 5 | `storm_kelvin` | `T∞ = T₀ + e^{E_q} + D Θ`, `Θ = Σ θ_k Y_k` over the four harmonics of degree ≤ 1, `E_q` the exponent without its storm drivers 4–7, `D` the cooling state; no `κ` | −2 (four `θ_k` in; the five storm coefficients and `κ` out) | — | F125, R1 P1 (a) |
| 6 | `storm_kelvin_weimer` | 5, with Weimer's loss: the cooling acts on `D + δ`, `δ = (T_g − ε)/θ₀` held over each interval; `T_g = T₀ + exp(c₀,₀ + c₁,₀ f + c₂,₀ f²)`, the field's own quiet temperature at its `Y₀₀` coefficients of drivers 0–2 and the interval's `f = (F10.7a − 150)/100`; `θ₀` the `Y₀₀` part of `Θ`; `ε` fitted in [380, 2000] K | −1 (row 5's, and `ε`) | 5 | F125, R1 P1 (b) |
| 7 | `season_flux` | The caps of `default` with drivers 12–15 (`f cos ω`, `f sin ω`, `f cos 2ω`, `f sin 2ω`) at degree 0. No Rust change: the evaluator carries the sixteen drivers | 4 | — | Ф23.AE step 2 |
| 8 | `sigma_flux` | `σ = σ₀ (F10.7a/150)^p` on each row, `p` fitted in [−3, 3] from 0 | 1 (`p`) | — | Ф23.AB step 2, I3 I2 |
| 9 | `level_reference` | The level of a row whose satellite has no scale in the fold: the mean of the training satellites' log scales, the reference's 0 among them, at 300 km and above; GOCE's log scale below 300 km where GOCE trains, else that mean. The fit is `default`'s: its parameters are read from `default`'s run of the same split, and refused unless the training satellites and the size agree | 0 | — | Ф23.AB step 2, I3 I1 |
| 10 | `goce_zero` | GOCE's log scale held at 0, as the reference's is; the boundary scale's log bounded at ±3 instead of ±0.7 | −1 | — | Ф23.AB step 2, I3 I1 |
| 11 | `lyman_alpha` | `F` replaced by `F̄₈₁ L/L̄₈₁`: `L` the Lyman-α composite (LISIRD, CC0, register row `lisird-lyman-alpha`) on the day before, `L̄₈₁` its mean over the 81 days that end on the row's day; so the excess is `F̄₈₁ (L/L̄₈₁ − 1)/100` and saturates as now | 0 | — | Ф23.AF, I3 I4 |

**Why these eleven.** Each is named by `plans/18` Ф23.AA, and B1 fixes them before a number is read.

- "Each with the nitric-oxide step in two sub-steps" is read as numerics carried by rows 1–3, not as three more
  candidates. §10.41 books the two sub-steps for "the next batch of refits" because the step errs by up to 1.63 %
  of the peak, a twentieth of the fold spread. Ф30.Q ports them with whatever wins. A one-step twin would be the
  same equation solved twice, which B6 cannot order and B7 would then ask to unite with itself. The one-step forms
  were read in §10.46 and §10.48; they are not candidates here. `default` keeps its one step, because it is the
  frozen field.
- The measured-EUV arm, row 11, is in because Ф23.Z found that the level carries the regime-5 miss (§10.48, "the
  split behind the sign"): 21 of the 25 misses have the model above the measurement with a level above 1, and 17
  of them fall inside their band once the level is removed. Ф23.AF runs only if that holds.
- Row 9 needs no fit. Its storm-out folds score only satellites that trained, each at its own scale, so its two
  storm-out cells are 0 by construction and it cannot pass B3. It is in the batch because the ticket names it;
  what it can show is in its family folds and the spheres.
- In row 10's GOCE fold GOCE does not train, so only the lifted bound acts there.

**Nesting (B6).** Row 3 nests rows 1 and 2, since it is each of them with the other's term added. Row 6 nests
row 5. Row 6 is row 5 with the loss added, but no constant `ε` makes `δ` vanish while `T_g` moves, so row 5 is a
limit of row 6 in the term and not in a parameter. It is counted as nested because comparing the two is what
asks whether the loss earns its place. The comparison only adds a condition, so it errs toward refusal
(rule 13). Rows 4, 7 and 8 nest `default` at `W` = 81, at zero coefficients and at `p` = 0. Every candidate is
compared with `default` anyway. No other candidate nests another.

**m = 11.** If B7 asks for a second batch, its candidates join m.

**Printed for each candidate, deciding nothing.**

- The peak ratio, model over measured peak enhancement, by the storm's `peak_ap` in the bins of
  `PEAK_AP_EDGES`. The ticket says "first-day `ap`". The protocol's storm carries `peak_ap`, the largest 3-hourly
  `ap` of the run whose first peak is `t0`, and B4 reads that.
- The mean peak error `|peak M/O − 1|` on §10.14's 16 comparisons: eight storms, two missions.
- For row 11, Ф23.AF's target. Regime 5's coverage on the campaign rows (`tools/regime-coverage.py`, each family's
  table built without it) is 88 % or more. It is printed met or not met; entry is B's.
- For the profile rival that enters, if one does, row R1.

## B4's two quantities, drawn (row R5)

Row R5 registers this on 2026-12-05, before any fit of R4's batch and in a commit of its own (B4, rule 24). It
fixes how each quantity of B4 is drawn for the baseline, `default`, and for a candidate. B4's distance, its
worse side and its tie rule are unchanged.

**The peak ratio at `peak_ap` ≥ 300.**

- *Rows.* For a form, five storm tables of §10.33's protocol, one family held out in each
  (`tools/fit-sdtm-corpus.py --storms --folds FAMILY --storm-table T`), pooled. These are §10.22's held-out
  comparisons. One comparison is one storm seen by one satellite. Its peak ratio is `storm_assessment`'s peak
  M/O: the model's peak enhancement over the measured one (rule 22). A comparison enters when its storm's
  `peak_ap` is 300 or more and its peak ratio is finite.
- *Statistic.* The median of those peak ratios, §10.22's statistic (0.727 on 33 comparisons there). The mean
  is not used, because a measured enhancement near zero sends it anywhere (§10.22: worst 29.5).
- *The baseline's interval.* A 95 % percentile interval from 4 000 draws. Each draw takes the storms (`t0`) with
  replacement, and every comparison of a drawn storm goes with it; its median is the draw's value. The seed is
  20261205. The cluster is the storm, because the satellites of one storm see one event. The interval is printed
  at three decimals, rounded inward: the lower end up, the upper end down.
- *A candidate's value.* Its median, printed at three decimals and rounded to nearest.
- *Why this errs toward refusal.* About nine storms reach `peak_ap` 300 (§10.41). A percentile interval on that
  few clusters is too narrow. Clause (2) can only refuse, so a narrow baseline interval, and inward rounding,
  refuse more and admit less (rule 13).

**The `C_d` each sphere arm needs: a stated rule, not a 95 % interval.**

No 95 % interval over the spheres exists. The four arms hold 1, 2, 1 and 2 launches: GFZ-1; ODERACS on STS-60 and
STS-63; Starshine 3; ANDE-RR and ANDE-2. The spheres of one launch fly the same years at the same heights and see
one atmosphere, so the launch is the cluster. A percentile interval over one or two clusters is no interval
(§10.43: "no interval can be put on them"). What can be resampled is the data the field is fitted on. So
clause (2)'s sphere part is decided by this rule.

- *Fields.* A form's field is its fit on the split `frozen-2020`, written by `tools/evaluate-sdtm.py export` and
  read by `lifetime_campaign --field` (§10.58). The baseline and the candidate are paired on the same split, the
  same spheres and the same leads.
- *Statistic.* For each arm of B4 (GFZ-1, ODERACS, Starshine 3, ANDE), the median `C_d` the field needs over the
  arm's spheres and leads, as `tools/evaluate-sdtm.py spheres --field-file F` prints it. The target is the arm's
  smooth-sphere band in §10.43: 2.23–2.37 (GFZ-1, ODERACS), 2.18–2.30 (Starshine 3), 2.23–2.31 (ANDE).
- *The baseline's band, in place of an interval.* `[lo, hi]` is the smallest and the largest arm median over six
  fields of `default`: its five family folds and `frozen-2020`. It is printed at three decimals, rounded inward.
- *A candidate's value.* Its arm median under its `frozen-2020` field, printed at three decimals and rounded to
  nearest.
- *Why the range of six fits.* It shows how far the needed `C_d` moves when the baseline's own data change, a
  family at a time. That is the scale on which a candidate's field differs from the baseline's. The range is
  narrower than the jackknife's 95 % interval over the five families. That interval scales the leave-one-out
  spread by about n − 1 = 4 in variance and then by the t quantile at 4 degrees of freedom, 2.78. So the range
  errs toward refusal (rule 13).
- *Rejected.* A band of zero width at the baseline's own value: with B4's tie rule it refuses every candidate
  that is not strictly closer on all four arms at three decimals, so it would turn "not worse" into "better".
  The jackknife's 95 % interval: it widens the band toward entry.

**What R5 leaves as B4 has it.** A candidate whose field the lifetime worker cannot read prints no sphere value,
and by B4 it fails (2). Today the worker reads only the frozen form's keys (§10.58).

## The storm state's history in the arms (row R6)

Row R6 registers this on 2026-12-06, before any fit of R4's batch and in a commit of its own (rule 24). The user
took the choice on 2026-12-06.

- *The asymmetry it removes.* Since `d89d244` the lifetime worker reads every candidate of R4 (§10.62). A form
  that moves the storm state (the sub-steps, `kn`, Weimer's loss) runs that state once over the whole feed from
  its first interval, as the generator's grid runs it. A form that keeps the shipped state, `default` among
  them, ran it from rest over the shipped window, `coefficients::HISTORY` = 120 three-hourly intervals, as the
  shipped worker does. On the exports of §10.62 the window put the state off by up to 4.9e-4 of
  max(|D|, 1 ap) on the real `default` and 2.8e-3 on a smoke fold of `sigma_flux`, and the whole feed by
  4.4e-15. So two fields of one batch were read on drivers built two ways.
- *The rule.* In the sphere arm of B4 (R5's six `default` fields and each candidate's `frozen-2020` field) and in
  R1's lifetime row, every field runs its storm state once over the whole feed from its first interval, the way
  `DriverHistory::for_candidate` runs a form that moves the state. That holds for `default` and for a candidate
  whose state is the shipped one. The shipped worker, the frozen field and the numbers §10.43 and §10.58 printed
  keep the window: they are not arms of this batch.
- *Why.* The comparison is between fields. The whole feed is the generator's own history and is exact against
  it; the window is an approximation the shipped field was sized for (worst 0.0063 ap over the corpus span),
  not a property of any form. Building every field's drivers one way takes the history out of the difference.
- *Rejected.* Each form on its own path, as it stood: the difference between `default` and a candidate that
  moves the state would carry the window's error on one side only.

R5's last sentence, "Today the worker reads only the frozen form's keys (§10.58)", described the worker before
`d89d244`. Since that commit it reads every candidate of R4, so (2) can be read for each of them.

## Ф23.AD's batch (row R10)

Row R10 registers this on 2026-12-20, before any fit of its candidates and in a commit of its own (rule 24). It
is `plans/18` Ф23.AD, and the first batch read for R2 (`plans/20` §5.11). The candidate code enters in a later
commit than this text.

- **The baseline is R1,** the shipped `nitric_flux_wang_k2` (§10.65): R3's clauses read with R1 wherever they
  say `default`. Each candidate is R1 with the boundary's atomic oxygen times `e^c`, every other species where it
  is (`tools/gen_sdtm_coefficients.profile`'s `oxygen`, `derivations/sdtm_composition.mac`), and nothing else:
  R1's caps, cooling, sub-steps, `kn`, saturation and gain, the fitted `σ`, boundary scale and satellite scales.
- **The candidates.** `S = ln(1 + X/15)`, with `X` the storm drive (R1's 3-hourly `ap`) through the unit-gain
  filter `dX/dt = (H − X)/τ_c`, `H` held over each interval and `X` = 0 from 120 days before the fold's first row
  (`fit-sdtm-corpus.py`'s `fast_grid`). `φ` is the row's geographic latitude, so the term needs no input that
  `SdtmPoint` lacks; the weight `sin²φ − 1/3` averages to 0 over the sphere, so `d₀` is the sphere's mean
  depletion per unit of `S` and `d₂` its rise toward the poles (`derivations/sdtm_oxygen_two_part.mac` 4, 5).

| # | candidate | `c` | new parameters, bounds and start | nests |
|---|---|---|---|---|
| 1 | `r1_oxygen_quiet` | `c_q` | `c_q` in [−1, 1.5] from 0 | — |
| 2 | `r1_oxygen_depletion` | `−S (d₀ + d₂ (sin²φ − 1/3))` | `d₀` in [−1, 1] from 0.05, `d₂` in [−3, 3] from 0.05, `ln τ_c` (hours) in [ln 3, ln 480] from ln 24 | — |
| 3 | `r1_oxygen_two_part` | `c_q − S (d₀ + d₂ (sin²φ − 1/3))` | all four, as in 1 and 2 | 1, 2 |

  The bounds are Ф23.J's (§10.46) where they exist: oxygen from e⁻¹ to e^1.5 of Jacchia's, a depletion of either
  sign up to one e-fold per unit of `S` (3.04 at `ap` 300), its time from a heating's 3 h to 20 days. `d₂`'s
  bound is three times `d₀`'s, because at the pole its weight is 2/3. The depletion's starts are off 0 so that
  `τ_c` has a gradient. A parameter that ends at a bound is printed as such.
- **m = 3,** this batch's. R2's further candidates (`plans/20` §5.11) join it as B1 says; m never falls.
- **The fits.** Each candidate on the five family folds, the eleven storm-out folds and `frozen-2020`
  (`tools/evaluate-sdtm.py run`), and through §10.33's storm protocol held out by family, five tables, with the
  flags of R1's tables (`--fit-sigma --cooling --excess-saturation fit --storm-gain input-power --caps
  storm-log1-lin --storms --folds FAMILY --storm-table T --rival NAME`). R1's five tables are rerun on the current
  code beside them, and the read uses the rerun.
- **Clause (1)** is B2–B3: for each candidate against R1, and for row 3 also against rows 1 and 2 (B6), the four
  cells of `tools/cluster-intervals.py --field c --against b --kind K`, K = `family` and `storm`, group "all
  rows", levels `family` and `storm`. A cell passes when its printed upper end is below zero.
- **Clause (2)** is B4 with R5's draws, R1 as the baseline. *The peak ratio:* R1's interval from its five rerun
  tables (4 000 draws of whole storms, seed 20261205, rounded inward), each candidate's median rounded to nearest.
  *The spheres:* R1's band is the smallest and largest arm median over six fields of R1, its five family folds and
  `frozen-2020`, exported and run by `tools/evaluate-sdtm.py spheres --whole-history` (R6); a candidate's value is
  its `frozen-2020` field's. The sphere part is read only for a candidate that passes (1) against R1 and against
  every candidate it nests: (2) can only refuse, so a candidate that fails (1) does not enter whatever its spheres
  show, and they are printed as not run. A candidate that passes (1) needs its term in the lifetime worker
  (`spacelab_propagation::sdtm_candidate`) before its spheres can be read; until it is there, by R5's last
  paragraph, it fails (2).
- **Entry and selection** are B5–B7 on this list. The union of rows 1 and 2 is row 3, so B7's second batch is row 3
  itself: if rows 1 and 2 enter and row 3 does not, nothing is selected.

**Printed for each candidate, deciding nothing.**

- Its fitted `c_q`, `d₀`, `d₂` and `τ_c` in each fold, and which sit at a bound.
- The peak ratio by `peak_ap` in the bins of `PEAK_AP_EDGES`, and the mean `|peak M/O − 1|` over all comparisons
  and over §10.14's 16, as §10.63 prints them.
- The named cases of the storm protocol: Halloween 2003's recovery (GRACE A, CHAMP), February 2022 (GRACE-FO C,
  Swarm A) and 12 May 2024 (Swarm A, B).
- The storm-out folds of 2003-10-29 and 2024-05-10: each MAPE and its difference from R1's, on the same rows; and
  on the 2024-05-10 fold, the mean `ln(model/measured)` in 30° bands of geographic latitude, R1 beside it (§10.66
  found that storm's drop at 40–60° N).
- **Validation rows, never fitted.** Each field's `frozen-2020` fit, R1's beside the candidates'.
  - *GOLD:* §10.42's table of bias by phase and magnetic-latitude band, and of each pixel's change from its own
    pre-storm mean, on §10.42's 722 013 pixels. A field's column ratio at a pixel is the closed form of
    `derivations/sdtm_oxygen_two_part.mac` 3 at its `c` there and its boundary scale, times the area factor of the
    geometric column, read from §10.42's `pixels.out` as its ratio over its own closed form. G1 makes `T∞`
    unnecessary for the column; the area factor carries the old field's `T∞`, which §10.42 shows moves it by at
    most 0.6 % between 700 and 1500 K.
  - *TianMu-1:* §10.42's local O/N₂ at 520 km, the quiet level and the changes by node and latitude, from each
    field's own `T∞` and `c` at the points.
  - *GUVI* (`guvi-on2`, internal-only, `number-public`): the same two tables as GOLD's where its files are on
    disk; if they are not, the row says so.
  - *The helium winter bulge:* every candidate leaves the boundary's helium where it is, so its helium at any
    `T∞` is R1's. Printed as that statement; no helium data are read.
  - *GOLD's disk temperature:* where GOLD's `TDISK` files are on disk, the change of each field's `T∞` beside it;
    if they are not, the row says so.

## R2 W2's batch (row R12)

Row R12 registers this on 2026-12-21, in a commit of its own, before any candidate's code, fit or score, and
before the new set N is built or run (rule 24). The rule is Ф30.P's (B1, B2, B4–B7), with two changes, both
stated here: B3 is replaced by the guard G, because the target of this batch is the lifetime and the density is
what it must not spend; and the lifetime clause L and the confirmation C are added.

**The baseline** is R1, `nitric_flux_wang_k2`: its fits of the five family folds, the eleven storm-out folds and
`frozen-2020` as they stand, its five storm tables, and its `frozen-2020` export for the lifetime and sphere arms.

**The batch, m = 2.** Each candidate is R1 with the change its row names and nothing else.

| # | candidate | the change to R1 | new parameters | nests |
|---|---|---|---|---|
| 1 | `r1_boundary_free` | The boundary's log scale bounded at ±3 instead of ±0.7 | 0 | 2 |
| 2 | `r1_goce_zero` | 1, and GOCE's log scale held at 0, as the reference's is (Ф23.AA's `goce_zero`, §10.63, on R1) | −1 | — |

Row 1 nests row 2, since row 2 is row 1 with GOCE's scale at a limit, 0. Neither changes a formula: the density,
the profile and every Rust path are R1's, and only the bounds of the fit and one held scale differ. So there is no
new derivation; the lifetime worker reads each export as it reads R1's (§10.58). Each is fitted on the 17 splits
and run through §10.33's storm protocol held out by family, by the commands §10.69 used.

**G, the density guard (in the place of B3).** For a candidate c against a form b, the four cells of B2:
`tools/cluster-intervals.py --field c --against b --kind K`, K = `family` and `storm`, group "all rows", levels
`family` and `storm`, the cell `c - b` in points of MAPE. c passes G against b when each printed upper end is
below **+0.20**. A printed +0.20 does not pass, and a cell not printed does not pass (rule 13). Why 0.20: it is
1 % of R1's pooled 20.78 % on the family folds (§10.69), a change no user of a density reads, while a
lifetime gain of 0.01–0.03 in `|ln|` is the size of the gap. A margin on the upper end, not a point, so that a
noisy fold cannot let a worse density through.

**L, the lifetime clause, on §10.37's calibration part.** The objects are §10.37's calibration part, as
`tools/evaluate-sdtm.py lifetimes` reads it (Ф30.O): the 220 `(lead, launch)` objects, under the measured indices,
`B` fitted as §10.37 fits it. Each field is its `frozen-2020` export, read through `--field-file` with
`--whole-history` (R6); R1 is read the same way, never through the compiled-in field. A pair is an object both
fields fitted. The statistic is `stat(|ln T/T_true|, c) − stat(|ln T/T_true|, b)` for `stat` the median and the
mean, with its 95 % percentile interval from 4 000 draws of launches, every pair of a drawn launch going with it,
seed 20261111 (`tools/lifetime-campaign.py`'s `clustered`). c passes L against b when both printed upper ends
(three decimals) are below 0; a printed −0.000 or +0.000 does not pass.

**B4 with R1 as the baseline.** As R5 draws it: the peak ratio at first-peak `ap` ≥ 300, R1's interval
[0.473, 0.823] as §10.69 printed it, and each candidate's median from its five storm tables; the sphere arms'
`C_d`, R1's band from its six fields (five family folds and `frozen-2020`), each candidate's value from its
`frozen-2020` export, all with `--whole-history`. As in R10, the sphere arms are run only for a candidate that
passes G and L against R1; (2) can only refuse, so this changes no outcome.

**Entry and selection.** c enters when it passes G, L and B4 against R1 and G and L against every candidate it
nests (B5, B6). B7 selects.

**N, the new set.** §10.37's objects come from `data/validation/reentry/` as it stands: `satcat.tsv` (sha256
`51f785acac27bd4d…`) and 4 383 element files (`elements/`, the sha256 of their sorted `name size` lines is
`27d6915afc44bee1…`). N is every `(lead, launch)` that `select`'s rules admit, unchanged (GCAT types D, R and C, the
last set within 5 days of the decay, eccentricity below 0.02, perigee above 180 km at the start, a drop of at
least 1 km over the fit window and no rise above 3 km, a start in 1990 or later, an analog cycle), whose launch has
**no job in `jobs.tsv` at any lead**. Each `(lead, launch)` takes the lowest catalogue number that passes. Nothing
is thinned. Its jobs are `select`'s, with the members `O;P`: no ensemble. Each field and NRLMSISE-00 run them. A
scratch count of these rules on 2026-12-21, before this row, gave 76 `(lead, launch)` on 43 launches (33, 20, 12, 7
and 4 at 7, 30, 90, 365 and 1 095 days); the code that builds N prints its count, and if it differs this
definition holds and the difference is explained. N is not later in time than §10.37's set. The archive holds no
later re-entry that `select` admits: its 464 objects that decayed after 2013-04-22, the last decay of §10.37's
jobs, have a last element set a median of 357 days before the decay. So N interleaves with §10.37's parts over
1990–2013 and shares their Sun; it holds no object of either. Its drivers are the indices of 1990–2013, and no
density row is read, so `docs/sdtm1-blind-protocol.md` is not touched.

**C, the confirmation, on N.** N is built and run once, after every calibration clause above is decided, for R1,
both candidates and NRLMSISE-00, and its scores are read once. The selected form passes C when the point values of
both its median and its mean difference against R1 on N, as L computes them, are below 0 as printed. If it fails,
the batch selects nothing. If nothing is selected, N is still read once and every field is printed.

**When W2 leaves "where we are not ahead".** Only when the selected form minus NRLMSISE-00 on N has the upper end
of its median difference below 0 (`plans/20` §5.11: a number on held-out data). Printed whatever it shows.

**Printed for each field, deciding nothing.** On both sets: its own median, mean and signed median of `|ln|` by
lead; the persistence errors; its difference from NRLMSISE-00 and from R1, median and mean; `diagnose`'s height
contrast (the median `ln(T/T_true)` of the starts below 260 km minus that of the starts at 300–400 km) with its
interval. For each candidate's fold: its `σ` and its boundary scale, and whether either sits on a bound.

## R2 W4's batch (row R13)

Row R13 registers this on 2026-12-21, in a commit of its own, before any candidate's code, fit or score (rule 24).
The rule is Ф30.P's (B1, B2, B4–B7) with R12's clauses G and L, two more clauses, D and L′, and a check A on the
fits. Each candidate names the clauses it must pass and against which forms, because the three candidates aim at two
targets: the density on held-out families (W4) and the lifetime (W2).

**The baseline** is R1, `nitric_flux_wang_k2`, as R12 reads it: its fits of the five family folds, the eleven
storm-out folds and `frozen-2020` as they stand, its five storm tables, its `frozen-2020` export, and its run of
§10.37's calibration part that §10.71 recorded (R12's L, `--whole-history`).

**The reference** is `r1_boundary_free`, R12's first candidate: R1 with the boundary's log scale bounded at ±3. Every
candidate below is it with terms added, so it is the limit of each (helium's terms and `q` at 0), and each is read
against it. It is not a candidate of this batch, and it does not enter m. Its 17 fits, five storm tables,
`frozen-2020` export and calibration run are §10.71's, as that run left them.

**The batch, m = 3.** Each candidate is `r1_boundary_free` with the change its row names and nothing else: R1's
caps, cooling, sub-steps, `kn`, saturation, gain, satellite scales and their bounds, and the boundary's ±3.

| # | candidate | the change | new parameters, bounds, start | nests |
|---|---|---|---|---|
| 1 | `r1_helium` | helium's boundary density `n_He,J71 e^c`, `c = h₀ + h₁ Y₁₀ + h₂ Y₂₀ + Y₁₀ (h_c cos ω + h_s sin ω)`, every other species where it is | the five `h` in [−3, 3], from 0 | `r1_boundary_free` |
| 2 | `r1_sigma_temperature` | the shape `σ = σ₀ ((T∞ − T₀)/600 K)^(−q)` at each point | `q` in [−3, 3], from 0; `σ₀` in R1's bounds of `σ` | `r1_boundary_free` |
| 3 | `r1_helium_sigma` | both | the six | `r1_helium`, `r1_sigma_temperature`, `r1_boundary_free` |

`Y₁₀ = √3 sin φ` and `Y₂₀ = √5 (3 sin²φ − 1)/2` are the field's fully normalised harmonics of geographic latitude
`φ`, and `ω = 2π d/365.25` is the fit's annual phase, `d` the day of the year with its hour (`boundary_latitude`'s,
§10.49). The forms are published ones: a boundary density of each species with its own expansion in latitude and
season is DTM's (Barlier et al. 1978, *Ann. Géophys.* 34, 9) and MSIS's (Hedin 1987, *J. Geophys. Res.* 92, 4649);
helium's winter bulge is Keating & Prior (1968, *Space Res.* 8, 982), which Jacchia (1971, SAO Special Report 332)
carries as a seasonal-latitudinal term of helium. `q` = 0 is Bates's constant shape (1959, *Proc. R. Soc. A* 253,
451), the form R1 ships; `q` = 1 is the constant temperature gradient at the lower boundary,
`σ = T′₀/(T∞ − T₀)`, of MSIS-86 and NRLMSISE-00 (Hedin 1987; Picone et al. 2002, *J. Geophys. Res.* 107, 1468),
with `T′₀ = 600 K × σ₀`. No coefficient of any model is read; every `h`, `σ₀` and `q` is fitted here. `q` moves
only the shape: `σ` stays positive, so `T(ζ) = T∞ − (T∞ − T₀) e^(−σζ)` stays monotone with `T₀ ≤ T ≤ T∞`, and each
species' density stays closed-form, positive and decreasing with height. The derivation that proves it, a second
engine and the `f64` code's pins enter before the first fit, through `derivations/verify.sh`'s helpers.

**The fits.** Each candidate on the 17 splits and through §10.33's storm protocol held out by family, five tables,
by the commands §10.71 used, and its `frozen-2020` export for the lifetime and sphere arms. The `frozen-2020` fit is
needed for the export; its scored rows are written but not read until the end, and only for a selected form.

**The clauses**, for a candidate `c` against a form `b`:

- **D, the density gain** (B3): each of B2's four cells (`tools/cluster-intervals.py --field c --against b --kind
  K`, K = `family` and `storm`, group "all rows", levels `family` and `storm`, the cell `c - b` in points of MAPE)
  has its printed upper end below 0. A printed `-0.00` does not pass.
- **G, the density guard** (R12): each printed upper end below +0.20.
- **L, the lifetime gain** (R12): on §10.37's calibration part, both printed upper ends (three decimals), of the
  median and of the mean difference in `|ln T/T_true|`, below 0; a printed −0.000 or +0.000 does not pass.
- **L′, the lifetime guard:** the same two upper ends below +0.010. Why 0.010: 40 % of R1's gap of 0.025 to
  NRLMSISE-00 (§10.71), so a density gain may not buy a lifetime loss of the size of the gap.
- **B4** against R1, as R12 reads it: the peak ratio at first-peak `ap` ≥ 300 against R1's [0.473, 0.823], each
  candidate's median from its five storm tables; the sphere arms' `C_d`, R1's band from its six fields and each
  candidate's from its `frozen-2020` export, `--whole-history`. As in R10 and R12 the sphere arms are run only for a
  candidate that passes every other clause; (2) can only refuse.
- **A, no bound active.** In each of the candidate's 17 fits, every parameter that has a finite bound in
  `fit-sdtm-corpus.py`'s fit lies more than 10⁻⁶ of its bound interval's width from each end. A parameter at a bound
  is a form the data did not choose: the bound did. R1 itself fails A (its boundary scale is at −0.7 in all 17
  fits), which is why every candidate here carries the ±3 of `r1_boundary_free`.

| candidate | its aim | against R1 | against `r1_boundary_free` | against the candidates it nests | and |
|---|---|---|---|---|---|
| `r1_helium` | density (W4) | D, L′ | D, L′ | — | B4, A |
| `r1_sigma_temperature` | lifetime (W2) | G, L | G, L | — | B4, A |
| `r1_helium_sigma` | both | D, L | D, L | `r1_helium`: G, L; `r1_sigma_temperature`: D, L′ | B4, A |

So the union enters only if its profile part buys lifetime without costing density, and its helium part buys
density without costing lifetime.

**Entry and selection** are B5–B7: the selected form is the entrant that no other entrant nests. The union of rows 1
and 2 is row 3, so B7's second batch is row 3 itself: if rows 1 and 2 enter and row 3 does not, nothing is
selected. If nothing is selected, R1 changes no form (D-39).

**Not read.** §10.71's set N: R12 reads it once, for its own batch, so it is not a set for this one. §10.37's test
part. Any row on or after 2026-05-01.

**After the selection, deciding nothing.** For a selected form only, its `frozen-2020` rows are read once: §10.38's
table and paired differences (days, years, storms) against R1 and against NRLMSISE-00, and §10.38's Ф30.M contrasts
(local time 0–9 h minus 12–18 h; GRACE-FO C against Swarm B at 487–537 km), public; against the best licensed model
in a private block only. Its confirmation is a blind row: an R2 registration needs a dated amendment of
`docs/sdtm1-blind-protocol.md`, which this batch drafts and does not apply.

**Printed for each candidate, deciding nothing.** Each fold's boundary scale, `σ₀`, `q` and the five `h`, and which
sit at a bound; `tools/residual-structure.py night` and `projection` on its family folds; the night-side MAPE by
family; the peak ratio by `peak_ap` bin; `tools/lifetime-campaign.py diagnose`'s height contrast on the calibration
part with its interval.

**The outcome (2026-12-21, §10.72 step 3).** No candidate enters; nothing is selected; R1 changes no form (B7, D-39).
`r1_helium` fails D and A; `r1_sigma_temperature` fails G, B4 and A; `r1_helium_sigma` fails D, G, B4 and A. In
all 51 fits `σ₀` sits at its upper bound, 6e-5 per m, as it already did in all 17 of `r1_boundary_free`'s, which
the registration had not checked. L and L′ were not run, because no lifetime number could change the outcome; the
verdict prints them as failing for "not printed". The sphere arms were not run (R10, R12). m stays 3 for this
batch. A next batch that frees `σ` would be a new registration, with its own m.

## R2 W5's batch (row R14)

Row R14 registers this on 2026-12-21, in a commit of its own, before any candidate's code, fit or score (rule 24).
It follows §10.73's step 1, which fits nothing and reads no density row. The rule is R13's: Ф30.P's B1, B2 and
B4–B7 with the clauses D, G, L, L′ and the check A exactly as "R2 W4's batch (row R13)" defines them, read against
the forms each candidate's row below names.

**The baseline** is R1, `nitric_flux_wang_k2`, as R12 and R13 read it: its 17 fits, five storm tables, `frozen-2020`
export and §10.71's run of §10.37's calibration part. **The reference** is `r1_boundary_free`, as R13 reads it: its
17 fits, storm tables, export and calibration run are §10.71's. It is not a candidate and does not enter m.

**The profile of every candidate.** MSIS's form (Hedin 1987; Picone et al. 2002), `σ = T′₁₂₀/(T∞ − T₀)` at each point,
so the boundary's gradient is `T′(120 km) = T′₁₂₀` for every `T∞` (`derivations/sdtm_gradient_composition.mac` 11). `T′₁₂₀` is
fitted in **[10, 50] K/km**, the published range of §10.73 (Donahue & Carignan 1975; Jacchia 1971's largest
gradient, about 10 K/km, at its lower end), from 12 K/km. In R13's code this is `σ₀ ((T∞ − T₀)/600 K)^(−q)` with `q`
held at 1 and `σ₀ = T′₁₂₀/600 K` in [1/60 000, 1/12 000] per m, from 2e-5 per m. No coefficient of any model is read:
`T′₁₂₀` and every composition term are fitted here.

**The batch, m = 3.** Each candidate is `r1_boundary_free` (R1 with the boundary's log scale in ±3) with the profile
above and the change its row names, and nothing else.

| # | candidate | the change | new parameters, bounds, start | nests |
|---|---|---|---|---|
| 1 | `r1_gradient` | the profile alone | `T′₁₂₀` | — |
| 2 | `r1_gradient_composition` | and the boundary's oxygen `n_O,J71 e^(c_O)` and helium `n_He,J71 e^(h₀)`, every other species where it is | `c_O` in R10's bounds of `c_q`, [−1, 1.5]; `h₀` in R13's [−3, 3]; each from 0 | `r1_gradient` |
| 3 | `r1_gradient_composition_helium` | and helium's `h₁ Y₁₀ + h₂ Y₂₀ + Y₁₀ (h_c cos ω + h_s sin ω)`, R13's terms | the four `h` in [−3, 3], from 0 | `r1_gradient_composition`, `r1_gradient` |

`c_O` is R10's quiet oxygen level and the helium terms are R13's, each with the harmonics and the annual phase R13
defines. The boundary scale moves N₂ with every species, so with `c_O` and `h₀` the boundary's three main species
each have a level of their own; O₂ and Ar follow N₂.

**The fits** are R13's: each candidate on the 17 splits and through §10.33's storm protocol held out by family, five
tables, by the commands §10.72 used. The `frozen-2020` fit is written, and its scored rows are not read until the end,
and only for a selected form.

**The clauses**, as R13 defines D, G, L, L′, B4 and A:

| candidate | its aim | against R1 | against `r1_boundary_free` | against the candidates it nests | and |
|---|---|---|---|---|---|
| `r1_gradient` | the profile on a physical bound | G, L | G, L | — | B4, A |
| `r1_gradient_composition` | density, with `T′₁₂₀` off its bounds | D, L′ | D, L′ | `r1_gradient`: D, L′ | B4, A |
| `r1_gradient_composition_helium` | density on GRACE-FO and Swarm (W4) | D, L′ | D, L′ | `r1_gradient_composition`: D, L′; `r1_gradient`: D, L′ | B4, A |

**The order of the arms.** The lifetime arm (L, L′ on §10.37's calibration part) and B4's sphere arms are run only
for a candidate that passes every density clause of its row, B4's peak ratio and A. For any other candidate they
are printed as not run, and `tools/batch-rule.py` reads a missing cell as a failure, so a candidate can enter only
if they were run. The Rust worker's oxygen level, which the export and the lifetime arm need for rows 2 and 3,
enters in code only if one of them reaches that arm.

**Entry and selection** are B5–B7: the selected form is the entrant that no other entrant nests. If nothing is
selected, R1 changes no form (D-39).

**Not read.** §10.71's set N. §10.37's test part. Any row on or after 2026-05-01.

**After the selection, deciding nothing.** For a selected form only: its `frozen-2020` rows are read once, §10.38's
table and paired differences (days, years, storms) against R1 and against NRLMSISE-00, and §10.38's Ф30.M contrasts,
public; against the best licensed model in a private block only. Its confirmation is a blind row: an R2
registration needs a dated amendment of `docs/sdtm1-blind-protocol.md`, which this batch drafts and does not apply.

**Printed for each candidate, deciding nothing.** Each fold's `T′₁₂₀`, boundary scale, `c_O` and `h`, and which sit at a
bound, against §10.73's two predictions (`r1_gradient`'s `T′₁₂₀` on 50 K/km in every fit; rows 2 and 3 with `T′₁₂₀` inside
in every fit); the boundary's column O/N₂ by `derivations/sdtm_oxygen_two_part.mac` 3, R1's 0.4818 times
`e^(c_O) e^(0.42887 s)`, against GOLD's level (§10.69); the peak ratio by `peak_ap` bin.

**The outcome (2026-12-21, §10.73 step 3).** No candidate enters; nothing is selected; R1 changes no form (B7, D-39).
`r1_gradient` fails G and passes A: its `T′₁₂₀` rests at 27–48 K/km in all 17 fits, inside the published range, so
§10.73's first prediction (on 50 K/km) is refuted. `r1_gradient_composition` fails D, A and B4, and
`r1_gradient_composition_helium` fails D, A and B4: in 15 of their 17 fits `c_O` sits at its lower bound −1, while
`T′₁₂₀` falls to 16–29 K/km, as the second prediction says. L and L′ and the sphere arms were not run, as this row
registers; the verdict prints them as failing for "not printed". m stays 3 for this batch.
