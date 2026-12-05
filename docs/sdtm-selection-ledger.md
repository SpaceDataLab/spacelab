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

## Every form the harness has read

The harness reads a form only by its name. `tools/evaluate-sdtm.py run --field` takes a key of its `FIELDS`
and nothing else, and `tools/uncertainty-scores.py` scores the methods of its `METHODS`. These two registries
are the harness's log of forms: a form scored on the harness's folds is a key in one of them. No key has left
`FIELDS` since the harness began on 2026-11-01 (its git history, read 2026-12-05). The run directories under
`data/validation/sdtm-eval/` hold one directory per key that was run; they are not committed.
`tools/check-sdtm-ledger.py` (in `just gates`) holds the table below to the registries. A key with no row, a
row with no key, or a count in the next line that differs from the rows makes it red. Where the run
directories are on disk, each one must name a key.

**31 forms in the harness's registries, 23 of them read since 2026-11-11.** Before 2026-11-11 the harness read
eight forms. Six are rows 3–7 above or their limits, read again by §10.36. `centred` is §10.36's window of the
flux, which row 9 also rejects, and `bins6` is the shipped uncertainty. Since then it has read 20 fields of the
density and 3 rival uncertainties. Two ablation rungs, `two_constant` and `nitric`, restate the two sides of row 3.
The harness read them on the eleven storm-out folds as well, which row 3 never had, so they count again here. The
table adds to rows 1–8's "at least 25", and so the paper's statement of the forks is at least 25 + 23 = 48 forms
read on the same five families.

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
| `nitric_flux_wang` | `evaluate-sdtm.py` | 2026-11-11 | §10.46, `e1a9ef4` | family, storm, storm protocol | A candidate of Ф23.AA's batch (D-35) |
| `flux_memory` | `evaluate-sdtm.py` | 2026-11-11 | §10.48, `04ad815` | family, storm | A candidate of Ф23.AA's batch |
| `flux_memory_fit` | `evaluate-sdtm.py` | 2026-11-11 | §10.48, `04ad815` | family, storm | Nothing: its interval spans 0 |
| `degree3` | `evaluate-sdtm.py` | 2026-11-12 | §10.49, `0b3ffac` | family | Fails the contrast rule written before its folds ran |
| `boundary_latitude` | `evaluate-sdtm.py` | 2026-11-12 | §10.49, `0b3ffac` | family | Fails the contrast rule written before its folds ran |
| `flux_latitude` | `evaluate-sdtm.py` | 2026-11-12 | §10.49, `0b3ffac` | family | Nothing: read after the data, descriptive |
| `flux_boundary_latitude` | `evaluate-sdtm.py` | 2026-11-12 | §10.49, `0b3ffac` | family, storm | Read after the data: it goes to the blind test as B5, and becomes a choice here only if B5 holds |
| `no_swarm` | `evaluate-sdtm.py` | 2026-11-12 | §10.49, `0b3ffac` | family | Read after the data: Swarm stays in training |
| `continuous` | `uncertainty-scores.py` | 2026-11-12 | §10.50, `9c77a80` | family | The better forecast by log score and CRPS, short of the target; Ф30.Q ships it opt-in (D-36), so it is chosen on these folds |
| `conformal_bins` | `uncertainty-scores.py` | 2026-11-12 | §10.50, `9c77a80` | family | Nothing: buys nothing |
| `conformal_continuous` | `uncertainty-scores.py` | 2026-11-12 | §10.50, `9c77a80` | family | Nothing: buys nothing |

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
