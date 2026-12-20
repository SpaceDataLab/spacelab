# Limitations and the uncertainty budget

An access window printed to the millisecond is a lie if the orbit it came from is uncertain by
kilometres. This document separates the two uncertainties `spacelab` actually has — the **engine**,
which is what this codebase controls, and the **input ephemeris**, which it does not — so that no
result is quoted to more precision than it holds. Without this separation, validation is theatre:
you can match a reference to nanoseconds and still be seconds wrong about reality.

A row that a results record cites (`spacelab-scenario`, plan 20 Ф34.H) carries an anchor
`<a id="lim-…">`; the id stays when the row's text changes, and `crates/spacelab-scenario/tests/run.rs`
fails when a cited id is not here exactly once.

## The two budgets

| Source | Magnitude | What sets it |
|---|---|---|
| **Engine — frame chain** | ground track **2.3 mm** vs Skyfield over 1.6 h, against an 11 mm bar (`spacelab-sgp4/tests/ground_track.rs`, C1) | our TEME→ITRF and geodesy vs an independent lineage |
| **Engine — event edges** | access-window edges **92 µs** from Orekit (`docs/comparisons.md`, C2) | the TEME→ITRF path and the two SGP4 transcriptions. *Not* mainly root-finding: every edge lies within 25 µs of the root of its own elevation (`spacelab/tests/access_oracle.rs`, G2) |
| **Engine — integrator** | DOP853 order-8 verified to **~1e-29** in CAS; energy bounded, not drifting, for the symplectic methods | the numerical method, measured, not assumed |
| <a id="lim-eop-zeroed"></a>**Earth orientation** (if zeroed) | **38.0 ms** of pass-edge shift, measured — 464× the residual that remains once it is supplied | `ΔUT1 = −0.481 s` at the fixture epoch turns the Earth 7.2″, ~223 m at the equator, which a ground track sweeping at ~6.9 km/s crosses in tens of ms. Every coverage test now names an [`EopSource`]; zeroing it is `EopSource::NoEop` and is a declaration |
| <a id="lim-refraction"></a>**Model — atmospheric refraction** | pass edges **0.8 s** at a 10° mask to **20 s** at the horizon, one-signed (`spacelab/tests/refraction_in_access.rs`) | the elevation geometry is geometric by contract; **the conversion is now a constructor** — `Refraction::elevation_mask`, `ElevationDetector::apparent`, `Sensor.elevation_apparent`, `elevation_mask_apparent` — and a caller who states a geometric mask still gets one |
| <a id="lim-light-time"></a>**Model — light time** | range **51.8 m** at the horizon, line of sight **1.79″–5.30″** with a range-independent `|v|/c` ceiling of 5.30″ (`spacelab/tests/light_time_in_measurements.rs`) | the measurement geometry is instantaneous; the solver exists and nothing calls it by default |
| **Input — TLE / SGP4** | **1–3 km/day**, along-track dominant | the element set's own accuracy and SGP4's mean-element theory |

The engine terms are three to five orders of magnitude below the input term. **The TLE error is the
floor**, and everything the *engine* does is comfortably inside it.

The refraction and light-time rows are the exceptions, and they are a different kind of term: not
engine limits but models left out, biases rather than scatter, and each overtakes the TLE floor in
the regime it belongs to — refraction as the mask approaches the horizon, light time whenever the
question is a *measurement* rather than a pass time. They are listed here rather than under
"modelling simplifications" alone because a budget that omits them is wrong about which term
dominates.

The two are not the same size against the same yardstick, and it matters which question is being
asked. For a *pass time* the light-time term is negligible: 51.8 m of range at the horizon is 7 ms
of pass time at 7.5 km/s, well inside the TLE floor. For a *measurement residual* it is the
dominant modelling term by two orders of magnitude over the engine — which is why it sits in this
table under the estimation path and not under coverage.

## What the TLE error means for an access window

A LEO satellite moves at ~7.5 km/s. A **1 km** along-track position error is therefore about
**0.13 s** of pass-time uncertainty; a few days off the TLE epoch, at a few km/day, is **0.5–2 s**.
This is the *real* uncertainty on a rise/set time — three orders of magnitude larger than the engine's
82 µs agreement with Orekit, and larger still than the millisecond a root-finder can resolve.

So a coverage product should report access windows to about a **second**, and a max-gap revisit to
about **a minute**, when its input is a TLE. Reporting them tighter is false precision: the extra
digits are the engine's, not the world's.

That second holds at a working mask of 10° or so. Take the mask down toward the horizon and the
refraction row above takes over — 20 s on a grazing pass — and the answer is no longer uncertain by a
second in either direction but systematically late to open and early to close.

## The consequence for the strong claims

- **"Access-window edges to the millisecond"** — true of the *engine* (C2: 82 µs), false of the
  *answer* when the orbit is a TLE. Quote the second.
- **"Revisit gap of 1.2 h"** (`constellation` tests) — the *hours* digit is real; do not defend the
  minutes against a TLE-sourced ephemeris.
- **The only way past this floor is better input**, not a better engine: orbit determination from
  tracking observations, which is exactly what `spacelab-estimation` exists to do (square-root
  information filter, `notes/14`). With a precise state and a real force model, the engine's
  millimetres and milliseconds finally become the answer's, and this budget is rewritten around the
  covariance of the fit rather than the TLE.

## Numerical floors that depend on where the state sits

Most of this document is about the *world* being less certain than the engine. This section is the
one place where the engine's own arithmetic is the limit, and it is reachable from the crate's own
domain rather than hypothetical.

**A sigma-point filter's accuracy depends on the magnitude of its state.** The scaled unscented
transform perturbs the mean by `γS`, and at the Van der Merwe default `α = 1e-3` that is a
*thousandth* of a standard deviation. An ECI position in metres against a converged metre-level
covariance therefore asks `f64` to resolve a `1e-6` perturbation on a number of order `1e7` — and the
weights that then combine the cloud are `±1/α² = ±1e6`.

Measured by `spacelab-estimation/examples/srukf_origin_sweep.rs`: one SR-UKF update on a linear
problem with `P₀ = diag(1e-6, 4e-6)`, `σ = 1e-3`, `h(x) = x₀ + x₁`, against the closed-form Kalman
gain, sweeping `|x̂|`. Relative error in the posterior correction and in the posterior covariance;
the last column is the covariance-form `unscented_transform` on the same decade.

| `\|x̂\|` | mean (before) | mean (now) | covariance (now) | plain transform (before → now) |
|---|---|---|---|---|
| 1e0 | 1.8e-7 | 5.6e-8 | 8.6e-11 | 8.2e-11 → 8.2e-11 |
| 1e3 | 2.4e-4 | 1.3e-9 | 1.8e-8 | 2.7e-7 → 4.6e-8 |
| 1e5 | 7.6e-3 | 8.7e-8 | 7.7e-7 | 3.6e-4 → 7.6e-5 |
| 1e6 | **1.1e-1** | 2.3e-7 | 7.7e-7 | 4.9e-2 → 2.6e-3 |
| 1e7 | **9.9e-1** | 9.9e-4 | 2.0e-3 | 3.2e-1 → 1.6e-1 |
| 1e9 | **9.9e-1** | 3.8e-3 | 5.4e-2 | 5.2e4 → 2.6e3 |

"Before" is the direct `Σ Wᵢᵐ Yᵢ`, whose intermediates are a million times its own answer; "now"
accumulates every cloud from its own centre point (`unscented::centered_residuals`), which is the
same number in exact arithmetic. That buys five orders of magnitude at `1e6` — a converged LEO fit in
metres — and turns a filter that was returning noise at `1e7` into one that is right to 1e-3.

What is left is not the accumulation. `sigma_points` can only offset the mean by `γS`, and on a state
of 1e7 that offset is itself quantized at `ulp(1e7) = 1.9e-9`, so the measurement function is handed
a perturbation already `ulp(x̂)/γS ≈ 1e-3` wrong. **Past `|x̂| ≈ 1e6` with a metre-level covariance,
the state has to be re-centred by the caller** — filter a deviation from a reference trajectory, not
an absolute position — because no arrangement of the arithmetic inside the filter reaches past that.

The covariance-form `unscented_transform` gives out two decades earlier than the square-root filter
(2.6e-3 against 7.7e-7 at `1e6`): its centre weight `W₀ᶜ ≈ −1e6` multiplies the *square* of a mean
offset that is zero in exact arithmetic, so what it multiplies is rounding. Prefer
`SquareRootUnscentedKalman` when the state is large.

**The `k`-fold coverage area loses digits where three or more cap circles nearly coincide.**
`kfold_areas` (Ф31.D) cuts each circle at its crossings with the others. Circles `δ` apart that pass
through one point cross there at an angle of order `δ`, so rounding moves those crossings by about
`2⁻⁵³/δ` along the circles and can swap their order; `δ` is a set's largest
`angle(c_i, c_j) + |ρ_i − ρ_j|`. Measured against the same arcs at 60 digits on 336 random sets of
three or four such circles, `δ` from about `10⁻⁶` to `10⁻¹²` (2026-11-25; the test
`near_coincident_corpus_within_its_bounds` prints the table again from the sets that
`derivations/kfold_coverage_area.gp` writes and checks): left apart, the areas were off by up to
`6.3 · 2⁻⁵³/δ`; moved onto one circle, by up to `3.3 δ`. Once three or more circles chain by pairs
within `2⁻²⁸` in centre and in half-angle (each such pair at most `δ = 2⁻²⁷` apart), the code moves
them and returns `snap_bound`, which held every measured error 4.4 times over; otherwise no bound is
returned. The worst error the shipped code made on the corpus was 2.2e-8 sr, in the `10⁻⁸` decade.
Circles more than `10⁻⁶` rad apart (6 m on the ground) lose at most about 7e-10 sr by the worst
constant; the `10⁻⁶` decade measured 2.2e-10 sr.

<a id="lim-long-run-coverage"></a>**Long-run coverage finds the extrema of `h±` from samples, and the incommensurate case is a declaration.** `long_run_coverage` (Ф31.F) takes the total variation of the boundary curves `h± = κu − α ± Δ` over the extrema it finds: 64 samples a piece between band edges, each sampled turn refined by golden section. Two extrema closer together than the samples are missed and cost twice the height of that wiggle; on the gates' 21 cases nothing was missed (`ν` within 7e-16 of the 60-digit roots of `h′`), but no bound covers every orbit. A floating-point `κ` is rational, so `Rates::Incommensurate` is the caller's statement that the track does not repeat over the time that matters; the time average then equals the space average only in the limit, and a finite span of an orbit near a short repeat track (`κ` near `Nd/Np` with small `Np`) can sit up to `1/Np` from `P` at one ground longitude (the commensurate bound). The orbit is circular with constant rates, the footprint a spherical cap of fixed half-angle on a spherical Earth; eccentricity, a varying altitude and the oblate Earth are outside it. Rates the M0 analysis of plan 18 listed differ in `ν` by up to 0.2 % (0.1111773 against 0.1113953 for the first case); the rows here come from the 60-digit route (two quadratures, the roots of `h′`), which the code matches to 7e-16; the simulation, at 2e-4 standard error, cannot separate the two.

**A repeat track's swath rule takes the track near a crossing as its tangent great circle, at the equator.** `RepeatTrack::equator_covered` (Ф27.D) covers the equatorial arc `|x| ≤ asin(sin(W/2R)/sin i′)` about each crossing on a sphere of radius `R`. The true track curves away from that circle as the Earth turns under it. At the swath's edge the distance from the equatorial point to the true track, a 60-digit minimum over the argument of latitude, differs from the rule's by 4.5e-8 (relative) for 233/16 at 98.2° with 185 km, 1.3e-7 for 143/10 at 98.62° with 290 km, 2.5e-6 for 385/27 at 98.65° with 1270 km, and 1.7e-4 for 15/1 at 51.6° with 2000 km (`derivations/repeat_track_gaps.gp` (d') prints them). A gap within that much of the swath is decided by the model, not by the track; the decision's allowance covers rounding only. The rule speaks for the equator, where gaps are widest for a near-polar track; it says nothing about other latitudes, where the ascending and descending crossings are two copies of the node set shifted by a non-integer amount, and their union need not keep the three-gap form (at the equator the shift is `Np − Nd` half-slots, an integer, and it does). The orbit is circular and its rates enter only through `κ = Nd/Np`.

<a id="lim-eclipse-beta"></a>**The eclipse fraction near its onset is bounded in β, not in the fraction.** `eclipse_fraction`
(Ф31.G) leaves 0 as a square root: with `d = β* − |β|`, `πf ≈ √(2 tan β*·d)`. An error `δ` in β
therefore moves `f` by up to `(κ/π)·√(2 tan β*·δ)`, `κ = (β*/2)/sin(β*/2) ≤ π/(2√2)`, and no bound
in `f` alone is uniform there. The computed `f` is the exact fraction at a β within `8u·tan β*` of
the input; at 700 km (`tan β* = 2.078`, `κ = 1.0545`) that is up to 2.9e-8 of `f` at the onset,
and away from it the measured error is 1 ulp. The β the analytic Sun gives is good to `0.0132°`,
which moves `f` by up to 0.0104 (62 s of the 98.8 min revolution), only near the onset. The
cylinder ignores the Sun's disc: at 700 km the penumbra adds at most 0.0472 of a revolution (280 s)
to it, 264 s at `β*`, and `conical_eclipse` gives both cones. The seasons rest on a circular orbit,
its mean plane turning about the pole of date at the epoch (which moves `20″` a year), and on
`AnalyticSun`, which is refused more than a Julian century from J2000.

<a id="lim-power-budget"></a>**The power budget is one flat panel on a circular orbit, lit by the Sun alone.** `power` (Ф31.K) averages the clipped incidence cosine over a revolution in which the orbit plane and the Sun are fixed and the radius is constant; an eccentric orbit, a plane that turns within the revolution and a load that varies are outside it. One flat panel: no shadowing of the panel by the body or by another panel, no cosine-loss curve beyond the clipped cosine, no albedo or Earth infrared on the panel (both are in `earth_radiation.rs`, not here). Degradation is a constant fraction a year and the temperature term is linear in `ΔT`, which the caller gives; the coupling to the panel's temperature (plan 20 Ф34.E) is not closed. The irradiance is the IAU 2015 nominal `1361 W m⁻²`, which the measured value leaves by about 0.08 % over a solar cycle. The cylinder's shadow is sharp; with the cones the penumbra is taken as dark at one end of each enclosure and lit at the other, and the true value lies between them (tested on the partial penumbra of `lighting_ratio`). The depth of discharge is the energy drawn per revolution, an upper bound on the drawdown between any two instants of a periodic revolution, exact when all of the deficit falls in one arc; the battery is an energy store with two constant efficiencies, without voltage, temperature, ageing or a charge-rate limit. The half-angle near the eclipse's onset carries the eclipse module's band in β (above), which the budget's gate allows for. Over a study the budget is evaluated at samples; between them `margin_floor` bounds how far the margin's lower end can fall, from the rates of β and of the Sun's distance (510 m/s, `AnalyticSun`'s series) over half the longest gap, so the study's floor is a proven lower bound under H-libm, not outward-rounded, and not the study's minimum: it is as loose as the bound over a whole box, the box as wide as the step makes it (1° of β for a daily step), so on the daily samples of the library's tests it lies 77 000 J to 237 000 J below the least sample, where the instants between samples fall at most 1 400 J below it; the largest fall over a box reaches 70 % of that box's bound (14 % or more wherever the margin moves), and the bound shrinks with the step, linearly away from the eclipse's onset and as its square root there. A step so long that the nearer distance leaves the cones' domain refuses the output.

<a id="lim-sensor-calculators"></a>**The design-time sensor calculators are first-order closed forms on a sphere that does not turn.** `design` (Ф31.N) takes the Earth as a sphere of the caller's radius and the look in the plane of nadir; an ellipsoid enters only through `ground_displacement`, which needs the hit point and its normal from `geoloc`. The GSD is the local scale, the derivative of the ground point times `ifov`, not the arc between the pixel's edges (a part in `ifov²`); the swath's edges are rays, with no terrain. The MTF is that of a clear circular pupil (no central obscuration, no aberration, no defocus), a box detector, a linear smear and Gaussian jitter; sinusoidal vibration, TDI phasing and the image chain's processing are not modelled, and no RER or edge overshoot is computed from the MTF. The SNR is an axial pixel of a Lambertian scene at one effective wavelength (no `cos⁴` fall-off, no spectral integral, no quantisation noise); with no dark current and no read noise it is `√S`, finite, because the shot noise is the signal's own. The SAR forms assume a circular orbit over a sphere that does not turn (no Doppler centroid, no Earth rotation in `v_g`), ideal rectangular spectra (no weighting window: a window broadens the resolutions by its own factor, 1.5 in Kononov's example), stripmap only (no ScanSAR, TOPS or spotlight), and the antenna gain towards the cell as the caller gives it; the ambiguity-to-signal ratios are not computed, only the PRF constraints. The NESZ is the noise-equivalent `σ⁰` of the processed image under the linear-FM approximation of the Doppler. The pulse-timing verdict errs on the refusing side by `8u·(t_f + τ)`. GIQE 5 (`giqe5_niirs`, NGA's *GIQE Version 5.0* of 2015, read at source) is a regression, not a derivation: its coefficients predict a well-enhanced panchromatic image's NIIRS with a standard error of 0.28 to 0.40 NIIRS, and the document finds it less precise below an SNR of 5; elevations below the 8.9° of its data are refused (its §5 says 8.5°), and its assumption of `Q = λN/p` between 1 and 2 is not checked, because `Q` is not an input. The RER and the SNR are the caller's: the document defines neither from an MTF or a radiometry, so the module's MTF chain and pixel SNR do not feed them, and no RER is computed from the MTF. Its smear model, equation (6), is not shipped. GIQE 3 and 4 are not shipped: they need the edge overshoot and the noise gain of an enhanced image, which the document defers to another reference, it calls GIQE 4 obsolete, and its Table 1 leaves RER = 0.9 to neither of GIQE 4's branches.

<a id="lim-thermal-one-node"></a>**The thermal balance is one node, no conduction.** `thermal` (Ф34.E) treats the spacecraft as one isothermal node that exchanges heat with space through one flat plate: no gradient inside the node, no conduction or radiation between parts, no heat leak through the rest of the body, no view of the plate to the body and no shadowing of it. The plate is fixed in RSW, so its view of the Earth is constant over a revolution; inertially fixed and Sun-tracking radiators are not covered. Its optics are grey and diffuse (`ε` absorbs the Earth's infrared as well). The Earth is a sphere of uniform albedo and infrared exitance, the ECSS-E-ST-10-04C averages 0.3 and 230 W m⁻² by default, which the standard itself spreads over 0.05–0.6 and 150–350 W m⁻²: the caller gives the hot and the cold case its own. The albedo is **bounded, not modelled**: between the cap's least and greatest solar zenith, 8 % of the albedo apart over the sub-solar point at 550 km and far wider towards the terminator, where the upper end can be thousands of times the albedo that actually arrives; the hot case therefore errs high, which rule 13 asks, and by more than a model would. The electricity the cells draw off is taken from the direct sunlight only, as the power budget counts it. The orbit is circular with the Sun and the plane fixed over the revolution, as in `power`; the time constant is linearised about the orbit-average equilibrium; the periodic extremes carry the shooting's `10⁻¹² T` and the integrator's tolerance. Every value is under H-libm, not outward-rounded. `earth_radiation.rs`, the Knocke map of the non-uniform Earth, is not used: it returns the net flux vector for radiation pressure, which for a plate cut by its own plane is the front less the back, not one face's irradiance.

<a id="lim-lifetime-screening"></a>**A lifetime verdict is a screening, never a certificate.** `lifetime_screening` (Ф31.J, D-48) holds each rule as a record of the public text it was read from: ESA ESSB-ST-U-007 Issue 1 (2023-10-30) 5.4.2.3 a.1 and b.3, IADC-02-01 Rev. 4 (2025-01-16) 5.3.2, 47 CFR 25.283(e) (effective 2024-09-09), and the EU Space Act proposal COM(2025) 335, whose Annex V 3.4.2 sets no number and so never gives a verdict. Only the lifetime part of each clause is screened: ESA's cumulative collision probability below 10⁻³ is not. ISO 24113:2023 and ISO 27852:2024 were not read, and none of their clauses is implemented. No text defines a year, so `n` years is read as `n·365` to `n·366` days and a verdict needs the whole window on one side of both. The window is Ф23.F's split-conformal one, calibrated at leads of 7 to 1 095 days on the error of an ensemble median with a fitted ballistic coefficient; at 5 and 25 years, and at the 90th percentile, its coverage is not measured, and a radius used there is the caller's assumption. The solar-cycle sweep spaces its starts over 11 Julian years (ESSB 6.2 f NOTE 1); its percentile is the nearest rank over the starts, past the horizon it is censored and can fail a rule but never pass one, and one member whose propagation broke down leaves the verdict undetermined. Each start needs an atmosphere: the measured indices end today, so a start whose decay runs past them reads a scenario (`lifetime_drivers::Scenario`), and the Sun's guess is then part of the answer. A `spacelab-scenario` `LIFETIME` output chooses no scenario unless it asks for one with `FORECAST = ANALOG_CYCLES` (`#lim-lifetime-forecast`): without it, a start whose span leaves the measured history, or the 40 days before its last observed one whose centred 81-day mean holds a forecast, is refused `SPACE_WEATHER`. At an end-of-life eccentricity of exactly 0.3 the clause names no percentile; the 90th is taken. King-Hele's equations assume a static, non-rotating, spherically symmetric exponential atmosphere with one scale height read at the perigee, and `e ≤ 0.2`; their truncation is bounded by `K_a e³` and `2K_e e²` relative, the scale height's change with height is not, and co-rotation is folded into the ballistic coefficient by the caller. They are the fast route and a check: the route that reads NRLMSISE-00 and SDTM-1 is `lifetime`'s DSST decay.

<a id="lim-lifetime-forecast"></a>**A lifetime forecast replays the past cycles a history holds, and it is a guess, not a measurement.** `FORECAST = ANALOG_CYCLES` (Ф31.J) runs each start once per earlier solar cycle the space-weather file names, aligned on the minima `lifetime_drivers::cycle_minima` finds in the observed F10.7 (the 361-day centred mean every 30 days, each minimum within 15 days of that mean's lowest point), and holds the last observed day's indices as the persistence baseline. What it does not cover: a Sun outside the range of the cycles in the file (a cycle weaker or stronger than every past one, or a grand minimum); the phase of a start more than one cycle past the last minimum, which is counted from that minimum, so its members drift out of step as cycles differ in length; the next minimum's date, which no member knows; any geomagnetic storm but the analog's own, unscaled, so the storms of the forecast years are those of the past cycles; the cycle-to-cycle trend in the density (the secular cooling of §10.43); a member per offset around each phase (§10.37 drew three, ±183 days; this draws one); and a start whose span no past cycle reaches in the readable history, refused `NO_ANALOG_CYCLE` — CelesTrak's SW-All file fetched 2026-11-12, observed from 1957-10-01 to 2026-11-11, gives a start on 2027-01-01 five past cycles at a 5-year horizon and three at 25 years, since a cycle's replayed span must end inside the observed days, and the recent cycles drop out as the horizon grows. With two to five members the percentile is a nearest rank over very few draws, the window `[T e^{−r}, T e^{r}]` around it is `SAMPLED`, and it encloses neither the members' spread nor the future lifetime: `r` was calibrated on ensemble medians at leads of 7 to 1 095 days (§10.37), not on this ensemble at 5 or 25 years. The relaxation `τ = 730` days of each analog's flux ratio was chosen on flux before 1990 alone and is not refitted to the file.

**Launch geometry is a direct ascent on a sphere, and the dispersion maps are first order.** `launch`
(Ф31.O) solves the triangle between the site, the node and the pole at the site's **geocentric**
latitude, with the site standing for the injection point: a dog-leg or a downrange injection is
another triangle. Passed the geodetic latitude instead (up to `0.19°` larger), the reach narrows,
which errs on the refusing side, but the azimuth and the node move. The reach verdict refuses the
1.2e-16 rad band between `PI` and `π` at the retrograde edge, which is reachable. The node is on the
mean equator and equinox of date from GMST82; nutation (up to 1.1 s of local time), polar motion and
`ΔT` in the precession angles are left out. The maps from `(δa, δe, δi, δΩ)` to the node's local time
and to the lifetime are first order: the lifetime's second-order term is `δa/(2H)` of its first
(4 % for 5 km at `H = 60` km), and the Monte Carlo of `tests/launch.rs` shows its mean. At `e = 0`
the eccentricity enters only at second order, as `2e²Ω̇` in the node rate and as a faster decay
that the lifetime map, a circular decay through a static atmosphere, does not carry.

**The GPU conjunction screen works in binary32 and widens no threshold.** From 4 096 objects
`pairwise_min_approach` (`spacelab-gpu`) runs its all-pairs screen in WGSL `f32`. WGSL rounds
`+ − *` to either neighbour, not to nearest, and computes `sqrt` as `1 / inverseSqrt`, within 2 and
2.5 ULP (W3C WGSL, Candidate Recommendation Draft of 28 November 2026, §15.7.4). Under those rules,
at window 0, each output is within `C·D`, `C = 7·2⁻²³(1 + 2⁻¹⁶) < 8.35e-7`, of the exact least
separation `D` of the `f32` states it is given (`derivations/gpu_screen_bound.mac` and `.gp`). A
caller who rounds `f64` states to `f32` adds the input rounding, `√3·ulp32(L)` for coordinates within
`L`. At `D = 10 km` the output is then within 0.875 m for `|x| < 2²³ m` (LEO), 6.94 m for
`|x| < 2²⁶ m` (out to GEO) and 21.9 mm for `|x| < 2¹⁷ m` (a cell-relative frame). The bound needs
every pair's `f32` points at least `2⁻²⁰ m` apart; at GEO, two objects within 4 m of each other can
round to one `f32` point, and that pair is outside the bound. Two parts are missing (Ф34.D-2).
With a window the bound does not hold: the rounding of `Δv` times `t`, a velocity term
`ulp32(v)·window`, and of the sum `Δr + Δv·t`, which rounds at the size of its terms and not of the
result, are not derived yet. And the kernel does not widen the threshold: a caller who compares its
outputs with a threshold must add the margin to the threshold, or the screen can drop a pair the
`f64` path keeps.

## What an event scan can miss

`spacelab_coverage::find_events` samples `g(t)` at a fixed step and refines each sign change between
two samples by Brent. **Two crossings inside one step are not reported.** Both samples then lie on
the same side of zero, so a pass, an eclipse or a contact shorter than the step is lost, and nothing
in the result shows it. An odd number of crossings inside one step is reported as one. The step is
the caller's choice, and the scan cannot check it. `tests/event.rs` plants a pass 0.1 long between
two samples 0.5 apart, and the fixed scan reports nothing.

<a id="lim-scan-floor"></a>`access::windows` avoids this limit, down to a floor. It steps by `|g| / max_rate`, where
`max_rate` bounds `|dg/dt|`, and `g` cannot reach zero before the end of such a step.
`find_events_rate_bounded` uses the same step rule for any event function with a rate bound, and on
the planted pass it finds both crossings at their exact times. The guarantee of both scans has a
scope:

- It holds only if `max_rate` bounds the rate of the `g` that is evaluated. With a bound a hundred
  times too small, the same test loses the pass again.
- The step never falls below a floor: a billionth of the scan span, and at least four ulps of its
  bounds. Two crossings closer together than the floor can still share a step. Over one day the
  floor is 86 µs.
- A loose bound costs steps, not answers. Near a crossing where `|dg/dt|` is the fraction `r` of
  `max_rate`, each step closes only the fraction `r` of the distance that remains.

<a id="lim-zone-boundary"></a>A zone scan (`spacelab::access::ZoneConstraint`) has one more floor. Its
function is the extreme of the elevation over the zone, found by branch and bound to a tolerance of
`1e-6 m / h` in sine at the satellite's height `h`, and a zone's boundary is itself 1e-6 m wide
(`spacelab::zone::ON_EDGE_M`). Where the search ends within that tolerance of the mask without
deciding, the extreme it reached decides, so a window in which the zone's extreme passes the mask by
less than a micrometre at the satellite's height can be lost.

## Modelling simplifications currently in force

- <a id="lim-separation-scope"></a>**Minimum separation is per Walker shell.** The scenario runner's
  `MINIMUM_SEPARATION` is the closed form of `spacelab_constellation::walker_min_separation` for the
  satellites of one shell. Pairs across two shells, and the explicit orbits of a scenario, are not
  screened; the closed form holds only while every node and argument of latitude of the shell turns at
  common rates (two-body or secular `J2` motion of a circular shell), not under drag or tesseral terms.

- <a id="lim-export-drawing"></a>**An export draws; the study computes.** The GeoJSON and CZML exports
  of a study (`spacelab_scenario::to_geojson`, `to_czml`, Ф31.P) carry every computed number to the
  bit with its kind, and draw the geometry from them. A drawing is straight between its points in
  longitude and latitude (RFC 7946 §3.1.1), so it departs from the true curve between them, by an
  amount not bounded here: a ground track is its samples joined straight, `STEP` apart; a zone is
  its geodesic edges sampled at most 50 km apart; a footprint is the 360-gon inscribed in its cap,
  each vertex on the cap's boundary to rounding. Joined by great circles instead, that polygon dips
  inside the cap by `θ − atan(cos(π/360) tan θ)`, at most `atan((1 − c)/(2√c))` with
  `c = cos(π/360)`: **1.903 883·10⁻⁵ rad, 121.43 m** on a sphere of radius `a`, whatever the cap's
  size (`derivations/footprint_ngon_sag.mac`, PARI/GP second engine). Near a pole a straight segment
  in longitude and latitude departs from the great circle by more. Each footprint vertex is the
  point of WGS 84 on the ray through the cap's boundary direction, since the cap lies on the sphere
  of `lim-two-nadirs`. A zone holding both poles whose complement crosses the antimeridian has no
  drawing in this version: the export refuses it, typed (`ExportError::Zone`).

- <a id="lim-collision-exposure"></a>**Collision exposure is the user's flux, the tracked catalogue
  and a kinetic gas.** `spacelab_estimation::exposure` (Ф31.M) ships no debris population model
  (D-54): the flux table of `cumulative_collision_probability` is the caller's, through a
  cross-section in m⁻² s⁻¹, so a table per unit area of a randomly tumbling one-sided plate (the
  convention printed fluxes may use) must be scaled to it first — by 4 for an isotropic field.
  ECSS-E-ST-10-04C's printed reference fluxes are not shipped. A spatial density from a catalogue
  (`spatial_density`) counts only what the catalogue holds: CelesTrak's public catalogue is the
  tracked population, roughly 10 cm and larger in LEO, and nothing smaller; it is averaged over
  latitude and longitude, so a shell's density at high latitude is understated for a population
  of near-polar orbits. The encounter rate `ρσw` is a kinetic gas: rectilinear encounters,
  positions uniform over the screening cross-section, a mean relative speed `w` that is the
  caller's, or `(4/π)√(μ/r)` only for circular orbits whose normals are uniform on the sphere —
  the real LEO population is not, and its `w` depends on the candidate's inclination. The
  manoeuvre-rate bracket of `pc_threshold_radii` holds for an isotropic Gaussian error in the
  encounter plane, the same for every conjunction, and a hard-body disc; real covariances are
  far from isotropic. The probability errs high only relative to the exposure it is given, and
  rests on libm's `expm1` within 8 ulp, which is not an H-libm row (0 ulp measured on the test
  rows). A conjunction count from the screen is over-dispersed by repeated encounters of one
  pair, so the kinetic count is its mean, not its spread.

- <a id="lim-contact-plan"></a>**A contact plan is a link budget on a sphere, the user's loss and no
  schedule.** `spacelab_sensors::comms` (Ф31.I) takes the slant range on a sphere of radius
  6 378 137 m at the altitude of the satellite's circular orbit above it, while the scan judges the
  elevation from the station on the WGS 84 ellipsoid, at its height and along its geodetic zenith;
  the two differ by the station's height and by the ellipsoid's departure from the sphere at its
  latitude (21.4 km at the poles), which moves the slant range and so each step's break-even
  elevation. The atmospheric loss is the caller's zenith figure times the cosecant of the elevation,
  a flat-atmosphere law that grows without bound towards the horizon (the floor of 10⁻⁴ rad keeps it
  finite): no gas, cloud or rain model is run, and no rain-fade statistics, so a margin for an
  availability is the caller's to put into the required `C/N₀`. No pointing or polarisation loss,
  no antenna pattern over elevation, no Doppler. The rate steps switch at their elevations at once,
  with no hysteresis or acquisition time. The station takes every satellite at once: half-duplex
  operation, antenna slew and handover, and scheduling among satellites it sees together are not
  modelled, so two satellites' volumes over one station add only if it has a channel for each.

- <a id="lim-long-run-scenario"></a>**Long-run coverage in a scenario is a torus on a sphere, fixed at
  the epoch.** `LONG_RUN_COVERAGE` (Ф31.A) hands each circular satellite and ground point to
  `long_run_coverage` (see [its row](#lim-long-run-coverage)): an Earth of radius 6 378 137 m turning
  at the nominal rate with no LOD, the ground point at its geocentric latitude, and its mask taken
  above the sphere's horizon, where the access scans take it above the ellipsoid's along the
  geodetic zenith, at the point's height; the two agree only on the equator at height 0, where
  `crates/spacelab-scenario/tests/long_run.rs` holds them together. The inclination is the plane's to
  the ITRF equator at the epoch, and the torus keeps it; under `J2_SECULAR` the runner turns the
  plane about the GCRF pole, about 0.15° from the Earth's in 2026, so its own track's inclination to
  the equator can move by twice that over a nodal cycle, which the output does not follow. The
  statistics are `ESTIMATE`s, with the tolerance the library's gates meet, not a bound at the inputs
  given: a missed pair of turns of a boundary curve lowers the passes and is not reported, and a
  count states one pass. `REPEAT` applies to every satellite of the study, and one off its cycle refuses the output; one within the tolerance has its
  node crossings drift up to a tenth of a slot over each cycle, so the cycle through the epoch is
  the one described and later ones move. Without `REPEAT` the statistics are limits over all time,
  which no finite `DURATION` reaches; the output does not use the duration. An eccentric orbit is
  refused and a rectangular field of view is not supported, neither having a fixed cap.

- <a id="lim-delta-v-budget"></a>**A Δv budget is impulsive, circular and `J₂`-only.** The items of
  `spacelab_propagation::delta_v` (Ф31.L) are impulsive burns between circular orbits and the
  transfer and phasing ellipses that join them, about a point mass; a near-circular orbit is
  treated as the circle of its semi-major axis. Plane spreading uses the first-order secular `J₂`
  node rate only: no `J₂²`, drag decay of the drift orbit, third bodies or node drift during the two
  transfers, which together move the node difference by 0.4 % in the 20-day case flown with `J₂`.
  Drag make-up holds a circular orbit through a static atmosphere at the density given; a
  co-rotating atmosphere is overtaken more slowly, so the item errs high. The avoidance allowance is
  the caller's count times the caller's Δv, an assumption, not a prediction. Edelbaum's spiral
  (`spacelab_astro::lowthrust::edelbaum_delta_v`) is an averaged optimum for long spirals at
  constant acceleration below a 114.59° plane change, with no eclipses and no `J₂`. No
  launch-vehicle performance, finite-burn loss or mass ratio enters; the budget sums magnitudes,
  which bounds any combination of the same burns from above.
- <a id="lim-report-drawing"></a>**A report's figures draw; its tables compute.** The report of a
  study (`spacelab_scenario::to_html`, `to_tex`, Ф31.Q) prints every number of the study with its
  kind in its tables. Its two figures, a ground-track map and a window timeline, are drawings: they
  keep the limits of `lim-export-drawing`, since they are drawn from the same geometry, and their
  coordinates are rounded to two decimals of the drawing unit, 0.005° of the SVG map and 0.01° of
  the TikZ one, with no kind. Labels on the map can overlap, and neither figure has tick labels: the
  captions give the graticule's spacing and the study's span. A ground track is drawn with every
  sample, so a long study at a fine step makes a large figure; how many points `pdflatex` holds in
  one TikZ path before its memory runs out is not measured. In the LaTeX, a character outside
  printable ASCII in the scenario's text (a name, the title) prints as its code point, `U+XXXX`,
  since `pdflatex` has no glyph for most of them. A gate or a limitation is a repository-relative
  link, which resolves from the root of a checkout at the recorded revision.

- <a id="lim-two-nadirs"></a>**Two nadirs, now both expressible.** Cell zeniths use the geodetic normal, while `Cone` and
  `AgileOptical` measure off-nadir from the *geocentric* one. The deflection is
  `atan(e²/(2√(1−e²)))` = **0.192 424 3°** at the surface — at geodetic latitude **45.096 2°**, not
  45° — falling to **0.177 125°** at 550 km, which is **1.70 km** of ground straight below.
  `derivations/nadir_deflection.mac` derives both the closed form and the values at height.

  `Boresight::Fixed` now takes any axis and `spacelab_earth::geodetic_nadir` produces the geodetic
  one, so the convention is a choice a caller states rather than one the crate makes silently. It is
  more general than a nadir switch on purpose: an *agile* instrument slews, and the crate could not
  express a commanded pointing at all before. **What remains** is that `Cone::new` still measures from
  the geocentric nadir, because changing what a bare half-angle means would silently move every
  existing footprint — and that no attitude *error* is modelled, this being the difference between two
  exact conventions rather than between a convention and a spacecraft.
- **Brouwer–Lyddane carries its periodic terms to first order.** Its mean motion therefore lacks
  the short-period `δa` of J2², J3 and J4, and the propagated state drifts along track from the
  zonal equations of motion: **366 m** over three revolutions of a near-circular LEO and **2.2 km**
  at `e = 0.3`, J2–J5 (`brouwer_lyddane.rs`, S1); halving J2 quarters the J2 part. The
  osculating→mean fixed point does not converge within about 8° of retrograde equatorial, which is
  refused as `MeanElementsDiverged`.
- **Eckstein–Hechler is a theory to first order in the eccentricity.** Its periodic terms stop at
  `e`, and it carries J2² and J3–J6 short periods in `a` alone, so the propagated state leaves the
  zonal equations of motion by **114 m** over three revolutions of a near-circular LEO and **1.4 km**
  at `e = 0.05`, J2–J6 (`eckstein_hechler.rs`, S1); at small J2 the residual grows as `e²`. Its
  secular rates are evaluated at `e = 0`, so the eccentricity vector's turning rate is short by the
  factor `(1 − e²)⁻²` of the J2 rate, 2e² relative. Orbits with `e > 0.1`, near-equatorial or
  within `|sin² i − 4/5| < 10⁻³` of the critical inclination are refused.
- **SDTM-1's corpus field is fitted on eight satellites, and its envelope is theirs.** It is in the
  repository and in no release yet: release 0.3.0 carries the pilot field, and the corpus field, its
  storm gain, its envelope, the drag bridges and the solar-wind field came after it
  (`docs/verification.md` §10.25). `sdtm::coefficients` was fitted on 365 214 rows of the TU Delft v02 corpus — CHAMP, GRACE A/B, GOCE,
  GRACE-FO C and Swarm A/B/C, 2000-07 to 2026-04, **225 to 545 km**, F10.7a **65.8 to 231.9**
  (`docs/verification.md` §10.25–§10.28). With each mission family held out it holds **20.8 %** MAPE
  pooled, against NRLMSISE-00's 45.7 % on the same rows, and is below NRLMSISE-00 in every flux and
  storm bin (§10.28). Outside 225–545 km the profile is an extrapolation of the Bates form. The boundary
  scale sits on its fit bound, as in every fold. The levels of the eight instruments differ by up to
  9.4 % (`SATELLITE_SCALE`); the field is GRACE-FO C's. Those densities are the producer's newest
  reprocessing, v02c, which sits below v02 where both exist: 4.4 % at the median on the same instants,
  24 % in the lowest density tercile of June 2018. Which version is right is not known. Fitted on v02,
  the other families' held-out MAPE is 0.33 points worse [+0.15, +0.52], so the field stays on v02c
  (§10.45).
  `sdtm::coefficients::UNCERTAINTY` is the width
  that goes with this — `σ` of `ln(model/measured)` 0.23 to 0.29 by regime, whose 90 % interval covers
  87.8 to 99.6 % of each family held out, and 89.2 to 90.9 % of each regime (§10.65). The daily flux excess
  saturates at about 26 sfu (`sdtm::FluxExcess`, §10.26), which took the 0.74 % of rows with an excess
  of 70 sfu or more from 79 % to 25 % MAPE. **One regime is still known to be poor: high flux in storm
  time.** There the 90 % interval covers 80.8 % of the §10.2 campaign, and on 2024-05-10 (233 against
  163 sfu) the model is 1.22–1.41 times too dense before the storm begins and 36.2 % MAPE over the
  day. That level before the storm carries most of the misses, not the storm: held out, 21 of the
  campaign rows the interval misses with the model too dense lie in a storm window, and 17 of them fall
  inside it once the model is divided by its level before that storm. Inside the storms of May 2024 and
  June 2025 the model so divided is below the measurement (`docs/verification.md` §10.48). **Inside
  225–545 km and F10.7a 65.8–231.9 sfu SDTM-1 is the recommended model; NRLMSISE-00 is
  the baseline everywhere and the model to use outside that envelope** (`docs/verification.md`
  §10.28). The envelope is `sdtm::coefficients::ENVELOPE`, `sdtm1_envelope()` and `sl_sdtm1_envelope`
  in the bridges, and each bridge has an SDTM-1 drag constructor beside the NRLMSISE-00 one; neither
  refuses an arc that leaves the envelope (§10.29). The library has no default atmosphere: every drag
  path names its model. The calibrated
  NRLMSISE-00 of §10.2 (28.9 %) is a correction fitted on the caller's own densities, and the same
  layer applies to SDTM-1.
  One convention is load-bearing and easy to get wrong: `SdtmPoint::altitude` is **geodetic** height
  above the reference ellipsoid, because that is the column the fit read (TU Delft's, GRS80) and what
  JB2008, DTM2020 and NRLMSISE-00 all take. `sdtm::REFERENCE_RADIUS` is the effective radius of the
  geopotential reduction and *not* a datum: a sphere of that radius is 21.371 km below the GRS80
  surface at the equator, so reading the two as interchangeable is a factor of 1.44 in equatorial
  density at 400 km. `sdtm::SdtmAtmosphere` takes the same geodetic closure the NRLMSISE-00 wrapper
  does, which is the way to avoid deciding this by hand.
- **SDTM-1 under-reaches the peak of the largest storms.** Its storm driver is heating with
  nitric-oxide cooling (§10.24), driven by 3-hourly `ap` over thirty-one days of history
  (`coefficients::HISTORY`: the nitric oxide's time grows as the 81-day flux falls, §10.65), and
  scaled by `(F10.7a/150)^κ`, `κ` = −1.15 (`sdtm::StormGain`, §10.27–§10.28): a storm counts 2.2
  times as much at F10.7a = 75 as at 150. Scored on Bruinsma & Laurens (2024)'s protocol over the
  203 storms the corpus covers since 2000, each satellite by the fit that held its family out (627
  comparisons), R1's peak is within ±25 % on 58 % (the frozen baseline of `e06f607`: 57 %), with
  median peak ratio 0.99 and 1.03 for single-peak storms (1.00 and 1.03); the onset is within ±3 h
  on 68 % (68 %) and the recovery within ±6 h on 81 % (79 %) (§10.65). By phase, in Wang et al.
  (2026)'s form, the measured density is 5.4 % above the debiased model in the onset, 1.9 % in main
  and recovery and 3.6 % after the storm (165 storms of 2001–2023; the baseline's 5.5, 2.0 and
  3.5 %, §10.33). The largest storms (`ap` ≥ 300) reach only 0.59 of the observed peak enhancement
  (0.63): 2024-05-10 0.50–0.58 (0.58–0.69). **A drag prediction through a severe storm should be
  expected to run low at the peak by about two fifths.** The numbers that follow in this item are
  the baseline's (§10.30–§10.32). JB2008, driven by hourly `Dst`, remains the reference on storm peaks in the
  published assessment (23.7 % mean error; SDTM-1 26.2 % on the same 16 comparisons, in sample).
  SDTM-1's deficit is at the peak, not in the timing or the storm's mean: the model's peak comes a
  median 1.5 h after the measured one, and over the storm it is a tenth low. Between storms that `ap`
  rates alike the ratio runs from 0.365 to 1.51 (storm medians at a first-day mean `ap` of 120 or
  more), so one severe storm can be off by more, either way (§10.30). USGS `Dst` as SDTM-1's driver
  made it worse (§10.15). Hourly `ap60` made it worse under the old kernel (§10.15); under the cooling
  state it recovers a fifth of the large-storm gap (0.64 → 0.71) and sharpens the peak's timing. It is
  not the shipped driver: GFZ's forecast of it reaches 72 h and is described as under development.
  Neither the nitric oxide's drive nor a fast uncooled mode lifts the largest storms (§10.30). Driven
  half by the measured solar wind and half by `ap60`, a held-out fit lifts them to 0.94 of the
  observed peak at the median, with the pooled error 20.75 → 20.45 % and the storm-day rows 23.4 →
  23.7 % (§10.31). That field is in the repository, opt-in, as `sdtm::solar_wind_coefficients` (§10.32), for
  reconstruction and nowcasting. It cannot drive a prediction: the solar wind is measured less than
  an hour before it reaches the Earth.
- **SDTM-1 does not overcool after a storm, and its saturated flux excess hides a sustained
  decline.** Its storm state cannot go below zero (§10.24), so after a storm the model returns to
  its quiet level from above. On 12 May 2024 Swarm A and C measured the density 25–27 % below the
  quiet day before the storm, above 45° N in the morning (Ranjan et al. 2024's target); SDTM-1 is
  3.6 % below that day and NRLMSISE-00 13 % above it. After the Halloween storms of 2003 the
  measured density fell 28–33 % as the daily flux fell from 257 to 190 sfu; SDTM-1 fell at most 3 %,
  because both spans are past the saturation of its daily excess (§10.26), and NRLMSISE-00 fell
  25–26 % (`docs/verification.md` §10.34). **In the days after a severe storm the measured density
  can be up to a third below SDTM-1's.** The drop is not in the storm state's dynamics: four rival
  terms held out — a boundary-oxygen factor, a quiet offset, a linear storm state and a flux-scaled
  nitric-oxide time — take 12 May 2024 at best to 9.4 % below the quiet day, against the 25–27 %
  measured (§10.46). Over the 627 storm comparisons SDTM-1 is not too dense
  after a storm on average: its post-storm `⟨O/C⟩`, measured over the model divided by its pre-storm
  level, is 1.004–1.083 in every bin of the storm's peak `ap`. So these are events, not a bias of the
  post-storm phase.
- **For a lifetime with a fitted ballistic coefficient, SDTM-1 is not better than NRLMSISE-00.** On 146
  held-out re-entries, one object a launch, SDTM-1's median `|ln T/T_true|` is 0.025 [0.004, 0.042] larger
  and its mean 0.010 [−0.003, 0.023] larger (`docs/verification.md` §10.37). A fitted coefficient absorbs the
  density's level, which is where SDTM-1 is ahead, so this test sees the shape in height and time. A decay
  reads SDTM-1 down to its 120 km boundary (`lifetime_drivers::decay_envelope`), because a coefficient fitted
  through SDTM-1 and handed to NRLMSISE-00 below 225 km brings the object down too fast. **Below 225 km the
  field is checked only through these lifetimes**, never against a measured density. The conformal re-entry
  window covers inside its stated band at every lead for both models; the analog ensemble alone is too narrow.
  The sample holds objects that did come down.
- **On years it was not fitted on, SDTM-1 is ahead of NRLMSISE-00 and JB2008.** Fitted
  on the rows before 2020 and scored on 109 221 rows of 2020–2026 at 419–542 km, it reads 21.2 % MAPE against
  NRLMSISE-00's 44.9 % and the clean-room JB2008's 26.4 % (`docs/verification.md` §10.38). In storm time,
  24 storms do not resolve its lead.
  DTM2020 was run on these rows in the development tree, and its licence keeps that comparison out of the
  public release (`docs/provenance.md` §1, D-32).
  NRLMSIS 2.x, WAM-IPE and TIE-GCM were not run, each for a stated reason.
- **SDTM-1 is thin at 200–350 km near solar minimum, in its own years and before them.** A smooth sphere of
  known area-to-mass needs a drag coefficient of 2.23–2.37 for its true lifetime. ANDE's spheres, which decayed
  in 2007–2010 inside SDTM-1's fitted years, need 2.49–2.96 under SDTM-1: it is too thin there by roughly
  7–25 %, and NRLMSISE-00, at 1.66–2.15, too dense. It is not fitted before 2001 and has no secular term, and
  there it is thin as well: ODERACS (1994–1996) needs 2.77–3.17 and GFZ-1 (1995–1999) 2.84–3.51 under SDTM-1,
  NRLMSISE-00 1.89–2.29 and 2.23–2.61 (`docs/verification.md` §10.39, §10.43). Both models need about 11 % less
  in 2007–2010 than in 1994–1996: that is the era's share, and the rest of SDTM-1's deficit stays in its own
  years. Starshine 3, at solar maximum in 2001–2003, needs 2.16–2.33 under SDTM-1. Ten spheres from four
  launches carry no interval, and below 225 km the field has no measured rows. For a low orbit near solar
  minimum, or a date before 2001, check SDTM-1 against NRLMSISE-00.
- **For a 1–3-day orbit prediction with a fitted drag scale, SDTM-1 is not better than NRLMSISE-00.** On 598
  TU Delft arcs of GRACE-FO C and Swarm at 419–543 km in 2020–2026, with the state and a drag scale fitted on
  the 24 h before and held, the median 72 h along-track error is 1 794 m under SDTM-1 and 1 802 m under
  NRLMSISE-00; the median of `ln(error under SDTM-1 / error under NRLMSISE-00)` is −0.014 [−0.071, +0.012]
  (`docs/verification.md` §10.57). The fitted scale absorbs the density's level, where SDTM-1 is ahead, and its
  day-to-day variation is no closer to the truth. No arc below 420 km was tested.
- **SDTM-1 reads part of the quiet latitude structure wrong.** On quiet days CHAMP and GOCE measure a contrast
  that SDTM-1 lacks: `100 ×` the mean `ln(model/measured)` at `|lat|` ≥ 60° minus that at `|lat|` < 40° is
  +11.4 and +12.1, +17 in the winter hemisphere, where NRLMSISE-00 reads −1.1 and +4.5. Above 400 km at low flux
  the sign turns. No latitude term tested held out removes it on every family (`docs/verification.md` §10.49).
- **SDTM-1's 90 % interval does not cover every satellite family at 90 %.** Held out by family, the worst
  family in each of the six cells is covered 82.2–87.8 %. No interval built from the model's inputs reaches
  90 % for every family: six cells, a continuous `σ(x)` and split-conformal rivals all leave one family wider
  than the rest in each cell (`docs/verification.md` §10.50). The shortfall is a scale, not a satellite's level:
  the between-satellite share of the held-out standardised residual is 0.026 [0.011, 0.106], and a level term
  with a Student quantile buys nothing (§10.67). The interval is calibrated for a satellite like the corpus's:
  held out, a family is covered 87.8–99.6 %, and its worst cell 82.2–87.8 %. **For a new satellite, ask the
  table for 95 %:** at `NORMAL_95` the six cells cover every family and cell held out at 90 %, within the
  joint sampling tolerance of 33 sets (worst point 87.3 %, CHAMP at high flux; 89.1–92.2 % elsewhere). The
  interval is 19 % wider in `ln ρ`. A per-cell scale that bounds a new family's spread also meets the target,
  but it is a worse forecast than that (`docs/verification.md` §10.70).
- **SDTM-1's composition is Jacchia's at 120 km, held fixed, and it is not a product.** Its column O/N₂ is
  52 % below GOLD's in every storm phase and latitude band, 0.49 against 1.04, where NRLMSISE-00 is 6–15 % below;
  its column does not respond to a storm, and at a fixed height its storm response is heating alone
  (`docs/verification.md` §10.42). The fit reads total mass density, which these errors can leave right.
- **SDTM-1's solar-wind field reconstructs and nowcasts; it does not forecast.**
  `sdtm::solar_wind_coefficients` (§10.32) runs its storm state hourly on `(1 − s)·ap60 + s·N`,
  `s` = 0.500, over 336 hours (fourteen days) of history that end at the hour before the sample. It
  was fitted on OMNI's hourly averages, time-shifted from L1 to the bow-shock nose, and on GFZ's
  `ap60`. A caller with real-time L1 data shifts it to the bow shock and averages it by the hour
  first. No real-time series was in the fit, and their error is not in the uncertainty table:
  whether a storm reconstructed on real-time solar wind scores better than on `ap60` alone is not
  measured. An hour without the solar wind drives by its `ap60`, so a gap degrades to the `ap60`
  drive and does not fail; the Halloween 2003 storm, whose plasma ACE did not measure, is such a
  storm throughout. The map from Newell's coupling onto `ap60`'s scale holds its end values, so a
  coupling above the strongest knot, 120 848, reads as `ap60` 534 however strong the solar wind is.
  The field moves the storm peaks, not the storm-day rows (§10.31). On the Starlink storm of
  February 2022 (`ap` 56) it overshoots: the density it predicts rises 140–188 %, where the measured
  density rises 99–123 %, and its highest orbit is 30 h early (§10.34). Its 90 % interval covers
  78.2 % of the worst family's rows in the low-flux active cell, and no campaign test runs it
  (§10.32). Each field's storm driver is its own state: the 3-hourly field's driver is not the
  solar-wind field's input, and the reverse.
- **The gas–surface models beyond Sentman carry no fitted constants, and the bridges expose Sentman
  only.** `cll_panel`, `SurfaceModel` and `langmuir_coverage` (`docs/verification.md` §10.35) take
  the accommodations and the Langmuir constant from the caller. The published Langmuir constants for
  diffuse re-emission, 1.44e6 and 3e6 Pa⁻¹, differ by a factor of two, and both reached the
  repository through citing papers only. A drag fit consistent with TU Delft's densities, and so
  with SDTM-1's corpus, uses diffuse re-emission at an accommodation of 0.85; any other surface
  model changes the inferred density by the ratio of the drag coefficients. The coefficients use one
  mean molar mass, not a speed ratio per species. The Python and C bridges expose `sentman_panel`
  only.
- **NRLMSISE-00 has no answer above 123.435 km on a flare day, and only its direct calls refuse
  with a type.** The model's thermosphere is the Bates–Walker profile, which exists only where
  `T∞ > T_lb > 0` and its gradient `g0 > 0`. The daily F10.7 term of `T∞` is concave
  (`0.00166·ΔF − 5.54e-6·ΔF²` at F10.7a = 150), so a previous-day flux measured during a flare pulls
  `T∞` below `T_lb`: 707.6 sfu against an 81-day mean of 98.8 (2005-09-10) gives `T∞` = 9.7 K on a
  CHAMP row at 375 km. At an 81-day mean of 90–100 sfu the edge lies between 561 and 625 sfu
  (`derivations/nrlmsise00_flux_domain.mac`, four rows). There `gtd7`, `gtd7d` and `gts7` return
  `Nrlmsise00Error::NoTemperatureProfile`, `sl_nrlmsise00_density` returns `SL_ERR_DOMAIN`, and the
  Python `nrlmsise00_density` raises `ValueError`. NRL's subroutine returns NaN, an infinity or the
  density of a profile with no exosphere. At and below 123.435 km the model holds `T∞` at its global
  mean, so the same day still has an answer there. **Two paths have no error channel and answer NaN
  instead:** the drag wrapper `Nrlmsise00Atmosphere`, because the `Atmosphere` trait returns a bare
  density, and the lifetime drivers' `ScenarioAtmosphere`. In a drag run the adaptive driver rejects
  the NaN step and stops with `StepUnderflow` (C `SL_ERR_COMPUTE`, Python `ValueError`); a lifetime
  run comes back `Lifetime::Unresolved`, the outcome for a density that does not evaluate. In the
  TU Delft archive this affects 2005-09-10, 2006-12-07 and 2011-03-08 (`docs/verification.md`
  §10.21). Screening a flare-contaminated daily F10.7 is the caller's data decision; the library
  does not replace the value.
- **In the drag path an empirical atmosphere contributes a radial density gradient and no horizontal one.**
  `Drag`'s state-transition matrix needs `∂ρ/∂r`, and four of the five atmospheres exist only in `f64`,
  so each wrapper lifts the value through a local exponential `ρ = ρ₀·exp(−(|r| − |r₀|)/H)`. Two things
  that costs, the same for all of them: the along-track and cross-track derivative of the density is
  **zero** in the STM, although the diurnal bulge moves the real density by a factor of 2.7 across half
  a day — defensible because the radial gradient is a factor of `e` every scale height and so dominates
  the partials, but it is a modelling choice and not an approximation with a bound; and the lift is
  local, measured at 0.01 % over 1 km and 3.4 % over 50 km, which only matters to a caller that
  evaluates it once and reuses it rather than letting an integrator re-evaluate it every step.
  Where the wrappers differ is `H`: JB2008, DTM2020 and NRLMSISE-00 read it from a second model
  evaluation 10 km higher, so it is a finite difference of a table and it has a fallback arm for the
  storm-lifted layer where the 10 km step is not monotone; `sdtm::SdtmAtmosphere` has a closed form and
  uses the model's own analytic `dρ/dz`, so its radial term is exact and it needs neither the second
  evaluation nor the fallback. `d z/d|r|` is taken as one in all four, which is exact at the pole and
  the equator and low by 5.4e-6 at 45°.
- **Past the last published index day there is a baseline, not a forecast.**
  `space_weather::extend_forecast` carries the feed forward by persistence or by 27-day recurrence, and
  both are what a forecast has to beat rather than one themselves. Measured over 420 origins in the last
  fifteen years (`docs/verification.md` §10.13): persistence is worth 4.2 flux units of F10.7 at one day
  and degrades to a plateau near 18, recurrence sits flat at about 14.5 from the start and overtakes it
  at a lead of 8 days — 2 days for `Ap`. NOAA's own `PRD` forecast is in the same file and is *not*
  scored anywhere here, because a single snapshot carries it only for days that have not happened yet;
  doing so needs an archive of past snapshots this repository does not keep. A caller propagating more
  than a week past the last measurement is inside that, and `FluxQuality::Extrapolated` marks every day
  it applies to.
- **Analytic low-precision ephemerides** — the Sun is the Astronomical Almanac series and the Moon
  Montenbruck–Gill's, and both are perturbation-grade rather than pointing-grade. Measured over
  ±1 century of J2000 at 512 epochs (`spacelab-propagation/src/ephemeris.rs`, generated by
  `derivations/analytic_ephemeris.py`): the Sun within **47.4″** (0.0132°) and 9.9e-5 AU of ERFA
  `epv00`, the Moon within **278″** (4.6′) and **458 km** of ERFA `moon98`. That is why they enter as
  third-body and radiation-pressure perturbations and never as the answer.
- **The Moon's single-epoch Horizons check is a sample, not a bound** — 145 km and 0.0039° at J2000
  (`spacelab-propagation/tests/ephemeris.rs`), where the Moon was near apogee. The ±1-century sweep
  above is the bound, and it is a factor of three larger.
- **The measurement geometry is instantaneous unless a caller says otherwise, and now they can.**
  `spacelab_estimation::measurement` still forms every observable from one state, one station and one
  instant — that is the right shape for a geometry that is differentiated — and
  `spacelab_estimation::observed` is what chooses the epoch. `Signal::DownLeg` solves
  `c τ = |r_sat(t_r − τ) − r_station|` and evaluates the observable there; `Signal::Instantaneous` is
  the old convention, now stated rather than inherited. Against Orekit's own `Range` on a two-body
  orbit the modelled range closes from **62.5 m** to **6.6e-7 m** and the range rate from 0.169 m/s to
  **3.3e-9 m/s** (`spacelab/tests/light_time_oracle.rs`, §4.21). On the ISS day the untreated error is
  **51.8 m** of range at the horizon and up to **5.30″** of angular lag — the latter bounded by
  `|v|/c` whatever the range, and spanning 1.79″–5.30″ over the day as the transverse fraction of
  the velocity changes, against a factor of 1461 in the range error over the same samples
  (`spacelab/tests/light_time_in_measurements.rs`).
  Three things remain deliberately outside it. The **partial** correction needs the satellite's
  acceleration at emission and takes it as an argument, because this crate has no force model; the
  term reaches only observables whose partial has non-zero velocity rows, so a range and an angle are
  exactly unaffected by it. The **state transition matrix must reach the emission epoch** — chaining
  `Φ(t_r, t₀)` instead is worth `τ/t_r`, which over a 100 s arc is 2.3e-4, an order of magnitude
  *more* than the light-time correction on the row itself. And the **two-way** solution stays in
  `spacelab_slr::two_way_light_time`, whose iterates are pinned to the ULP against ILRS normal points;
  the oracle measures the gap between the two observables at **3.33 m**, which is what a second
  implementation would have to be worth.
- **Aberration is modelled, on the observation rather than on the model, and the term is the diurnal
  one** — 0.262″ at this station's latitude, the observer's 381.9 m/s over `c`. The 20.5″ annual term
  does *not* apply: station and satellite share the Earth's barycentric velocity, which cancels in a
  geocentric frame. `Aberration::diurnal(observer, ω)` builds the velocity as `ω × r`, verified
  against ERFA `ab` to **6.206e-17 rad** over 20 station-and-direction pairs (§4.20), and it is
  reachable from C and from Python. What no code does is apply it *automatically*: it stays off
  `spacelab_estimation::measurement`, whose functions are differentiated by `spacelab-autodiff` and
  have no use for a term that would be differentiated to zero. A caller who wants aberrated angles
  composes the two, as `tests/reduction.rs` does.
- **The chain's terrestrial realization is unnamed, and cannot be named from `finals2000A`.** Where a
  *product* states its frame the workspace now reads it — `spacelab_gnss::ReferenceFrame` takes SP3
  line 1 columns 47–51, and the four tests that difference an orbit against station coordinates
  assert the two agree — but `finals2000A` has no header at all, so the frame the CIO chain lands in
  is whatever the file's vintage realizes and nothing can recover which. The IERS C04 product says it
  in its own second line; reading that is what would close this, and §9's "EOP series" row now
  carries the reason. Until then a station and a satellite are checked against each other, and
  neither is checked against the chain.
- **The bridges read an EOP series but do not compose the frame chain from it.** Both read
  `finals2000A` and EOP 20 C04 (`sl_eop_series_*`, `EopSeries`) and convert UTC to TAI, TT, TDB and
  UT1 (Ф31.B). Their `teme_to_itrf` still takes `xp`, `yp` and `lod_seconds` as arguments defaulting
  to zero: a caller passes what the series returned, and nothing stops one from passing nothing and
  shipping the 38.0 ms silently. `EopSource` and `teme_to_itrf_at` close that inside the workspace
  and do not reach the bridges; nor do the series' reference frame (`EopSeries::frame`), its raw rows
  or the subdaily correction. The C ABI carries an epoch as `int64_t` nanoseconds, so it refuses a
  label from April 2292 on with `SL_ERR_DOMAIN`, where Python's integers carry the epoch.
- **Access windows reach the bridges from SGP4 and from ITRF tables over stations and zones, and an
  SGP4 scan's completeness rests on a tested hypothesis.** `sl_access_sgp4` and `access_sgp4` (Ф31.C)
  scan an element set over stations on WGS 84 with a geometric mask, composing the frame chain from
  a series handle or from none. A scan misses no window longer than a billionth of its span only if
  its rate bound — the element set's mean-orbit perigee speed plus the Earth's rotation at apogee,
  times 1.1 — bounds the rate of the elevation constraint.
  `crates/spacelab/tests/bridge_access_reference.rs` samples that rate on every reference scan,
  where its largest difference quotient reaches 0.84 of the bound; nothing proves it for SGP4's
  formulas. `sl_access_tabulated` and `access_tabulated` scan a table of ITRF positions and
  velocities — an OEM, an SP3 file with velocity records, a numerical propagator's output — whose
  rate bound is proved for its cubic Hermite interpolant; but the windows are the interpolant's, the
  frame and time conversions to the table are the caller's, an SP3 file without velocity records
  has no entry point, and a table is one segment, so an OEM's segments are scanned one by one.
  Root isolation on the Taylor polynomial (Ф22.C, not yet written) is in neither bridge.
- **A zone's boundary is a micrometre wide, and its access windows rest on a search of that
  boundary.** `spacelab::zone`, `sl_zone_contains` and `zone_contains` (Ф31.C) take a polygon on
  WGS 84 whose edges are shortest geodesics, interior on the left. A point within 1e-6 m of an edge, measured across it, is on the
  boundary and belongs to the zone and to its complement; nothing finer is resolved. An edge whose
  ends come within 2fπ (1.207°, 134 km) of antipodal on the auxiliary sphere is refused, so no edge
  spans more than about 19 900 km: split a longer one. Self-intersection is found by the signs of
  latitude differences at vertex longitudes, exactly as far as those doubles go — a meeting their
  rounding hides, such as two edges overlapping along a stretch other than a meridian, is not
  found. A latitude of ±π/2 is read as the geodesic code reads it, a point 0.4 nm from the pole on
  its own meridian, so a vertex there is not "the pole" for every meridian at once. Zone access
  (`spacelab::access::zone_sgp4_windows` and `zone_tabulated_windows`, `sl_access_zone_*`,
  `access_zone_*`) asks whether any or all of a zone's points see the satellite above a geometric
  mask, refraction being the caller's. It rests on the elevation over the ellipsoid having two
  critical points only, which holds for a satellite strictly above it: an instant below the surface
  is refused, and so is the whole scan. Every probe searches the boundary by branch and bound, so
  its cost grows with the number of edges and with how close the extreme is to the mask; no
  benchmark has measured it. A window in which the zone's extreme passes the mask by less than a
  micrometre at the satellite's height can be lost, and the SGP4 scan carries the station scan's
  rate hypothesis, tested but not proved for SGP4, times `1 + |sin mask|` for any point.
- **SGP4's last bits are the platform's C library's in a workspace build.** The `sgp4` crate calls
  `num_traits::Float::sin`, `cos`, `atan2` and `powf` and `FloatCore::powi`, and num-traits forwards
  them to `std`'s methods whenever `num-traits/std` is in the build: in every workspace build and in
  the Python bridge, from `anise`'s `nalgebra`, `criterion` and `proptest`. The C library built
  alone (`cargo build -p spacelab-capi`) runs them on `libm`. So an SGP4 state, and all that is
  computed from one, differs between glibc, the UCRT and Apple's libm in its last bits until the
  change to `sgp4` that calls `libm` by name ships (Ф34.O). The bridges' access and zone references
  (`crates/spacelab/tests/bridge_access_reference.rs` and `bridge_access_zone.rs`,
  `crates/spacelab-capi/tests/access.rs` and `zone.rs`) are held to the bit on glibc only; elsewhere
  every SGP4 edge is held to `2(tol + 4ε|t|)` plus 4 mm over 100 m/s, 240 µs at their 100 µs `tol`
  (derived in `crates/spacelab/tests/sgp4_edge_bound/mod.rs`), where Windows and macOS moved one by
  at most 5.2e-10 s.
- **`spacelab-astrometry` is otherwise Rust-only.** Exposing aberration in both bridges was the first
  time either depended on the crate at all; plate solving, TAN/SIP world coordinates, blind asterism
  matching and streak reduction are still unreachable from C and from Python. That is the #319 drift
  pattern at crate granularity, and it is stated here rather than closed in passing.
- **Atmospheric refraction in the access geometry is a stated convention, no longer an omission.**
  `ElevationMask` and `ElevationDetector` compare against the *geometric* elevation and always will:
  that is the angle the predicate measures, and the batch kernel must never carry an atmosphere.
  What was missing was the conversion at the boundary where a caller states a threshold, and its
  absence cost **0.81–1.18 s** of pass edge at a 10° mask, **2.0–8.6 s** at 5° and **9.3–20.3 s** at
  the horizon on the ISS day of `spacelab/tests/refraction_in_access.rs` — always opening early and
  closing late, so a *bias* that, unlike the TLE error it is the size of, does not average out.

  It is now a constructor on every surface: `Refraction::elevation_mask` and
  `ElevationDetector::apparent` in Rust, `Sensor.elevation_apparent` plus `refraction_apparent` /
  `refraction_geometric` in Python, `sl_refraction_apparent` / `sl_refraction_geometric` in C, and
  `elevation_mask_apparent` in C++. Before that neither bridge exposed refraction at all, so a
  Python or C caller could not correct the bias even knowing it was there.

  The correction stays exact rather than approximate, and that is a property and not a hope:
  `h ↦ h + R(h)` is strictly increasing — swept at 0.001° from the fit's −1° floor to the zenith,
  91 001 samples, in `observability.rs` — so an apparent mask is exactly one geometric mask and shifting the threshold
  once gives the same edges as refracting every sample. What separates the two routes is the 3.7″ by
  which the Sæmundsson and Bennett fits disagree, measured in the same test, not an approximation in
  the shift. **What remains** is that the geometric mask is still the default when a caller passes a
  bare number, because changing that would silently move every existing caller's answer.
- **GPT3 jumps at ±87.5° and gives each pole 72 values.** On the outer rows of its 5° grid and
  poleward of them no cell surrounds the site, and `spacelab_gnss::gpt3` reads the nearest node, as
  TU Wien's `gpt3_5_fast.m` does: the row at ±87.5° and the node of the site's 5° longitude cell,
  the eastern one on a cell edge. Equatorward of 87.5° the value is bilinear, so the model is not
  continuous across that latitude: at 16.37° E on day 1 at 0 m the step is 0.046 K and 0.0033 hPa.
  At a pole every longitude names the same place, and the model gives one value per column: at 0 m
  in the north they spread over 2.0 K and 2.5 hPa in January; at Amundsen–Scott's 2 835 m over
  2.5 K and 4.0 hPa in January and 17.2 K and 8.8 hPa in July. `derivations/gpt3_evaluation.mac`
  prints these sizes. A caller at a pole chooses the value by the longitude it passes.
- **The node's drift is the Sun's yearly mean, and the design is on one mean theory.**
  `node_local_time` (Ф31.H) moves the local time by the Sun's yearly-mean `di/dt = K·sin 2ψ` and
  the `J₂` slope `D` of the node rate. It leaves out the Sun's and the Moon's own node rates, their
  periodic terms, the Sun's eccentricity and `J₂²`; at 700 km over 1110 days the DSST check bounds
  them at 0.61 to 0.76 min of local time and uses at most 0.43 of that. The drift assumes the orbit
  is at the Sun-synchronous inclination of the **mean**: one set to it at an instant carries the
  Sun's and the Moon's periodic terms there, up to `5·10⁻⁵` rad, and drifts linearly by 1.6 min in
  three years more. `local_time_of_node` measures `ψ` on the equator and equinox of date; the DSST,
  which turns `J₂` about the J2000 pole, holds its node against the J2000 mean Sun, and the check
  measures it there. Next to noon the Jacobi functions lose `k/k'`, and the Landen step's
  `1/(2√k')`: `7·10⁻¹⁴` rad from `ψ₀ = −10⁻³`, `4·10⁻¹⁴` from `10⁻⁹` rad off noon after
  `√(2DK)·t = 10`. `design_mean_orbit` returns
  **mean** Eckstein–Hechler elements, neither osculating nor another theory's mean set; it holds
  only the zonal field, so no drag and no third body; its Sun-synchronous rate is one turn per
  tropical year about a fixed pole; it does not set the node (`raan_for_local_time` does, in
  `spacelab-propagation`); and its frozen point leaves the theory's closed form moving `e_y` by
  `eps1·eps2`, `−1.6·10⁻⁸` at 700 km.

## What release 0.3.0 still carries

Release 0.3.0 (crates.io and PyPI, 2026-10-26) holds these defects. The repository corrects all but
the first, and the corrections reach a user with the next release.

- **The GPU porkchop solves no short-way transfer of most geometries.** Its bisection starts at
  `z = −50`, where `y(z)` is negative on the short way, so the cell is refused at once
  (`spacelab-gpu`, `LAMBERT_SHADER`). The crate's test passes on its long-way cells. Open in the
  repository too.
- **Four functions lost every digit on part of their domain and said nothing.** `igrf::field_ecef`
  dropped the east component within 1.5e-8 rad of the polar axis (0.1 m at 6 771 km), the poles
  included; `so3_log` returned the zero vector for an exact half-turn, and `Se3::log` and
  `Se23::log` with it; `RobustPolicy::StudentT` gave a zero variance once the prior exceeded the noise
  by about 1e16, so the update took the observation as exact; `AttitudeError::angle` returned 0 below
  about 2e-8 rad.
  Each now uses a form with no cancellation there; `docs/verification.md` §1.1 bounds the round-off
  of three of the rewrites.
- **An SGP4-XP element set (ephemeris type 4) was propagated with SGP4.** Every entry point now
  refuses it (`docs/verification.md` §3).
- **GPT3 continued its last full cell linearly beyond ±87.5°** (Orekit's choice), where TU Wien's
  routine reads the nearest node. The repository now reads the nearest node (Ф24.S): at 89.9° N,
  16.37° E on day 1 at 0 m the pressure moves from 1016.35 to 1014.94 hPa and the temperature from
  245.78 to 248.76 K. Every site equatorward of 87.5° keeps its bits.

## What cannot ship, and why

Some of the best models in this domain are not in the tree, or are in it and cannot leave it, for
reasons that are legal rather than technical. Each is named here with the clause that binds and the
thing that stands in for it, so that a reader who wonders why the library does not simply use the
best model finds the answer instead of a gap. `docs/provenance.md` holds the readings.

- **NRLMSIS 2.0 / 2.1.** The NRL licence forbids "any non-academic, commercial purposes", "any
  modification or improvement" and dissemination; a Fortran-to-Rust port is a prohibited
  modification, and US 10,641,925 B2 claims the model's estimation method. Substitute: NRLMSISE-00
  (a US Government work, re-based on the NRL FORTRAN) with the calibration layer, and our own
  thermosphere model on open data, SDTM-1 (`docs/verification.md` §10). NRLMSIS 2.1 remains a dated
  comparator number.
- **DTM2020.** CNES / Met Office / Elecnor Deimos licence: academic, non-commercial only; no
  modification; no dissemination "or any of its supporting data".
  The development tree runs it as a comparator, and the public release prints no number computed from
  it: the register gives them the class `number-private` (`docs/provenance.md` §1, D-32). Substitute:
  the same as above.
- **SGP4-XP.** No public algorithm specification exists, so there is nothing to implement from.
  Substitute: SGP4 with SupGP element sets; a learned corrector on open data is planned and not built.
  An SGP4-XP element set (ephemeris type 4) is refused, not propagated with SGP4, by every SGP4
  entry point: the Rust constructors, both OMM readers, the GPU batch, the C ABI and Python.
- **HWM14.** CC BY-NC-ND: no derivatives, no commercial use. Substitute: our own wind model fitted
  to TU Delft's CC BY 4.0 crosswinds; HWM14 is run as an oracle.
- **MT_CKD.** Research-only; "may not be incorporated into proprietary software … or commercial
  software" without AER's written consent, and the clause reaches "any modified version" — so even
  our own re-interpolated coefficients could not ship. Substitute: our band model fitted to HITRAN
  lines (free with citation), with the MT_CKD gap measured and recorded.
- **JB2008, SET's solar indices and HASDM.** SET's JB2008 License Agreement (2026-10-15) covers the
  code and the index files `SOLFSMY.TXT` / `DTCFILE.TXT`: the licensee's own research and internal use
  only, no translation except to compile and interface, no redistribution of the index files. So the
  public tree carries no JB2008 port and no excerpt of those files, and every JB2008 number in these
  documents was measured in the development tree. The HASDM database is "for research purposes only"
  with commercial use "only through an explicit agreement with SET". Substitute: SDTM-1 and
  NRLMSISE-00 with the calibration layer, and JB2008 written from its papers, which still takes SET's
  index files as its drivers (`docs/verification.md` §10.19). NOAA's public WAM-IPE nowcast, measured
  as a feed, does not help as it stands (`docs/verification.md` §10.18).

  **JB2008 acknowledgement (interim).** This document prints JB2008 numbers computed with the index
  files `SOLFSMY.TXT` and `DTCFILE.TXT` of Space Environment Technologies (SET) as input. JB2008 is
  the model of Bowman et al. (2008), "A New Empirical Thermospheric Density Model JB2008 Using New
  Solar and Geomagnetic Indices", AIAA 2008-6438. The numbers are published under §7 of SET's JB2008
  License Agreement of 2026-10-15, which allows them in publications and reports with the
  acknowledgement and citation of SET's JB2008 Publication Acknowledgement (Notice to Users). That
  text was requested from SET on 2026-10-26; it replaces this note when it arrives.
- **Kyoto Dst, and forecast troposphere products.** WDC Kyoto "does not allow commercial
  applications" of its indices; TU Wien's VMF *forecast* products are non-commercial. Substitute:
  GFZ's Hp30 / Hp60 (CC BY 4.0) as the storm driver, and GPT3 for a troposphere without a grid.

## Capabilities deliberately deferred

These are differences against Orekit 13.1.7, GMAT R2025a, NEPTUNE, ODTBX, Basilisk and 42 that were
examined and decided against rather than missed. Each names the condition that would reopen it, so
that a future review starts from the decision instead of rediscovering the gap.

**Four entries on this list shipped the day after it was written, and the list went on saying they
had not.** `1f011b7` (2026-08-16) recorded RTCM/SSR/NTRIP, SINEX code biases, a mission-sequence and
targeting language, and LinCov as deferred; `b4aff69` (2026-08-17) shipped all four. That is the
failure mode a "deliberately deferred" list is *most* prone to, because nothing recomputes it: it is
prose asserting the absence of files, and a file appearing does not disturb it. Each is now a row in
`docs/verification.md` with a measured residual and a mutation verdict —
`spacelab-gnss/src/{rtcm,ntrip,sinex_bias}.rs` (`reseal-rtcm`, 415 caught, 0 survivors),
`spacelab-astro/src/targeting.rs` (`seal-targeting`), `spacelab-estimation/src/lincov.rs`
(`seal-lincov`, clean on the first pass). The entries are gone from the list below rather than
restated, and this paragraph is what remains of them.

- **IIRV.** A legacy NASA fixed-column state format. The CCSDS family in `spacelab-ndm` covers every
  interface that is currently exchanged; no consumer here asks for IIRV. Still the only survivor of
  the original list.

### The boundary the control pillar draws

`spacelab-control` closed the feedback ring the workspace did not have: attitude laws, latency as
three separate numbers, delayed-argument integration by the method of steps, the delay margin, LQR
and element feedback on the orbit, and distributed consensus over delayed links. What it stops short
of is worth stating with the same discipline, because a loop that exists invites the assumption that
every loop exists.

- **The loop commands an ideal body torque, and no actuator produces one.** There is no reaction
  wheel, no momentum management or desaturation, no thruster on/off modulation, no magnetorquer and
  no gimbal. `Latency::actuator` is one number, a pure transport delay — not the actuator's
  dynamics, its saturation or its quantisation. Reopens when a mission needs a wheel-sizing or a
  desaturation-cadence answer, which is the first question a real ADCS asks after the gains.
- **`closed_loop` does not run on `delayed`.** The fixed-step loop makes the delayed lookup exact
  when the latency is a whole number of steps — the case a fixed-rate ADCS is actually in — and
  `Latency::steps` refuses a non-commensurate delay rather than rounding one silently. A loop with a
  non-commensurate latency therefore cannot be simulated end to end with the estimator in it. Neither
  published delay result needs it: both linearise to a plant the DDE integrator drives directly.
- **The delay margin is the *linearised* loop's.** `margin` solves the characteristic equation of a
  second-order small-angle model, and §4.13 measures it against a nonlinear integration of the same
  loop. A margin for a large-angle slew, a saturating actuator or a gain-scheduled controller is not
  what it computes and would not be conservative.
- **No orbit-control or formation scenario has been run in Basilisk or 42.** §4.16 compares the
  *attitude* pillar against both; §4.14's station-keeping budget and §4.15's consensus bound stand on
  their own oracles — a physics floor and a published theorem — and neither has a second
  implementation behind it.
- **42 is used as an opinion on the plant, never on the controller.** Its `ThreeAxisFSW` is a
  quaternion PD with wheels and a solar-array gimbal, not the bare MRP Lyapunov law, so running a
  like-for-like controller in it needs a source change — a NOSA v1.3 *Modification*, with §3.C's
  changelog and §3.F's registration attached. Reopens if a controller comparison is worth those
  obligations; the plant comparison, which needs no source change, is what is published instead.

Checked in the same review and found **not** to be gaps, so they need no re-checking:
manoeuvres and empirical accelerations (`spacelab-propagation/src/maneuver.rs`); multi-body harmonic
gravity (Earth plus the lunar field in `lunar.rs`); Taylor-algebra / field propagation (`stt.rs` plus
`spacelab-autodiff`); attitude providers and event detectors; box-wing drag/SRP and Earth albedo; and
the tide set, which is ahead of Orekit's.
