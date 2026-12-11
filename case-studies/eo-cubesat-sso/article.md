# A 3U imaging CubeSat at 550 km: one scenario file, one year, every number with its kind

*Draft. Case study 1 of three. Every number below is in
[`eo-cubesat-sso.results`](eo-cubesat-sso.results) or [`eo-cubesat-sso-data.results`](eo-cubesat-sso-data.results),
or is an input of [`eo-cubesat-sso.scn`](eo-cubesat-sso.scn) or [`eo-cubesat-sso-data.scn`](eo-cubesat-sso-data.scn);
`just case-studies` regenerates the results and checks that this text still quotes them.*

## What the mission needs

A 3U CubeSat carries a small push-broom imager. It must see the ground at a few metres, keep
its battery positive through the eclipses of a whole year, stay between freezing and warm, keep
its altitude for a three-year mission, and leave orbit soon enough after it. The question for a
first design review is not the exact answer but whether the design closes, and how much each
number can be trusted.

This study is not a real mission's. Every input is an assumption, stated with its source or its
reasoning below.

## The scenario

The study starts on 2026-06-21 (the June solstice) and lasts one year. The orbit moves under the
secular `J2` rates, with no drag inside the study.

| Input | Value | Source or reasoning |
|---|---|---|
| Altitude, circular | 550 km | a common rideshare altitude for small imagers |
| Inclination | 97.593° | sun-synchronous: the `J2` node rate makes one turn per tropical year (solved in Maxima) |
| Right ascension of the node | 247.5° | puts the descending node near `10:30` local time at the epoch, the Sun being near 90° of right ascension |
| Solar array | 0.085 m², efficiency 0.295 | two deployed wings, four faces of seven triple-junction cells, facing zenith on a nadir-pointing body |
| Array ageing, temperature | 0.0275 per year over 3 years; −0.0022 per K at 35 K above rating | typical triple-junction values, assumed |
| Load, battery | 6 W orbit average; 36 Wh usable, 0.95 each way | assumed bus and payload duty |
| Thermal node | 3600 J/K, 6 W inside; plate of two faces of 0.034 m², ε 0.85, α 0.6 | 4 kg of aluminium-like heat capacity; the two long side faces |
| Imager | 580 mm, f/6, 5.5 µm pixels, 650 nm; half field 1.11° | 4096 pixels across; Nyquist at 90.9 cycles per mm |
| Scene, detector | 10 W m⁻² sr⁻¹; transmission 0.8, quantum efficiency 0.6, 0.0007 s, 10 electrons read noise | a reflectance-0.3 scene at 45° solar zenith in a 100 nm band, atmosphere ignored |
| Drag | density 3.18e-13 kg/m³, `B` = 0.0165 m²/kg | Vallado's exponential atmosphere (*Fundamentals of Astrodynamics and Applications*, Table 8-4, 500 km base: 6.967e-13 kg/m³, scale height 63.822 km); 0.03 m² over 4 kg |
| Propulsion | 60 m/s | assumed capacity of a small propulsion module |

The array is deployable rather than body-mounted. A 3U's body faces carry about a quarter of a
wing pair's cells, and on a 10:30 orbit the Sun stays 16° to 26° from the orbit plane, so a
zenith-facing panel sees it at a low mean cosine; body-mounted cells would not carry 6 W.

## How to read the numbers

Each number in the results carries its kind:

- **EXACT** — a closed form evaluated at the inputs, in binary64 under the library's `libm`
  hypothesis; not outward-rounded. "Exact" means no sampling and no root search, not "true to the
  last bit of the physics".
- **ENCLOSURE** — an interval that holds the quantity, with the value at the end that is safe for
  the decision (the upper end of an eclipse, the lower end of a margin).
- **SAMPLED** — found by a scan or a root search, with its error bound written beside it.

A lifetime verdict is a **screening, never a certificate** (decision D-48 of the project plan):
it reads the conservative end of a window against the rule's limit, and the window's width is an
assumption of the study.

## Results

### Light and shadow

| Quantity | Value | Kind |
|---|---|---|
| Least β over the year | 15.77° to 16.02° | ENCLOSURE |
| Eclipse per revolution at the epoch | 35.1 min | EXACT |
| Longest eclipse over the year | 35.13 min to 35.15 min | ENCLOSURE |
| β at which eclipses stop | 67.0° | EXACT |

The orbit is in eclipse every revolution of the year: one season, from the study's start to its
end. The Sun never climbs above 26° from the orbit plane (the β series of the report).

### Power

| Quantity | Value | Kind |
|---|---|---|
| Mean array power at the epoch | 8.56 W | ENCLOSURE |
| Battery margin per revolution at the epoch | 12087 J | ENCLOSURE |
| Worst daily sample: margin | 11533 J | ENCLOSURE |
| Worst daily sample: depth of discharge | 0.150 | ENCLOSURE |
| Floor of the margin between samples | 9623 J | EXACT |

The design closes at every daily sample, and the floor bounds the margin between samples from
below, so no instant of the year falls under 9623 J a revolution. The worst sample is in early
August, 3888000 s after the epoch, with β at 19.23°.

### Thermal

| Case | Least | Greatest | Kind |
|---|---|---|---|
| Hot (β 30°, albedo 0.35, 260 W/m² infrared, perihelion) | 281.2 K | 287.6 K | ENCLOSURE |
| Cold (β 15°, albedo 0.25, 200 W/m² infrared, aphelion) | 254.0 K | 257.0 K | ENCLOSURE |

The hot case reads each enclosure's upper end and the cold case its lower end, the safe sides.
The node swings from −19.1 °C to 14.4 °C between the two cases: the cold case is below what
lithium-ion cells accept for charging, so the battery needs a heater or the plate a smaller
emitting area. The hot and the cold β bracket the β range of the study's own β output.

### Δv

| Item | Δv | Margin | Kind |
|---|---|---|---|
| Injection error of 10 km | 5.47 m/s | 0.1 | EXACT |
| Drag make-up, three years at 550 km | 14.29 m/s | 0.25 | EXACT |
| Collision avoidance, one 0.2 m/s manoeuvre a year | 0.6 m/s | 0 | EXACT |
| Disposal: perigee to 450 km | 27.62 m/s | 0.05 | EXACT |
| Total with margins | 53.48 m/s | | EXACT |

The total fits the 60 m/s module. The total is summed with every operation rounded upward, so
a "fits" errs on the refusing side.

### Imager

| Quantity | Value | Kind |
|---|---|---|
| Ground sample distance at nadir | 5.22 m | EXACT |
| Swath | 21.3 km | EXACT |
| System MTF at 90.9 cycles per mm | 0.192 | EXACT |
| Signal, noise, SNR | 7206 electrons, 85.5 electrons, 84.3 | EXACT |

The MTF is the product of diffraction (0.558), the detector (0.637), the one-pixel smear of a
push-broom line (0.637) and jitter (0.850). A predicted image quality on the NIIRS scale by
`GIQE 5` exists in the library (`spacelab_sensors`), but the scenario format does not ask for it yet.

### Lifetime

Two lifetimes are screened, each over six starts spread through an 11-year toy solar cycle: the
library's `EXPONENTIAL_CYCLE` atmosphere, Vallado's density at 500 km with its scale height,
varied by ±0.8 over the cycle. It is a **test atmosphere, not a forecast**: one scale height from
550 km down to re-entry, and a cycle of fixed shape.

| Quantity | From 550 km, no disposal | After the disposal burn | Kind |
|---|---|---|---|
| Median lifetime | 7.35 years | 2.52 years | SAMPLED |
| Window about the median | 5.44 to 9.92 years | 1.87 to 3.40 years | ENCLOSURE |
| Five-year rules, FCC and ESA | fail | pass | screening |
| 25-year rule, IADC | pass | pass | screening |

The members' lifetimes from 550 km run from 4.70 to 8.92 years;
from the disposal orbit, perigee near 450 km, from 1.76 to 5.88 years. The windows are enclosures of `[T e^(−r), T e^(r)]` with an illustrative radius
`r` of 0.3, not a calibration. Without the disposal burn the CubeSat screens as passing the
25-year rule and failing both five-year rules; with it, all three pass.

### On measured data: collision exposure and a lifetime forecast

The second scenario reads two files that are not in the repository: CelesTrak's active-satellite
catalogue (element sets dated 2026-07-16 to 2026-08-18) and CelesTrak's `SW-All.csv` space weather
(observed to 2026-08-08). The run records the SHA-256 of each.

| Quantity | Value | Kind |
|---|---|---|
| Catalogued objects | 16085 | EXACT |
| Objects in the shell 550 ± 25 km | 1544.6 | EXACT |
| Conjunction rate, 5 m hard body | 3.88e-11 per second | EXACT |
| Manoeuvre rate at Pc 1e-4, 200 m position error | 4.62 /yr | ENCLOSURE |
| Collision probability over three years, assumed flux | 9.0e-7 | EXACT |

The catalogue is the active satellites only, no debris and no rocket bodies, so its density is
a floor. Most of the objects that cross this shell belong to one large constellation's
operating shells (a count by name, outside this run), which is why the manoeuvre rate is several a
year. The flux, 1e-5 per m² per year, is an assumption,
not a MASTER or ORDEM output; the library ships no debris model and takes the flux as an input.

Under `NRLMSISE-00`, driven by three past solar cycles replayed from the measured history
(`ANALOG_CYCLES`), the forecast lifetime from 550 km is longer than under the toy cycle:

| Quantity | Value | Kind |
|---|---|---|
| Members' lifetimes | 9.09, 11.01 and 11.50 years | SAMPLED |
| Persistence baseline (indices held at the last observed day) | 17.12 years | SAMPLED |
| Window of the median | 8.15 to 14.86 years | SAMPLED |

The verdicts agree with the toy cycle's: fail both five-year rules, pass the 25-year rule. The
forecast is a guess built from the past, not a measurement.

## What the library does not model here

- The eclipse, power and thermal outputs take a circular orbit whose plane is fixed over each
  revolution, and one flat panel or plate: no body shadowing, no attitude that changes between
  imaging and Sun-pointing ([limitations: power](../../docs/limitations.md#lim-power-budget),
  [eclipse](../../docs/limitations.md#lim-eclipse-beta)).
- The thermal model is one node with no conduction; the albedo is bounded, not modelled
  ([thermal](../../docs/limitations.md#lim-thermal-one-node)).
- The Δv budget is impulsive, circular and `J2`-only
  ([Δv](../../docs/limitations.md#lim-delta-v-budget)).
- The imager is a first-order design calculator on a sphere: no atmosphere, no aberrations, no
  image processing ([sensors](../../docs/limitations.md#lim-sensor-calculators)).
- Lifetime verdicts are screenings, and the toy atmosphere is a test model
  ([screening](../../docs/limitations.md#lim-lifetime-screening),
  [forecast](../../docs/limitations.md#lim-lifetime-forecast)).
- The collision exposure takes the user's flux and the tracked catalogue as a kinetic gas
  ([collision](../../docs/limitations.md#lim-collision-exposure)).
- Not yet in the scenario format: ground-station contact plans and data volume, long-run revisit
  statistics of a target, and the `GIQE 5` image-quality prediction.

## How to regenerate

```
just case-studies          # regenerate and compare every report; check this article's numbers
just case-studies write    # write the reports after a deliberate change, then review the diff
```

The data part runs only where `data/validation/density/SW-All.csv` and `data/supgp/gp-active.tle`
are present; `just case-studies` says on its last line whether it ran.
