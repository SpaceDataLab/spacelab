# Six small SAR satellites in one dawn-dusk plane: radar, timing, power and spacing

*Draft. Case study 3 of three. Every number below is in [`sar-train.results`](sar-train.results)
or is an input of [`sar-train.scn`](sar-train.scn); `just case-studies` regenerates the results and
checks that this text still quotes them.*

## What the mission needs

Six X-band SAR satellites share one sun-synchronous dawn-dusk plane, one after another, so that a
point under the plane is revisited six times as often as by one satellite. Each radar must resolve
about a metre, see a vegetated scene above its noise floor, and time its pulses so that every echo
falls between two transmissions and clear of the strong return from nadir. The radar draws a
kilowatt when it is on, so the power budget has to survive the eclipse season that a dawn-dusk
orbit still has. The satellites must never come close to one another, and each needs the Δv to
reach its slot, hold its altitude and leave orbit.

This study is not a real mission's. Every input is an assumption, stated with its reasoning
below.

## The scenario

The study starts on 2026-06-21 (the June solstice) and lasts one year. The orbits move under the
secular `J2` rates.

| Input | Value | Reasoning |
|---|---|---|
| Plane | one Walker plane of 6, 60° apart, node at 0° | at the June solstice the Sun is near 90° of right ascension, so a node at 0° is the dawn-dusk plane, ascending node near `06:00` |
| Altitude, inclination | 550 km, 97.593° | sun-synchronous at 550 km (the `J2` node rate makes one turn per tropical year) |
| Radar | 9.65 GHz (0.031067 m), 100 MHz chirp, 3.2 m antenna, gain 12500 | a 3.2 m by 0.5 m antenna of aperture efficiency 0.6 |
| Radar power, noise | 400 W average; 500 K system temperature, losses 2 | assumed |
| Scene | σ⁰ = 0.0316 (−15 dB) | a vegetated scene in X band, assumed |
| Look and swath | 30° look; swath from 29° to 31° | stripmap |
| Pulse | 0.000025 s, nadir return 0.00001 s long, PRF 5460 Hz | the PRF lies in the clear band of this swath above 1.15 times the Doppler bandwidth |
| Array, load, battery | 0.65 m² at 0.295, facing the Sun's side of the orbit normal; 118 W; 500 Wh | an 80 W bus and a 1200 W radar on for three minutes of each revolution, as an orbit average |
| Drag | density 3.18e-13 kg/m³, `B` = 0.0388 m²/kg | Vallado's exponential atmosphere (Table 8-4, 500 km base); 1.5 m² over 85 kg |
| Propulsion | 200 m/s | assumed |

## How to read the numbers

Each number in the results carries its kind: **EXACT**, a closed form at the inputs (binary64, not
outward-rounded); **ENCLOSURE**, an interval that holds the quantity, valued at the end safe for
the decision; **SAMPLED**, found by a scan or a root search, with its error bound beside it.

## Results

### The radar

| Quantity | Value | Kind |
|---|---|---|
| Slant-range resolution | 1.50 m | EXACT |
| Ground-range resolution at 30° | 2.76 m | EXACT |
| Azimuth resolution | 1.47 m | EXACT |
| Doppler bandwidth | 4740.7 Hz | EXACT |
| NESZ | 0.0215 (−16.7 dB) | EXACT |
| SNR of the −15 dB scene | 1.47 (1.7 dB) | EXACT |

The noise floor scales with the chirp's bandwidth at a fixed average power: finer range
resolution spreads the same energy over smaller cells. At 100 MHz this radar sees the vegetated
scene 1.7 dB above its noise; at three times the bandwidth it would not.

### Pulse timing

| Quantity | Value | Kind |
|---|---|---|
| Echo of the swath, from | 0.0042523 s after its pulse | EXACT |
| to | 0.0043745 s | EXACT |
| Nadir echo | 0.0036692 s | EXACT |
| Verdict at 5460 Hz | clear, 23 pulses in flight | EXACT |
| Clear band of PRFs about it | 5440.8 Hz to 5486.4 Hz | EXACT |

At 5460 Hz the echo falls between two transmissions and no earlier pulse's nadir return lands in
it. The band is narrow, so the PRF has little room to move. The library does not check the azimuth ambiguity (the PRF against the Doppler
bandwidth) or the range and azimuth ambiguity-to-signal ratios; the PRF was placed above the
Doppler bandwidth by hand, inside the band the library reports.

### Spacing within the plane

| Quantity | Value | Kind |
|---|---|---|
| Least angle between two satellites, over all time | 60.0° | ENCLOSURE |
| Least distance | 6928.137 km | ENCLOSURE |

Six satellites evenly phased in one plane are 60° apart, and the chord of 60° is the orbit's
radius. The closed form holds for all time while all six turn at common secular rates.

### Light, shadow and power

| Quantity | Value | Kind |
|---|---|---|
| β at the epoch | −74.14° | EXACT |
| Eclipse season | from 11608583 s to 20006487 s after the epoch, ±1 s | SAMPLED |
| Least \|β\| over the year | 58.91° to 58.93° | ENCLOSURE |
| Longest eclipse | 21.73 min to 21.74 min | ENCLOSURE |
| Mean array power at the epoch | 195.2 W | ENCLOSURE |
| Worst daily sample: margin per revolution | 118200 J to 127083 J | ENCLOSURE |
| Worst daily sample: depth of discharge | 0.0883 to 0.0916 | ENCLOSURE |
| Floor of the margin between samples | 87682 J | EXACT |

A dawn-dusk orbit is in full sun most of the year, but not all of it: from early November to early
February the Sun drops below 67.0° from the plane (the β at which eclipses start) and each
revolution has up to 21.74 min of shadow. The worst daily sample, 15724800 s after the epoch,
is at the December solstice. The array carries the 118 W load there with a positive margin, and the
floor between samples is positive too, so the budget closes over the whole year.

### Δv

| Item | Δv | Margin | Kind |
|---|---|---|---|
| Phasing to the farthest slot, 180° in 300 revolutions | 8.44 m/s | 0.1 | EXACT |
| Drag make-up, five years at 550 km | 56.00 m/s | 0.5 | EXACT |
| Collision avoidance, two 0.5 m/s manoeuvres a year | 5.0 m/s | 0 | EXACT |
| Disposal: perigee to 300 km | 70.01 m/s | 0.05 | EXACT |
| Total with margins | 171.80 m/s | | EXACT |

The total fits the 200 m/s module. Drag dominates: a SAR satellite carries a large antenna and
array for its mass. The phasing takes 19.9 days for the farthest slot.

## What the library does not model here

- **A close train.** Satellites seconds apart along one track, as interferometric trains fly, are
  explicit orbits, not a Walker shell, and the minimum separation is computed only for Walker
  shells ([separation](../../docs/limitations.md#lim-separation-scope)). Nor are relative motion,
  formation-keeping control or differential drag modelled.
- The radar is a first-order design calculator: ideal rectangular spectra, stripmap only, no
  ambiguity ratios, no antenna pattern across the swath
  ([sensors](../../docs/limitations.md#lim-sensor-calculators)).
- The power budget takes a constant load, so the radar's burst draw and the battery's peak current
  are not checked; one flat panel, a circular orbit fixed over each revolution
  ([power](../../docs/limitations.md#lim-power-budget),
  [eclipse](../../docs/limitations.md#lim-eclipse-beta)).
- The Δv budget is impulsive, circular and `J2`-only
  ([Δv](../../docs/limitations.md#lim-delta-v-budget)).
- Not yet in the scenario format: downlink contact plans and data volume, and revisit statistics
  of a target.

## How to regenerate

```
just case-studies          # regenerate and compare every report; check this article's numbers
just case-studies write    # write the reports after a deliberate change, then review the diff
```
