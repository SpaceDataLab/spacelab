# Twenty-four satellites for store-and-forward IoT: coverage, gateways and a per-plane power check

*Draft. Case study 2 of three. Every number below is in [`iot-walker.results`](iot-walker.results)
or is an input of [`iot-walker.scn`](iot-walker.scn); `just case-studies` regenerates the results
and checks that this text still quotes them.*

## What the mission needs

A store-and-forward IoT constellation collects short messages from terminals on buoys, vessels
and farms, and forwards them to a few gateways. It does not need continuous coverage; it needs
every terminal to see a satellite often enough, every satellite to reach a gateway often enough,
satellites that never come close to each other, and a power design that closes in every orbital
plane, not only in the first one drawn.

This study is not a real operator's. Every input is an assumption, stated with its reasoning
below.

## The scenario

The study starts on 2026-06-21 and lasts one day, 86400 s. The orbits move under the secular `J2`
rates.

| Input | Value | Reasoning |
|---|---|---|
| Constellation | Walker delta 24/6/1: 6 planes of 4, phasing 1 | a small constellation with planes evenly spread in node |
| Altitude, inclination | 600 km, 60° | mid-latitude service; the coverage band reaches the gateway latitudes |
| Terminal link | cone of 65° half-angle, 10° minimum elevation | a wide UHF antenna; terminals need the satellite above their local obstructions |
| Gateways | Limassol, Singapore, Hartebeesthoek; 5° mask | sites spread in latitude and longitude, not a real network |
| Service zone | a box around Cyprus, latitude 33.5° to 36°, longitude 31.5° to 35.5°; 10° mask | maritime terminals reporting through the constellation |
| Power, design A | 0.06 m² of cells on the zenith face, efficiency 0.295 | a 6U on a nadir-pointing body, body-mounted |
| Power, design B | the same 0.06 m² on two wings tracking the Sun on two axes | deployable |
| Load, battery | 5 W orbit average; 77 Wh usable | assumed |
| Propulsion | 250 m/s | an assumed electric propulsion module |

## How to read the numbers

Each number in the results carries its kind: **EXACT**, a closed form at the inputs (binary64, not
outward-rounded); **ENCLOSURE**, an interval that holds the quantity, valued at the end safe for
the decision; **SAMPLED**, found by a scan or a root search, with its error bound beside it.

## Results

### Coverage at the epoch

| Quantity | Value | Kind |
|---|---|---|
| Footprint half-angle, each satellite | 15.82° | EXACT |
| Area seen by at least one satellite | 5.34 sr, 42.5 % of the sphere | ENCLOSURE |
| Area seen by at least two | 0.374 sr, 2.98 % of the sphere | ENCLOSURE |
| Area seen by three or more | 0 sr | ENCLOSURE |

The footprint is set by the 10° elevation, not by the 65° cone. With 24 such footprints, less
than half the Earth is covered at any instant: the constellation is a store-and-forward design,
and its value lies in how often a terminal is revisited, which this output does not measure.

### Gateways and the service zone

The access scan finds every window longer than its step floor, each edge within 0.001 s
(SAMPLED). The results list every window of each satellite with each gateway and with the zone.
For example, satellite `IOT-1-1` sees Limassol 5 times in the day, the first time from 17702.8 s
to 18342.0 s after the epoch, and sees the Cyprus zone 4 times, the first from 17738.0 s to
18320.3 s: inside the gateway's window, since the zone asks for 10° of elevation and the gateway
for 5°.

### Separation

| Quantity | Value | Kind |
|---|---|---|
| Least angle between any two satellites, over all time | 14.36° | ENCLOSURE |
| Least distance | 1744.5 km | ENCLOSURE |
| Between planes | 2 apart | EXACT |

This is the closed form for a circular Walker shell. It holds for all time under the secular `J2`
rates, which turn every node and argument of latitude together; drag differences between the
satellites would break it.

### Eclipse and power, plane by plane

At 60° inclination the planes drift through β at different phases, so on any one day they see
the Sun very differently. On the epoch day the first satellite of each plane sees:

| Plane | β | Eclipse per revolution | Design A: mean array power | Design A: worst margin | Design B: worst margin |
|---|---|---|---|---|---|
| 1 | −36.56° | 32.05 min | 4.79 W | −2813 J | 40212 J |
| 2 | −10.91° | 35.24 min | 5.85 W | 2679 J | 36801 J |
| 3 | 37.25° | 31.89 min | 4.75 W | −3051 J | 39480 J |
| 4 | 83.40° | 0 min | 0.69 W | −26348 J | 75648 J |
| 5 | 35.94° | 32.19 min | 4.83 W | −4032 J | 40102 J |
| 6 | −11.98° | 35.18 min | 5.83 W | 2965 J | 36690 J |

Kinds: β and the eclipse are EXACT, the power figures ENCLOSURE.

Design A, cells on the zenith face of a nadir-pointing body, does not close: the battery loses
energy every revolution in four of the six planes. The plane in full sun is the worst, because
at β 83.40° the Sun is nearly along the orbit normal and the zenith face sees it almost edge-on.
Every plane passes through such a season (the node drifts relative to the Sun), so the design
fails for every satellite at some time of year, not only for plane 4. Design B, the same cells on
Sun-tracking wings, closes in every plane with margin; its floor between samples is positive in
all six (36625 J at the least).

### Δv

| Item | Δv | Margin | Kind |
|---|---|---|---|
| Opening a plane's node by 60° in 270 days on a lower drift orbit | 128.61 m/s | 0.1 | EXACT |
| Phasing to the farthest slot, 180° in 300 revolutions | 8.41 m/s | 0.1 | EXACT |
| Drag make-up, five years at 600 km | 7.21 m/s | 0.5 | EXACT |
| Disposal: perigee to 350 km | 69.24 m/s | 0.05 | EXACT |
| Total with margins | 234.24 m/s | | EXACT |

The total fits the 250 m/s module. Three launches each deliver two adjacent planes, and the
second plane of each pair drifts to its node on an orbit 6860.9 km in semi-major axis: spreading
planes by differential `J2` drift costs more than half the budget. A longer drift costs less, at
the price of a later start of service. The drag density is Vallado's exponential atmosphere at
600 km (1.454e-13 kg/m³, Table 8-4) with `B` = 0.011 m²/kg.

## What the library does not model here

- **Revisit statistics and contact plans.** The time between a terminal's contacts, the total
  contact time per gateway, and the data volume are what a store-and-forward design is judged by.
  `LONG_RUN_COVERAGE` gives the long-run fraction of time in view, the passes per revolution and
  the mean pass and gap of a circular orbit over a ground point, but this study does not ask for it
  and has not checked it against its own windows. `CONTACT_PLAN`
  computes the contact time and the data volume of an adaptive-coding link, but needs a link budget
  this study does not have; so it lists every window rather than summarising them.
- The k-fold coverage is an instant at the epoch, on a sphere, for footprints made by a cone and an
  elevation mask ([limitations](../../docs/limitations.md#lim-two-nadirs)).
- The access scans use no Earth orientation data, no refraction and no light time
  ([orientation](../../docs/limitations.md#lim-eop-zeroed),
  [refraction](../../docs/limitations.md#lim-refraction),
  [light time](../../docs/limitations.md#lim-light-time),
  [scan floor](../../docs/limitations.md#lim-scan-floor),
  [zones](../../docs/limitations.md#lim-zone-boundary)).
- The minimum separation is per Walker shell and holds only under common secular rates
  ([separation](../../docs/limitations.md#lim-separation-scope)).
- One flat panel per budget, a constant load, a circular orbit fixed over each revolution
  ([power](../../docs/limitations.md#lim-power-budget),
  [eclipse](../../docs/limitations.md#lim-eclipse-beta)).
- The Δv budget is impulsive, circular and `J2`-only; an electric module would spiral, not burn
  ([Δv](../../docs/limitations.md#lim-delta-v-budget)).
- A one-day study samples each plane's β once. A full year of all six planes is a separate study
  with no gateways: a year of access windows for 24 satellites makes a report too long to read.

## How to regenerate

```
just case-studies          # regenerate and compare every report; check this article's numbers
just case-studies write    # write the reports after a deliberate change, then review the diff
```
