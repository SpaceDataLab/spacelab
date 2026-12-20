# SDTM-1 in nowcast and forecast mode: the design of the two tables

Design of 2026-12-16 (`plans/18` Ф30.R). It is a design and not a registration. Nothing here has been run, no
hypothesis is stated, and no rule here binds a reader of the results until a later commit registers it. The
blind test has its own protocol, [`sdtm1-blind-protocol.md`](sdtm1-blind-protocol.md), and this file changes
nothing in it. **No density row of 2026-05 or later is read for these tables** while that protocol still has a
hypothesis to read. A later use of those rows needs a dated amendment there first.

## 1 · Why two more tables

Every density score of SDTM-1 in `docs/verification.md` §10.36–§10.67 but one is a reconstruction: the model
reads the indices measured up to the row. A user who asks for a density now, or in two days, does not have them. Two
results in hand touch the question, and neither answers it. §10.51 holds the last index on STORM-AI's cases,
with one fold made for that benchmark. §10.57 holds the indices at the epoch, but scores orbits and not
densities. The paper needs the density error as a function of what was known, with the model fixed.

The three modes are three tables, never pooled and never averaged (`plans/17` rule 12):

| mode | valid time `t` | what the model may read |
|---|---|---|
| reconstruction | any | the indices measured up to `t`, as §10.36 and §10.38 read them |
| nowcast | `t = t0`, lead 0 | what was published by the issue time `t0` |
| forecast | `t = t0 + h`, `h` = 6, 12, 24, 48, 72 h | what was published by `t0`, and forecasts issued by `t0` |

## 2 · The information set

**The one rule.** A value enters only if its publication time is at or before `t0`. A row of the driver table
therefore carries four times: the start and the end of the interval it describes, the time it was published,
and the time this repository fetched it. The scorer takes the publication time where a source states it, and the
fetch time otherwise, because the fetch time is an upper bound on publication. The bound can only make the
information set smaller, so an error in it costs skill and never leaks.

**What SDTM-1 reads, and when it exists.** The default field reads F10.7 of the day before, its trailing 81-day
mean, and 31 days of 3-hourly `ap` that end with the interval before the row.

| driver | at lead `h`, the part that is not measured yet | primary rule for a past `t0` |
|---|---|---|
| F10.7 of the day before `t` | from `h` = 24 h on; also at lead 0 when the feed is a day late | a day's value is usable 48 h after that UTC day ends |
| trailing 81-day mean | the same days, inside the window | recomputed over the filled days, never held: the window moves on |
| 3-hourly `ap` | every interval from the last published one to `t` | an interval's value is usable 3 h after it ends |
| the storm state | follows from `ap` | rebuilt from the filled `ap`, never carried as a number |

The 48 h are the longer of the two latencies that §10.13 measured on the index file this library reads (1 and 2
days), so the rule is not favourable. The 3 h are an assumption of this design, not a measurement. The run prints
0, 3 and 24 h beside each other, and 3 h is the primary only if a log of fetches supports it by then.

**Definitive values.** A past `t0` has no snapshot of what the feed held then. The archive holds today's
definitive `ap` and F10.7, not the quick-look values of that hour. A table built on them is labelled **latency
only, definitive values**. It measures the cost of not knowing the future and leaves out the cost of a value
that was later revised. A table from archived snapshots is labelled **as issued**. The two are never pooled.

**Leaks to test for.** Each one is planted in a test, and the scorer must refuse it (`plans/17` rule 16):

1. an index whose publication time is after `t0`, by one interval;
2. a centred 81-day mean, which holds 40 days after `t0`. NRLMSISE-00's convention is the centred mean, so it
   takes the trailing mean in both tables, and its row says that this is not its own convention;
3. a forecast issued after `t0`: the newest issue on disk instead of the newest one at `t0`;
4. a fit that saw the row. The rows from 2020 on are scored by the field frozen at 2020;
5. a climatology, a threshold or a level correction computed over the scored period;
6. a measured density used as an input. TU Delft's densities are published months later, so no row that claims
   a nowcast may correct the level from them.

## 3 · The rows

**Rows scored.** §10.38's: the corpus rows from 2020-01-01 to 2026-04-30 at the harness's cadence, about one
per 2 h and satellite. The issue times are 00, 06, 12 and 18 UT. A row belongs to a lead when it lies within 1 h
of `t0 + h`. The same rows are scored for every model and driver, and a row that one of them cannot answer
leaves the table for all of them, with the count printed.

**Table 1, nowcast.**

| row | model | drivers |
|---|---|---|
| 1 | SDTM-1 (R1), frozen at 2020 | measured up to the row: the reconstruction, as the bound |
| 2 | SDTM-1 (R1), frozen at 2020 | published by `t0`, the gap held at the last value |
| 3 | SDTM-1 (R1), frozen at 2020 | published by `t0`, the gap filled from 27 days before |
| 4 | SDTM-1 (R1), frozen at 2020 | climatology: §4 |
| 5 | the frozen baseline (`e06f607`), frozen at 2020 | as row 2 |
| 6 | NRLMSISE-00, trailing flux mean | as row 2 |
| 7 | SDTM-1 with the solar wind | a named skip: OMNI is not a real-time product, and no real-time solar wind is archived |

**Table 2, forecast.** For each lead, rows 1 to 6 again, where "held" is persistence and "27 days before" is
recurrence, and these:

| row | model | drivers |
|---|---|---|
| 8 | SDTM-1 (R1) | the issued GFZ forecast of `ap`, its median; F10.7 as in row 2 |
| 9 | SDTM-1 (R1) | the issued GFZ forecast, its maximum: an upper scenario, not a forecast mean |
| 10 | SDTM-1 (R1) | the issued NOAA 45-day `ap` and F10.7, where a snapshot holds them |

Rows 8 to 10 exist only as issued (§5). SDTM-1 with the solar wind has no row: its driver is measured less than an
hour ahead.

**Columns**, the same in both tables:

| column | why |
|---|---|
| rows, days, storm-level clusters, storms | the size of the evidence, before any score |
| MAPE, and 100 · mean of the absolute `ln M/O` | §10.38's two metrics: MAPE favours a model that runs low |
| median `M/O` | the level apart from the spread |
| the same at daily `Ap` ≥ 50 | storm time, by the measured index |
| coverage of the 90 % interval | the interval is calibrated with measured indices, so it should fall with the lead |
| difference to row 2, paired, with its interval | the skill over persistence |
| share of the gap closed: (row 2 − this row) / (row 2 − row 1) | numerator: the gain over persistence; denominator: the most any driver can gain |

The share has no meaning where persistence is as good as the measured index. It is printed only where the
interval of its denominator excludes zero.

**Storms, without the forecaster's dilemma.** Rows chosen because a storm happened reward a forecast that always
cries storm (Lerch et al. 2017, *Statist. Sci.* 32, 106–127). So the storm block is printed twice: on the issues
with a measured `ap` ≥ 50 within the lead, and on the issues whose forecast said so. The second block holds the
false alarms. No claim rests on the first alone.

## 4 · The baselines

- **Persistence:** the last published `ap` and F10.7 held to `t`. §10.13 finds it the better forecast of F10.7 up
  to a lead of 5 days, and of `Ap` at one day only.
- **Recurrence:** the value 27 days before. §10.13 finds it the better forecast of `Ap` from a lead of 2 days.
  It is in both tables, so that no row is compared with the weaker baseline alone.
- **Climatology:** F10.7 at its own trailing 81-day mean, and `ap` at its mean over the 81 days that end at the
  last published interval. Both are known at `t0`, so it is a climatology without the scored period in it.
- **The reconstruction** is a bound, not a competitor.

## 5 · What GFZ's forecast archive supports today

GFZ issues a 72-hour forecast of Hp30, Hp60 and Kp, with `ap30`, `ap60` and `ap`, every hour, and keeps only the
current issue (`docs/provenance.md`, `gfz-hpo-forecast`, CC BY 4.0). `tools/archive-hpo-forecast.py` stores one
issue a week. On 2026-12-16 the archive holds four: 2026-12-05 00:09, 2026-12-06 23:22, 2026-12-07 04:21 and
2026-12-14 04:18 UT.

- **It supports the reader and the leak tests.** Every issue has the 3-hourly `ap` that SDTM-1 reads: the
  ensemble's median and maximum to 72 h, and the members by name. The files do not state their issue time. The
  time is the server's `Last-Modified`, which the manifest keeps, with the fetch time as the bound.
- **It supports no score.** Four issues cannot carry an interval, and the first three overlap. Every issue is
  after 2026-05, so the densities that would score it are blind rows, and none is in hand.
- **A median and a maximum are no distribution.** They allow a point score and a scenario, not a CRPS.
- **The members are not equal.** The file of the EUHFORIA member in the issue of 2026-12-14 was last modified on
  2026-10-12. The reader must check each member's own time against the issue and drop a stale one by name.

**How long until it can.** A storm peak falls inside a given weekly issue's 72 h with probability 72/168. At the
corpus's rate of storms (`tools/storm-events.py`, `docs/verification.md` §10.68):

| storm peak | storms a year | years to 10 storms, one issue a week | one issue a day |
|---|---|---|---|
| `ap60` ≥ 100 | 7.61 | 3.1 | 1.3 |
| `ap60` ≥ 200 | 1.90 | 12.3 | 5.3 |
| `ap60` ≥ 300 | 0.62 | 37.6 | 16.1 |

So the weekly archive reaches a storm statement in about three years and a daily one in about sixteen months.
The rate is a mean over more than two solar cycles; near a minimum it is lower. The same
daily fetch should keep the index file's forecast rows, which §10.13 could not score for want of snapshots. The
cadence is a decision about an external host and is not taken here.

## 6 · Intervals and the least evidence

- The draws are `tools/cluster-intervals.py`'s: 4 000 resamples of whole clusters, paired on the same rows,
  seed 20261101. The levels are the day, the storm (a row outside every storm window goes to its 27-day block)
  and, for the retrospective table, the year.
- Leads of one issue are one draw. All rows that any lead of an issue scores go to that issue's cluster, because
  72 h forecasts issued 6 h apart share most of their storm.
- A level with fewer than 10 clusters prints its point value and no interval, as the blind protocol's §4 does.
- A statement about storms needs 10 storms in the block it is made on. Below that the cell reads "not resolved".
- `ap60` ≥ 300 gets no row. The corpus holds 16 such storms in 26 years and the span from 2020 six (§10.68). The
  paper names them as cases, and their evidence class is §10.68's.

## 7 · What can be built before any new data

The retrospective tables, rows 1 to 6, need nothing that is not on disk: the indices, the corpus and the
field frozen at 2020. They need a driver table with the four times of §2, the substitution of filled drivers in
`tools/evaluate-sdtm.py`'s loader, and the six planted leaks. Before the first run, a commit of its own must fix:

1. one primary cell: the proposal is table 2, lead 24 h, row 3 against row 2, all rows, storm level;
2. the rule for its words, as the blind protocol's §5 has them;
3. the row in `docs/sdtm-selection-ledger.md`, because the choice between held and recurrent drivers is a choice
   read on rows that SDTM-1's other numbers use.

Rows 8 to 10 wait for the archive. Their first read needs a registration of its own.
