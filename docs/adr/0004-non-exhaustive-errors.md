# 4. Every public error enum is `#[non_exhaustive]`

*Status:* accepted, 2026-12-07 (Ф32.A). *Supersedes:* nothing.

## Context

`tools/error-enums.py` reads rustdoc's JSON of the published crates, so it counts what a user can
name, once, in the crate that defines it. On 2026-12-07, in the 29 crates that 0.3.0 published, it
finds 70 public error enums in 19 crates: 55 implement `core::error::Error`, and 15 are named
`…Error` without the impl. Four are `#[non_exhaustive]`: `BrouwerLyddaneError`, `ConverterError`,
`DsstError` and `TleError`. The other 66 are exhaustive. The private tree and its public cut hold
the same 70: no excluded root defines a public enum. `spacelab-scenario`, new in 0.4.0, was written
to this decision: its `ScenarioError` and `RunError` are `#[non_exhaustive]` from the start, which
makes 72 in 20 of the 30 published crates.

On an exhaustive public enum a new variant is a breaking change, because a caller's `match` without
a wildcard no longer compiles. The library adds variants on purpose: outside its domain a function
returns a typed error, never NaN, a panic or a silent extrapolation, and each new refusal is a new
way to fail. `cargo semver-checks` against 0.3.0 reports four such variants since that release, each
on its own a reason for a breaking release: `LeapError::OutsideCalendar` and
`LeapError::OutsideTdbSeries`, `ConnectError::TimedOut` and `PropagationError::Sgp4XpElements`.

Release 0.4.0 breaks the API in any case (`docs/releases/v0.4.0.md` lists the commits that do), so
it is the one release in which closing the enums costs a user nothing extra.

## Decision

1. Every public error enum of a published crate carries `#[non_exhaustive]`: the 66 in 0.4.0, and a
   new one when it is written. An error enum is a public enum that implements `core::error::Error`
   or whose name ends in `Error`.
2. Data enums stay exhaustive. A frame, a regime or a time scale is a closed set that a caller
   matches on to be told when a case is added; an error is reported, and a caller needs no compiler
   help to forward a variant it has not seen.
3. Inside the workspace, a `match` on another crate's error enum takes a wildcard arm, and every
   variant that exists keeps the arm it had, so no caller of the bridges sees a change. In the C ABI
   the wildcard returns `SL_ERR_COMPUTE`, the computation that started and failed (three matches:
   access, Klobuchar, the CIO interpolator); in the Python bridge it raises `ValueError`, the base of
   every exception class the bridge defines (three functions: access, the time chain, EOP). A test
   that names each refusal panics on a variant it does not name. A new variant still gets its own
   mapping and a test in the commit that adds it, because the compiler no longer asks for one.
4. `tools/error-enums.py --check` runs in `just release-check` and fails on an exhaustive public
   error enum. It reads rustdoc, not the source, so a re-export or a private module cannot hide one.

## Consequences

- A downstream `match` on any of the 66 needs a wildcard arm once, in 0.4.0.
- From 0.4.0 on, a new error variant is a minor change, and a new refusal does not force a breaking
  release.
- A downstream caller is no longer told by the compiler that a variant was added. The release notes'
  table lists every commit marked breaking, and a new variant is listed there as a results change
  when it refuses an input that used to return a number.
- Struct-like variants keep public fields that a caller can construct and destructure. Adding a field
  to one stays a breaking change; that is not decided here.
- Error structs are not covered.

## Alternatives

- **Keep the enums exhaustive and release a new minor version for each new variant.** Rejected: four
  variants since 0.3.0 would have been four breaking releases, and each new refusal adds one.
- **One opaque error struct per crate with a `kind()` accessor, as `std::io::Error`.** Rejected for
  now: a larger break than an attribute, and a caller loses the variants' fields to pattern matching.
  It stays open if a crate's errors need a source chain or context.
- **`#[non_exhaustive]` on each variant as well.** Not taken: it would let a variant gain fields, but
  a caller could then no longer build the error in a test. Revisit when a variant needs a field.
- **A workspace-wide error type.** Rejected: it couples every crate to every other crate's failures.
