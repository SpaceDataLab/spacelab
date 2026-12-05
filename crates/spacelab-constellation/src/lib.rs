//! Constellation design — generators that turn a family's parameters into the circular Keplerian
//! element sets a coverage or conjunction analysis consumes.
//!
//! spacelab has a coverage engine (`spacelab_coverage`) and a collision-probability engine, but no
//! way to *build* a standard constellation to feed them. This crate closes that loop: a family
//! generator emits [`spacelab_elements::KeplerianElements`] (plane-major), which the caller
//! propagates and hands to the coverage / conjunction machinery — *generate → propagate → coverage /
//! revisit / conjunctions*.
//!
//! Generators are `no_std` and allocation-free: each satellite is delivered through a `FnMut`
//! callback (as `spacelab_coverage` and the halo families do), so the caller decides whether to
//! collect into a `Vec`, stream, or filter.
//!
//! Families:
//! - [`Walker`] — Delta/Star, the standard `i: T/P/F` symmetric pattern (Walker 1984).
//! - [`StreetOfCoverage`] — near-polar streets tiled for continuous coverage (Lüders / Adams–Rider).
//! - [`FlowerConstellation`] — satellites on one repeating space track (Mortari et al. 2004).
//! - [`LatticeFlower`] — the 2-D integer-lattice unification of Walker and Flower (Avendaño, Davis &
//!   Mortari 2013).
//! - [`KinematicallyRegular`] — a constellation as the orbit of a seed under a finite rotation group
//!   (Mozhaev): cyclic (= Walker), dihedral, and tetrahedral symmetry.
//! - [`DraimTetrahedral`] — the four-satellite continuous global coverage constellation (Draim 1987).
//! - [`TwoTierShell`] — two-tier surveillance of a spherical shell of near-Earth space (SSA), with the
//!   space-visibility geometry and the launch-cost objective.
//!
//! Plus the Mozhaev classification of symmetry groups ([`PointGroup`], [`MozhaevSymbol`]) and, behind
//! the `std` feature, the α-characteristic coverage figure of merit as an enclosure
//! ([`alpha_characteristic`], [`covering_radius`] at one instant) and the cheapest Walker Delta proven
//! to reach a footprint ([`minimum_walker`]); and the exact area covered at least `k` times by
//! spherical caps at one instant ([`kfold_areas`]). Without allocating, the exact minimum distance
//! between two satellites of a Walker or circular lattice shell over all time
//! ([`walker_min_separation`]), with the verdict whether the shell keeps a keep-out distance.
//!
//! And for a repeat ground track ([`RepeatTrack`], `no_std`): the exact gaps between its equator
//! crossings after any number of revolutions, its sub-cycles, and whether a swath closes the equator;
//! and for one circular orbit over a ground point ([`long_run_coverage`], `no_std`): the fraction of
//! time covered, the passes per revolution, the mean pass and the mean gap, as integrals when the
//! rates are declared incommensurate and as finite sums over a repeat cycle when they are not.
//!
//! # Example
//!
//! ```
//! use spacelab_constellation::{Walker, WalkerPattern};
//! use spacelab_core::Angle;
//!
//! // An Iridium-like 66/6/2 Walker Star at 780 km.
//! let (a, mu) = (6.378e6 + 7.8e5, 3.986e14);
//! let walker = Walker {
//!     pattern: WalkerPattern::Star,
//!     inclination: Angle::from_degrees(86.4),
//!     planes: 6,
//!     per_plane: 11,
//!     phasing: 2,
//!     semi_major_axis: a,
//!     mu,
//! };
//! let mut count = 0;
//! walker.generate(|elements| {
//!     // Every satellite flies a circular orbit: |r| = a and, by vis-viva, |v| = √(μ/a).
//!     let (r, v) = elements.to_state();
//!     assert!((r.norm() - a).abs() < 1e-6);
//!     assert!((v.norm() - (mu / a).sqrt()).abs() < 1e-9);
//!     count += 1;
//! });
//! assert_eq!(count, walker.total());
//! ```

#![cfg_attr(not(any(test, feature = "std")), no_std)]

#[cfg(any(feature = "std", test))]
pub mod analysis;
pub mod draim;
pub mod flower;
#[cfg(any(feature = "std", test))]
pub mod kfold;
pub mod lattice;
pub mod long_run;
pub mod mozhaev;
#[cfg(any(feature = "std", test))]
mod outward;
pub mod repeat_track;
pub mod separation;
pub mod shell;
pub mod soc;
pub mod symmetric;
pub mod walker;

#[cfg(any(feature = "std", test))]
pub use analysis::{
    AlphaEnclosure, AlphaError, alpha_characteristic, covering_radius, minimum_walker,
};
pub use draim::DraimTetrahedral;
pub use flower::FlowerConstellation;
#[cfg(any(feature = "std", test))]
pub use kfold::{CapError, KfoldAreas, SphericalCap, kfold_areas};
pub use lattice::LatticeFlower;
pub use long_run::{
    LongRun, LongRunError, LongRunGeometry, LongRunStats, Rates, long_run_coverage,
};
pub use mozhaev::{GroupType, MozhaevSymbol, PointGroup};
pub use repeat_track::{
    Gap, GapSet, Nodes, RepeatTrack, RepeatTrackError, SubCycle, SubCycles, Swath,
};
pub use separation::{
    SeparationError, SeparationVerdict, ShellSeparation, lattice_min_separation,
    walker_min_separation,
};
pub use shell::{ShellTier, TwoTierShell, characteristic_velocity, observes};
pub use soc::{SocGeometry, StreetOfCoverage};
pub use symmetric::{KinematicallyRegular, Symmetry};
pub use walker::{Walker, WalkerPattern};

// The README's example, run by `cargo test --doc` as crates.io shows it (tools/gen-readme.py).
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
