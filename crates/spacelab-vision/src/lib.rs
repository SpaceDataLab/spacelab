//! **deepvision** — the CNN forward-pass primitives, the third Phase-8 line.
//!
//! The building blocks that run a convolutional network over space imagery: [`conv2d`], [`relu`],
//! [`max_pool2d`], [`dense`] and [`softmax`]. Pure Rust, `no_std`, `libm` only — **no ML framework**,
//! so it links anywhere (embedded / offline) and adds no heavy dependency tree. Tensors are
//! caller-provided row-major `f64` slices in **HWC** layout (height, width, channel); a caller sizes
//! the outputs with [`conv_out_dim`] / [`pool_out_dim`].
//!
//! This is the inference kernel. Loading *trained* models exported to ONNX is the opt-in `onnx`
//! module (`--features onnx`, pure-Rust `tract`); it pulls a `std`-only dependency and stays out of
//! the default `no_std` build.
//!
//! # Example
//!
//! ```
//! use spacelab_vision::{Conv2d, conv_out_dim, conv2d, max_pool2d, relu};
//!
//! // A 4 × 4 single-channel image in HWC layout: rows -5..-2, -1..2, 3..6, 7..10.
//! let image: Vec<f64> = (0..16).map(|k| f64::from(k) - 5.0).collect();
//! // A 3 × 3 kernel with a single 1 at its centre is the identity under one pixel of zero padding.
//! let kernel = [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
//! let conv = Conv2d { weights: &kernel, bias: &[0.0], out_channels: 1, kernel: 3, stride: 1, pad: 1 };
//! assert_eq!(conv_out_dim(4, 3, 1, 1), 4);
//! let mut features = vec![0.0; 16];
//! assert_eq!(conv2d(&image, 4, 4, 1, &conv, &mut features), (4, 4));
//! assert_eq!(features, image);
//! // ReLU, then 2 × 2 max pooling: each output is the largest non-negative value of its block.
//! relu(&mut features);
//! let mut pooled = vec![0.0; 4];
//! assert_eq!(max_pool2d(&features, 4, 4, 1, 2, 2, &mut pooled), (2, 2));
//! assert_eq!(pooled, [0.0, 2.0, 8.0, 10.0]);
//! ```

#![cfg_attr(not(any(test, feature = "std")), no_std)]

pub mod nn;

#[cfg(any(feature = "std", test))]
pub mod model;

#[cfg(any(feature = "std", test))]
pub mod graph;

#[cfg(any(feature = "std", test))]
pub mod detect;

#[cfg(feature = "onnx")]
pub mod onnx;

pub use nn::{
    BatchNormParams, Conv2d, ConvTranspose2d, add, batch_norm, concat_channels, conv_out_dim,
    conv_transpose2d, conv2d, dense, global_avg_pool, max_pool2d, pad2d, pool_out_dim, relu,
    sigmoid, softmax,
};

#[cfg(any(feature = "std", test))]
pub use model::{Layer, Sequential, weights_from_le_bytes};

#[cfg(any(feature = "std", test))]
pub use graph::{Graph, Node, Op};

#[cfg(any(feature = "std", test))]
pub use detect::{BBox, decode_box, generate_anchors, nms};

#[cfg(feature = "onnx")]
pub use onnx::{OnnxError, OnnxModel, threshold_mask};

// The README's example, run by `cargo test --doc` as crates.io shows it (tools/gen-readme.py).
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;
