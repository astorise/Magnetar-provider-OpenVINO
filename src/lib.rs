//! Intel OpenVINO 2.x execution Provider for the Magnetar local AI Runtime,
//! via the official OpenVINO C API (`openvino_c`).
//!
//! **Status: device-discovery skeleton, no compute Kernels yet.**
//! See [`provider::OpenVinoProvider`]'s own module doc comment and this
//! crate's README for what that means and why.

mod ov_sys;
mod provider;

pub use provider::{OpenVinoProvider, openvino_provider_metadata};
