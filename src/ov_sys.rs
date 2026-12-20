//! Minimal, hand-declared FFI surface for the OpenVINO 2.x C API -- only the
//! four stable, publicly documented entry points this baseline's runtime and
//! device discovery actually calls, matching the official headers in
//! `openvinotoolkit/openvino`:
//!
//! - `src/bindings/c/include/openvino/c/ov_common.h`:
//!   - `ov_status_e` (`OK = 0`, signed enum starting with `OK = 0` and negative
//!     error codes such as `GENERAL_ERROR = -1`)
//! - `src/bindings/c/include/openvino/c/ov_core.h`:
//!   - `typedef struct ov_core ov_core_t;`
//!   - `typedef struct { char** devices; size_t size; } ov_available_devices_t;`
//!   - `ov_core_create`
//!   - `ov_core_get_available_devices`
//!   - `ov_available_devices_free`
//!   - `ov_core_free`
//!
//! Model reading, compilation, inference requests, and per-device property
//! queries are future work and not declared here yet -- see this crate's own
//! README for why runtime/device discovery alone is this baseline's whole
//! scope.
//!
//! # Honesty about verification
//!
//! These declarations are transcribed verbatim from the official public
//! OpenVINO C API headers (`openvinotoolkit/openvino`, fetched directly rather
//! than recalled from memory) and are exercised by
//! [`crate::provider::OpenVinoProvider::new`]. On development machines and CI
//! runners without an OpenVINO runtime library installed, the only path
//! exercised at runtime is the library's absence (dynamic loading fails
//! outright and the Provider gracefully reports unavailable).

use std::os::raw::{c_char, c_int};

/// `ov_status_e`'s `OK` value (`0`) -- the only variant this baseline's
/// discovery path distinguishes; any non-zero status code is treated
/// uniformly as "discovery failed", matching
/// [`crate::provider::OpenVinoProvider`]'s graceful-unavailability posture.
pub const OV_STATUS_OK: c_int = 0;

/// Opaque handle matching `typedef struct ov_core ov_core_t;`.
#[repr(C)]
pub struct OvCore {
    _private: [u8; 0],
}

/// Device-name array returned by `ov_core_get_available_devices`, matching:
///
/// ```c
/// typedef struct {
///     char** devices;
///     size_t size;
/// } ov_available_devices_t;
/// ```
#[repr(C)]
pub struct OvAvailableDevices {
    pub devices: *mut *mut c_char,
    pub size: usize,
}

impl Default for OvAvailableDevices {
    fn default() -> Self {
        Self {
            devices: std::ptr::null_mut(),
            size: 0,
        }
    }
}

/// `OPENVINO_C_API(ov_status_e) ov_core_create(ov_core_t** core);`
pub type OvCoreCreateFn = unsafe extern "C" fn(core: *mut *mut OvCore) -> c_int;

/// `OPENVINO_C_API(ov_status_e) ov_core_get_available_devices(const ov_core_t* core, ov_available_devices_t* devices);`
pub type OvCoreGetAvailableDevicesFn =
    unsafe extern "C" fn(core: *const OvCore, devices: *mut OvAvailableDevices) -> c_int;

/// `OPENVINO_C_API(void) ov_available_devices_free(ov_available_devices_t* devices);`
pub type OvAvailableDevicesFreeFn = unsafe extern "C" fn(devices: *mut OvAvailableDevices);

/// `OPENVINO_C_API(void) ov_core_free(ov_core_t* core);`
pub type OvCoreFreeFn = unsafe extern "C" fn(core: *mut OvCore);

/// Platform-specific OpenVINO C API wrapper shared library names attempted
/// via `libloading` at runtime. No build-time dependency on any of them.
#[cfg(target_os = "windows")]
pub const OV_C_LIBRARY_CANDIDATES: &[&str] = &["openvino_c.dll"];
#[cfg(target_os = "linux")]
pub const OV_C_LIBRARY_CANDIDATES: &[&str] = &["libopenvino_c.so"];
#[cfg(target_os = "macos")]
pub const OV_C_LIBRARY_CANDIDATES: &[&str] = &["libopenvino_c.dylib"];
#[cfg(not(any(target_os = "windows", target_os = "linux", target_os = "macos")))]
pub const OV_C_LIBRARY_CANDIDATES: &[&str] = &[];
