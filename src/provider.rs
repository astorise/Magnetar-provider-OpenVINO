//! `OpenVinoProvider`: a device-discovery skeleton for the Intel OpenVINO 2.x
//! runtime via the official OpenVINO C API (`openvino_c`), deliberately not
//! yet a kernel-executing Provider.
//!
//! # Status: runtime/device discovery only, no compute kernels
//!
//! `OpenVinoProvider::new()` always constructs successfully and gracefully
//! reports [`ProviderHealth::Unavailable`] when no OpenVINO C API runtime
//! library or available device is found. Even when OpenVINO *is* present and
//! reports devices, this baseline advertises zero Kernels and no
//! `DeviceDescriptor` entries yet: real model compilation and execution
//! require verified target hardware and an implementation of the Provider
//! execution surface.
//!
//! # Graceful unavailability
//!
//! `OpenVinoProvider::new()` never fails Runtime initialization for the
//! absence of hardware or the OpenVINO C API shared library: it attempts to
//! dynamically load the library (`ov_sys::OV_C_LIBRARY_CANDIDATES`), resolve
//! all four required symbols (`ov_core_create`, `ov_core_get_available_devices`,
//! `ov_available_devices_free`, `ov_core_free`), create an `ov_core_t`, and
//! query available devices. Any failure at any step (library not found, symbol
//! not found, non-`OK` status code, null core handle, or zero reported
//! devices) is treated uniformly as "no usable OpenVINO runtime/device here"
//! -- [`ProviderHealth::Unavailable`], never a construction error or panic.

use magnetar_core::provider_status::ProviderHealth;
use magnetar_provider_api::provider_api::{
    Provider, ProviderError, ProviderMetadata, ProviderRegistry,
};

use crate::ov_sys::{
    OV_C_LIBRARY_CANDIDATES, OV_STATUS_OK, OvAvailableDevices, OvAvailableDevicesFreeFn, OvCore,
    OvCoreCreateFn, OvCoreFreeFn, OvCoreGetAvailableDevicesFn,
};

const OPENVINO_PROVIDER_NAME: &str = "openvino";
const OPENVINO_PROVIDER_VERSION: &str = env!("CARGO_PKG_VERSION");
const OPENVINO_PROVIDER_VENDOR: &str = "Intel (OpenVINO)";

pub fn openvino_provider_metadata() -> ProviderMetadata {
    ProviderMetadata::new(
        OPENVINO_PROVIDER_NAME,
        OPENVINO_PROVIDER_VERSION,
        OPENVINO_PROVIDER_VENDOR,
        "Device-discovery skeleton for the Intel OpenVINO 2.x runtime via the \
         OpenVINO C API -- no compute Kernels implemented yet (see this \
         crate's own README)",
    )
}

/// The OpenVINO Provider itself. Registers as a built-in Provider (no
/// dynamic-library Provider ABI in this baseline).
pub struct OpenVinoProvider {
    metadata: ProviderMetadata,
    /// `Some(count)` only when `openvino_c` was dynamically loaded,
    /// `ov_core_create` succeeded, and `ov_core_get_available_devices`
    /// reported at least one device. `count` itself is currently unused
    /// beyond "is it positive" -- no per-device descriptor is built yet.
    device_count: Option<usize>,
}

impl OpenVinoProvider {
    pub fn new() -> Self {
        Self {
            metadata: openvino_provider_metadata(),
            device_count: Self::discover_device_count(),
        }
    }

    /// Attempts to dynamically load the OpenVINO C API shared library and
    /// query its available device count. Returns `None` for *any* failure
    /// along the way (library not found, symbol not found, non-`OK` status,
    /// null handle, or zero available devices).
    fn discover_device_count() -> Option<usize> {
        let library = OV_C_LIBRARY_CANDIDATES
            .iter()
            .find_map(|name| unsafe { libloading::Library::new(*name).ok() })?;

        // SAFETY: These four symbols are transcribed verbatim from the
        // official OpenVINO 2.x C API headers (`ov_common.h` and `ov_core.h`
        // in `openvinotoolkit/openvino`; see `ov_sys.rs`). All four symbols
        // are resolved before creating `ov_core_t` so cleanup functions are
        // guaranteed available once handles/arrays are allocated.
        unsafe {
            let ov_core_create: libloading::Symbol<OvCoreCreateFn> =
                library.get(b"ov_core_create\0").ok()?;
            let ov_core_get_available_devices: libloading::Symbol<OvCoreGetAvailableDevicesFn> =
                library.get(b"ov_core_get_available_devices\0").ok()?;
            let ov_available_devices_free: libloading::Symbol<OvAvailableDevicesFreeFn> =
                library.get(b"ov_available_devices_free\0").ok()?;
            let ov_core_free: libloading::Symbol<OvCoreFreeFn> =
                library.get(b"ov_core_free\0").ok()?;

            let mut core: *mut OvCore = std::ptr::null_mut();
            if ov_core_create(&mut core) != OV_STATUS_OK || core.is_null() {
                return None;
            }

            let mut devices = OvAvailableDevices::default();
            let status = ov_core_get_available_devices(core, &mut devices);
            let count = if status == OV_STATUS_OK {
                let count = devices.size;
                ov_available_devices_free(&mut devices);
                Some(count)
            } else {
                None
            };

            ov_core_free(core);

            match count {
                Some(n) if n > 0 => Some(n),
                _ => None,
            }
        }
    }

    /// Whether this Provider found a usable OpenVINO runtime with at least
    /// one reported device.
    pub fn is_available(&self) -> bool {
        self.device_count.is_some()
    }
}

impl Default for OpenVinoProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl Provider for OpenVinoProvider {
    fn metadata(&self) -> ProviderMetadata {
        self.metadata.clone()
    }

    fn register(&self, _registry: &mut ProviderRegistry) -> Result<(), ProviderError> {
        // No Devices to register yet -- this baseline does not build a
        // `DeviceDescriptor` even when OpenVINO reports devices (see this
        // module's own "Status" doc comment); `devices()` keeps the
        // `Provider` trait's own empty-`Vec` default.
        Ok(())
    }

    fn health(&self) -> ProviderHealth {
        if self.is_available() {
            ProviderHealth::Available
        } else {
            ProviderHealth::Unavailable
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn discovery_never_grants_compute() {
        for (device_count, health) in [
            (None, ProviderHealth::Unavailable),
            (Some(1), ProviderHealth::Available),
        ] {
            let provider = OpenVinoProvider {
                metadata: openvino_provider_metadata(),
                device_count,
            };
            assert_eq!(provider.health(), health);
            assert!(provider.devices().is_empty());
            assert!(provider.kernel_advertisements().is_empty());
            assert!(provider.execution_api().is_none());
        }
    }

    #[test]
    fn metadata_is_well_formed() {
        let provider = OpenVinoProvider::new();
        let metadata = provider.metadata();
        assert_eq!(metadata.name, OPENVINO_PROVIDER_NAME);
        assert_eq!(metadata.vendor, OPENVINO_PROVIDER_VENDOR);
        assert!(!metadata.description.is_empty());
    }

    #[test]
    fn real_discovery_never_promotes_a_device_count_to_compute() {
        let provider = OpenVinoProvider::new();
        assert!(provider.execution_api().is_none());
        assert!(provider.devices().is_empty());
    }
}
