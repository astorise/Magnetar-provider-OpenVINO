# magnetar-provider-openvino

## Purpose

An Intel OpenVINO 2.x execution Provider for the
[Magnetar](https://github.com/astorise/Magnetar) local AI Runtime,
implementing Magnetar's `Provider` contract via the official
[OpenVINO](https://github.com/openvinotoolkit/openvino) C API
(`openvino_c`).

## Status

**Device-discovery skeleton, not a full Provider.** `OpenVinoProvider::new()`
dynamically loads the OpenVINO 2.x C API runtime shared library
(`openvino_c.dll` on Windows, `libopenvino_c.so` on Linux,
`libopenvino_c.dylib` on macOS -- no build-time dependency on any of them,
loaded via `libloading`) and calls the official `ov_core_create`,
`ov_core_get_available_devices`, `ov_available_devices_free`, and
`ov_core_free` entry points (declarations transcribed directly from
`ov_common.h` and `ov_core.h` in `openvinotoolkit/openvino`) to discover
whether a usable OpenVINO runtime and at least one device exist. When they do
not -- including on development machines and CI runners without OpenVINO
installed -- it gracefully reports `ProviderHealth::Unavailable` and zero
Devices.

**What is real and verified**: the graceful-unavailability path itself.
`OpenVinoProvider::new()` constructs successfully, exposes well-formed
metadata (`name = "openvino"`, `vendor = "Intel (OpenVINO)"`), reports empty
`devices()`, and reports `ProviderHealth::Unavailable` on a host without an
OpenVINO C API runtime installed.

### Supported profile

| Backend | Discovery | Runtime Devices | Operators / dtype / shape | Compute |
|---|---|---|---|---|
| Intel OpenVINO C API | Available device count | None | None qualified | Unsupported |
| Direct Level Zero, Qualcomm QNN and other NPU paths | None | None | None qualified | Unsupported |

A positive count may include a CPU or GPU. It does not establish NPU access
or delegated inference. Portable tests simulate both discovery outcomes and
check that neither exposes a Runtime Device, kernel or execution API.
Qualification on a real NPU remains pending.

**What is explicitly not implemented, and why**: no compute Kernels
(`ProviderExecutionApi`), no `DeviceDescriptor` entries beyond checking
whether `ov_core_get_available_devices` returns a non-zero count, and no
model reading/compilation/inference. Full execution support should be
implemented and verified against real OpenVINO-supported hardware rather
than guessed without runtime verification.

## What a future contributor with an OpenVINO runtime/hardware would need to do

1. Extend `src/ov_sys.rs` with device property queries (`ov_core_get_property`)
   and build `magnetar_core::device::DeviceDescriptor` values from the
   reported device names.
2. Extend `src/ov_sys.rs` with OpenVINO's model/compilation/inference C API
   (`ov_core_read_model`, `ov_core_compile_model`, `ov_compiled_model_*`,
   `ov_infer_request_*`) and implement `ProviderExecutionApi`.
3. Verify operator behavior against `providers/cpu`'s reference implementation
   on real OpenVINO-supported hardware.

## Governing contract

Implements Magnetar's generic `Provider`/`Device`/`ProviderExecutionApi`
contracts from the main [Magnetar](https://github.com/astorise/Magnetar)
repository's `magnetar-provider-api` and `magnetar-core` crates.

## Relationship to magnetar-runtime

This Provider is loaded and driven by the Runtime's own Provider registry,
never the reverse -- `magnetar-runtime` has zero compile-time dependency
on this crate (the same externalization invariant every Provider/Component/
Format module in this workspace observes). It is pinned into the main
Magnetar repository as a git submodule at `providers/openvino`.

This crate depends on `magnetar-provider-api` (the Provider contract) and
`magnetar-core`, not on `magnetar-runtime`: Runtime changes above those layers
no longer reach its lockfile.

## Continuous integration

`.github/workflows/ci.yml` runs on every pull request and on every push to
`main`. It calls the Module CI workflow that the main
[Magnetar](https://github.com/astorise/Magnetar) repository defines once for
all module repositories
([`submodule-ci.yml`](https://github.com/astorise/Magnetar/blob/main/.github/workflows/submodule-ci.yml)):
formatting, Clippy with warnings denied, tests with the committed `Cargo.lock`, and `cargo-deny`.

The crate is built inside a Magnetar checkout, at `providers/openvino`, with the Rust
toolchain Magnetar pins. The Magnetar revision is the branch named like this
repository's branch when Magnetar has one, otherwise Magnetar's `main`; the
first step of each run prints which one was used. A change that spans both
repositories is validated by pushing the Magnetar branch first, then a branch
of the same name here.

A test failure that names `Cargo.lock` means the Runtime's dependency set
changed in Magnetar; refresh the lockfile with `cargo update -w` from this
crate's directory inside a Magnetar checkout.

To reproduce the checks locally, from a Magnetar checkout with this
repository at its submodule path:

```bash
cargo fmt --manifest-path providers/openvino/Cargo.toml -- --check
cargo clippy --locked --manifest-path providers/openvino/Cargo.toml --all-targets -- -D warnings
cargo test --locked --manifest-path providers/openvino/Cargo.toml
cargo deny --manifest-path providers/openvino/Cargo.toml check
```
