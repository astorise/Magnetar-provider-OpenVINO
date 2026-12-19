# magnetar-provider-npu

## Purpose

An Intel NPU ("VPU"-class) execution Provider for the
[Magnetar](https://github.com/astorise/Magnetar) local AI Runtime,
implementing Magnetar's `Provider` contract for NPU Devices via the real,
vendor-neutral oneAPI [Level Zero](https://github.com/oneapi-src/level-zero)
API -- the same low-level API Intel's own NPU driver stack exposes
(`ZE_INIT_FLAG_VPU_ONLY` is Level Zero's own real flag for NPU/VPU-class
devices specifically, distinct from its GPU discovery path).

## Status

**Real driver-discovery skeleton, not a full Provider.** `NpuProvider::new()`
dynamically loads the real Level Zero loader shared library (`ze_loader.dll`
on Windows, `libze_loader.so.1` on Linux -- no build-time dependency on
either, the same `libloading`-based dynamic-loading posture
[`providers/rocm`](https://github.com/astorise/Magnetar-provider-ROCm)
already establishes for HIP) and calls the real, public
`zeInit(ZE_INIT_FLAG_VPU_ONLY)`/`zeDriverGet` Level Zero API entry points
(transcribed directly from the real, public `ze_api.h` header, not
recalled from memory) to discover whether a usable NPU driver exists. When
it does not -- including on every machine and CI runner this crate has
actually been developed and tested on, none of which has a real Intel NPU
or Level Zero driver installed -- it gracefully reports
`ProviderHealth::Unavailable` and zero Devices, exactly like `CudaProvider`
does for CUDA and `RocmProvider` does for ROCm when no compatible hardware
is present.

**What is real and verified**: the graceful-unavailability path itself.
`NpuProvider::new()` constructs successfully and `is_available()`/
`health()` correctly report "no NPU driver here" on a genuinely
Level-Zero-less machine -- confirmed on this crate's own development
environment and confirmed again by this repository's CI (`ubuntu-latest`,
also genuinely without a Level Zero NPU driver), the same
two-environments-agree verification `providers/rocm`'s own README already
establishes for the equivalent ROCm case.

### Supported profile

| Vendor path | Discovery | Device enumeration | Operators / dtype / shape | Compute |
|---|---|---|---|---|
| Intel oneAPI Level Zero (`ZE_INIT_FLAG_VPU_ONLY`) | Driver count only | None | None qualified | Unsupported; zero Kernel advertisements |
| Intel OpenVINO | Not implemented | None | None qualified | Unsupported |
| Qualcomm QNN / other NPU | Not implemented | None | None qualified | Unsupported |

No NPU was detected on this Windows host; the Level Zero loader and real
device path were not exercised here. This is a hardware skip, not a passing
delegated-compute qualification. The initial supported compute profile is
therefore empty. Driver discovery alone does not establish a Device or LLM
execution readiness.

**What is explicitly not implemented, and why**: no compute Kernels
(`ProviderExecutionApi`), no per-device enumeration beyond a raw driver
count, no Kernel advertisements. Writing real NPU compute kernels and
claiming they are correct without ever running them on real Intel NPU
hardware would be unverifiable guesswork -- exactly the category of
confident-but-untested work this repository's own development practice
avoids everywhere else. This crate stops at the boundary of what can
actually be verified from a Level-Zero-less development environment: real
driver discovery, honestly reporting unavailability when that is the
truth.

## What a future contributor with real Intel NPU hardware would need to do

1. Extend `src/ze_sys.rs` with the real per-driver device enumeration API
   (`zeDeviceGet`) and per-device properties (`zeDeviceGetProperties`),
   building real `magnetar_core::device::DeviceDescriptor` values from
   them, mirroring `providers/cuda`'s own `device.rs`.
2. Implement Level Zero's real module/kernel compilation and execution API
   (`zeModuleCreate`, `zeKernelCreate`, `zeCommandListAppendLaunchKernel`)
   and `ProviderExecutionApi`, mirroring `providers/cuda`'s own
   `CudaKernels`/`CudaExecutor`.
3. Verify every ported Kernel against `providers/cpu`'s reference
   implementation on real Intel NPU hardware, the same `provider-compute`
   conformance profile `providers/cuda` already passes for CUDA.

## Governing contract

Implements Magnetar's generic `Provider`/`Device`/`ProviderExecutionApi`
contracts from the main [Magnetar](https://github.com/astorise/Magnetar)
repository's `magnetar-runtime` crate. No dedicated OpenSpec capability
exists yet for this crate specifically; one should be scoped in the main
repository's `openspec/specs/` once real Kernel execution work here
begins, the same way `providers/cuda`'s own `cuda-provider` capability was.

## Relationship to magnetar-runtime

This Provider is loaded and driven by the Runtime's own Provider registry,
never the reverse -- `magnetar-runtime` has zero compile-time dependency
on this crate (the same externalization invariant every Provider/Component/
Format module in this workspace observes). It is pinned into the main
Magnetar repository as a git submodule at `providers/npu`.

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

The crate is built inside a Magnetar checkout, at `providers/npu`, with the Rust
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
cargo fmt --manifest-path providers/npu/Cargo.toml -- --check
cargo clippy --locked --manifest-path providers/npu/Cargo.toml --all-targets -- -D warnings
cargo test --locked --manifest-path providers/npu/Cargo.toml
cargo deny --manifest-path providers/npu/Cargo.toml check
```
