//! Linux x86-64 raw invocation mechanism for the two admitted signatures.

#[cfg(feature = "embedded-frame-regions")]
use crate::frame_region::FrameRegionCapsule;
use crate::platform::linux::executable_memory::ExecutableMemory;
#[cfg(feature = "embedded-frame-regions")]
use frankenengine_native_capsule_api::frame_region::MAX_REGION_FUEL;
use thiserror::Error;

type FixedProbeFunction = unsafe extern "C" fn(u64) -> u64;
#[cfg(feature = "embedded-frame-regions")]
type FrameRegionFunction = unsafe extern "C" fn(*mut u64) -> u64;

pub(crate) fn invoke_fixed_probe(
    image: &ExecutableMemory,
    entrypoint_offset: usize,
    input: u64,
) -> Result<u64, RawInvokeError> {
    let entry = image
        .entry_address(entrypoint_offset)
        .ok_or(RawInvokeError::InvalidEntrypoint)?;

    // NCC-SAFETY-X86-RAW-INVOKE-001
    // SAFETY: the only caller holds a FixedProbeCapsule created from the
    // opaque output of the pinned Cranelift worker after exact plan, target,
    // receipt, seal, metadata, entrypoint-offset, signature, feature, and W^X
    // validation. The admitted code has the System V `u64 -> u64` ABI, owns no
    // Rust references, performs no helper calls, has no unwind edge, and the
    // RX image outlives this synchronous call. A native fault is process-fatal
    // by contract and is never caught or converted into portable fallback.
    // Probe: crate::tests::fixed_probe_is_correct_rx_only_bounded_and_retired.
    let result = unsafe {
        let function =
            std::mem::transmute::<*mut std::ffi::c_void, FixedProbeFunction>(entry.as_ptr());
        function(input)
    };
    Ok(result)
}

/// Runs a frame region over `frame`, if that has the slots of its plan and no
/// more fuel than a run may have.
#[cfg(feature = "embedded-frame-regions")]
pub(crate) fn invoke_frame_region(
    capsule: &FrameRegionCapsule,
    frame: &mut [u64],
) -> Result<u64, RawInvokeError> {
    if frame.len() != capsule.slots() {
        return Err(RawInvokeError::FrameLength);
    }
    if frame
        .get(capsule.fuel_slot())
        .is_none_or(|fuel| *fuel > MAX_REGION_FUEL)
    {
        return Err(RawInvokeError::FuelLimit);
    }
    let entry = capsule
        .image()
        .entry_address(capsule.entrypoint_offset())
        .ok_or(RawInvokeError::InvalidEntrypoint)?;

    // NCC-SAFETY-X86-FRAME-INVOKE-001
    // SAFETY: only FrameRegionCapsule::activate makes a FrameRegionCapsule,
    // and its image and its slot count come from one opaque
    // FrameRegionCompilation. Only the pinned worker makes one of those, from
    // a plan that passed validation; receipt, seal, entrypoint offset,
    // signature, target features and W^X were checked at activation.
    // The code has the System V `fn(*mut u64) -> u64` ABI. The worker derives
    // every address it uses as this pointer plus 8 times a slot number below
    // the plan's slot count, which is the length of the exclusively borrowed,
    // aligned and initialized slice checked above; any bits are valid u64s.
    // It calls nothing, keeps no pointer, does not unwind and has no unwind
    // tables, and ends because every loop of a valid plan spends fuel, of
    // which there is a limited amount. Its stack frame is smaller than a page,
    // so on a thread of Rust's standard library or the main thread an overflow
    // meets the guard page. Like all compiled Rust code, it relies on the
    // clear direction flag and the default MXCSR of the System V ABI; nothing
    // here checks these. The borrowed capsule keeps the RX image mapped during
    // this synchronous call, and ExecutableMemory, neither Send nor Sync,
    // keeps it on this thread. A native fault is process-fatal and is never
    // turned into a portable fallback.
    // Probe: crate::frame_region::tests::random_plans_agree_with_the_evaluator.
    let result = unsafe {
        let function =
            std::mem::transmute::<*mut std::ffi::c_void, FrameRegionFunction>(entry.as_ptr());
        function(frame.as_mut_ptr())
    };
    Ok(result)
}

#[derive(Debug, Error)]
/// Failure before entering native code.
pub enum RawInvokeError {
    /// The validated entry offset was outside the live executable image.
    #[error("entrypoint is outside the executable image")]
    InvalidEntrypoint,
    /// The frame does not have the number of slots the code was compiled for.
    #[cfg(feature = "embedded-frame-regions")]
    #[error("frame has the wrong number of slots")]
    FrameLength,
    /// The frame has more fuel than a run may have.
    #[cfg(feature = "embedded-frame-regions")]
    #[error("frame has too much fuel")]
    FuelLimit,
}
