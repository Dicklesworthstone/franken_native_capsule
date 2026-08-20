//! Linux x86-64 fixed-signature raw invocation mechanism.

use crate::platform::linux::executable_memory::ExecutableMemory;
use thiserror::Error;

type FixedProbeFunction = unsafe extern "C" fn(u64) -> u64;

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

#[derive(Debug, Error)]
/// Failure before entering the fixed native ABI.
pub enum RawInvokeError {
    /// The validated entry offset was outside the live executable image.
    #[error("fixed-probe entrypoint is outside the executable image")]
    InvalidEntrypoint,
}
