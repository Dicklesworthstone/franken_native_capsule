//! Linux x86-64 raw invocation mechanism for the two admitted signatures.

#[cfg(feature = "embedded-frame-regions")]
use crate::frame_region::FrameRegionCapsule;
use crate::platform::linux::executable_memory::ExecutableMemory;
#[cfg(feature = "embedded-frame-regions")]
use frankenengine_native_capsule_api::frame_region::{
    BUFFER_ENTRY_BYTES, BUFFER_LENGTH_OFFSET, MAX_REGION_BUFFERS, MAX_REGION_FUEL, RegionBuffer,
};
use thiserror::Error;

type FixedProbeFunction = unsafe extern "C" fn(u64) -> u64;
#[cfg(feature = "embedded-frame-regions")]
type FrameRegionFunction = unsafe extern "C" fn(*mut u64, *const BufferEntry) -> u64;

/// What native code gets to know of a buffer.
#[cfg(feature = "embedded-frame-regions")]
#[repr(C)]
#[derive(Clone, Copy)]
struct BufferEntry {
    start: *mut u8,
    bytes: u64,
}

#[cfg(feature = "embedded-frame-regions")]
const _: () = {
    assert!(std::mem::size_of::<BufferEntry>() == BUFFER_ENTRY_BYTES);
    assert!(std::mem::offset_of!(BufferEntry, start) == 0);
    assert!(std::mem::offset_of!(BufferEntry, bytes) == BUFFER_LENGTH_OFFSET);
};

#[cfg(feature = "embedded-frame-regions")]
impl BufferEntry {
    const NONE: Self = Self {
        start: std::ptr::null_mut(),
        bytes: 0,
    };

    fn of(buffer: &mut RegionBuffer<'_>) -> Self {
        let bytes = buffer.byte_length() as u64;
        let start = match buffer {
            RegionBuffer::Bytes(bytes) => bytes.as_mut_ptr(),
            RegionBuffer::Ints(numbers) => numbers.as_mut_ptr().cast(),
            RegionBuffer::Floats(numbers) => numbers.as_mut_ptr().cast(),
        };
        Self { start, bytes }
    }
}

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

/// Runs a frame region over `frame` and `buffers`, if the frame has the slots
/// of its plan and no more fuel than a run may have, and if there are as many
/// buffers as the plan declares.
#[cfg(feature = "embedded-frame-regions")]
pub(crate) fn invoke_frame_region(
    capsule: &FrameRegionCapsule,
    frame: &mut [u64],
    buffers: &mut [RegionBuffer<'_>],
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
    if buffers.len() != capsule.buffers() || buffers.len() > MAX_REGION_BUFFERS {
        return Err(RawInvokeError::BufferCount);
    }
    let mut table = [BufferEntry::NONE; MAX_REGION_BUFFERS];
    for (entry, buffer) in table.iter_mut().zip(buffers) {
        *entry = BufferEntry::of(buffer);
    }
    let entry = capsule
        .image()
        .entry_address(capsule.entrypoint_offset())
        .ok_or(RawInvokeError::InvalidEntrypoint)?;

    // NCC-SAFETY-X86-FRAME-INVOKE-001
    // SAFETY: only FrameRegionCapsule::activate makes a FrameRegionCapsule,
    // and its image and its counts of slots and buffers come from one opaque
    // FrameRegionCompilation. Only the pinned worker makes one of those, from
    // a plan that passed validation; receipt, seal, entrypoint offset,
    // signature, target features and W^X were checked at activation.
    // The code has the System V `fn(*mut u64, *const BufferEntry) -> u64` ABI.
    // The worker derives every address in the frame as the first pointer plus
    // 8 times a slot number below the plan's slot count, which is the length
    // of the exclusively borrowed, aligned and initialized slice checked
    // above; any bits are valid u64s.
    // It reads the entries of buffers below the plan's count, checked above,
    // from the table, which it does not write. All 16 entries of the table are
    // initialized, and it lives until this call has returned. Each entry below
    // that count has the address and the number of bytes of an initialized
    // slice of u8, i32 or f64 that `buffers` borrows exclusively until this
    // call ends; any bits are valid in all three, and they do not overlap each
    // other, the frame or the table. The code does not read the entries after
    // them. The worker makes an address in a buffer only behind a test that
    // the whole element lies below that number of bytes, and it accesses the
    // element with instructions that need no alignment.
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
    // Probes, all in crate::frame_region::tests:
    // random_plans_agree_with_the_evaluator,
    // elements_outside_a_buffer_are_not_touched,
    // short_buffers_are_never_overrun and
    // every_entry_of_the_table_has_its_own_buffer.
    let result = unsafe {
        let function =
            std::mem::transmute::<*mut std::ffi::c_void, FrameRegionFunction>(entry.as_ptr());
        function(frame.as_mut_ptr(), table.as_ptr())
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
    /// There are not as many buffers as the code was compiled for.
    #[cfg(feature = "embedded-frame-regions")]
    #[error("wrong number of buffers")]
    BufferCount,
}
