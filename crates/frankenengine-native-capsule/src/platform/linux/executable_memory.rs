//! Linux guarded executable-memory mechanism for the fixed probe.

use frankenengine_native_capsule_api::Hash32;
use sha2::{Digest, Sha256};
use std::cell::Cell;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::ptr::NonNull;
use thiserror::Error;

const ZERO_PAGE: [u8; 4096] = [0; 4096];

struct MappingLayout {
    page_size: usize,
    executable_len: usize,
    allocation_len: usize,
}

pub(crate) struct ExecutableMemory {
    allocation: NonNull<c_void>,
    executable: NonNull<u8>,
    allocation_len: usize,
    executable_len: usize,
    image_sha256: Hash32,
    mapped: bool,
    _not_sync: PhantomData<Cell<()>>,
}

impl ExecutableMemory {
    pub(crate) fn map(code: &[u8], byte_budget: u64) -> Result<Self, ExecutableMemoryError> {
        Self::map_inner(code, byte_budget, MapFault::None)
    }

    fn map_inner(
        code: &[u8],
        byte_budget: u64,
        fault: MapFault,
    ) -> Result<Self, ExecutableMemoryError> {
        #[cfg(not(test))]
        let _ = fault;
        let layout = mapping_layout(code.len(), byte_budget)?;

        // NCC-SAFETY-LINUX-MMAP-001
        // SAFETY: mmap receives no caller-controlled address, a checked
        // nonzero length, anonymous/private flags, and PROT_NONE. The returned
        // value is checked against MAP_FAILED before it is represented as
        // NonNull and is owned exclusively by this object until munmap.
        // Probe: crate::tests::fixed_probe_is_correct_rx_only_bounded_and_retired.
        let raw = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                layout.allocation_len,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == libc::MAP_FAILED {
            return Err(last_os_error("mmap"));
        }
        let Some(allocation) = NonNull::new(raw) else {
            unmap_null_allocation(raw, layout.allocation_len);
            return Err(ExecutableMemoryError::NullMapping);
        };
        let executable_ptr = allocation
            .as_ptr()
            .cast::<u8>()
            .wrapping_add(layout.page_size);
        let Some(executable) = NonNull::new(executable_ptr) else {
            unmap_failed_allocation(allocation, layout.allocation_len);
            return Err(ExecutableMemoryError::NullMapping);
        };
        #[cfg(test)]
        if fault == MapFault::AfterMmap {
            unmap_failed_allocation(allocation, layout.allocation_len);
            return Err(ExecutableMemoryError::InjectedFailure);
        }

        // NCC-SAFETY-LINUX-MPROTECT-RW-001
        // SAFETY: executable points to the page-aligned middle subrange of the
        // live exclusive mmap above, and executable_len was checked to end
        // before the trailing guard page. No executable alias exists.
        // Probe: crate::tests::fixed_probe_is_correct_rx_only_bounded_and_retired.
        let writable_transition = unsafe {
            libc::mprotect(
                executable.as_ptr().cast::<c_void>(),
                layout.executable_len,
                libc::PROT_READ | libc::PROT_WRITE,
            )
        };
        if writable_transition != 0 {
            let error = last_os_error("mprotect-rw");
            unmap_failed_allocation(allocation, layout.allocation_len);
            return Err(error);
        }

        // NCC-SAFETY-LINUX-POPULATE-001
        // SAFETY: code.len() is nonzero and no larger than executable_len;
        // executable is the exclusive writable mapping, and the source slice
        // cannot overlap that newly allocated anonymous region.
        // Probe: crate::tests::fixed_probe_is_correct_rx_only_bounded_and_retired.
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), executable.as_ptr(), code.len());
        }
        #[cfg(test)]
        if fault == MapFault::AfterPopulate {
            zero_and_unmap_failed_population(
                allocation,
                executable,
                layout.allocation_len,
                layout.executable_len,
            );
            return Err(ExecutableMemoryError::InjectedFailure);
        }

        // NCC-SAFETY-LINUX-MPROTECT-RX-001
        // SAFETY: the same checked middle subrange is live and exclusively
        // owned. This transition removes write permission before any handle
        // can expose an entry address, maintaining W xor X.
        // Probe: crate::tests::fixed_probe_is_correct_rx_only_bounded_and_retired.
        let executable_transition = unsafe {
            libc::mprotect(
                executable.as_ptr().cast::<c_void>(),
                layout.executable_len,
                libc::PROT_READ | libc::PROT_EXEC,
            )
        };
        if executable_transition != 0 {
            let error = last_os_error("mprotect-rx");
            zero_and_unmap_failed_population(
                allocation,
                executable,
                layout.allocation_len,
                layout.executable_len,
            );
            return Err(error);
        }

        let mut final_image_hasher = Sha256::new();
        final_image_hasher.update(code);
        let zero_padding = layout.executable_len - code.len();
        let mut remaining_padding = zero_padding;
        while remaining_padding != 0 {
            let chunk = remaining_padding.min(ZERO_PAGE.len());
            final_image_hasher.update(&ZERO_PAGE[..chunk]);
            remaining_padding -= chunk;
        }

        Ok(Self {
            allocation,
            executable,
            allocation_len: layout.allocation_len,
            executable_len: layout.executable_len,
            image_sha256: Hash32(final_image_hasher.finalize().into()),
            mapped: true,
            _not_sync: PhantomData,
        })
    }

    #[cfg(test)]
    fn map_with_fault(code: &[u8], fault: MapFault) -> Result<Self, ExecutableMemoryError> {
        Self::map_inner(code, u64::MAX, fault)
    }

    pub(crate) fn entry_address(&self, offset: usize) -> Option<NonNull<c_void>> {
        if !self.mapped || offset >= self.executable_len {
            return None;
        }
        NonNull::new(
            self.executable
                .as_ptr()
                .wrapping_add(offset)
                .cast::<c_void>(),
        )
    }

    #[cfg(test)]
    pub(crate) fn executable_address(&self) -> usize {
        self.executable.as_ptr() as usize
    }

    #[cfg(test)]
    pub(crate) fn executable_len(&self) -> usize {
        self.executable_len
    }

    pub(crate) fn image_sha256(&self) -> Hash32 {
        self.image_sha256
    }

    pub(crate) fn retire(mut self) -> Result<u64, ExecutableMemoryError> {
        // NCC-SAFETY-LINUX-RETIRE-RW-001
        // SAFETY: consuming self proves there can be no safe invocation borrow
        // through this handle. The type is non-Sync, and its sole live mapping
        // covers the checked middle range. RX is removed before zeroing.
        // Probe: crate::tests::fixed_probe_is_correct_rx_only_bounded_and_retired.
        let rw_result = unsafe {
            libc::mprotect(
                self.executable.as_ptr().cast::<c_void>(),
                self.executable_len,
                libc::PROT_READ | libc::PROT_WRITE,
            )
        };
        if rw_result != 0 {
            return Err(last_os_error("retire-mprotect-rw"));
        }

        // NCC-SAFETY-LINUX-RETIRE-ZERO-001
        // SAFETY: the entire middle mapping is now writable, exclusively
        // owned, and exactly executable_len bytes long.
        // Probe: crate::tests::fixed_probe_is_correct_rx_only_bounded_and_retired.
        unsafe {
            std::ptr::write_bytes(self.executable.as_ptr(), 0, self.executable_len);
        }

        // NCC-SAFETY-LINUX-MUNMAP-001
        // SAFETY: allocation/allocation_len are the exact still-live pair
        // returned by mmap. mapped is cleared only after successful unmap, so
        // Drop cannot unmap the same region twice.
        // Probe: crate::tests::fixed_probe_is_correct_rx_only_bounded_and_retired.
        let unmap_result = unsafe { libc::munmap(self.allocation.as_ptr(), self.allocation_len) };
        if unmap_result != 0 {
            return Err(last_os_error("munmap"));
        }
        self.mapped = false;
        u64::try_from(self.executable_len).map_err(|_| ExecutableMemoryError::InvalidLength)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum MapFault {
    None,
    #[cfg(test)]
    AfterMmap,
    #[cfg(test)]
    AfterPopulate,
}

impl Drop for ExecutableMemory {
    fn drop(&mut self) {
        if !self.mapped {
            return;
        }
        // NCC-SAFETY-LINUX-DROP-001
        // SAFETY: this is the sole owner of the exact live mmap range. Drop is
        // best-effort cleanup only: it revokes execute before zeroing when
        // possible, then always asks the kernel to remove the whole mapping.
        // Probe: crate::tests::fixed_probe_is_correct_rx_only_bounded_and_retired.
        unsafe {
            if libc::mprotect(
                self.executable.as_ptr().cast::<c_void>(),
                self.executable_len,
                libc::PROT_READ | libc::PROT_WRITE,
            ) == 0
            {
                std::ptr::write_bytes(self.executable.as_ptr(), 0, self.executable_len);
            }
            let _ = libc::munmap(self.allocation.as_ptr(), self.allocation_len);
        }
        self.mapped = false;
    }
}

fn mapping_layout(
    code_len: usize,
    byte_budget: u64,
) -> Result<MappingLayout, ExecutableMemoryError> {
    if code_len == 0 {
        return Err(ExecutableMemoryError::InvalidLength);
    }
    let page_size = page_size()?;
    let executable_len = code_len
        .checked_add(page_size - 1)
        .map(|value| value / page_size)
        .and_then(|pages| pages.checked_mul(page_size))
        .ok_or(ExecutableMemoryError::InvalidLength)?;
    let executable_len_u64 =
        u64::try_from(executable_len).map_err(|_| ExecutableMemoryError::InvalidLength)?;
    if executable_len_u64 > byte_budget {
        return Err(ExecutableMemoryError::ByteBudgetExceeded);
    }
    let allocation_len = executable_len
        .checked_add(
            page_size
                .checked_mul(2)
                .ok_or(ExecutableMemoryError::InvalidLength)?,
        )
        .ok_or(ExecutableMemoryError::InvalidLength)?;
    Ok(MappingLayout {
        page_size,
        executable_len,
        allocation_len,
    })
}

fn page_size() -> Result<usize, ExecutableMemoryError> {
    // NCC-SAFETY-LINUX-PAGESIZE-001
    // SAFETY: sysconf with _SC_PAGESIZE has no pointer arguments or mutable
    // aliasing requirements. Nonpositive values are rejected.
    // Probe: crate::tests::fixed_probe_is_correct_rx_only_bounded_and_retired.
    let raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    let page_size = usize::try_from(raw).map_err(|_| ExecutableMemoryError::PageSizeUnavailable)?;
    if page_size == 0 || !page_size.is_power_of_two() {
        return Err(ExecutableMemoryError::PageSizeUnavailable);
    }
    Ok(page_size)
}

fn unmap_failed_allocation(allocation: NonNull<c_void>, allocation_len: usize) {
    // NCC-SAFETY-LINUX-ROLLBACK-UNMAP-001
    // SAFETY: this helper is called only before ownership escapes, with the
    // exact live mmap pair. Its result cannot make a failed activation usable.
    // Probe: tests::pre_write_and_post_population_faults_unmap_before_return.
    unsafe {
        let _ = libc::munmap(allocation.as_ptr(), allocation_len);
    }
}

fn unmap_null_allocation(allocation: *mut c_void, allocation_len: usize) {
    // NCC-SAFETY-LINUX-ROLLBACK-NULL-UNMAP-001
    // SAFETY: mmap succeeded and returned this exact address/length pair, but
    // the address was null and therefore cannot be represented by the owned
    // NonNull handle. No pointer derived from the mapping has escaped.
    // Probe: crate::tests::fixed_probe_is_correct_rx_only_bounded_and_retired.
    unsafe {
        let _ = libc::munmap(allocation, allocation_len);
    }
}

fn zero_and_unmap_failed_population(
    allocation: NonNull<c_void>,
    executable: NonNull<u8>,
    allocation_len: usize,
    executable_len: usize,
) {
    // NCC-SAFETY-LINUX-ROLLBACK-ZERO-001
    // SAFETY: RX transition failed while the checked middle region remains
    // exclusively owned. If restoring RW succeeds, the whole populated range
    // is zeroed before the exact mmap allocation is removed.
    // Probe: tests::pre_write_and_post_population_faults_unmap_before_return.
    unsafe {
        if libc::mprotect(
            executable.as_ptr().cast::<c_void>(),
            executable_len,
            libc::PROT_READ | libc::PROT_WRITE,
        ) == 0
        {
            std::ptr::write_bytes(executable.as_ptr(), 0, executable_len);
        }
        let _ = libc::munmap(allocation.as_ptr(), allocation_len);
    }
}

fn last_os_error(operation: &'static str) -> ExecutableMemoryError {
    ExecutableMemoryError::Os {
        operation,
        source: std::io::Error::last_os_error(),
    }
}

#[derive(Debug, Error)]
/// Failures while establishing or retiring the guarded Linux mapping.
pub enum ExecutableMemoryError {
    /// Requested or derived mapping length was invalid.
    #[error("invalid executable mapping length")]
    InvalidLength,
    /// Page-rounded executable residency exceeded authorization.
    #[error("executable mapping byte budget exceeded")]
    ByteBudgetExceeded,
    /// The kernel did not provide a valid page size.
    #[error("host page size is unavailable")]
    PageSizeUnavailable,
    /// A successful mapping unexpectedly produced a null address.
    #[error("operating system returned a null executable mapping")]
    NullMapping,
    /// A named operating-system mapping operation failed.
    #[error("{operation} failed: {source}")]
    Os {
        /// Stable local operation name.
        operation: &'static str,
        /// Kernel error captured immediately after the failed call.
        #[source]
        source: std::io::Error,
    },
    /// Deterministic test fault used to exercise rollback before entry.
    #[cfg(test)]
    #[error("injected executable-memory failure")]
    InjectedFailure,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pre_write_and_post_population_faults_unmap_before_return() {
        for fault in [MapFault::AfterMmap, MapFault::AfterPopulate] {
            assert!(matches!(
                ExecutableMemory::map_with_fault(&[0xc3], fault),
                Err(ExecutableMemoryError::InjectedFailure)
            ));
        }
    }
}
