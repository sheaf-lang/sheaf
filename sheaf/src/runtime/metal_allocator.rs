// Copyright (c) 2026 Damien Boureille
// Licensed under the MIT License.

use super::buffer_convert::iree_err;
use super::iree_ffi::*;
use super::iree_session::status_message;
use crate::core::error::SheafError;

const POOL_BUDGET_ENV: &str = "SHEAF_METAL_POOL_MIB";
const MAX_FREE_BUFFERS: usize = 8;

// IREE hal/allocator.h and hal/utils/caching_allocator.h.
#[repr(C)]
struct MemoryHeap {
    memory_type: iree_hal_memory_type_t,
    allowed_usage: iree_hal_buffer_usage_t,
    max_allocation_size: u64,
    min_alignment: u64,
}

#[repr(C)]
struct PoolParams {
    heap: MemoryHeap,
    max_allocation_size: u64,
    max_allocation_capacity: u64,
    max_free_allocation_count: usize,
}

unsafe extern "C" {
    fn iree_hal_device_allocator(device: *mut iree_hal_device_t) -> *mut iree_hal_allocator_t;
    fn iree_hal_device_replace_allocator(
        device: *mut iree_hal_device_t,
        allocator: *mut iree_hal_allocator_t,
    );
    fn iree_hal_allocator_release(allocator: *mut iree_hal_allocator_t);
    fn iree_hal_caching_allocator_create_with_pools(
        count: usize,
        params: *const PoolParams,
        allocator: *mut iree_hal_allocator_t,
        host_allocator: iree_allocator_t,
        out: *mut *mut iree_hal_allocator_t,
    ) -> iree_status_t;
}

fn budget_bytes(value: &str) -> Result<u64, SheafError> {
    value.parse::<u64>().ok().and_then(|mib| mib.checked_mul(1 << 20))
        .ok_or_else(|| iree_err(&format!("{POOL_BUDGET_ENV} must be a non-negative integer number of MiB")))
}

/// Installs the cache on a newly created Metal device, before any session uses it.
///
/// # Safety
/// The device must be valid, idle, and not yet shared with another thread.
pub(super) unsafe fn configure(device: *mut iree_hal_device_t) -> Result<(), SheafError> {
    let capacity = match std::env::var(POOL_BUDGET_ENV) {
        Ok(value) => budget_bytes(&value)?,
        Err(std::env::VarError::NotPresent) => return Ok(()),
        Err(std::env::VarError::NotUnicode(_)) => {
            return Err(iree_err(&format!("{POOL_BUDGET_ENV} must be valid UTF-8")));
        }
    };
    if capacity == 0 {
        return Ok(());
    }

    // Exclude host-visible staging and mapping allocations from this pool.
    let params = PoolParams {
        heap: MemoryHeap {
            memory_type: IREE_HAL_MEMORY_TYPE_DEVICE_LOCAL,
            allowed_usage: IREE_HAL_BUFFER_USAGE_TRANSFER | IREE_HAL_BUFFER_USAGE_DISPATCH_STORAGE,
            max_allocation_size: u64::MAX,
            min_alignment: 4,
        },
        max_allocation_size: capacity,
        max_allocation_capacity: capacity,
        max_free_allocation_count: MAX_FREE_BUFFERS,
    };
    let mut allocator = std::ptr::null_mut();
    unsafe {
        let status = iree_hal_caching_allocator_create_with_pools(
            1, &params, iree_hal_device_allocator(device), system_allocator(), &mut allocator,
        );
        if !iree_status_is_ok(status) {
            let message = status_message(status);
            iree_status_free(status);
            return Err(iree_err(&format!("cannot initialize Metal allocation pool: {message}")));
        }
        iree_hal_device_replace_allocator(device, allocator);
        iree_hal_allocator_release(allocator);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::budget_bytes;

    #[test]
    fn metal_pool_budget_is_checked() {
        assert_eq!(budget_bytes("0").unwrap(), 0);
        assert_eq!(budget_bytes("512").unwrap(), 512 << 20);
        assert!(budget_bytes("-1").is_err());
        assert!(budget_bytes("18446744073709551615").is_err());
    }
}
