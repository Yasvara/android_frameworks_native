//! Yasvara Rust core for `libmemtrackproxy` (`memtrack.proxy` service inside `system_server`).
//!
//! Eliminates C++ data races via lock-free atomics, adds branchless bitmask validation,
//! NEON default-HAL message matching, NEON record aggregation, and a bounded short-TTL
//! direct-mapped cache indexed with ARMv9.2 HW CRC32C (strictly 0 SVE/SVE2).

pub mod simd;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

// Android UID constants (matches <private/android_filesystem_config.h>)
pub const AID_ROOT: u32 = 0;
pub const AID_SYSTEM: u32 = 1000;
pub const AID_SHELL: u32 = 2000;

// Binder exception codes (matches <android/binder_status.h>)
pub const EX_UNSUPPORTED_OPERATION: i32 = -7;

// Validation status codes returned over FFI
pub const STATUS_OK: i32 = 0;
pub const STATUS_ILLEGAL_ARGUMENT: i32 = 1;
pub const STATUS_SECURITY: i32 = 2;

// Valid `MemtrackType` values: OTHER(0), GL(1), GRAPHICS(2), MULTIMEDIA(3), CAMERA(4)
const VALID_TYPE_MASK: u32 = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 4);

// LINT.IfChange — must match hardware/interfaces/memtrack/aidl/default/Memtrack.cpp
const MEMTRACK_DEFAULT_MSG: &[u8] = b"memtrack default implementation";

// Direct-mapped cache for bursty getMemory() polling (e.g. dumpsys meminfo / AMS).
// 32 slots, 5 ms TTL, max 16 records inline per slot (zero heap allocation on hot path).
const CACHE_SLOTS: usize = 32;
const MAX_CACHED_RECORDS: usize = 16;
const CACHE_TTL: Duration = Duration::from_millis(5);

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemtrackRecordC {
    pub flags: i32,
    pub _pad: i32,
    pub size_in_bytes: i64,
}

#[derive(Clone, Copy)]
struct CacheEntry {
    pid: i32,
    mtype: i32,
    count: u8,
    valid: bool,
    inserted_at: Option<Instant>,
    records: [MemtrackRecordC; MAX_CACHED_RECORDS],
}

impl CacheEntry {
    const fn empty() -> Self {
        Self {
            pid: -1,
            mtype: -1,
            count: 0,
            valid: false,
            inserted_at: None,
            records: [MemtrackRecordC {
                flags: 0,
                _pad: 0,
                size_in_bytes: 0,
            }; MAX_CACHED_RECORDS],
        }
    }
}

static IS_GET_MEMORY_SUPPORTED: AtomicBool = AtomicBool::new(true);
static TOTAL_CALLS: AtomicU64 = AtomicU64::new(0);
static CACHE_HITS: AtomicU64 = AtomicU64::new(0);
static CACHE: Mutex<[CacheEntry; CACHE_SLOTS]> = Mutex::new([CacheEntry::empty(); CACHE_SLOTS]);

#[inline(always)]
pub fn check_uid(calling_uid: u32) -> bool {
    calling_uid == AID_SYSTEM || calling_uid == AID_ROOT || calling_uid == AID_SHELL
}

#[inline(always)]
pub fn is_valid_memtrack_type(mtype: i32) -> bool {
    let u = mtype as u32;
    u < 32 && ((1u32 << u) & VALID_TYPE_MASK) != 0
}

#[inline(always)]
pub fn validate_get_memory(calling_pid: i32, calling_uid: u32, req_pid: i32, mtype: i32) -> i32 {
    if req_pid < 0 {
        return STATUS_ILLEGAL_ARGUMENT;
    }
    if calling_pid != req_pid && !check_uid(calling_uid) {
        return STATUS_SECURITY;
    }
    if !is_valid_memtrack_type(mtype) {
        return STATUS_ILLEGAL_ARGUMENT;
    }
    STATUS_OK
}

#[inline(always)]
pub fn validate_gpu_device_info(calling_uid: u32) -> i32 {
    if !check_uid(calling_uid) {
        STATUS_SECURITY
    } else {
        STATUS_OK
    }
}

/// Checks if a HAL error matches the default stub implementation.
/// Uses NEON byte comparison and atomically disables future HAL `getMemory` calls on match.
#[inline]
pub fn check_and_record_default_impl(exception_code: i32, msg: &[u8]) -> bool {
    if exception_code == EX_UNSUPPORTED_OPERATION && simd::neon_memeq(msg, MEMTRACK_DEFAULT_MSG) {
        IS_GET_MEMORY_SUPPORTED.store(false, Ordering::Release);
        return true;
    }
    false
}

// ============================================================================
// C ABI Exports
// ============================================================================

#[no_mangle]
pub extern "C" fn memtrack_proxy_rs_reset_state() {
    IS_GET_MEMORY_SUPPORTED.store(true, Ordering::Release);
    if let Ok(mut guard) = CACHE.lock() {
        for slot in guard.iter_mut() {
            *slot = CacheEntry::empty();
        }
    }
}

#[no_mangle]
pub extern "C" fn memtrack_proxy_rs_validate_get_memory(
    calling_pid: i32,
    calling_uid: u32,
    req_pid: i32,
    mtype: i32,
) -> i32 {
    TOTAL_CALLS.fetch_add(1, Ordering::Relaxed);
    validate_get_memory(calling_pid, calling_uid, req_pid, mtype)
}

#[no_mangle]
pub extern "C" fn memtrack_proxy_rs_validate_gpu_info(calling_uid: u32) -> i32 {
    validate_gpu_device_info(calling_uid)
}

#[no_mangle]
pub extern "C" fn memtrack_proxy_rs_is_get_memory_supported() -> bool {
    IS_GET_MEMORY_SUPPORTED.load(Ordering::Acquire)
}

/// Checks whether a HAL exception matches the default stub implementation.
///
/// # Safety
/// If `msg_ptr` is non-null, it must point to at least `msg_len` readable bytes.
#[no_mangle]
pub unsafe extern "C" fn memtrack_proxy_rs_check_default_impl(
    exception_code: i32,
    msg_ptr: *const u8,
    msg_len: usize,
) -> bool {
    if msg_ptr.is_null() {
        return false;
    }
    // SAFETY: Caller guarantees `msg_ptr` is valid for `msg_len` readable bytes.
    let slice = unsafe { core::slice::from_raw_parts(msg_ptr, msg_len) };
    check_and_record_default_impl(exception_code, slice)
}

/// Looks up a cached `(pid, mtype)` entry if still within the 5 ms TTL.
///
/// # Safety
/// `out_ptr` must be valid for `max_len` writable `MemtrackRecordC` entries, and `out_count`
/// must be a valid writable pointer.
#[no_mangle]
pub unsafe extern "C" fn memtrack_proxy_rs_cache_get(
    pid: i32,
    mtype: i32,
    out_ptr: *mut MemtrackRecordC,
    max_len: usize,
    out_count: *mut usize,
) -> bool {
    if out_ptr.is_null() || out_count.is_null() {
        return false;
    }
    let idx = (simd::hw_hash_pid_type(pid, mtype) as usize) & (CACHE_SLOTS - 1);
    let Ok(guard) = CACHE.lock() else {
        return false;
    };
    let entry = &guard[idx];
    if !entry.valid || entry.pid != pid || entry.mtype != mtype {
        return false;
    }
    let Some(ts) = entry.inserted_at else {
        return false;
    };
    if ts.elapsed() > CACHE_TTL {
        return false;
    }
    let count = entry.count as usize;
    if count > max_len {
        return false;
    }
    if count > 0 {
        // SAFETY: `count <= max_len` and `out_ptr` is valid for `max_len` writes.
        unsafe { core::ptr::copy_nonoverlapping(entry.records.as_ptr(), out_ptr, count) };
    }
    // SAFETY: `out_count` is non-null and writable per caller contract.
    unsafe { *out_count = count };
    CACHE_HITS.fetch_add(1, Ordering::Relaxed);
    true
}

/// Stores up to `MAX_CACHED_RECORDS` records for `(pid, mtype)`.
///
/// # Safety
/// If `len > 0`, `in_ptr` must be valid for `len` readable `MemtrackRecordC` entries.
#[no_mangle]
pub unsafe extern "C" fn memtrack_proxy_rs_cache_put(
    pid: i32,
    mtype: i32,
    in_ptr: *const MemtrackRecordC,
    len: usize,
) {
    if len > MAX_CACHED_RECORDS || (len > 0 && in_ptr.is_null()) {
        return;
    }
    let idx = (simd::hw_hash_pid_type(pid, mtype) as usize) & (CACHE_SLOTS - 1);
    let Ok(mut guard) = CACHE.lock() else {
        return;
    };
    let slot = &mut guard[idx];
    slot.pid = pid;
    slot.mtype = mtype;
    slot.count = len as u8;
    slot.valid = true;
    slot.inserted_at = Some(Instant::now());
    if len > 0 {
        // SAFETY: `len <= MAX_CACHED_RECORDS` and `in_ptr` is valid for `len` reads.
        unsafe { core::ptr::copy_nonoverlapping(in_ptr, slot.records.as_mut_ptr(), len) };
    }
}

/// Aggregates SoA `(flags, sizes)` arrays using AArch64 NEON.
///
/// # Safety
/// If `len > 0`, `flags_ptr` and `sizes_ptr` must be valid for `len` reads. Any non-null
/// output pointer must be valid for a single write.
#[no_mangle]
pub unsafe extern "C" fn memtrack_proxy_rs_sum_records(
    flags_ptr: *const i32,
    sizes_ptr: *const i64,
    len: usize,
    out_total: *mut i64,
    out_private: *mut i64,
    out_shared: *mut i64,
) {
    if flags_ptr.is_null() || sizes_ptr.is_null() || len == 0 {
        if !out_total.is_null() {
            // SAFETY: non-null output pointer is writable per caller contract.
            unsafe { *out_total = 0 };
        }
        if !out_private.is_null() {
            // SAFETY: non-null output pointer is writable per caller contract.
            unsafe { *out_private = 0 };
        }
        if !out_shared.is_null() {
            // SAFETY: non-null output pointer is writable per caller contract.
            unsafe { *out_shared = 0 };
        }
        return;
    }
    // SAFETY: Caller guarantees `flags_ptr` and `sizes_ptr` are valid for `len` reads.
    let flags = unsafe { core::slice::from_raw_parts(flags_ptr, len) };
    // SAFETY: Caller guarantees `sizes_ptr` is valid for `len` reads.
    let sizes = unsafe { core::slice::from_raw_parts(sizes_ptr, len) };
    let (t, p, s) = simd::neon_sum_memtrack_records(flags, sizes);
    if !out_total.is_null() {
        // SAFETY: non-null output pointer is writable per caller contract.
        unsafe { *out_total = t };
    }
    if !out_private.is_null() {
        // SAFETY: non-null output pointer is writable per caller contract.
        unsafe { *out_private = p };
    }
    if !out_shared.is_null() {
        // SAFETY: non-null output pointer is writable per caller contract.
        unsafe { *out_shared = s };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validation_matrix() {
        assert_eq!(validate_get_memory(100, 10001, -1, 0), STATUS_ILLEGAL_ARGUMENT);
        assert_eq!(validate_get_memory(100, 10001, 100, 0), STATUS_OK);
        assert_eq!(validate_get_memory(100, 10001, 200, 0), STATUS_SECURITY);
        assert_eq!(validate_get_memory(100, AID_ROOT, 200, 2), STATUS_OK);
        assert_eq!(validate_get_memory(100, AID_SYSTEM, 200, 4), STATUS_OK);
        assert_eq!(validate_get_memory(100, AID_SHELL, 200, 1), STATUS_OK);
        assert_eq!(validate_get_memory(100, AID_ROOT, 200, 5), STATUS_ILLEGAL_ARGUMENT);
        assert_eq!(validate_get_memory(100, AID_ROOT, 200, -1), STATUS_ILLEGAL_ARGUMENT);

        assert_eq!(validate_gpu_device_info(10001), STATUS_SECURITY);
        assert_eq!(validate_gpu_device_info(AID_SYSTEM), STATUS_OK);
        assert_eq!(validate_gpu_device_info(AID_ROOT), STATUS_OK);
        assert_eq!(validate_gpu_device_info(AID_SHELL), STATUS_OK);
    }

    #[test]
    fn test_default_impl_short_circuit() {
        memtrack_proxy_rs_reset_state();
        assert!(memtrack_proxy_rs_is_get_memory_supported());
        assert!(!check_and_record_default_impl(EX_UNSUPPORTED_OPERATION, b"other error"));
        assert!(memtrack_proxy_rs_is_get_memory_supported());
        assert!(check_and_record_default_impl(
            EX_UNSUPPORTED_OPERATION,
            b"memtrack default implementation"
        ));
        assert!(!memtrack_proxy_rs_is_get_memory_supported());
        memtrack_proxy_rs_reset_state();
    }

    #[test]
    fn test_neon_sum_parity() {
        let flags = [
            simd::FLAG_PRIVATE,
            simd::FLAG_SHARED,
            simd::FLAG_SHARED_PSS,
            simd::FLAG_PRIVATE | simd::FLAG_SHARED,
            0,
            simd::FLAG_PRIVATE,
            simd::FLAG_SHARED,
        ];
        let sizes = [4096i64, 8192, 16384, 32768, -100, 1024, 2048];
        let neon = simd::neon_sum_memtrack_records(&flags, &sizes);
        let scalar = simd::scalar_sum_memtrack_records(&flags, &sizes, flags.len());
        assert_eq!(neon, scalar);
        assert_eq!(neon, (4096 + 8192 + 16384 + 32768 + 1024 + 2048, 4096 + 32768 + 1024, 8192 + 16384 + 32768 + 2048));
    }

    #[test]
    fn test_cache_roundtrip() {
        memtrack_proxy_rs_reset_state();
        let rec = [
            MemtrackRecordC { flags: simd::FLAG_PRIVATE, _pad: 0, size_in_bytes: 12345 },
            MemtrackRecordC { flags: simd::FLAG_SHARED, _pad: 0, size_in_bytes: 67890 },
        ];
        // SAFETY: `rec` and `out` are valid stack-allocated arrays of matching lengths.
        unsafe {
            memtrack_proxy_rs_cache_put(4242, 2, rec.as_ptr(), rec.len());
            let mut out = [MemtrackRecordC::default(); 4];
            let mut out_n = 0usize;
            assert!(memtrack_proxy_rs_cache_get(4242, 2, out.as_mut_ptr(), 4, &mut out_n));
            assert_eq!(out_n, 2);
            assert_eq!(out[0], rec[0]);
            assert_eq!(out[1], rec[1]);
        }
    }
}
