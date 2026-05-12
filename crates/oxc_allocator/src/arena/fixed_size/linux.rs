use std::{alloc::Layout, ptr::NonNull};

#[cfg(not(target_env = "musl"))]
use std::alloc::{GlobalAlloc, System};
#[cfg(target_env = "musl")]
use std::ffi::c_void;

use crate::generated::fixed_size_constants::{BLOCK_ALIGN, BLOCK_SIZE};

use super::super::Arena;

// Linux's system allocator supports high alignment allocations directly, so we just request what we want.
// Musl's allocator can return a pointer for this request that it later fails to free, so musl uses mmap directly.
// We assume other non-MacOS, non-Windows platforms support high alignment allocations.

/// Layout of backing allocations.
const ALLOC_LAYOUT: Layout = match Layout::from_size_align(BLOCK_SIZE, BLOCK_ALIGN) {
    Ok(layout) => layout,
    Err(_) => unreachable!(),
};

const _: () = assert!(ALLOC_LAYOUT.size() > 0);

#[cfg(target_env = "musl")]
const MMAP_SIZE: usize = BLOCK_SIZE + BLOCK_ALIGN;

#[cfg(target_env = "musl")]
const PROT_READ: i32 = 0x1;
#[cfg(target_env = "musl")]
const PROT_WRITE: i32 = 0x2;
#[cfg(target_env = "musl")]
const MAP_PRIVATE: i32 = 0x02;
#[cfg(target_env = "musl")]
const MAP_ANONYMOUS: i32 = 0x20;
#[cfg(target_env = "musl")]
const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

#[cfg(target_env = "musl")]
unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: isize,
    ) -> *mut c_void;

    fn munmap(addr: *mut c_void, length: usize) -> i32;
}

impl<const MIN_ALIGN: usize> Arena<MIN_ALIGN> {
    /// Construct a static-sized [`Arena`] backed by an allocation made via the [`System`] allocator.
    ///
    /// The returned [`Arena`] uses a single chunk of `BLOCK_SIZE` bytes, aligned on `BLOCK_ALIGN`.
    /// It cannot grow.
    ///
    /// Returns `None` if the allocation fails.
    ///
    /// See module-level docs for the rationale and platform-specific allocation strategy.
    pub fn new_fixed_size() -> Option<Self> {
        let (chunk_ptr, backing_alloc_ptr) = allocate_fixed_size()?;

        debug_assert!(chunk_ptr.addr().get().is_multiple_of(BLOCK_ALIGN));

        // SAFETY:
        // * Region starting at `chunk_ptr` with `BLOCK_SIZE` bytes is the allocation we just made.
        // * `chunk_ptr` has high alignment (`BLOCK_ALIGN`).
        // * `BLOCK_SIZE` is large and a multiple of 16.
        // * `chunk_ptr` has permission for writes.
        let arena =
            unsafe { Self::from_raw_parts(chunk_ptr, BLOCK_SIZE, backing_alloc_ptr, ALLOC_LAYOUT) };

        Some(arena)
    }
}

#[cfg(not(target_env = "musl"))]
fn allocate_fixed_size() -> Option<(NonNull<u8>, NonNull<u8>)> {
    // Allocate block of memory aligned on `BLOCK_ALIGN`.
    // SAFETY: `ALLOC_LAYOUT` does not have zero size.
    let alloc_ptr = unsafe { System.alloc(ALLOC_LAYOUT) };
    let alloc_ptr = NonNull::new(alloc_ptr)?;

    Some((alloc_ptr, alloc_ptr))
}

#[cfg(target_env = "musl")]
fn allocate_fixed_size() -> Option<(NonNull<u8>, NonNull<u8>)> {
    // Allocate enough virtual address space to carve out one `BLOCK_ALIGN`-aligned block,
    // then release the unused prefix and suffix so the retained mapping is exactly `BLOCK_SIZE`.
    // SAFETY: Arguments request a private anonymous mapping, and `MMAP_SIZE` is non-zero.
    let mapping_ptr = unsafe {
        mmap(
            std::ptr::null_mut(),
            MMAP_SIZE,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANONYMOUS,
            -1,
            0,
        )
    };
    if mapping_ptr == MAP_FAILED {
        return None;
    }

    let mapping_addr = mapping_ptr as usize;
    let chunk_addr = mapping_addr.next_multiple_of(BLOCK_ALIGN);
    let prefix_size = chunk_addr - mapping_addr;
    let suffix_addr = chunk_addr + BLOCK_SIZE;
    let suffix_size = mapping_addr + MMAP_SIZE - suffix_addr;

    if prefix_size != 0 {
        // SAFETY: The prefix is a page-aligned subrange of the mapping returned by `mmap`.
        unsafe { munmap(mapping_ptr, prefix_size) };
    }

    if suffix_size != 0 {
        // SAFETY: The suffix is a page-aligned subrange of the mapping returned by `mmap`.
        unsafe { munmap(suffix_addr as *mut c_void, suffix_size) };
    }

    // SAFETY: `chunk_addr` is the start of the retained mapping.
    let chunk_ptr = unsafe { NonNull::new_unchecked(chunk_addr as *mut u8) };

    Some((chunk_ptr, chunk_ptr))
}

pub(crate) unsafe fn dealloc_fixed_size(backing_alloc_ptr: *mut u8, layout: Layout) {
    #[cfg(target_env = "musl")]
    {
        debug_assert_eq!(layout, ALLOC_LAYOUT);
        // SAFETY: Musl fixed-size allocations are retained as exactly one `BLOCK_SIZE` mmap mapping.
        unsafe { munmap(backing_alloc_ptr.cast::<c_void>(), BLOCK_SIZE) };
    }

    #[cfg(not(target_env = "musl"))]
    {
        // SAFETY: `ALLOC_LAYOUT` does not have zero size.
        unsafe { System.dealloc(backing_alloc_ptr, layout) };
    }
}
