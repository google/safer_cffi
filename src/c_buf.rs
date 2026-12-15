// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 <LICENSE or
// https://www.apache.org/licenses/LICENSE-2.0> or the MIT license
// <LICENSE or https://opensource.org/licenses/MIT>, at your
// option. This file may not be copied, modified, or distributed
// except according to those terms.

//! Safe handles for raw-pointer-backed arrays in C structs.
//!
//! These types centralise `unsafe` access to `(*mut T, L)` field pairs (where `L`
//! is an integer length type such as `c_int` or `usize`).
//! They support generic memory allocators via [`core::alloc::Allocator`], defaulting to
//! the [`LibcAlloc`] allocator (`malloc`/`realloc`/`free`).
//!
//! # Usage
//!
//! Given a `#[repr(C)]` struct with raw pointer fields:
//!
//! ```
//! use std::os::raw::c_int;
//! use safer_cffi::{CBufPtr, CVecRefMut};
//!
//! #[repr(C)]
//! struct MyStruct {
//!     items: CBufPtr<f32>,    // repr(transparent) wrapper around *mut f32
//!     item_len: c_int,
//! }
//!
//! impl MyStruct {
//!     // Shared slice accessor — returns &[T] (from &self).
//!     fn items(&self) -> &[f32] {
//!         // SAFETY: the length of `items` is `item_len`.
//!         unsafe { self.items.with_len(self.item_len) }
//!     }
//!
//!     // Mutable slice accessor — returns &mut [T] (from &mut self).
//!     fn items_mut(&mut self) -> &mut [f32] {
//!         // SAFETY: the length of `items` is `item_len`.
//!         unsafe { self.items.with_len_mut(self.item_len) }
//!     }
//!
//!     // Mutable vector accessor — returns CVecRefMut (from &mut self and &mut item_len).
//!     fn items_vec_mut(&mut self) -> CVecRefMut<'_, f32, c_int> {
//!         // SAFETY: the length of `items` is `item_len`.
//!         unsafe { self.items.as_vec_mut(&mut self.item_len) }
//!     }
//! }
//!
//! let mut my_struct = MyStruct {
//!     items: CBufPtr::null(),
//!     item_len: 0,
//! };
//!
//! // Read:
//! let len = my_struct.items().len();
//! for item in my_struct.items() { /* ... */ }
//!
//! // Resizing / dynamic vector mutation:
//! my_struct.items_vec_mut().push_back(40.0);
//!
//! // Mutate slice in place:
//! my_struct.items_mut()[0] = 2.0;
//!
//! // Clone impl: the clone is owned by the new struct, which must free it again.
//! let mut cloned = MyStruct {
//!     items: CBufPtr::clone_and_leak(my_struct.items()),
//!     item_len: my_struct.item_len,
//! };
//!
//! // Drop impl:
//! my_struct.items_vec_mut().clear();
//! cloned.items_vec_mut().clear();
//! ```

use crate::alloc::{DropByPtrAllocator, LibcAlloc};
use crate::c_vec::CVecRefMut;
use crate::errors::AllocError;
use core::alloc::{Allocator, Layout};
use core::fmt;
use core::marker::PhantomData;
use core::ops::{Deref, DerefMut};
use core::ptr::{self, NonNull};

/// Rejects zero-sized `T`s, which do not exist in C and are not supported by [`CBufPtr`],
/// [`OwnedCBufPtr`], and [`CVecRefMut`].
///
/// Must be called in a `const` block so that the check happens at compile time.
const fn assert_not_zst<T>() {
    assert!(core::mem::size_of::<T>() > 0, "T has zero size, which is not supported");
}

/// The maximum slice length for type `T` that stays within the
/// [`isize::MAX`]-byte limit required by [`core::slice::from_raw_parts`].
///
/// On 64-bit platforms this vastly exceeds `c_int::MAX`, so any runtime
/// comparison against it is optimized away by the compiler.
pub(crate) const fn max_slice_len<T>() -> usize {
    const {
        assert_not_zst::<T>();
    }
    isize::MAX as usize / core::mem::size_of::<T>()
}

// ---------------------------------------------------------------------------
//  CBufLen — integer types suitable for C slice lengths
// ---------------------------------------------------------------------------

/// An integer type that can represent the length of a C slice.
///
/// This trait is implemented for primitive integer types commonly used in C FFIs
/// (e.g. `c_int`, `usize`, `u32`, `i32`, etc.).
///
/// # Safety
///
/// Safe methods on [`CVecRefMut`] (such as
/// [`as_slice`](CVecRefMut::as_slice), [`as_slice_mut`](CVecRefMut::as_slice_mut),
/// [`push_back`](CVecRefMut::push_back), and [`clear`](CVecRefMut::clear)) rely on the conversions
/// defined by this trait to preserve memory safety and prevent out-of-bounds access.
///
/// Implementations of this trait must guarantee:
/// 1. **Purity and Determinism**: `<Self as TryInto<usize>>::try_into` and `<Self as
///    TryFrom<usize>>::try_from` must be pure functions without side effects, returning the exact
///    same result for identical inputs every time.
/// 2. **Round-trip Equivalence**: For any `n: usize` that successfully converts to `L =
///    Self::try_from(n)`, `L.try_into()` must return `Ok(n)`.
/// 3. **Non-negative handling**: For signed types, negative values must fail conversion via
///    `TryInto<usize>` (returning `Err`).
/// 4. **No Interior Mutability**: `Self` must not use interior mutability (`Cell`, `UnsafeCell`,
///    `Atomic*`, etc.) to change its conversion output over time.
/// 5. **Maximum Value**: `Self::MAX` must be the maximum value representable by `Self` as a
///    non-negative `usize`, such that `Self::try_from(Self::MAX)` succeeds and round-trips. For any
///    `n: usize > Self::MAX`, `Self::try_from(n)` must return `Err`.
/// 6. **Default Value**: `Self::default().try_into()` must return `Ok(0)`.
pub unsafe trait CBufLen:
    Copy
    + TryInto<usize, Error: core::error::Error>
    + TryFrom<usize, Error: core::error::Error>
    + Default
    + 'static
{
    /// The maximum value representable by this length type as a non-negative `usize`.
    const MAX: usize;
}

// SAFETY: Primitive unsigned integer types satisfy purity, determinism,
// and round-trip conversion to/from `usize` within their representable ranges,
// with `Default::default()` equal to `0` and `MAX` set to the maximum value representable as a
// `usize`.
unsafe impl CBufLen for usize {
    const MAX: usize = usize::MAX;
}
// SAFETY: see usize
unsafe impl CBufLen for u8 {
    const MAX: usize = u8::MAX as usize;
}
// SAFETY: see usize
unsafe impl CBufLen for u16 {
    const MAX: usize = u16::MAX as usize;
}
// SAFETY: see usize
unsafe impl CBufLen for u32 {
    const MAX: usize = const_min_u128(u32::MAX as u128, usize::MAX as u128) as usize;
}
// SAFETY: see usize
unsafe impl CBufLen for u64 {
    const MAX: usize = const_min_u128(u64::MAX as u128, usize::MAX as u128) as usize;
}

// SAFETY: Primitive signed integer types satisfy purity, determinism,
// and correctly fail conversion via `TryInto<usize>` on negative values,
// with `Default::default()` equal to `0` and `MAX` set to the maximum value representable as a
// `usize`.
unsafe impl CBufLen for isize {
    const MAX: usize = isize::MAX as usize;
}
// SAFETY: see isize
unsafe impl CBufLen for i8 {
    const MAX: usize = i8::MAX as usize;
}
// SAFETY: see isize
unsafe impl CBufLen for i16 {
    const MAX: usize = i16::MAX as usize;
}
// SAFETY: see isize
unsafe impl CBufLen for i32 {
    const MAX: usize = const_min_u128(i32::MAX as u128, usize::MAX as u128) as usize;
}
// SAFETY: see isize
unsafe impl CBufLen for i64 {
    const MAX: usize = const_min_u128(i64::MAX as u128, usize::MAX as u128) as usize;
}

const fn const_min_u128(a: u128, b: u128) -> u128 {
    if a < b {
        a
    } else {
        b
    }
}

// ---------------------------------------------------------------------------
//  CBufPtr — repr(transparent) wrapper around *mut T
// ---------------------------------------------------------------------------

/// A `#[repr(transparent)]` wrapper around `*mut T` for use in `#[repr(C)]`
/// structs.
///
/// `CBufPtr` provides [`with_len`](Self::with_len) / [`try_with_len`](Self::try_with_len) to get a
/// `&[T]` slice, [`with_len_mut`](Self::with_len_mut) /
/// [`try_with_len_mut`](Self::try_with_len_mut) to get a `&mut [T]` slice,
/// [`as_vec_mut`](Self::as_vec_mut) to create a [`CVecRefMut`] handle,
/// and [`clone_and_leak`](Self::clone_and_leak) to clone a Rust slice into a
/// C-allocated buffer.
///
/// The allocator `A` defaults to [`LibcAlloc`]. It has the exact same layout and ABI
/// as `*mut T` and can be used directly in `#[repr(C)]` struct definitions without
/// affecting ABI compatibility.
///
/// Zero-sized `T`s are not supported and are rejected at compile time.
///
/// # Safety Invariants
///
/// - The pointer is either null, or points to an owned array of `T`s of externally specified length
///   that is not accessed through any other pointer. The array of `T`s ought to also be
///   initialized.
/// - The pointer is always aligned for `T`.
/// - If the pointer is non-null, it has been allocated with the allocator `A` with layout matching
///   `Layout::array::<T>(cap)` for some non-zero capacity `cap >= len` (note that
///   [`as_vec_mut`](Self::as_vec_mut) and [`as_vec_mut_in`](Self::as_vec_mut_in) additionally
///   require `cap == len`), and on the current thread if `A` is neither [`Send`] nor [`Sync`].
#[repr(transparent)]
pub struct CBufPtr<T, A = LibcAlloc> {
    ptr: *mut T,
    _allocator: PhantomData<A>,
}

impl<T, A: Allocator> CBufPtr<T, A> {
    /// Create a null `CBufPtr`.
    pub const fn null() -> Self {
        const {
            assert_not_zst::<T>();
        }
        // SAFETY: null pointers trivially satisfy all other safety invariants of CBufPtr.
        Self { ptr: ptr::null_mut(), _allocator: PhantomData }
    }

    /// Construct a `CBufPtr` from a raw pointer.
    ///
    /// # Safety
    ///
    /// The caller must ensure that `raw` satisfies all the safety invariants of
    /// [`CBufPtr`], including that if non-null, it points to properly aligned memory allocated
    /// by the allocator `A`.
    pub const unsafe fn from_raw(raw: *mut T) -> Self {
        const {
            assert_not_zst::<T>();
        }
        Self { ptr: raw, _allocator: PhantomData }
    }

    /// Construct a `CBufPtr` from a boxed slice.
    ///
    /// The boxed slice is leaked, so the caller must ensure that the returned `CBufPtr` is freed
    /// appropriately.
    pub fn from_boxed_slice(slice: Box<[T], A>) -> Self {
        if slice.is_empty() {
            return Self::null();
        }
        let (raw, _alloc) = Box::into_raw_with_allocator(slice);
        // SAFETY: `raw` is non-empty and `T` is not zero-sized, so it is a non-null, aligned
        // pointer to `raw.len()` initialised elements allocated by `A` with
        // `Layout::array::<T>(raw.len())`.
        unsafe { Self::from_raw(raw as *mut T) }
    }

    /// Return the inner raw pointer.
    pub const fn as_ptr(&self) -> *mut T {
        self.ptr
    }

    /// Return `true` if the inner pointer is null.
    pub fn is_null(&self) -> bool {
        self.ptr.is_null()
    }

    /// Create a shared (read-only) slice view with the given element length.
    ///
    /// Returns a plain `&[T]` whose lifetime is tied to `&self`, preventing
    /// mutation while the returned slice exists.
    ///
    /// # Safety
    ///
    /// Same safety requirements as [`try_with_len`](Self::try_with_len).
    ///
    /// # Panics
    ///
    /// Panics if `len` is negative or exceeds the maximum safe slice length. Use
    /// [`try_with_len`](Self::try_with_len) to return `None` instead of panicking; note that on a
    /// null pointer with `len > 0`, `with_len` returns `&[]` whereas `try_with_len` returns `None`.
    pub unsafe fn with_len<L: CBufLen>(&self, len: L) -> &[T] {
        let Ok(len): Result<usize, _> = len.try_into() else {
            panic!("CBufPtr: len is negative");
        };
        if self.ptr.is_null() {
            return &[];
        }
        // SAFETY: The caller satisfies `with_len`'s `# Safety` contract, which matches
        // `try_with_len`.
        unsafe { self.try_with_len(len) }
            .unwrap_or_else(|| panic!("CBufPtr: len {len} exceeds maximum safe slice length"))
    }

    /// Fallibly create a shared (read-only) slice view with the given element length.
    ///
    /// Returns `Some(&[])` when `len == 0` (even if `self` is null). Returns `None` without
    /// panicking if `len` is negative, cannot be converted to `usize`, exceeds
    /// `isize::MAX as usize / size_of::<T>()`, or if `self` is null while `len > 0`.
    ///
    /// Prefer this over [`with_len`](Self::with_len) at `extern "C"` boundaries where `len` comes
    /// from a C caller and an invalid length should return an error instead of aborting.
    ///
    /// # Safety
    ///
    /// If `self` is non-null and `len` converts to a `usize` in
    /// `1..=isize::MAX as usize / size_of::<T>()`:
    /// - `self` must be properly aligned for `T`, point to a single live allocation containing at
    ///   least `len` consecutively initialized elements of `T`, and remain live (not deallocated) and
    ///   valid for reads of `len * size_of::<T>()` bytes for the duration of the borrow of `&self`.
    /// - The memory referenced by the returned slice must not be mutated for the duration of the
    ///   borrow of `&self`, except inside an [`UnsafeCell`](core::cell::UnsafeCell).
    pub unsafe fn try_with_len<L: CBufLen>(&self, len: L) -> Option<&[T]> {
        let len: usize = len.try_into().ok()?;
        if len == 0 {
            return Some(&[]);
        }
        if self.ptr.is_null() || len > max_slice_len::<T>() {
            return None;
        }
        // SAFETY:
        // - `self.ptr` is non-null, `len > 0`, and `len <= max_slice_len::<T>()` guarantees
        //   `len * size_of::<T>() <= isize::MAX as usize` (`T` is non-ZST via `max_slice_len`).
        // - By the `# Safety` contract (and `CBufPtr`'s safety invariants), `self.ptr` is properly
        //   aligned for `T`, points to a single live allocation of at least `len` consecutively
        //   initialized elements of `T` (so `self.ptr` + `len` cannot wrap the address space),
        //   remains live (not deallocated) and valid for reads of `len * size_of::<T>()` bytes for
        //   the duration of the `&self` borrow, and is not mutated during that borrow except inside
        //   an `UnsafeCell`.
        Some(unsafe { core::slice::from_raw_parts(self.ptr, len) })
    }

    /// Create a mutable slice view over the array with the given element length.
    ///
    /// The lifetime of the result is tied to the exclusive borrow `&'a mut self`, preventing
    /// aliasing.
    ///
    /// # Safety
    ///
    /// Same safety requirements as [`try_with_len_mut`](Self::try_with_len_mut).
    ///
    /// # Panics
    ///
    /// Panics if `len` is negative or exceeds the maximum safe slice length. Use
    /// [`try_with_len_mut`](Self::try_with_len_mut) to return `None` instead of panicking; note
    /// that on a null pointer with `len > 0`, `with_len_mut` returns `&mut []` whereas
    /// `try_with_len_mut` returns `None`.
    pub unsafe fn with_len_mut<L: CBufLen>(&mut self, len: L) -> &mut [T] {
        let Ok(len): Result<usize, _> = len.try_into() else {
            panic!("CBufPtr: len is negative");
        };
        if self.ptr.is_null() {
            return &mut [];
        }
        // SAFETY: The caller satisfies `with_len_mut`'s `# Safety` contract, which matches
        // `try_with_len_mut`.
        unsafe { self.try_with_len_mut(len) }
            .unwrap_or_else(|| panic!("CBufPtr: len {len} exceeds maximum safe slice length"))
    }

    /// Fallibly create a mutable slice view over the array with the given element length.
    ///
    /// Returns `Some(&mut [])` when `len == 0` (even if `self` is null). Returns `None` without
    /// panicking if `len` is negative, cannot be converted to `usize`, exceeds
    /// `isize::MAX as usize / size_of::<T>()`, or if `self` is null while `len > 0`.
    ///
    /// Prefer this over [`with_len_mut`](Self::with_len_mut) at `extern "C"` boundaries where
    /// `len` comes from a C caller and an invalid length should return an error instead of
    /// aborting.
    ///
    /// # Safety
    ///
    /// If `self` is non-null and `len` converts to a `usize` in
    /// `1..=isize::MAX as usize / size_of::<T>()`:
    /// - `self` must be properly aligned for `T`, point to a single live allocation containing at
    ///   least `len` consecutively initialized elements of `T`, and remain live (not deallocated) and
    ///   valid for reads and writes of `len * size_of::<T>()` bytes for the duration of the borrow
    ///   of `&mut self`.
    /// - The memory referenced by the returned slice must not be accessed through any other
    ///   pointer (not derived from the returned slice) for the duration of the borrow of
    ///   `&mut self`.
    pub unsafe fn try_with_len_mut<L: CBufLen>(&mut self, len: L) -> Option<&mut [T]> {
        let len: usize = len.try_into().ok()?;
        if len == 0 {
            return Some(&mut []);
        }
        if self.ptr.is_null() || len > max_slice_len::<T>() {
            return None;
        }
        // SAFETY:
        // - `self.ptr` is non-null, `len > 0`, and `len <= max_slice_len::<T>()` guarantees
        //   `len * size_of::<T>() <= isize::MAX as usize` (`T` is non-ZST via `max_slice_len`).
        // - By the `# Safety` contract (and `CBufPtr`'s safety invariants), `self.ptr` is properly
        //   aligned for `T`, points to a single live allocation of at least `len` consecutively
        //   initialized elements of `T` (so `self.ptr` + `len` cannot wrap the address space),
        //   remains live (not deallocated) and valid for reads and writes of `len * size_of::<T>()`
        //   bytes for the duration of the `&mut self` borrow, and is not accessed through any other
        //   pointer during that borrow.
        Some(unsafe { core::slice::from_raw_parts_mut(self.ptr, len) })
    }

    /// Create a mutable vector handle with the given element length and custom [`Allocator`].
    ///
    /// This is the primary way to construct a [`CVecRefMut`]. The lifetime
    /// `'_` is tied to the exclusive borrow of `&mut self`, preventing aliasing
    /// while the returned handle exists.
    ///
    /// # Safety
    ///
    /// - If `self.ptr` is non-null and `*len > 0`, `self.ptr` points to an allocation of exactly
    ///   `*len` initialized elements of `T` allocated with `Layout::array::<T>(*len)` by `alloc`.
    /// - The instance of `A` passed to this function MUST BE the same instance that was used for
    ///   allocation of `self`.
    ///
    /// # Panics
    ///
    /// Panics if `*len` is negative, exceeds the maximum safe slice length, if `self.ptr` is null
    /// and `*len > 0`, or if `self.ptr` is non-null and `*len == 0`.
    pub unsafe fn as_vec_mut_in<'a, L: CBufLen>(
        &'a mut self,
        len: &'a mut L,
        alloc: A,
    ) -> CVecRefMut<'a, T, L, A> {
        let Ok(slice_len): Result<usize, _> = (*len).try_into() else {
            panic!("CBufPtr: len is negative");
        };
        assert!(
            slice_len <= max_slice_len::<T>(),
            "CBufPtr: len {slice_len} exceeds maximum safe slice length"
        );
        assert!(
            !self.ptr.is_null() || slice_len == 0,
            "CBufPtr: null pointer with non-zero length {slice_len}"
        );
        // ZSTs are not supported, so a non-null allocation always has non-zero length; rejecting
        // non-null + zero length here ensures `try_push_back` and `clear` always know the exact
        // non-zero `Layout::array::<T>(len)` to pass to `Allocator`.
        assert!(self.ptr.is_null() || slice_len > 0, "CBufPtr: non-null pointer with zero length");
        // SAFETY: The caller guarantees the pointer/len/cap invariants and allocator compatibility.
        // `&mut self` ties the lifetime of the returned `CVecRefMut` to the exclusive borrow,
        // preventing aliasing through `self`.
        CVecRefMut { ptr: self, len, capacity: None, alloc }
    }

    /// Create a capacity-tracking mutable vector handle with a custom [`Allocator`].
    ///
    /// Unlike [`as_vec_mut_in`](Self::as_vec_mut_in), the returned [`CVecRefMut`] also
    /// borrows a separate `cap` field describing how many elements the allocation can
    /// hold. This lets [`push_back`](CVecRefMut::push_back) append into spare capacity
    /// without reallocating and grow geometrically once full, saving reallocations.
    ///
    /// # Safety
    ///
    /// - If `self.ptr` is non-null and `*cap > 0`, `self.ptr` points to an allocation of exactly
    ///   `*cap` elements of `T` allocated with `Layout::array::<T>(*cap)` by `alloc`, with the
    ///   first `*len` elements initialized.
    /// - The instance of `A` passed to this function MUST BE the same instance that was used for
    ///   allocation of `self`.
    ///
    /// # Panics
    ///
    /// Panics if `*len` or `*cap` is negative, if `*cap` exceeds the maximum safe slice
    /// length, if `*len > *cap`, if `self.ptr` is null and `*cap > 0`, or if `self.ptr` is
    /// non-null and `*cap == 0`.
    pub unsafe fn as_vec_mut_with_cap_in<'a, L: CBufLen, C: CBufLen>(
        &'a mut self,
        len: &'a mut L,
        cap: &'a mut C,
        alloc: A,
    ) -> CVecRefMut<'a, T, L, A, C> {
        let Ok(slice_len): Result<usize, _> = (*len).try_into() else {
            panic!("CBufPtr: len is negative");
        };
        let Ok(slice_cap): Result<usize, _> = (*cap).try_into() else {
            panic!("CBufPtr: cap is negative");
        };
        assert!(
            slice_cap <= max_slice_len::<T>(),
            "CBufPtr: cap {slice_cap} exceeds maximum safe slice length"
        );
        assert!(slice_len <= slice_cap, "CBufPtr: len {slice_len} exceeds cap {slice_cap}");
        assert!(
            !self.ptr.is_null() || (slice_cap == 0 && slice_len == 0),
            "CBufPtr: null pointer with non-zero capacity {slice_cap}"
        );
        // ZSTs are not supported, so a non-null allocation always has non-zero capacity; rejecting
        // non-null + zero capacity here ensures `try_push_back` and `clear` always know the exact
        // non-zero `Layout::array::<T>(cap)` to pass to `Allocator`.
        assert!(
            self.ptr.is_null() || slice_cap > 0,
            "CBufPtr: non-null pointer with zero capacity"
        );
        // SAFETY: The caller guarantees the pointer/len/cap invariants and allocator compatibility.
        // `&mut self` ties the lifetime of the returned `CVecRefMut` to the exclusive borrow,
        // preventing aliasing through `self`.
        CVecRefMut { ptr: self, len, capacity: Some(cap), alloc }
    }

    /// Clone the contents of a Rust slice into a new C-allocated buffer using a custom
    /// [`Allocator`].
    ///
    /// This function allocates a new buffer using `alloc`, clones each element
    /// from `src` into it, and returns a [`CBufPtr`] to the buffer.
    /// If successful, the caller assumes ownership of the returned pointer and is
    /// responsible for freeing it via `alloc` and dropping its elements.
    /// If not null, the returned pointer points to `src.len()` cloned elements.
    ///
    /// Returns `Ok(CBufPtr::null())` for empty slices and `Err(AllocError)` on
    /// allocation failure.
    pub fn try_clone_and_leak_in(src: &[T], alloc: A) -> Result<CBufPtr<T, A>, AllocError>
    where
        T: Clone,
    {
        if src.is_empty() {
            return Ok(CBufPtr::null());
        }
        let layout = Layout::for_value(src);
        let slice = alloc.allocate(layout)?;
        let dst = slice.as_ptr() as *mut T;

        /// Drop guard that cleans up allocated memory and drops initialized elements
        /// if element cloning panics.
        ///
        /// # Safety invariant:
        /// - `ptr` was allocated via `alloc::allocate` and is properly aligned for `T`.
        /// - The first `initialized` elements at `ptr` are valid instances of `T`.
        struct CloneDropGuard<'g, T, A: Allocator> {
            alloc: &'g A,
            ptr: NonNull<u8>,
            layout: Layout,
            initialized: usize,
            _marker: PhantomData<T>,
        }

        impl<'g, T, A: Allocator> Drop for CloneDropGuard<'g, T, A> {
            fn drop(&mut self) {
                if self.initialized > 0 {
                    let slice = ptr::slice_from_raw_parts_mut(
                        self.ptr.as_ptr() as *mut T,
                        self.initialized,
                    );
                    // SAFETY: By the safety invariants of `CloneDropGuard`, `self.ptr` is aligned
                    // for `T` and the first `self.initialized` elements are
                    // valid, fully initialized instances of `T` that can be
                    // safely dropped in place.
                    unsafe { ptr::drop_in_place(slice) };
                }
                // SAFETY: By the safety invariants of `CloneDropGuard`, `self.ptr` was allocated
                // via `self.alloc` with `self.layout`.
                unsafe { self.alloc.deallocate(self.ptr, self.layout) };
            }
        }

        let non_null = NonNull::new(dst as *mut u8).unwrap();
        // Safety note: `non_null` was allocated with `alloc` using `layout` (aligned for `T`),
        // and 0 elements are initialized, trivially satisfying the safety invariants.
        let mut guard = CloneDropGuard {
            alloc: &alloc,
            ptr: non_null,
            layout,
            initialized: 0,
            _marker: PhantomData::<T>,
        };

        // Clone each element directly into the allocated buffer.
        for (i, item) in src.iter().enumerate() {
            // SAFETY: `dst.add(i)` is within the allocated region and not yet
            // initialised, so `ptr::write` is the correct way to place a value.
            // Alignment is guaranteed by `CBufPtr`'s safety invariant.
            unsafe { ptr::write(dst.add(i), item.clone()) };
            // There is now one more initialized element, so increment.
            guard.initialized += 1;
        }

        // Success: disarm the guard so the buffer is leaked to the caller as intended.
        core::mem::forget(guard);

        // SAFETY: `dst` was just allocated via `alloc` and all `src.len()` elements were fully
        // initialised.
        Ok(unsafe { CBufPtr::from_raw(dst) })
    }

    /// Clone the contents of a Rust slice into a leaked [`CBufPtr`] using a custom [`Allocator`].
    /// Returns null for empty slices.
    ///
    /// # Panics
    /// Panics if allocation fails.
    pub fn clone_and_leak_in(src: &[T], alloc: A) -> CBufPtr<T, A>
    where
        T: Clone,
    {
        Self::try_clone_and_leak_in(src, alloc).expect("CBufPtr: allocation failed")
    }
}

impl<T> CBufPtr<T, LibcAlloc> {
    /// Create a mutable vector handle with the given element length and custom [`Allocator`].
    ///
    /// This is the primary way to construct a [`CVecRefMut`]. The lifetime
    /// `'_` is tied to the exclusive borrow of `&mut self`, preventing aliasing
    /// while the returned handle exists.
    ///
    /// # Safety
    ///
    /// - This pointer is tracked with length only (no capacity).
    /// - If `self.ptr` is non-null and `*len > 0`, `self.ptr` points to an allocation of exactly
    ///   `*len` initialized elements of `T` allocated with `LibcAlloc`.
    ///
    /// # Panics
    ///
    /// Panics if `*len` is negative, exceeds the maximum safe slice length, if `self.ptr` is null
    /// and `*len > 0`, or if `self.ptr` is non-null and `*len == 0`.
    pub unsafe fn as_vec_mut<'a, L: CBufLen>(
        &'a mut self,
        len: &'a mut L,
    ) -> CVecRefMut<'a, T, L, LibcAlloc> {
        // SAFETY: The caller upholds this function's `# Safety` contract, which matches
        // that of `as_vec_mut_in`.
        // The only additional requirement is allocator compatibility, which is an invariant of
        // `CBufPtr<T, LibcAlloc>` and the fact that all instances of `LibcAlloc` are equivalent.
        unsafe { self.as_vec_mut_in(len, LibcAlloc) }
    }

    /// Create a capacity-tracking mutable vector handle backed by [`LibcAlloc`].
    ///
    /// Like [`as_vec_mut`](Self::as_vec_mut), but also borrows a separate `cap` field so
    /// that [`push_back`](CVecRefMut::push_back) can append into spare capacity without
    /// reallocating and grow geometrically once full, saving reallocations.
    ///
    /// # Safety
    ///
    /// - This pointer is tracked with length and capacity.
    /// - If `self.ptr` is non-null and `*cap > 0`, `self.ptr` points to an allocation of exactly
    ///   `*cap` elements of `T` allocated with `LibcAlloc`, with the first `*len` elements
    ///   initialized.
    ///
    /// # Panics
    ///
    /// Panics if `*len` or `*cap` is negative, if `*cap` exceeds the maximum safe slice
    /// length, if `*len > *cap`, if `self.ptr` is null and `*cap > 0`, or if `self.ptr` is
    /// non-null and `*cap == 0`.
    pub unsafe fn as_vec_mut_with_cap<'a, L: CBufLen, C: CBufLen>(
        &'a mut self,
        len: &'a mut L,
        cap: &'a mut C,
    ) -> CVecRefMut<'a, T, L, LibcAlloc, C> {
        // SAFETY: The caller upholds this function's `# Safety` contract, which matches
        // that of `as_vec_mut_with_cap_in`.
        // The only additional requirement is allocator compatibility, which is an invariant of
        // `CBufPtr<T, LibcAlloc>` and the fact that all instances of `LibcAlloc` are equivalent.
        unsafe { self.as_vec_mut_with_cap_in(len, cap, LibcAlloc) }
    }

    /// Clone the contents of a Rust slice into a new C-allocated buffer using [`LibcAlloc`].
    ///
    /// Returns `Ok(CBufPtr::null())` for empty slices and `Err(AllocError)` on
    /// allocation failure.
    pub fn try_clone_and_leak(src: &[T]) -> Result<CBufPtr<T, LibcAlloc>, AllocError>
    where
        T: Clone,
    {
        Self::try_clone_and_leak_in(src, LibcAlloc)
    }

    /// Clone the contents of a Rust slice into a leaked [`CBufPtr`] suitable
    /// for storage in a C struct. Returns null for empty slices.
    ///
    /// # Panics
    /// Panics if `malloc` returns null (out of memory).
    pub fn clone_and_leak(src: &[T]) -> CBufPtr<T, LibcAlloc>
    where
        T: Clone,
    {
        Self::try_clone_and_leak(src).expect("CBufPtr: allocation failed")
    }
}

// SAFETY: `CBufPtr` logically owns the pointed-to array of `T`s allocated by `A`. Sending it to
// another thread is sound when both `T: Send` (elements can move across threads) and `A: Send`
// (allocations from `A` can be freed from another thread, including via `OwnedCBufPtr::drop` when
// `A: DropByPtrAllocator`).
unsafe impl<T: Send, A: Send> Send for CBufPtr<T, A> {}

impl<T, A> fmt::Debug for CBufPtr<T, A> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("CBufPtr").field(&self.ptr).finish()
    }
}

impl<T, A: Allocator> Default for CBufPtr<T, A> {
    fn default() -> Self {
        Self::null()
    }
}

/// A [`CBufPtr`] that owns the allocated buffer.
///
/// This is a wrapper around [`CBufPtr`] that automatically deallocates the buffer when the
/// wrapper is dropped.
///
/// We require `T` to be `Copy`, as this implies `!Drop`, which means we can just free the pointer
/// and don't need the length of the buffer to call `Drop` on each element.
///
/// To transfer ownership back across the FFI boundary or leak the pointer without triggering
/// `Drop`, use [`into_c_buf_ptr`](Self::into_c_buf_ptr) or [`into_raw`](Self::into_raw).
///
/// # Safety Invariants
///
/// - If the inner pointer is non-null, this `OwnedCBufPtr` has ownership of the underlying heap
///   allocation allocated by `A`.
/// - All references to the pointed-to data borrow through this `OwnedCBufPtr`.
#[repr(transparent)]
#[derive(Debug, Default)]
pub struct OwnedCBufPtr<T: Copy, A: DropByPtrAllocator = LibcAlloc>(CBufPtr<T, A>);

impl<T: Copy, A: DropByPtrAllocator> Drop for OwnedCBufPtr<T, A> {
    fn drop(&mut self) {
        let Some(ptr) = NonNull::new(self.0.ptr.cast::<u8>()) else {
            return;
        };
        // SAFETY:
        // - By the safety invariants of `OwnedCBufPtr`, since `ptr` is non-null, `ptr` denotes a
        //   live, non-zero-sized block of memory allocated via `A`.
        // - `OwnedCBufPtr` holds ownership of the allocation, and since we are in `Drop::drop(&mut
        //   self)`, no references or aliases to the memory exist or can be used after this call
        //   because self cannot be currently borrowed and cannot be used once drop returns.
        // - If `A` is neither `Send` nor `Sync`, `OwnedCBufPtr<T, A>` is `!Send` (so `self` was
        //   created on this thread and, by `CBufPtr`'s safety invariant, `ptr` was allocated on
        //   this thread). Otherwise, `A::deallocate_by_ptr` is thread-safe.
        unsafe {
            A::deallocate_by_ptr(ptr);
        }
    }
}

impl<T: Copy, A: DropByPtrAllocator> OwnedCBufPtr<T, A> {
    /// Create a null `OwnedCBufPtr`.
    pub const fn null() -> Self {
        Self(CBufPtr::null())
    }

    /// Construct an `OwnedCBufPtr` from a raw pointer, transferring ownership of the allocation.
    ///
    /// # Safety
    ///
    /// - `raw` satisfies all the safety invariants of [`CBufPtr<T, A>`].
    /// - If `raw` is non-null, ownership of that allocation is transferred to the returned
    ///   `OwnedCBufPtr`. There are no other references to the allocation.
    pub const unsafe fn from_raw(raw: *mut T) -> Self {
        // SAFETY: The caller guarantees that `raw` satisfies all safety invariants of `CBufPtr<T,
        // A>` and transfers ownership of the allocation to this `OwnedCBufPtr`.
        Self(unsafe { CBufPtr::from_raw(raw) })
    }

    /// Construct an `OwnedCBufPtr` from a boxed slice.
    ///
    /// The `OwnedCBufPtr` takes ownership of the buffer backing the boxed slice.
    pub fn from_boxed_slice(slice: Box<[T], A>) -> Self {
        Self(CBufPtr::from_boxed_slice(slice))
    }

    /// Construct an `OwnedCBufPtr` from a [`Vec`] without shrinking its allocation.
    ///
    /// Unlike [`from_boxed_slice`](Self::from_boxed_slice) paired with `Vec::into_boxed_slice`,
    /// this transfers ownership of the vector's existing buffer directly without calling
    /// `shrink_to_fit()` (avoiding an extra reallocation/copy and any OOM abort if shrinking
    /// fails).
    ///
    /// Returns a null `OwnedCBufPtr` if `vec` is empty (freeing any unused capacity).
    ///
    /// Because the underlying allocation may have unused trailing capacity
    /// (`vec.capacity() >= vec.len()`), the returned pointer is valid for reading/writing up to
    /// `vec.len()` elements via [`with_len`](CBufPtr::with_len)/[`with_len_mut`](CBufPtr::with_len_mut)
    /// and for deallocation on drop via [`DropByPtrAllocator::deallocate_by_ptr`]. Do not pass
    /// `vec.len()` to [`as_vec_mut`](CBufPtr::as_vec_mut) / [`as_vec_mut_in`](CBufPtr::as_vec_mut_in)
    /// unless `vec.is_empty()` or `vec.capacity() == vec.len()`; for a non-empty `vec`, pass both
    /// `vec.len()` and `vec.capacity()` to
    /// [`as_vec_mut_with_cap`](CBufPtr::as_vec_mut_with_cap) /
    /// [`as_vec_mut_with_cap_in`](CBufPtr::as_vec_mut_with_cap_in) instead (for an empty `vec`, the
    /// returned pointer is null and its effective capacity is `0`).
    #[must_use]
    pub fn from_vec(vec: Vec<T, A>) -> Self {
        const {
            assert_not_zst::<T>();
        }
        if vec.is_empty() {
            return Self::null();
        }
        let (raw, _len, _cap, _alloc) = vec.into_raw_parts_with_allocator();
        // SAFETY:
        // - `assert_not_zst::<T>()` guarantees `size_of::<T>() > 0`, and `!vec.is_empty()` implies
        //   `vec.capacity() >= vec.len() > 0`, so `raw` is a non-null, properly aligned pointer to
        //   a live, non-zero-sized allocation from `A` with layout `Layout::array::<T>(cap)` and
        //   `len` initialized elements.
        // - When `A` is neither `Send` nor `Sync`, `Vec<T, A>` is `!Send` and `!Sync`, so `raw` was
        //   allocated on the current thread.
        // - By `DropByPtrAllocator`'s contract, the block remains valid after `_alloc` is dropped
        //   and can be freed by pointer alone in `OwnedCBufPtr::drop` without needing `_cap`.
        // - `T: Copy` has no drop glue, and ownership of the allocation transfers exclusively to
        //   the returned `OwnedCBufPtr`.
        unsafe { Self::from_raw(raw) }
    }

    /// Clone the contents of a Rust slice into a new buffer allocated with a custom [`Allocator`].
    ///
    /// Returns a null `OwnedCBufPtr` for empty slices and `Err(AllocError)` on allocation failure.
    pub fn try_clone_from_slice_in(src: &[T], alloc: A) -> Result<Self, AllocError> {
        // `try_clone_and_leak_in` returns a fresh allocation (or null) that nothing else points to,
        // so `Self` can take ownership of it.
        CBufPtr::try_clone_and_leak_in(src, alloc).map(Self)
    }

    /// Clone the contents of a Rust slice into a new buffer allocated with a custom [`Allocator`].
    /// Returns a null `OwnedCBufPtr` for empty slices.
    ///
    /// # Panics
    /// Panics if allocation fails.
    pub fn clone_from_slice_in(src: &[T], alloc: A) -> Self {
        Self::try_clone_from_slice_in(src, alloc).expect("OwnedCBufPtr: allocation failed")
    }

    /// Consumes the `OwnedCBufPtr`, returning the wrapped [`CBufPtr`] without deallocating it.
    pub fn into_c_buf_ptr(self) -> CBufPtr<T, A> {
        let ptr = self.0.ptr;
        core::mem::forget(self);
        CBufPtr { ptr, _allocator: PhantomData }
    }

    /// Consumes the `OwnedCBufPtr`, returning the inner raw pointer without deallocating it.
    pub fn into_raw(self) -> *mut T {
        self.into_c_buf_ptr().as_ptr()
    }
}

impl<T: Copy> OwnedCBufPtr<T, LibcAlloc> {
    /// Clone the contents of a Rust slice into a new C-allocated buffer using [`LibcAlloc`].
    ///
    /// Returns a null `OwnedCBufPtr` for empty slices and `Err(AllocError)` on allocation failure.
    pub fn try_clone_from_slice(src: &[T]) -> Result<Self, AllocError> {
        Self::try_clone_from_slice_in(src, LibcAlloc)
    }

    /// Clone the contents of a Rust slice into a new C-allocated buffer using [`LibcAlloc`].
    /// Returns a null `OwnedCBufPtr` for empty slices. In particular, this can be used for `Clone`
    /// impls of structs with `OwnedCBufPtr` fields.
    ///
    /// # Panics
    /// Panics if `malloc` returns null (out of memory).
    pub fn clone_from_slice(src: &[T]) -> Self {
        Self::try_clone_from_slice(src).expect("OwnedCBufPtr: allocation failed")
    }
}

impl<T: Copy, A: DropByPtrAllocator> Deref for OwnedCBufPtr<T, A> {
    type Target = CBufPtr<T, A>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl<T: Copy, A: DropByPtrAllocator> DerefMut for OwnedCBufPtr<T, A> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

#[cfg(test)]
mod tests {
    #![allow(clippy::undocumented_unsafe_blocks)]
    use super::*;
    use crate::testing::*;
    use core::cell::Cell;
    use core::sync::atomic::{AtomicUsize, Ordering};
    use googletest::prelude::*;
    use std::ffi::c_int;

    // -----------------------------------------------------------------------
    //  CBufPtr tests
    // -----------------------------------------------------------------------

    #[gtest]
    fn with_len_null_ptr() {
        let ptr = CBufPtr::<i32>::null();
        let s = unsafe { ptr.with_len(0) };
        assert_that!(s.len(), eq(0));
        assert!(s.is_empty());
    }

    #[gtest]
    fn with_len_nonnull_ptr_zero_len() {
        // Simulate a C struct where a buffer was allocated but len is 0.
        let raw_ptr = unsafe { libc::malloc(16) } as *mut i32;
        let ptr = unsafe { CBufPtr::from_raw(raw_ptr) };
        let s = unsafe { ptr.with_len(0) };
        assert_that!(s.len(), eq(0));
        assert!(s.is_empty());
        unsafe { free_array(ptr) };
    }

    #[gtest]
    #[should_panic(expected = "CBufPtr: len is negative")]
    fn with_len_negative_len() {
        let ptr = CBufPtr::<i32>::null();
        let _ = unsafe { ptr.with_len(-5) };
    }

    #[gtest]
    fn with_len_deref() {
        let (ptr, len) = unsafe { malloc_array([10, 20, 30]) };
        let s = unsafe { ptr.with_len(len) };
        assert_that!(s, container_eq([10, 20, 30]));
        assert_that!(s.len(), eq(3));
        assert!(!s.is_empty());
        unsafe { free_array(ptr) };
    }

    #[gtest]
    fn with_len_into_iterator() {
        let (ptr, len) = unsafe { malloc_array([1, 2, 3]) };
        let s = unsafe { ptr.with_len(len) };
        let collected: Vec<&i32> = s.iter().collect();
        assert_that!(collected, container_eq([&1, &2, &3]));
        unsafe { free_array(ptr) };
    }

    #[gtest]
    fn try_clone_and_leak_empty() {
        let result = CBufPtr::<i32>::try_clone_and_leak(&[]);
        assert_that!(result, ok(anything()));
        assert!(result.unwrap().is_null());
    }

    #[gtest]
    fn try_clone_and_leak_nonempty() {
        let src = [100, 200, 300];
        let cloned = CBufPtr::try_clone_and_leak(&src).unwrap();
        assert!(!cloned.is_null());
        // Verify cloned data is independent.
        let cloned_slice = unsafe { core::slice::from_raw_parts(cloned.as_ptr(), 3) };
        assert_that!(cloned_slice, container_eq([100, 200, 300]));
        unsafe {
            free_array(cloned);
        }
    }

    #[gtest]
    fn try_clone_and_leak_in_custom_allocator() {
        let alloc = TrackingAlloc::default();
        let src = [10, 20, 30];
        let cloned = CBufPtr::try_clone_and_leak_in(&src, &alloc).unwrap();
        assert!(!cloned.is_null());
        assert_that!(alloc.alloc_count.load(Ordering::SeqCst), eq(1));

        // SAFETY: `cloned` has 3 elements.
        let cloned_slice = unsafe { core::slice::from_raw_parts(cloned.as_ptr(), 3) };
        assert_that!(cloned_slice, container_eq([10, 20, 30]));

        let mut count: c_int = 3;
        let mut ptr = cloned;
        // SAFETY: `ptr` was allocated via `alloc` with `count` elements.
        let mut handle = unsafe { ptr.as_vec_mut_in(&mut count, &alloc) };
        handle.clear();
        assert_that!(alloc.dealloc_count.load(Ordering::SeqCst), eq(1));
    }

    #[gtest]
    fn try_clone_and_leak_panic_safety() {
        static DROPPED: AtomicUsize = AtomicUsize::new(0);

        #[derive(Debug)]
        struct PanickingClone(usize);
        impl Clone for PanickingClone {
            fn clone(&self) -> Self {
                if self.0 == 2 {
                    panic!("intentional clone panic");
                }
                Self(self.0)
            }
        }
        impl Drop for PanickingClone {
            fn drop(&mut self) {
                DROPPED.fetch_add(1, Ordering::SeqCst);
            }
        }

        let alloc = TrackingAlloc::default();
        let src = [PanickingClone(0), PanickingClone(1), PanickingClone(2)];

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = CBufPtr::try_clone_and_leak_in(&src, &alloc);
        }));
        assert!(result.is_err());
        // Cloned elements 0 and 1 must be dropped, and the buffer must be deallocated.
        assert_that!(alloc.alloc_count.load(Ordering::SeqCst), eq(1));
        assert_that!(alloc.dealloc_count.load(Ordering::SeqCst), eq(1));
        assert_that!(DROPPED.load(Ordering::SeqCst), eq(2));
    }

    // -----------------------------------------------------------------------
    //  from_boxed_slice tests
    // -----------------------------------------------------------------------

    #[gtest]
    fn from_boxed_slice_empty_is_null() {
        let alloc = TrackingAlloc::default();
        let boxed = Vec::<i32, _>::new_in(&alloc).into_boxed_slice();
        let ptr = CBufPtr::from_boxed_slice(boxed);
        assert!(ptr.is_null());
        assert_that!(alloc.alloc_count.load(Ordering::SeqCst), eq(0));
        assert_that!(alloc.dealloc_count.load(Ordering::SeqCst), eq(0));
    }

    #[gtest]
    fn from_boxed_slice_libc() {
        let mut v = crate::CVec::new_in(LibcAlloc);
        v.try_reserve_exact(1024).unwrap();
        v.resize(1024, 42u8);
        let ptr = OwnedCBufPtr::from_boxed_slice(v.into_boxed_slice());
        assert!(!ptr.is_null());
        assert!(unsafe { ptr.with_len(1024) }.iter().all(|&b| b == 42));
    }

    // -----------------------------------------------------------------------
    //  from_vec tests
    // -----------------------------------------------------------------------

    #[gtest]
    fn from_vec_empty_is_null() {
        use crate::CVec;

        let v: CVec<u8> = CVec::new_in(LibcAlloc);
        let ptr = OwnedCBufPtr::from_vec(v);
        expect_true!(ptr.is_null());
    }

    #[gtest]
    fn from_vec_empty_with_capacity_frees_and_is_null() {
        thread_local! {
            static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
            static DEALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
            static DEALLOC_BY_PTR_COUNT: Cell<usize> = const { Cell::new(0) };
        }
        ALLOC_COUNT.with(|c| c.set(0));
        DEALLOC_COUNT.with(|c| c.set(0));
        DEALLOC_BY_PTR_COUNT.with(|c| c.set(0));

        struct EmptyCapAlloc;

        // SAFETY: Delegates directly to `LibcAlloc`.
        unsafe impl Allocator for EmptyCapAlloc {
            fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
                LibcAlloc.allocate(layout)
            }

            unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
                DEALLOC_COUNT.with(|c| c.set(c.get() + 1));
                unsafe { LibcAlloc.deallocate(ptr, layout) };
            }
        }

        // SAFETY: Delegates directly to `LibcAlloc::deallocate_by_ptr`.
        unsafe impl DropByPtrAllocator for EmptyCapAlloc {
            unsafe fn deallocate_by_ptr(ptr: NonNull<u8>) {
                DEALLOC_BY_PTR_COUNT.with(|c| c.set(c.get() + 1));
                unsafe { LibcAlloc::deallocate_by_ptr(ptr) };
            }
        }

        let mut v: Vec<u8, _> = Vec::new_in(EmptyCapAlloc);
        v.try_reserve_exact(128).expect("reserve failed");
        expect_that!(ALLOC_COUNT.with(Cell::get), eq(1));

        let ptr = OwnedCBufPtr::from_vec(v);
        expect_true!(ptr.is_null());
        drop(ptr);
        expect_that!(DEALLOC_COUNT.with(Cell::get), eq(1));
        expect_that!(DEALLOC_BY_PTR_COUNT.with(Cell::get), eq(0));
    }

    #[gtest]
    fn from_vec_does_not_shrink_and_drops_allocator() {
        thread_local! {
            static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
            static SHRINK_COUNT: Cell<usize> = const { Cell::new(0) };
            static DEALLOC_BY_PTR_COUNT: Cell<usize> = const { Cell::new(0) };
            static DROP_COUNT: Cell<usize> = const { Cell::new(0) };
        }
        ALLOC_COUNT.with(|c| c.set(0));
        SHRINK_COUNT.with(|c| c.set(0));
        DEALLOC_BY_PTR_COUNT.with(|c| c.set(0));
        DROP_COUNT.with(|c| c.set(0));

        struct NoShrinkAlloc;

        impl Drop for NoShrinkAlloc {
            fn drop(&mut self) {
                DROP_COUNT.with(|c| c.set(c.get() + 1));
            }
        }

        // SAFETY: Delegates allocation to `LibcAlloc` and rejects `shrink` to prove
        // `OwnedCBufPtr::from_vec` never attempts to shrink-reallocate.
        unsafe impl Allocator for NoShrinkAlloc {
            fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
                LibcAlloc.allocate(layout)
            }

            unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
                unsafe { LibcAlloc.deallocate(ptr, layout) };
            }

            unsafe fn shrink(
                &self,
                _ptr: NonNull<u8>,
                _old_layout: Layout,
                _new_layout: Layout,
            ) -> Result<NonNull<[u8]>, AllocError> {
                SHRINK_COUNT.with(|c| c.set(c.get() + 1));
                Err(AllocError)
            }
        }

        // SAFETY: Delegates directly to `LibcAlloc::deallocate_by_ptr`.
        unsafe impl DropByPtrAllocator for NoShrinkAlloc {
            unsafe fn deallocate_by_ptr(ptr: NonNull<u8>) {
                DEALLOC_BY_PTR_COUNT.with(|c| c.set(c.get() + 1));
                unsafe { LibcAlloc::deallocate_by_ptr(ptr) };
            }
        }

        let mut v = Vec::new_in(NoShrinkAlloc);
        v.try_reserve_exact(4096).expect("reserve failed");
        v.extend_from_slice(b"hello");
        let orig_ptr = v.as_ptr();

        let ptr = OwnedCBufPtr::from_vec(v);
        expect_false!(ptr.is_null());
        expect_that!(ptr.as_ptr().cast_const(), eq(orig_ptr));
        expect_that!(ALLOC_COUNT.with(Cell::get), eq(1));
        expect_that!(SHRINK_COUNT.with(Cell::get), eq(0));
        expect_that!(DROP_COUNT.with(Cell::get), eq(1));
        expect_that!(DEALLOC_BY_PTR_COUNT.with(Cell::get), eq(0));
        expect_that!(unsafe { ptr.with_len(5) }, eq(b"hello"));

        drop(ptr);
        expect_that!(DEALLOC_BY_PTR_COUNT.with(Cell::get), eq(1));
    }

    #[gtest]
    fn from_vec_libc_preserves_pointer_and_supports_cap_tracking() {
        use crate::CVec;

        let mut v = CVec::new_in(LibcAlloc);
        v.try_reserve_exact(1024).expect("reserve failed");
        v.extend_from_slice(b"abc");
        let orig_ptr = v.as_ptr();
        let mut len = v.len();
        let mut cap = v.capacity();

        let mut ptr = OwnedCBufPtr::from_vec(v);
        expect_that!(ptr.as_ptr().cast_const(), eq(orig_ptr));
        expect_that!(unsafe { ptr.with_len(len) }, eq(b"abc"));

        let mut vec_ref = unsafe { ptr.as_vec_mut_with_cap(&mut len, &mut cap) };
        vec_ref.push_back(b'd');
        expect_that!(vec_ref.as_slice(), eq(b"abcd"));
        drop(vec_ref);
        // Appending within spare capacity must not reallocate.
        expect_that!(ptr.as_ptr().cast_const(), eq(orig_ptr));
        expect_that!(len, eq(4));
    }

    // -----------------------------------------------------------------------
    //  with_len_mut (&mut [T]) tests
    // -----------------------------------------------------------------------

    #[gtest]
    fn cslice_with_len_mut_null_ptr() {
        let mut ptr = CBufPtr::<i32>::null();
        let slice = unsafe { ptr.with_len_mut(0) };
        assert_that!(slice.len(), eq(0));
        assert!(slice.is_empty());
    }

    #[gtest]
    fn cslice_with_len_mut_nonnull_ptr_zero_len() {
        let mut ptr = unsafe { CBufPtr::from_raw(libc::malloc(16) as *mut i32) };
        let slice = unsafe { ptr.with_len_mut(0) };
        assert_that!(slice.len(), eq(0));
        assert!(slice.is_empty());
        unsafe { free_array(ptr) };
    }

    #[gtest]
    fn cslice_with_len_mut_read() {
        let (mut ptr, len) = unsafe { malloc_array([5, 6, 7]) };
        let slice = unsafe { ptr.with_len_mut(len) };
        assert_that!(&*slice, container_eq([5, 6, 7]));
        assert_that!(slice.len(), eq(3));
        unsafe { free_array(ptr) };
    }

    #[gtest]
    fn cslice_with_len_mut_modify() {
        let (mut ptr, len) = unsafe { malloc_array([1, 2, 3]) };
        let slice = unsafe { ptr.with_len_mut(len) };
        slice[0] = 99;
        assert_that!(&*slice, container_eq([99, 2, 3]));
        unsafe { free_array(ptr) };
    }

    #[gtest]
    fn cslice_with_len_mut_into_iterator() {
        let (mut ptr, len) = unsafe { malloc_array([1, 2, 3]) };
        let slice = unsafe { ptr.with_len_mut(len) };
        let collected: Vec<&mut i32> = slice.iter_mut().collect();
        assert_that!(collected.len(), eq(3));
        assert_that!(*collected[0], eq(1));
        assert_that!(*collected[1], eq(2));
        assert_that!(*collected[2], eq(3));
        unsafe { free_array(ptr) };
    }

    #[gtest]
    fn cslice_with_len_mut_into_iterator_empty() {
        let mut ptr = CBufPtr::<i32>::null();
        let slice = unsafe { ptr.with_len_mut(0) };
        let collected: Vec<&mut i32> = slice.iter_mut().collect();
        assert_that!(collected.len(), eq(0));
    }

    #[gtest]
    #[should_panic(expected = "CBufPtr: len is negative")]
    fn cslice_with_len_mut_negative_len() {
        let mut ptr = CBufPtr::<i32>::null();
        let _ = unsafe { ptr.with_len_mut(-5) };
    }

    // -----------------------------------------------------------------------
    //  try_with_len / try_with_len_mut tests
    // -----------------------------------------------------------------------

    #[gtest]
    fn try_with_len_valid_and_zero() {
        let null_ptr = CBufPtr::<i32>::null();
        assert_that!(unsafe { null_ptr.try_with_len(0) }, some(is_empty()));

        let (ptr, len) = unsafe { malloc_array([10, 20, 30]) };
        assert_that!(unsafe { ptr.try_with_len(0) }, some(is_empty()));
        assert_that!(unsafe { ptr.try_with_len(len) }, some(container_eq([10, 20, 30])));
        unsafe { free_array(ptr) };
    }

    #[gtest]
    fn try_with_len_rejects_null_negative_and_oversized() {
        let null_ptr = CBufPtr::<i32>::null();
        assert_that!(unsafe { null_ptr.try_with_len(1) }, none());
        assert_that!(unsafe { null_ptr.try_with_len(-1i32) }, none());
        assert_that!(unsafe { null_ptr.try_with_len(max_slice_len::<i32>() + 1) }, none());
        assert_that!(unsafe { null_ptr.try_with_len(usize::MAX) }, none());

        let (ptr, _len) = unsafe { malloc_array([42i32]) };
        assert_that!(unsafe { ptr.try_with_len(-1i32) }, none());
        assert_that!(unsafe { ptr.try_with_len(i32::MIN) }, none());
        assert_that!(unsafe { ptr.try_with_len(-5isize) }, none());
        assert_that!(unsafe { ptr.try_with_len(max_slice_len::<i32>() + 1) }, none());
        assert_that!(unsafe { ptr.try_with_len(usize::MAX) }, none());
        unsafe { free_array(ptr) };

        let (byte_ptr, _byte_len) = unsafe { malloc_array([7u8]) };
        assert_that!(unsafe { byte_ptr.try_with_len(max_slice_len::<u8>() + 1) }, none());
        assert_that!(unsafe { byte_ptr.try_with_len(usize::MAX) }, none());
        unsafe { free_array(byte_ptr) };
    }

    #[gtest]
    fn try_with_len_mut_valid_and_invalid() {
        let mut null_ptr = CBufPtr::<i32>::null();
        assert_that!(unsafe { null_ptr.try_with_len_mut(0) }.as_deref(), some(is_empty()));
        assert_that!(unsafe { null_ptr.try_with_len_mut(1) }, none());
        assert_that!(unsafe { null_ptr.try_with_len_mut(-1i32) }, none());
        assert_that!(unsafe { null_ptr.try_with_len_mut(max_slice_len::<i32>() + 1) }, none());

        let (mut ptr, len) = unsafe { malloc_array([5, 6, 7]) };
        assert_that!(unsafe { ptr.try_with_len_mut(0) }.as_deref(), some(is_empty()));
        assert_that!(unsafe { ptr.try_with_len_mut(-1i32) }, none());
        assert_that!(unsafe { ptr.try_with_len_mut(max_slice_len::<i32>() + 1) }, none());
        assert_that!(unsafe { ptr.try_with_len_mut(usize::MAX) }, none());

        let slice = unsafe { ptr.try_with_len_mut(len) }.unwrap();
        slice[1] = 60;
        assert_that!(unsafe { ptr.try_with_len(len) }, some(container_eq([5, 60, 7])));
        unsafe { free_array(ptr) };
    }

    #[gtest]
    fn owned_c_buf_ptr_try_with_len_deref() {
        let mut owned = OwnedCBufPtr::clone_from_slice(&[1i32, 2, 3]);
        assert_that!(unsafe { owned.try_with_len(3) }, some(container_eq([1, 2, 3])));
        assert_that!(unsafe { owned.try_with_len(usize::MAX) }, none());
        let slice = unsafe { owned.try_with_len_mut(3) }.unwrap();
        slice[0] = 9;
        assert_that!(unsafe { owned.try_with_len(3) }, some(container_eq([9, 2, 3])));
        assert_that!(unsafe { owned.try_with_len_mut(usize::MAX) }, none());
    }

    // -----------------------------------------------------------------------
    //  Generic Len tests (usize, u32, u8, i8, isize, u64)
    // -----------------------------------------------------------------------

    #[gtest]
    fn cslice_with_len_usize() {
        let result = malloc_array_typed::<i32, usize, 3>([10, 20, 30]);
        assert!(result.is_ok());
        let (ptr, len) = result.unwrap();
        let s = unsafe { ptr.with_len(len) };
        assert_that!(s, container_eq([10, 20, 30]));
        assert_that!(s.len(), eq(3));
        unsafe { free_array(ptr) };

        let null_ptr = CBufPtr::<i32>::null();
        let empty = unsafe { null_ptr.with_len(0usize) };
        assert!(empty.is_empty());
    }

    #[gtest]
    fn c_buf_ptr_layout() {
        // CBufPtr must have the exact same size and alignment as a raw pointer regardless of A.
        assert_eq!(core::mem::size_of::<CBufPtr<i32>>(), core::mem::size_of::<*mut i32>());
        assert_eq!(core::mem::align_of::<CBufPtr<i32>>(), core::mem::align_of::<*mut i32>());
        assert_eq!(
            core::mem::size_of::<CBufPtr<i32, TrackingAlloc>>(),
            core::mem::size_of::<*mut i32>()
        );
        assert_eq!(
            core::mem::align_of::<CBufPtr<i32, TrackingAlloc>>(),
            core::mem::align_of::<*mut i32>()
        );
    }

    #[gtest]
    fn c_buf_ptr_as_vec_mut_libc() {
        let mut ptr = CBufPtr::<i32>::null();
        let mut count: c_int = 0;
        let mut handle = unsafe { ptr.as_vec_mut(&mut count) };
        handle.push_back(123);
        assert_that!(&*handle, container_eq([123]));
        handle.clear();
        assert!(ptr.is_null());
        assert_that!(count, eq(0));
    }

    #[gtest]
    #[should_panic(expected = "CBufPtr: len is negative")]
    fn c_buf_ptr_as_vec_mut_negative_len() {
        let mut ptr = CBufPtr::<i32>::null();
        let mut count: c_int = -5;
        let _ = unsafe { ptr.as_vec_mut(&mut count) };
    }

    #[gtest]
    #[should_panic(expected = "CBufPtr: null pointer with non-zero length 5")]
    fn c_buf_ptr_as_vec_mut_null_ptr_non_zero_len() {
        let mut ptr = CBufPtr::<i32>::null();
        let mut count: c_int = 5;
        let _ = unsafe { ptr.as_vec_mut(&mut count) };
    }

    // -----------------------------------------------------------------------
    //  OwnedCBufPtr tests
    // -----------------------------------------------------------------------

    // `OwnedCBufPtr` frees via `DropByPtrAllocator::deallocate_by_ptr`, which has no `&self`, so
    // the counters can't be fields of the allocator. They are thread-local so that tests running
    // in parallel don't interfere; each test resets them in case a thread runs several tests.
    thread_local! {
        static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
        static DEALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    }

    #[derive(Default, Clone, Copy, Debug)]
    struct GlobalTrackingAlloc;

    unsafe impl Allocator for GlobalTrackingAlloc {
        fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
            ALLOC_COUNT.set(ALLOC_COUNT.get() + 1);
            LibcAlloc.allocate(layout)
        }

        unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
            DEALLOC_COUNT.set(DEALLOC_COUNT.get() + 1);
            unsafe { LibcAlloc.deallocate(ptr, layout) };
        }
    }

    // SAFETY: Delegates allocation and deallocation to `LibcAlloc` (global and thread-safe);
    // counters live in thread-local storage.
    unsafe impl DropByPtrAllocator for GlobalTrackingAlloc {
        unsafe fn deallocate_by_ptr(ptr: NonNull<u8>) {
            DEALLOC_COUNT.set(DEALLOC_COUNT.get() + 1);
            unsafe { LibcAlloc::deallocate_by_ptr(ptr) };
        }
    }

    #[gtest]
    fn owned_c_buf_ptr_layout() {
        assert_eq!(core::mem::size_of::<OwnedCBufPtr<i32>>(), core::mem::size_of::<*mut i32>());
        assert_eq!(core::mem::align_of::<OwnedCBufPtr<i32>>(), core::mem::align_of::<*mut i32>());
        assert_eq!(
            core::mem::size_of::<OwnedCBufPtr<i32, GlobalTrackingAlloc>>(),
            core::mem::size_of::<*mut i32>()
        );
        assert_eq!(
            core::mem::align_of::<OwnedCBufPtr<i32, GlobalTrackingAlloc>>(),
            core::mem::align_of::<*mut i32>()
        );
    }

    #[gtest]
    fn owned_c_buf_ptr_null() {
        let owned = OwnedCBufPtr::<i32>::null();
        assert!(owned.is_null());
        assert!(owned.as_ptr().is_null());
        let slice = unsafe { owned.with_len(0) };
        assert!(slice.is_empty());
        // Dropping null OwnedCBufPtr must be safe.
    }

    #[gtest]
    fn owned_c_buf_ptr_from_raw_and_drop_libc() {
        let (ptr, len) = unsafe { malloc_array([10, 20, 30]) };
        let mut owned: OwnedCBufPtr<_> = unsafe { OwnedCBufPtr::from_raw(ptr.as_ptr()) };
        assert!(!owned.is_null());

        // Test Deref to CBufPtr
        let slice = unsafe { owned.with_len(len) };
        assert_that!(slice, container_eq([10, 20, 30]));

        // Test DerefMut to CBufPtr
        let slice_mut = unsafe { owned.with_len_mut(len) };
        slice_mut[1] = 200;
        assert_that!(unsafe { owned.with_len(len) }, container_eq([10, 200, 30]));

        // Test Debug formatting
        let debug_str = format!("{:?}", owned);
        assert!(debug_str.starts_with("OwnedCBufPtr("));
    }

    #[gtest]
    fn owned_c_buf_ptr_custom_allocator_and_drop() {
        ALLOC_COUNT.set(0);
        DEALLOC_COUNT.set(0);

        let cloned = CBufPtr::try_clone_and_leak_in(&[1, 2, 3, 4], GlobalTrackingAlloc).unwrap();
        assert_that!(ALLOC_COUNT.get(), eq(1));
        assert_that!(DEALLOC_COUNT.get(), eq(0));

        {
            let mut owned =
                unsafe { OwnedCBufPtr::<i32, GlobalTrackingAlloc>::from_raw(cloned.as_ptr()) };
            assert!(!owned.is_null());

            assert_that!(unsafe { owned.with_len(4) }, container_eq([1, 2, 3, 4]));
            unsafe {
                owned.with_len_mut(4)[0] = 42;
            };
            assert_that!(unsafe { owned.with_len(4) }, container_eq([42, 2, 3, 4]));
        }

        // Dropping owned must call deallocate_by_ptr on the custom allocator.
        assert_that!(DEALLOC_COUNT.get(), eq(1));
    }

    #[gtest]
    fn owned_c_buf_ptr_into_c_buf_ptr_and_into_raw() {
        ALLOC_COUNT.set(0);
        DEALLOC_COUNT.set(0);

        let cloned = CBufPtr::try_clone_and_leak_in(&[5, 6, 7], GlobalTrackingAlloc).unwrap();
        let owned = unsafe { OwnedCBufPtr::<i32, GlobalTrackingAlloc>::from_raw(cloned.as_ptr()) };

        // Consuming owned via into_c_buf_ptr should not deallocate.
        let buf_ptr: CBufPtr<i32, GlobalTrackingAlloc> = owned.into_c_buf_ptr();
        assert_that!(DEALLOC_COUNT.get(), eq(0));
        assert_that!(unsafe { buf_ptr.with_len(3) }, container_eq([5, 6, 7]));

        // Re-wrap and test into_raw.
        let owned2 =
            unsafe { OwnedCBufPtr::<i32, GlobalTrackingAlloc>::from_raw(buf_ptr.as_ptr()) };
        let raw = owned2.into_raw();
        assert_that!(DEALLOC_COUNT.get(), eq(0));
        assert_that!(unsafe { core::slice::from_raw_parts(raw, 3) }, container_eq([5, 6, 7]));

        // Re-wrap and drop to verify cleanup.
        let owned3 = unsafe { OwnedCBufPtr::<i32, GlobalTrackingAlloc>::from_raw(raw) };
        drop(owned3);
        assert_that!(DEALLOC_COUNT.get(), eq(1));
    }

    #[gtest]
    fn owned_c_buf_ptr_clone_from_slice() {
        let src = [10, 20, 30];
        let owned = OwnedCBufPtr::clone_from_slice(&src);
        assert!(!owned.is_null());
        // The buffer is an independent copy.
        assert!(!core::ptr::eq(owned.as_ptr(), src.as_ptr()));
        assert_that!(unsafe { owned.with_len(src.len()) }, container_eq(src));
    }

    #[gtest]
    fn owned_c_buf_ptr_try_clone_from_slice_empty_is_null() {
        let owned = OwnedCBufPtr::<i32>::try_clone_from_slice(&[]).unwrap();
        assert!(owned.is_null());
    }

    #[gtest]
    fn owned_c_buf_ptr_clone_from_slice_in_custom_allocator() {
        ALLOC_COUNT.set(0);
        DEALLOC_COUNT.set(0);

        let owned = OwnedCBufPtr::clone_from_slice_in(&[1, 2, 3, 4], GlobalTrackingAlloc);
        assert_that!(ALLOC_COUNT.get(), eq(1));
        assert_that!(unsafe { owned.with_len(4) }, container_eq([1, 2, 3, 4]));

        drop(owned);
        assert_that!(DEALLOC_COUNT.get(), eq(1));
    }

    #[gtest]
    fn c_buf_len_default_and_max_roundtrip_and_overflow_fails() {
        fn check<T: CBufLen>() {
            let default_val: usize =
                T::default().try_into().expect("T::default().try_into() must succeed");
            assert_that!(default_val, eq(0));

            let max = T::MAX;
            let val = T::try_from(max).expect("T::try_from(T::MAX) must succeed");
            let roundtrip: usize = val.try_into().expect("T.try_into() must succeed");
            assert_that!(roundtrip, eq(max));
            if max < usize::MAX {
                assert!(T::try_from(max + 1).is_err());
            }
        }

        check::<usize>();
        check::<u8>();
        check::<u16>();
        check::<u32>();
        check::<u64>();
        check::<isize>();
        check::<i8>();
        check::<i16>();
        check::<i32>();
        check::<i64>();
    }

    #[gtest]
    fn c_buf_ptr_send_requires_allocator_send() {
        // `CBufPtr<T, A>` and `OwnedCBufPtr<T, A>` must only be `Send` when both `T: Send` and
        // `A: Send`; otherwise an `OwnedCBufPtr` backed by a thread-local (`!Send`) allocator could
        // be dropped on another thread.
        struct NonSendAlloc(PhantomData<*mut ()>);

        unsafe impl Allocator for NonSendAlloc {
            fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
                LibcAlloc.allocate(layout)
            }

            unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
                unsafe { LibcAlloc.deallocate(ptr, layout) };
            }
        }

        // SAFETY: `NonSendAlloc` is `!Send` (so cross-thread drop is prevented by the type system)
        // and delegates to `LibcAlloc`.
        unsafe impl DropByPtrAllocator for NonSendAlloc {
            unsafe fn deallocate_by_ptr(ptr: NonNull<u8>) {
                unsafe { LibcAlloc::deallocate_by_ptr(ptr) };
            }
        }

        #[derive(Clone, Copy)]
        struct NonSendFns(PhantomData<*mut ()>);

        // SAFETY: Delegates to `LibcFns`; `!Send` / `!Sync`.
        unsafe impl crate::AllocFns for NonSendFns {
            fn malloc(&self, size: usize) -> *mut core::ffi::c_void {
                unsafe { libc::malloc(size) }
            }

            unsafe fn free(&self, ptr: *mut core::ffi::c_void) {
                unsafe { libc::free(ptr) };
            }
        }

        trait IsSend {
            const IS_SEND: bool = false;
        }
        struct Check<T>(PhantomData<T>);
        impl<T> IsSend for Check<T> {}
        impl<T: Send> Check<T> {
            const IS_SEND: bool = true;
        }

        assert_that!(Check::<CBufPtr<i32, LibcAlloc>>::IS_SEND, eq(true));
        assert_that!(Check::<OwnedCBufPtr<i32, LibcAlloc>>::IS_SEND, eq(true));
        assert_that!(Check::<CBufPtr<i32, NonSendAlloc>>::IS_SEND, eq(false));
        assert_that!(Check::<OwnedCBufPtr<i32, NonSendAlloc>>::IS_SEND, eq(false));
        assert_that!(Check::<CBufPtr<i32, crate::CLikeAlloc<NonSendFns>>>::IS_SEND, eq(false));
        assert_that!(Check::<CBufPtr<*mut i32, LibcAlloc>>::IS_SEND, eq(false));
        assert_that!(Check::<OwnedCBufPtr<*mut i32, LibcAlloc>>::IS_SEND, eq(false));
    }
}
