//! Data-parallel loops and reducers for the Zera compiler.
//!
//! This crate is the Rust front end of Zera's prototype. It mirrors Zera's C++
//! interface (`cilk_for`, `cilk_reducer(id, reduce)`, `[[tapir::target]]`):
//!
//! ```ignore
//! use zera::{par_for, with_reducer, Sum, Target};
//!
//! let (total, ()) = with_reducer(Sum(0u64), |sum| {
//!     par_for(Target::Gpu, 0..v.len(), |i| sum.update(|s| s.0 += v[i] * v[i]));
//! });
//! ```
//!
//! How it works: when compiled with `--cfg zera` (done by the `cargo-zera`
//! driver), `par_for` and the reducer operations become calls to `__zera_*`
//! marker functions. Zera's `zera-rust-tapirify` LLVM pass replaces those
//! calls with Tapir parallel loops (`detach`/`reattach`/`sync`) and OpenCilk
//! reducer intrinsics, exactly the IR that Zera's C++ front end produces, and
//! Zera's existing passes then lower that IR to the CPU or the GPU.
//!
//! Without `--cfg zera`, everything runs serially, so the same code builds and
//! tests with a stock Rust toolchain.
//!
//! Safety: as with Rayon, loop bodies must be `Fn + Sync`, so the type checker
//! rejects unsynchronized writes to shared state. Shared accumulation goes
//! through reducers, whose views are private to each parallel strand.

#![no_std]

use core::marker::PhantomData;
use core::mem::MaybeUninit;
use core::ops::Range;

/// Where a parallel loop runs. The values are Tapir target IDs
/// (`llvm/Transforms/Tapir/TapirTargetIDs.h`); 0 means "the module default"
/// (OpenCilk on the CPU), in which case no `tapir.loop.target` is attached.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub enum Target {
    /// Multicore CPU (OpenCilk work stealing).
    Cpu = 0,
    /// NVIDIA GPU (Zera's CUDA lowering).
    Gpu = 2,
    /// AMD GPU (Kitsune's HIP lowering).
    Hip = 3,
}

#[cfg(zera)]
mod markers {
    pub type Body = unsafe extern "C" fn(*const u8, usize);
    pub type IdFn = unsafe extern "C" fn(*mut u8);
    pub type ReduceFn = unsafe extern "C" fn(*mut u8, *mut u8);
    extern "C" {
        pub fn __zera_par_for(lo: usize, hi: usize, target: u32, grainsize: u32, body: Body, env: *const u8);
        pub fn __zera_reducer_register(view: *mut u8, size: usize, id: IdFn, reduce: ReduceFn);
        pub fn __zera_reducer_unregister(view: *mut u8);
        pub fn __zera_hyper_lookup(view: *mut u8, size: usize, id: IdFn, reduce: ReduceFn) -> *mut u8;
    }
}

/// Calls the loop body for one iteration; the Zera pass inlines this into the
/// parallel loop it builds.
#[cfg(zera)]
#[inline(always)]
unsafe extern "C" fn body_trampoline<F: Fn(usize)>(env: *const u8, i: usize) {
    (*(env as *const F))(i)
}

/// Runs `body(i)` for every `i` in `range`, with all iterations logically in
/// parallel, on `target`.
#[inline(always)]
pub fn par_for<F: Fn(usize) + Sync>(target: Target, range: Range<usize>, body: F) {
    par_for_grain(target, range, 0, body)
}

/// Like [`par_for`], with an explicit grain size (0 = let Zera choose).
///
/// On GPU targets, Zera maps one thread to each iteration and ignores the
/// grain size, so a grain size `g > 1` is implemented here: ceil(n/g) threads,
/// each running iterations `t, t + T, t + 2T, ...` (T = thread count), which
/// keeps memory accesses coalesced. This matters most for reducers, which
/// Zera merges once per thread block with an atomic loop.
#[inline(always)]
pub fn par_for_grain<F: Fn(usize) + Sync>(target: Target, range: Range<usize>, grainsize: u32, body: F) {
    if matches!(target, Target::Gpu | Target::Hip) && grainsize > 1 {
        let (start, end) = (range.start, range.end);
        let n = end.saturating_sub(start);
        let g = grainsize as usize;
        let threads = (n + g - 1) / g;
        let body = &body;
        par_for_raw(target, 0..threads, 0, move |t| {
            let mut i = start + t;
            while i < end {
                body(i);
                i += threads;
            }
        });
    } else {
        par_for_raw(target, range, grainsize, body);
    }
}

/// One Zera parallel loop: one marker call, or a serial loop without Zera.
#[inline(always)]
fn par_for_raw<F: Fn(usize) + Sync>(target: Target, range: Range<usize>, grainsize: u32, body: F) {
    #[cfg(zera)]
    unsafe {
        markers::__zera_par_for(
            range.start,
            range.end,
            target as u32,
            grainsize,
            body_trampoline::<F>,
            &body as *const F as *const u8,
        );
    }
    #[cfg(not(zera))]
    {
        let _ = (target, grainsize);
        for i in range {
            body(i)
        }
    }
}

/// A mutable slice that parallel iterations write to at distinct indices,
/// like `out[i] = ...` inside a `cilk_for`. Accesses are unchecked.
pub struct DisjointMut<'a, T> {
    ptr: *mut T,
    len: usize,
    _borrow: PhantomData<&'a mut [T]>,
}

impl<T> Clone for DisjointMut<'_, T> {
    #[inline(always)]
    fn clone(&self) -> Self { *self }
}
impl<T> Copy for DisjointMut<'_, T> {}
unsafe impl<T: Send> Sync for DisjointMut<'_, T> {}
unsafe impl<T: Send> Send for DisjointMut<'_, T> {}

impl<'a, T> DisjointMut<'a, T> {
    #[inline(always)]
    pub fn new(slice: &'a mut [T]) -> Self {
        DisjointMut { ptr: slice.as_mut_ptr(), len: slice.len(), _borrow: PhantomData }
    }
    #[inline(always)]
    pub fn len(&self) -> usize { self.len }
    #[inline(always)]
    pub fn is_empty(&self) -> bool { self.len == 0 }
    /// # Safety
    /// `i < len`, and no other iteration accesses index `i` concurrently.
    #[inline(always)]
    pub unsafe fn write(&self, i: usize, v: T) { self.ptr.add(i).write(v) }
    /// # Safety
    /// `i < len`, and no other iteration writes index `i` concurrently.
    #[inline(always)]
    pub unsafe fn read(&self, i: usize) -> T where T: Copy { self.ptr.add(i).read() }
}

/// An associative operation with an identity, used by reducers.
pub trait Monoid: Sized {
    fn identity() -> Self;
    /// `self = self ⊕ other`, where `self` holds the logically earlier value.
    fn combine(&mut self, other: Self);
}

#[cfg(zera)]
unsafe extern "C" fn identity_trampoline<M: Monoid>(view: *mut u8) {
    (view as *mut M).write(M::identity())
}

#[cfg(zera)]
unsafe extern "C" fn reduce_trampoline<M: Monoid>(left: *mut u8, right: *mut u8) {
    // The runtime frees `right` after this call without running a destructor,
    // so move its value out here.
    let r = (right as *mut M).read();
    (*(left as *mut M)).combine(r)
}

/// A handle to a reducer, usable from inside parallel loops.
pub struct Reducer<'a, M: Monoid> {
    view: *mut M,
    _scope: PhantomData<&'a mut M>,
}

// Each parallel strand gets a private view, so sharing the handle is safe as
// long as views can move between threads.
unsafe impl<M: Monoid + Send> Sync for Reducer<'_, M> {}
unsafe impl<M: Monoid + Send> Send for Reducer<'_, M> {}

impl<M: Monoid> Reducer<'_, M> {
    /// Applies `f` to this strand's view of the reducer.
    #[inline(always)]
    pub fn update<R>(&self, f: impl FnOnce(&mut M) -> R) -> R {
        #[cfg(zera)]
        let view = unsafe {
            markers::__zera_hyper_lookup(
                self.view as *mut u8,
                core::mem::size_of::<M>(),
                identity_trampoline::<M>,
                reduce_trampoline::<M>,
            ) as *mut M
        };
        #[cfg(not(zera))]
        let view = self.view;
        f(unsafe { &mut *view })
    }
}

/// Creates a reducer starting at `init`, runs `f` with it, and returns the
/// reduced value together with `f`'s result.
#[inline(always)]
pub fn with_reducer<M: Monoid, R>(init: M, f: impl FnOnce(&Reducer<'_, M>) -> R) -> (M, R) {
    let mut cell = MaybeUninit::new(init);
    let view = cell.as_mut_ptr();
    #[cfg(zera)]
    unsafe {
        markers::__zera_reducer_register(
            view as *mut u8,
            core::mem::size_of::<M>(),
            identity_trampoline::<M>,
            reduce_trampoline::<M>,
        );
    }
    let r = f(&Reducer { view, _scope: PhantomData });
    #[cfg(zera)]
    unsafe {
        markers::__zera_reducer_unregister(view as *mut u8);
    }
    (unsafe { cell.assume_init() }, r)
}

/// Addition monoid.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[repr(transparent)]
pub struct Sum<T>(pub T);

macro_rules! impl_sum {
    ($($t:ty),*) => {$(
        impl Monoid for Sum<$t> {
            #[inline(always)]
            fn identity() -> Self { Sum(0 as $t) }
            #[inline(always)]
            fn combine(&mut self, other: Self) { self.0 = self.0.wrapping_add(other.0) }
        }
    )*};
}
impl_sum!(u32, u64, usize, i32, i64);

impl Monoid for Sum<f64> {
    #[inline(always)]
    fn identity() -> Self { Sum(0.0) }
    #[inline(always)]
    fn combine(&mut self, other: Self) { self.0 += other.0 }
}

/// Unified-memory allocator, so Rust heap data (`Vec`, `Box`) is reachable
/// from GPU loops. Install it in the binary with
/// `#[global_allocator] static A: zera::ManagedAlloc = zera::ManagedAlloc;`.
#[cfg(zera)]
pub struct ManagedAlloc;

#[cfg(zera)]
extern "C" {
    fn __kitcuda_mem_alloc_managed_aligned(size: usize, alignment: usize) -> *mut u8;
    fn __kitcuda_mem_free(ptr: *mut u8);
    fn __kitcuda_mem_realloc_managed(ptr: *mut u8, size: usize) -> *mut u8;
}

#[cfg(zera)]
unsafe impl core::alloc::GlobalAlloc for ManagedAlloc {
    #[inline]
    unsafe fn alloc(&self, layout: core::alloc::Layout) -> *mut u8 {
        __kitcuda_mem_alloc_managed_aligned(layout.size().max(1), layout.align().max(16))
    }
    #[inline]
    unsafe fn dealloc(&self, ptr: *mut u8, _layout: core::alloc::Layout) {
        __kitcuda_mem_free(ptr)
    }
    #[inline]
    unsafe fn realloc(&self, ptr: *mut u8, layout: core::alloc::Layout, new_size: usize) -> *mut u8 {
        if layout.align() <= 16 {
            // The runtime's realloc keeps the default 16-byte alignment.
            return __kitcuda_mem_realloc_managed(ptr, new_size);
        }
        let new = __kitcuda_mem_alloc_managed_aligned(new_size.max(1), layout.align());
        if !new.is_null() {
            core::ptr::copy_nonoverlapping(ptr, new, layout.size().min(new_size));
            __kitcuda_mem_free(ptr);
        }
        new
    }
}
