//! c[i] = a[i] + b[i] on an AMD GPU (Kitsune HIP lowering).
use zera::{par_for, Target};

#[cfg(zera)]
#[global_allocator]
static ALLOC: zera::ManagedAlloc = zera::ManagedAlloc;

fn main() {
    let n: usize = std::env::args().nth(1).map_or(1 << 24, |s| s.parse().unwrap());
    let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
    let b: Vec<f32> = (0..n).map(|i| 2.0 * i as f32).collect();
    let mut c = vec![0.0f32; n];
    {
        let (a, b) = (&a[..], &b[..]);
        let c_ptr = SyncPtr(c.as_mut_ptr());
        par_for(Target::Hip, 0..n, move |i| unsafe {
            *c_ptr.get().add(i) = a[i] + b[i];
        });
    }
    let bad = (0..n).filter(|&i| c[i] != a[i] + b[i]).count();
    println!("vecadd n={n}: {} ({bad} mismatches)", if bad == 0 { "PASS" } else { "FAIL" });
    std::process::exit((bad != 0) as i32);
}

/// Raw output pointer; each iteration writes a distinct element.
#[derive(Clone, Copy)]
struct SyncPtr(*mut f32);
unsafe impl Sync for SyncPtr {}
unsafe impl Send for SyncPtr {}
impl SyncPtr {
    #[inline(always)]
    fn get(self) -> *mut f32 { self.0 }
}
