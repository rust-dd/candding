//! The counting global allocator the `untied_lm_head` tests measure a build's heap with.

use std::alloc::GlobalAlloc;
use std::alloc::Layout;
use std::alloc::System;
use std::sync::Mutex;
use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering;

struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);
/// Held by every test in the binary, since the counters are process-wide.
pub static SERIAL: Mutex<()> = Mutex::new(());

#[global_allocator]
static ALLOCATOR: Counting = Counting;

fn grew(bytes: usize) {
  let live = LIVE.fetch_add(bytes, Ordering::SeqCst) + bytes;
  PEAK.fetch_max(live, Ordering::SeqCst);
}

unsafe impl GlobalAlloc for Counting {
  unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
    let ptr = unsafe { System.alloc(layout) };
    if !ptr.is_null() {
      grew(layout.size());
    }
    ptr
  }

  unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
    let ptr = unsafe { System.alloc_zeroed(layout) };
    if !ptr.is_null() {
      grew(layout.size());
    }
    ptr
  }

  unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
    unsafe { System.dealloc(ptr, layout) };
    LIVE.fetch_sub(layout.size(), Ordering::SeqCst);
  }

  unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
    let moved = unsafe { System.realloc(ptr, layout, new_size) };
    if !moved.is_null() {
      if new_size >= layout.size() {
        grew(new_size - layout.size());
      } else {
        LIVE.fetch_sub(layout.size() - new_size, Ordering::SeqCst);
      }
    }
    moved
  }
}

/// The heap a build leaves live and the most it held at once, both in bytes above what was live before it.
pub struct HeapUse {
  pub kept: usize,
  pub peak: usize,
}

pub fn heap_use_of<T>(build: impl FnOnce() -> T) -> (T, HeapUse) {
  let before = LIVE.load(Ordering::SeqCst);
  PEAK.store(before, Ordering::SeqCst);
  let built = build();
  let usage = HeapUse {
    kept: LIVE.load(Ordering::SeqCst).saturating_sub(before),
    peak: PEAK.load(Ordering::SeqCst).saturating_sub(before),
  };
  (built, usage)
}
