use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use vox_body::{
    score,
    sing,
    stream::{BodyStreamer, FRAME_SAMPLES, MAX_FRAME_VISEMES},
};

struct CountingAlloc;

static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOCS: AtomicUsize = AtomicUsize::new(0);
static CUR_FRAME: AtomicUsize = AtomicUsize::new(0);
static FIRST_FRAME: AtomicUsize = AtomicUsize::new(usize::MAX);
static FIRST_SIZE: AtomicUsize = AtomicUsize::new(0);
static FIRST_ALIGN: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::Relaxed) {
            let n = ALLOCS.fetch_add(1, Ordering::Relaxed);
            if n == 0 {
                FIRST_FRAME.store(CUR_FRAME.load(Ordering::Relaxed), Ordering::Relaxed);
                FIRST_SIZE.store(layout.size(), Ordering::Relaxed);
                FIRST_ALIGN.store(layout.align(), Ordering::Relaxed);
            }
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

#[test]
fn next_frame_into_performs_zero_heap_allocations_on_voiced_phrase() {
    let b = sing::body("alto").unwrap();
    let notes = score::parse("M AA1 62 0.8,; AH0 62 0.8").unwrap();
    let mut streamer = BodyStreamer::new(b, &notes, 60.0, b.controls(), 1, 0);
    let mut pcm = [0.0_f32; FRAME_SAMPLES];
    let mut vis = Vec::with_capacity(MAX_FRAME_VISEMES);

    ALLOCS.store(0, Ordering::SeqCst);
    COUNTING.store(true, Ordering::SeqCst);
    let mut frames = 0usize;
    while streamer.next_frame_into(&mut pcm, &mut vis).is_some() {
        frames += 1;
        CUR_FRAME.store(frames, Ordering::Relaxed);
    }
    COUNTING.store(false, Ordering::SeqCst);
    let allocs = ALLOCS.load(Ordering::SeqCst);
    let ff = FIRST_FRAME.load(Ordering::SeqCst);
    let fs = FIRST_SIZE.load(Ordering::SeqCst);
    let fa = FIRST_ALIGN.load(Ordering::SeqCst);
    assert!(frames > 50, "expected full multi-phrase stream, got {frames} frames");
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations during voiced streaming, got {allocs} (first at frame={ff} size={fs} align={fa} total_frames={frames})"
    );
}
