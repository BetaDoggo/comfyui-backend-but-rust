//! Opt-in process counters. Recording a copy never synchronizes the device.
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

static UP: AtomicU64 = AtomicU64::new(0);
static DOWN: AtomicU64 = AtomicU64::new(0);
static WAIT_NS: AtomicU64 = AtomicU64::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("PROFILE").is_some())
}

pub(super) fn allocated(total: usize) {
    if enabled() {
        PEAK.fetch_max(total, Relaxed);
    }
}

pub(super) fn copy(result: anyhow::Result<()>, direction: i32, bytes: usize) -> anyhow::Result<()> {
    if result.is_ok() && enabled() {
        let counter = if direction == super::H2D { &UP } else { &DOWN };
        counter.fetch_add(bytes as u64, Relaxed);
    }
    result
}

pub(super) fn wait<T>(f: impl FnOnce() -> T) -> T {
    if !enabled() {
        return f();
    }
    let start = Instant::now();
    let result = f();
    WAIT_NS.fetch_add(start.elapsed().as_nanos() as u64, Relaxed);
    result
}

#[cfg(target_os = "linux")]
fn proc_value(file: &str, field: &str) -> Option<u64> {
    let text = std::fs::read_to_string(file).ok()?;
    text.lines().find_map(|line| line.strip_prefix(field))?.split_whitespace().next()?.parse().ok()
}

#[derive(Clone, Copy)]
struct Snapshot {
    up: u64,
    down: u64,
    wait: u64,
    #[cfg(target_os = "linux")]
    reads: Option<u64>,
}

impl Snapshot {
    fn now() -> Self {
        Self {
            up: UP.load(Relaxed),
            down: DOWN.load(Relaxed),
            wait: WAIT_NS.load(Relaxed),
            #[cfg(target_os = "linux")]
            reads: proc_value("/proc/self/io", "read_bytes:"),
        }
    }
}

/// Counter differences include any overlapping activity in this process.
#[must_use]
pub struct Report {
    label: &'static str,
    start: Instant,
    before: Snapshot,
}

pub fn report(label: &'static str) -> Option<Report> {
    enabled().then(|| Report { label, start: Instant::now(), before: Snapshot::now() })
}

impl Drop for Report {
    fn drop(&mut self) {
        let wall = self.start.elapsed().as_secs_f64() * 1000.;
        let a = self.before;
        let b = Snapshot::now();
        let mib = |bytes: u64| bytes as f64 / 1048576.;
        #[cfg(target_os = "linux")]
        let os = {
            let reads = a.reads.zip(b.reads).map(|(start, end)| format!(" disk_read_mib={:.2}", mib(end.saturating_sub(start)))).unwrap_or_default();
            let rss = proc_value("/proc/self/status", "VmHWM:").map(|kb| format!(" peak_rss_mib={:.2}", kb as f64 / 1024.)).unwrap_or_default();
            reads + &rss
        };
        #[cfg(not(target_os = "linux"))]
        let os = "";
        eprintln!("[prof] {} wall_ms={wall:.2} h2d_mib={:.2} d2h_mib={:.2} sync_ms={:.2} peak_device_buffer_mib={:.2} peak_pinned_mib={:.2}{os}",
            self.label, mib(b.up.wrapping_sub(a.up)), mib(b.down.wrapping_sub(a.down)),
            b.wait.wrapping_sub(a.wait) as f64 / 1e6, mib(PEAK.load(Relaxed) as u64), mib(super::pinned_usage().1 as u64));
    }
}
