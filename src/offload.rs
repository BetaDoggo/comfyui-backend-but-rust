//! Weight residency and streaming ("system memory offloading").
//!
//! A model is split into units (transformer blocks). Each unit is packed into one contiguous
//! image in the exact device layout the kernels read (fused QKV/gate-up weights, f32 norms, ...).
//! Units [0, R) live in VRAM for the whole run; the rest stay in page-locked host memory and are
//! streamed into a small ring of VRAM slots on a dedicated copy stream. Copies for upcoming units
//! are issued as soon as a slot is released, so PCIe transfers overlap the compute of earlier
//! blocks and the compute stream only waits on an event when a copy is genuinely late.
//!
//! A lazy set ([`WeightSet::lazy`]) keeps no pinned copy of the model: units are read from the file's
//! mapping when they are about to be used, by reader threads that fill a few pinned staging buffers
//! ahead of compute. Clean file pages can be dropped without touching the pagefile, so a model larger
//! than free RAM costs reads, not paging. With --max-pinned-ram, sets that would
//! exceed the available pin budget use this reader under the default VRAM policy.
//! Units rewritten by a LoRA keep a pinned host image and go
//! straight to VRAM: a copy through staging would cross the memory bus twice, and it is the slow part.
//! So do the units that turn out to be streamed, which are copied on every evaluation, while RAM allows.
//!
//! Under ComfyUI's memory management ([`comfy_memory`], the default) plans are ignored: each unit is faulted into
//! VRAM on use while ComfyUI's budget allows, or copied into a shared cast buffer, and other allocations can take it
//! back out. `--legacy-offload` plans as above.

use crate::comfy_memory;
use crate::cuda::{memcpy_d2d, memcpy_h2d, pinned_remaining, DevBuf, Event, PinnedBuf, Stream};
use crate::st::{f32_bytes, Dt, SafeTensors};
use anyhow::{bail, Context, Result};
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex, RwLock};
use std::time::Instant;

pub const ALIGN: usize = 256;

#[derive(Clone)]
pub enum Src {
    /// raw bytes of one or more tensors, concatenated (int8 weights, f32 scales)
    Raw(Vec<String>),
    /// tensors converted to bf16 and concatenated
    Bf16(Vec<String>),
    /// f32 vector: bf16-rounded value (as ComfyUI holds it) + `add`
    F32(String, f32),
    /// literal bytes
    Bytes(Vec<u8>),
    /// 2D tensors as stored, each zero-padded to (rows, cols) and concatenated, for aligned GEMMs
    Padded(Vec<(String, usize, usize)>),
}

#[derive(Clone)]
struct Entry {
    src: Src,
    off: usize,
    len: usize,
}

/// How a tensor is held in a unit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Stored {
    Raw,
    Bf16,
    /// bf16-rounded value + this
    F32(f32),
}

/// Where a tensor sits in its unit.
#[derive(Clone, Copy, Debug)]
pub struct Placed {
    pub off: usize,
    pub len: usize,
    pub kind: Stored,
}

/// Device layout of one unit.
#[derive(Clone, Default)]
pub struct Layout {
    entries: Vec<Entry>,
    offsets: HashMap<String, usize>,
    pub size: usize,
}

impl Layout {
    pub fn new() -> Self {
        Self::default()
    }

    fn push(&mut self, key: &str, src: Src, len: usize) -> Result<()> {
        let off = self.size.checked_next_multiple_of(ALIGN).context("weight alignment overflow")?;
        self.size = off.checked_add(len).context("weight layout overflow")?;
        self.offsets.insert(key.to_string(), off);
        self.entries.push(Entry { src, off, len });
        Ok(())
    }

    pub fn raw(&mut self, st: &SafeTensors, key: &str, names: &[String]) -> Result<()> {
        let mut len = 0usize;
        for n in names {
            len = len.checked_add(st.info(n)?.len).context("raw weight size overflow")?;
        }
        self.push(key, Src::Raw(names.to_vec()), len)
    }

    pub fn bf16(&mut self, st: &SafeTensors, key: &str, names: &[String]) -> Result<()> {
        let mut len = 0usize;
        for n in names {
            len = len.checked_add(st.packed_len(n, Dt::BF16)?).context("bf16 weight size overflow")?;
        }
        self.push(key, Src::Bf16(names.to_vec()), len)
    }

    pub fn f32(&mut self, st: &SafeTensors, key: &str, name: &str, add: f32) -> Result<()> {
        let len = st.packed_len(name, Dt::F32)?;
        self.push(key, Src::F32(name.to_string(), add), len)
    }

    /// 2D tensors zero-padded to `(rows, cols)` each, one after another. Padding with zeros leaves their products as
    /// they are; it only aligns the strides.
    pub fn padded(&mut self, st: &SafeTensors, key: &str, parts: &[(String, usize, usize)]) -> Result<()> {
        let mut len = 0usize;
        for (n, rows, cols) in parts {
            let i = st.info(n)?;
            if i.shape.len() != 2 || i.shape[0] > *rows || i.shape[1] > *cols {
                anyhow::bail!("{n}: {:?} doesn't pad to {rows}x{cols}", i.shape);
            }
            len = rows.checked_mul(*cols).and_then(|n| n.checked_mul(i.dtype.size()))
                .and_then(|n| len.checked_add(n)).context("padded weight size overflow")?;
        }
        self.push(key, Src::Padded(parts.to_vec()), len)
    }

    pub fn bytes(&mut self, key: &str, b: Vec<u8>) {
        let len = b.len();
        self.push(key, Src::Bytes(b), len).expect("in-memory weight layout overflow");
    }

    /// Bytes of one entry.
    pub fn size_of(&self, key: &str) -> usize {
        let off = self.off(key);
        self.entries.iter().find(|e| e.off == off).map_or(0, |e| e.len)
    }

    pub fn off(&self, key: &str) -> usize {
        *self.offsets.get(key).unwrap_or_else(|| panic!("layout key {key}"))
    }

    pub fn has(&self, key: &str) -> bool {
        self.offsets.contains_key(key)
    }

    /// The keys of every entry.
    pub fn keys(&self) -> Vec<String> {
        self.offsets.keys().cloned().collect()
    }

    /// Every tensor of this unit that comes from the file, with its place.
    pub fn tensors(&self, st: &SafeTensors) -> Result<Vec<(String, Placed)>> {
        let mut v = Vec::new();
        for e in &self.entries {
            let (names, dt, kind) = match &e.src {
                Src::Raw(n) => (n.clone(), None, Stored::Raw),
                Src::Bf16(n) => (n.clone(), Some(Dt::BF16), Stored::Bf16),
                Src::F32(n, add) => (vec![n.clone()], Some(Dt::F32), Stored::F32(*add)),
                // padded copies aren't the file's layout; nothing patches them in place
                Src::Bytes(_) | Src::Padded(_) => continue,
            };
            let mut off = e.off;
            for n in names {
                let len = match dt {
                    Some(dt) => st.packed_len(&n, dt)?,
                    None => st.info(&n)?.len,
                };
                v.push((n, Placed { off, len, kind }));
                off += len;
            }
        }
        Ok(v)
    }

    /// Take this unit's tensors out of the process, once they are held elsewhere.
    pub fn evict(&self, st: &SafeTensors) {
        for e in &self.entries {
            match &e.src {
                Src::Raw(names) | Src::Bf16(names) => names.iter().for_each(|n| st.evict(n)),
                Src::F32(n, _) => st.evict(n),
                Src::Padded(parts) => parts.iter().for_each(|(n, ..)| st.evict(n)),
                Src::Bytes(_) => {}
            }
        }
    }

    pub fn pack(&self, st: &SafeTensors, dst: &mut [u8]) -> Result<()> {
        for e in &self.entries {
            Self::pack_entry(e, st, &mut dst[e.off..e.off + e.len])?;
        }
        Ok(())
    }

    /// [`Self::pack`] with the file's tensors copied on several threads: a copy out of the mapping is paced by its
    /// page faults, which threads take in parallel.
    pub fn pack_parallel(&self, st: &SafeTensors, dst: &mut [u8]) -> Result<()> {
        const PIECE: usize = 8 << 20;
        // (source address, offset in `dst`, bytes)
        let mut jobs: Vec<(usize, usize, usize)> = Vec::new();
        for e in &self.entries {
            match &e.src {
                Src::Raw(names) if !names.iter().any(|n| st.is_made(n)) => {
                    let mut o = e.off;
                    for n in names {
                        let b = st.bytes(n)?;
                        for c in (0..b.len()).step_by(PIECE) {
                            jobs.push((b.as_ptr() as usize + c, o + c, PIECE.min(b.len() - c)));
                        }
                        o += b.len();
                    }
                    anyhow::ensure!(o <= e.off + e.len && e.off + e.len <= dst.len(), "a unit's tensors overrun its layout");
                }
                _ => Self::pack_entry(e, st, &mut dst[e.off..e.off + e.len])?,
            }
        }
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(8);
        let (base, next) = (dst.as_mut_ptr() as usize, AtomicUsize::new(0));
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(|| {
                    while let Some(&(src, off, len)) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                        // the jobs' destinations are disjoint ranges of `dst`, checked above, and `dst` outlives the scope
                        unsafe { std::ptr::copy_nonoverlapping(src as *const u8, (base + off) as *mut u8, len) };
                    }
                });
            }
        });
        Ok(())
    }

    /// This unit as it can go to VRAM from the file's mapping: its large raw tensors where they lie, page-locked, and
    /// the rest packed in a small buffer. None when much of it isn't stored as the unit reads it, or the driver won't
    /// lock the mapping.
    fn map(&self, st: &SafeTensors) -> Result<Option<Image>> {
        let lies = |e: &Entry| matches!(&e.src, Src::Raw(names) if names.iter().all(|n| st.info(n).is_ok_and(|i| i.len >= MAPPED_MIN)));
        let rest_len: usize = self.entries.iter().filter(|e| !lies(e)).map(|e| e.len).sum();
        if rest_len * 8 > self.size {
            return Ok(None);
        }
        let mut rest = PinnedBuf::alloc(rest_len)?;
        let mut parts = Vec::new();
        let mut o = 0;
        for e in &self.entries {
            match &e.src {
                Src::Raw(names) if lies(e) => {
                    let mut off = e.off;
                    for n in names {
                        let Some(runs) = st.pin(n) else { return Ok(None) };
                        for (addr, len) in runs {
                            parts.push((off, addr, len));
                            off += len;
                        }
                    }
                }
                _ => {
                    Self::pack_entry(e, st, &mut rest.as_mut_slice()[o..o + e.len])?;
                    parts.push((e.off, rest.ptr() as usize + o, e.len));
                    o += e.len;
                }
            }
        }
        Ok(Some(Image::Mapped { rest, parts }))
    }

    fn pack_entry(e: &Entry, st: &SafeTensors, d: &mut [u8]) -> Result<()> {
        match &e.src {
            Src::Raw(names) => {
                let mut o = 0;
                for n in names {
                    let len = st.info(n)?.len;
                    st.read_into(n, &mut d[o..o + len])?;
                    o += len;
                }
            }
            Src::Bf16(names) => {
                let mut o = 0;
                for n in names {
                    let len = st.packed_len(n, Dt::BF16)?;
                    st.bf16_into(n, &mut d[o..o + len])?;
                    o += len;
                }
            }
            Src::F32(n, add) => {
                let v: Vec<f32> = st.f32_vec(n, true)?.into_iter().map(|x| x + add).collect();
                d.copy_from_slice(&f32_bytes(&v));
            }
            Src::Bytes(b) => d.copy_from_slice(b),
            Src::Padded(parts) => {
                d.fill(0);
                let mut o = 0;
                for (n, rows, cols) in parts {
                    let i = st.info(n)?;
                    let (es, (r, c)) = (i.dtype.size(), (i.shape[0], i.shape[1]));
                    let b = st.bytes(n)?;
                    for y in 0..r {
                        d[o + y * cols * es..][..c * es].copy_from_slice(&b[y * c * es..][..c * es]);
                    }
                    o += rows * cols * es;
                }
            }
        }
        Ok(())
    }
}

/// A unit lives in VRAM (`dev`), in page-locked RAM (`host`), or both. Units that started out
/// resident get their host copy packed lazily the first time they are demoted.
#[derive(Default)]
struct Copies {
    dev: Option<DevBuf>,
    host: Option<PinnedBuf>,
}

struct Slot {
    buf: DevBuf,
    unit: Option<usize>,
    ready: Event,
    free: Event,
    released: bool,
    /// The set's [`Patcher`] has been over the unit in it.
    patched: bool,
}

/// Changes units of a lazy set in VRAM each time they get there from the file. This is for changes that RAM has no room to
/// keep the result of: the file's mapping stays the only copy, and a unit that stays in VRAM is changed once.
pub(crate) trait Patcher: Send {
    /// Change `unit`, which has just been copied to `base`. Issued on `st`.
    fn patch(&self, unit: usize, base: *mut c_void, st: &Stream) -> Result<()>;
    fn changes(&self, unit: usize) -> bool;
    /// The VRAM it takes meanwhile, at most.
    fn scratch(&self) -> usize;
}

/// Where a model's weights live, to rewrite them in place.
pub enum Store<'a> {
    Set(&'a mut WeightSet),
    Buf(&'a DevBuf, &'a Layout),
}

impl Store<'_> {
    pub fn layouts(&self) -> &[Layout] {
        match self {
            Store::Set(w) => &w.layouts,
            Store::Buf(_, l) => std::slice::from_ref(*l),
        }
    }

    /// [`WeightSet::unit_image`]; None for a plain buffer.
    pub fn unit_image(&mut self, unit: usize) -> Result<Option<(*const u8, bool)>> {
        match self {
            Store::Set(w) => w.unit_image(unit),
            Store::Buf(..) => Ok(None),
        }
    }

    /// Copy `len` bytes of `src` over `unit` at `off`. Issued on `st`.
    pub fn write(&mut self, unit: usize, off: usize, src: &DevBuf, len: usize, st: &Stream) -> Result<()> {
        match self {
            Store::Set(w) => w.write(unit, off, src, len, st),
            Store::Buf(b, _) => memcpy_d2d(b.at(off), src.ptr(), len, st),
        }
    }
}

/// Units staged per reader thread, ahead of compute.
const STAGING: usize = 4;

/// Refuse a lazy set whose units can't pass through RAM beside everything loaded before it, rather than drive the machine to
/// swap. Its staging buffers are all it needs there: it reads from the file, and holds images only while RAM allows.
pub(crate) fn check_staging(what: &str, layouts: &[Layout]) -> Result<()> {
    const MARGIN: usize = 2 << 30;
    let need = STAGING * layouts.iter().map(|l| l.size).max().unwrap_or(0) + MARGIN;
    match available_ram() {
        Some(free) if free < need as u64 => Err(crate::lora::Unsupported(format!(
            "{what} needs {:.1} GB of free RAM to run beside what is loaded, and {:.1} GB is free. Close other programs, or unload the other models",
            need as f64 / 1e9, free as f64 / 1e9)).into()),
        _ => Ok(()),
    }
}

/// In place of a unit, tells a reader thread to stop.
const STOP: usize = usize::MAX;

/// RAM left available after a streamed unit of a lazy set is given a pinned image.
const KEEP_RAM_FREE: u64 = 8 << 30;

#[cfg(windows)]
#[repr(C)]
struct MemoryStatusEx {
    length: u32,
    load: u32,
    total_phys: u64,
    avail_phys: u64,
    rest: [u64; 5],
}

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn GlobalMemoryStatusEx(status: *mut MemoryStatusEx) -> i32;
}

/// Physical memory the system can hand out now, file cache included.
#[cfg(windows)]
pub(crate) fn available_ram() -> Option<u64> {
    let mut m = MemoryStatusEx { length: std::mem::size_of::<MemoryStatusEx>() as u32, load: 0, total_phys: 0, avail_phys: 0, rest: [0; 5] };
    (unsafe { GlobalMemoryStatusEx(&mut m) } != 0).then_some(m.avail_phys)
}

/// Physical memory the system can hand out now, file cache included: the kernel's own estimate.
#[cfg(not(windows))]
pub(crate) fn available_ram() -> Option<u64> {
    let info = std::fs::read_to_string("/proc/meminfo").ok()?;
    let kb = info.lines().find(|l| l.starts_with("MemAvailable:"))?.split_whitespace().nth(1)?.parse::<u64>().ok()?;
    Some(kb * 1024)
}

/// A unit a reader is done with: in its staging buffer, or None when it goes to VRAM from its image.
type Staged = (usize, u64, Result<Option<PinnedBuf>>);

/// Leave to fill a staging buffer, with the buffer if one is free and what it must wait for.
type Ticket = (Option<PinnedBuf>, Option<Event>);

/// The staging buffers of a lazy set. They are taken from the driver only when a unit has to pass
/// through one, so a set that is idle, or holds its images, keeps none.
struct Staging {
    tickets: Mutex<Vec<Ticket>>,
    ready: Condvar,
    /// Buffers on their way from [`Staging::make`], counted under the lock of `tickets`.
    making: AtomicUsize,
    generation: AtomicU64,
}

impl Staging {
    fn new() -> Self {
        Staging { tickets: Mutex::new((0..STAGING).map(|_| (None, None)).collect()), ready: Condvar::new(), making: AtomicUsize::new(0), generation: AtomicU64::new(0) }
    }

    fn current(&self, generation: u64) -> bool {
        self.generation.load(Ordering::SeqCst) == generation
    }

    /// The next ticket, or None once `generation` is over.
    fn take(&self, generation: u64) -> Option<Ticket> {
        let mut q = self.tickets.lock().unwrap();
        loop {
            if !self.current(generation) {
                return None;
            }
            if !q.is_empty() {
                return Some(q.remove(0));
            }
            q = self.ready.wait(q).unwrap();
        }
    }

    fn put(&self, t: Ticket) {
        self.tickets.lock().unwrap().push(t);
        // a reader may wait for a ticket, and `empty` for the last buffer being made
        self.ready.notify_all();
    }

    /// Put a ticket with a new buffer of `size` bytes, counted in `making` since it was asked for. A reader finds an
    /// empty ticket, and takes the buffer itself, if there is none to be had.
    fn make(&self, size: usize) {
        let buf = PinnedBuf::alloc(size).ok();
        let mut q = self.tickets.lock().unwrap();
        self.making.fetch_sub(1, Ordering::SeqCst);
        q.push((buf, None));
        self.ready.notify_all();
    }

    fn start(&self, generation: u64) {
        let _q = self.tickets.lock().unwrap();
        self.generation.store(generation, Ordering::SeqCst);
        self.ready.notify_all();
    }

    /// Give the waiting buffers back. Their copies must be finished.
    fn empty(&self) {
        let mut q = self.tickets.lock().unwrap();
        while self.making.load(Ordering::SeqCst) > 0 {
            q = self.ready.wait(q).unwrap();
        }
        q.iter_mut().for_each(|t| *t = (None, None));
    }
}

/// Raw tensors smaller than this are copied next to a mapped unit's other small parts.
const MAPPED_MIN: usize = 1 << 20;

/// A unit held in RAM, pinned unless there is no room for that.
enum Image {
    Pinned(PinnedBuf),
    Plain(Vec<u8>),
    /// The file's own pages, page-locked in its mapping, and what the file doesn't hold as the unit reads it in `rest`.
    /// `parts` are the unit's pieces, each (offset in the unit, address, bytes).
    Mapped { rest: PinnedBuf, parts: Vec<(usize, usize, usize)> },
}

impl Image {
    fn new(size: usize) -> Self {
        PinnedBuf::try_pinned(size).ok().flatten().map_or_else(|| Image::Plain(vec![0; size]), Image::Pinned)
    }

    /// The unit's bytes, unless they lie in the file's mapping.
    fn bytes(&mut self) -> Option<&mut [u8]> {
        match self {
            Image::Pinned(p) => Some(p.as_mut_slice()),
            Image::Plain(v) => Some(v),
            Image::Mapped { .. } => None,
        }
    }

    /// Read a mapped unit's pages from the file, ahead of the copies that page-lock them.
    fn read_in(&self) {
        if let Image::Mapped { rest, parts } = self {
            let own = rest.ptr() as usize..rest.ptr() as usize + rest.size();
            // SAFETY: the parts lie in the unit's file mapping, which lives as long as the image
            parts.iter().filter(|(_, p, _)| !own.contains(p)).for_each(|&(_, p, len)| unsafe { crate::st::read_in(p as *const u8, len) });
        }
    }
}

/// What a lazy set adds: the readers and what they have staged.
struct Lazy {
    st: Arc<SafeTensors>,
    images: Arc<Vec<RwLock<Option<Image>>>>,
    keep: Arc<AtomicBool>,
    /// Units that went through a cast buffer or a ring slot: they are copied on every evaluation, so the readers
    /// give them a pinned image when they next read them.
    streams: Arc<Vec<AtomicBool>>,
    /// A one-pass encoder sharing scarce RAM with a repeatedly streamed denoiser.
    stage_only: bool,
    /// Reuse the first staged copy of a repeatedly streamed unit while RAM permits.
    keep_staged: bool,
    /// Makes the buffers that take the place of kept ones, each of the size sent, beside the reader: page-locking one takes
    /// as long as reading a unit from a fast drive.
    maker: Option<(mpsc::Sender<usize>, std::thread::JoinHandle<()>)>,
    want: mpsc::Sender<(usize, u64)>,
    done: mpsc::Receiver<Staged>,
    staging: Arc<Staging>,
    staged: HashMap<usize, Option<PinnedBuf>>,
    asked: HashSet<usize>,
    /// Resident units whose VRAM holds their data.
    filled: Vec<bool>,
    generation: u64,
    readers: Vec<std::thread::JoinHandle<()>>,
}

impl Lazy {
    fn reset_requests(&mut self) {
        self.generation += 1;
        self.staging.start(self.generation);
        self.asked.clear();
        for (_, buf) in self.staged.drain() {
            if buf.is_some() {
                self.staging.put((buf, None));
            }
        }
    }
}

impl Drop for Lazy {
    fn drop(&mut self) {
        // The readers share the images and the staging buffers, and would free the last of them as they stop. Page-locked
        // memory and events released on another thread while the process exits hang or crash in the driver, so the
        // readers are stopped first and everything is released here.
        self.staging.start(u64::MAX);
        for _ in &self.readers {
            let _ = self.want.send((STOP, 0));
        }
        for r in self.readers.drain(..) {
            let _ = r.join();
        }
        if let Some((make, maker)) = self.maker.take() {
            drop(make);
            let _ = maker.join();
        }
    }
}

pub struct WeightSet {
    pub name: String,
    pub layouts: Vec<Layout>,
    stores: Vec<Copies>,
    /// Units rewritten since loading: the file no longer holds their contents.
    rewritten: Vec<bool>,
    streamed: Vec<usize>,           // unit ids streamed, in execution order
    slot_of: HashMap<usize, usize>, // unit -> slot currently holding it
    next_rank: usize,               // next index of `streamed` to copy
    rr: usize,                      // next slot to fill
    slots: Vec<Slot>,
    copy: Stream,
    lazy: Option<Lazy>,
    comfy: Option<Comfy>,
    patcher: Option<Box<dyn Patcher>>,
    pub copied_bytes: usize,
}

/// A set under ComfyUI's memory management: its model in [`comfy_memory`], and the units acquired and not yet released,
/// each pinned in VRAM (None) or in a cast buffer (its index).
struct Comfy {
    id: u64,
    held: HashMap<usize, Option<usize>>,
}

/// A fault or cast belongs here until the copy and stream dependency have succeeded.
struct Reservation {
    id: u64,
    unit: usize,
    cast: Option<usize>,
    committed: bool,
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if !self.committed {
            let result = match self.cast {
                Some(idx) => comfy_memory::cast_abandon(idx),
                None => crate::cuda::device_sync().and_then(|_| comfy_memory::unpin(self.id, self.unit)),
            };
            if let Err(e) = result {
                eprintln!("failed to release weight reservation: {e:#}");
            }
        }
    }
}

impl Comfy {
    fn new(name: &str, layouts: &[Layout]) -> Result<Option<Self>> {
        if !comfy_memory::enabled() {
            return Ok(None);
        }
        let id = comfy_memory::register(name, layouts.iter().map(|l| l.size).collect())?;
        Ok(Some(Comfy { id, held: HashMap::new() }))
    }

    /// Give back what `unit` holds.
    fn drop_hold(&self, unit: usize, hold: Option<usize>, compute: Option<&Stream>) -> Result<()> {
        match (hold, compute) {
            (None, _) => comfy_memory::unpin(self.id, unit),
            (Some(i), Some(c)) => comfy_memory::cast_release(i, c),
            (Some(i), None) => comfy_memory::cast_abandon(i),
        }
    }
}

impl Drop for WeightSet {
    fn drop(&mut self) {
        // A pageable staging buffer has no CUDA destructor to wait for an outstanding copy.
        if pinned_remaining().is_some() {
            let _ = self.copy.sync();
        }
        if let Some(c) = &mut self.comfy {
            for (u, h) in std::mem::take(&mut c.held) {
                let _ = c.drop_hold(u, h, None);
            }
            comfy_memory::unregister(c.id);
        }
    }
}

mod planning;
pub use planning::Plan;

/// Decide how many units (in order) stay resident within `budget` bytes of VRAM, reserving
/// `slots` streaming slots if anything has to be streamed.
pub fn plan(layouts: &[Layout], budget: usize, slots: usize) -> Plan {
    planning::plan_sizes(layouts.iter().map(|l| l.size), budget, slots)
}

impl WeightSet {
    pub(crate) fn lazy_file(&self) -> Result<Arc<SafeTensors>> {
        self.lazy.as_ref().map(|l| l.st.clone()).context("expected a lazy weight set")
    }

    /// Pack all units from `st` (multi-threaded; disk/page-cache bound), uploading resident ones.
    pub fn load(name: &str, st: &SafeTensors, layouts: Vec<Layout>, plan: Plan, threads: usize) -> Result<Self> {
        let t0 = Instant::now();
        // Avoid replacing a model-sized pinned copy with a model-sized pageable copy.
        // ComfyUI can fault the units from the original checkpoint on demand.
        if comfy_memory::enabled() && pinned_remaining().is_some_and(|remaining| {
            layouts.iter().map(|l| l.size.max(1).next_multiple_of(4096)).sum::<usize>() > remaining
        }) {
            let mut ws = Self::lazy(name, Arc::new(st.streaming_view()), layouts, plan, threads)?;
            ws.keep_staged_blocks();
            return Ok(ws);
        }
        // ComfyUI's policy decides residency as it runs, from a host copy of every unit
        let plan = if comfy_memory::enabled() { Plan { resident: 0, slots: 0 } } else { plan };
        let comfy = Comfy::new(name, &layouts)?;
        let n = layouts.len();
        let copy = Stream::new()?;
        let max_size = layouts.iter().map(|l| l.size).max().unwrap_or(0);
        let resident: Vec<bool> = (0..n).map(|i| i < plan.resident).collect();


        let mut dev: Vec<Option<DevBuf>> = Vec::with_capacity(n);
        for i in 0..n {
            dev.push(if resident[i] { Some(DevBuf::alloc(layouts[i].size)?) } else { None });
        }

        let nstage = threads.min(plan.resident).max(if plan.resident > 0 { 1 } else { 0 });
        let (free_tx, free_rx) = mpsc::channel::<PinnedBuf>();
        for _ in 0..nstage {
            free_tx.send(PinnedBuf::alloc(max_size)?)?;
        }
        let free_rx = Mutex::new(free_rx);
        let (done_tx, done_rx) = mpsc::channel::<(usize, Result<PinnedBuf>)>();
        let next = AtomicUsize::new(0);
        let mut host: Vec<Option<PinnedBuf>> = (0..n).map(|_| None).collect();
        let cancelled = AtomicBool::new(false);
        crate::pipeline::feedback::update("load_model", 0, n)?;
        std::thread::scope(|s| -> Result<()> {
            for _ in 0..threads.max(1) {
                let done_tx = done_tx.clone();
                let (layouts, resident, next, free_rx, cancelled) =
                    (&layouts, &resident, &next, &free_rx, &cancelled);
                s.spawn(move || loop {
                    if cancelled.load(Ordering::Relaxed) { break; }
                    crate::st::read_in_background();
                    let i = next.fetch_add(1, Ordering::SeqCst);
                    if i >= n { break; }
                    let buf = if resident[i] {
                        let Ok(buf) = free_rx.lock().unwrap().recv() else { break };
                        Ok(buf)
                    } else {
                        PinnedBuf::alloc(layouts[i].size)
                    };
                    let packed = buf.and_then(|mut b| layouts[i].pack(st, &mut b.as_mut_slice()[..layouts[i].size]).map(|_| b));
                    layouts[i].evict(st);
                    if done_tx.send((i, packed)).is_err() { break; }
                });
            }
            drop(done_tx);
            // Drop the sender before joining on every exit, including cancellation:
            // workers may be waiting for a reusable pinned buffer.
            let recycle = free_tx;
            for (done, (i, r)) in done_rx.iter().enumerate() {
                let buf = r?;
                if let Some(d) = &dev[i] {
                    d.upload_pinned(0, &buf, 0, layouts[i].size, &copy)?;
                    copy.sync()?;
                    let _ = recycle.send(buf);
                } else {
                    host[i] = Some(buf);
                }
                if let Err(e) = crate::pipeline::feedback::update("load_model", done + 1, n) {
                    cancelled.store(true, Ordering::Relaxed);
                    return Err(e);
                }
            }
            Ok(())
        })?;
        let stores: Vec<Copies> = (0..n).map(|i| Copies { dev: dev[i].take(), host: host[i].take() }).collect();

        let streamed: Vec<usize> = (plan.resident..n).collect();
        let mut slots = Vec::new();
        if !streamed.is_empty() {
            for _ in 0..plan.slots {
                slots.push(Slot { buf: DevBuf::alloc(max_size)?, unit: None, ready: Event::new()?, free: Event::new()?, released: true, patched: false });
            }
        }
        let resident_bytes: usize = layouts[..plan.resident].iter().map(|l| l.size).sum();
        let streamed_bytes: usize = layouts[plan.resident..].iter().map(|l| l.size).sum();
        eprintln!(
            "[{name}] {} units: {} resident ({:.2} GB VRAM), {} streamed from {} ({:.2} GB) via {} slots; packed in {:.1}s",
            n, plan.resident, resident_bytes as f64 / 1e9, streamed.len(),
            if stores.iter().filter_map(|u| u.host.as_ref()).all(PinnedBuf::is_pinned) { "pinned RAM" } else { "host RAM" },
            streamed_bytes as f64 / 1e9,
            slots.len(), t0.elapsed().as_secs_f64()
        );
        let mut ws = WeightSet {
            name: name.to_string(), layouts, stores, rewritten: vec![false; n], streamed, slot_of: HashMap::new(), next_rank: 0, rr: 0, slots,
            copy,
            lazy: None,
            comfy,
            patcher: None,
            copied_bytes: 0,
        };
        ws.prefetch_initial()?;
        Ok(ws)
    }

    /// A set that reads nothing until it is used. VRAM for the plan is taken now.
    pub fn lazy(name: &str, st: Arc<SafeTensors>, layouts: Vec<Layout>, plan: Plan, threads: usize) -> Result<Self> {
        let plan = if comfy_memory::enabled() { Plan { resident: 0, slots: 0 } } else { plan };
        let comfy = Comfy::new(name, &layouts)?;
        let n = layouts.len();
        let max_size = layouts.iter().map(|l| l.size).max().unwrap_or(0);
        let stores = (0..n).map(|i| Ok(Copies { dev: if i < plan.resident { Some(DevBuf::alloc(layouts[i].size)?) } else { None }, host: None })).collect::<Result<Vec<_>>>()?;
        let streamed: Vec<usize> = (plan.resident..n).collect();
        let mut slots = Vec::new();
        if !streamed.is_empty() {
            for _ in 0..plan.slots {
                slots.push(Slot { buf: DevBuf::alloc(max_size)?, unit: None, ready: Event::new()?, free: Event::new()?, released: true, patched: false });
            }
        }
        let (want, want_rx) = mpsc::channel::<(usize, u64)>();
        let (done_tx, done) = mpsc::channel::<Staged>();
        let staging = Arc::new(Staging::new());
        let images: Arc<Vec<RwLock<Option<Image>>>> = Arc::new((0..n).map(|_| RwLock::new(None)).collect());
        let want_rx = Arc::new(Mutex::new(want_rx));
        let keep = Arc::new(AtomicBool::new(false));
        let streams: Arc<Vec<AtomicBool>> = Arc::new((0..n).map(|_| AtomicBool::new(false)).collect());
        let mut readers = Vec::new();
        // one reader: more of them read no faster from a drive, and leave it less room for anyone else
        let _ = threads;
        for _ in 0..1 {
            let (want_rx, staging, done_tx, st, layouts, images, keep, streams) =
                (want_rx.clone(), staging.clone(), done_tx.clone(), st.clone(), layouts.clone(), images.clone(), keep.clone(), streams.clone());
            readers.push(std::thread::spawn(move || loop {
                crate::st::read_in_background();
                let Ok((unit, generation)) = want_rx.lock().unwrap().recv() else { break };
                if unit == STOP {
                    break;
                }
                // a streamed unit goes to VRAM from the file's mapping when it can: that takes no second copy of it in RAM
                // and no staging buffer, and leaves the file cache holding it when the process ends
                let mut mapped = matches!(&*images[unit].read().unwrap(), Some(Image::Mapped { .. }));
                let size = layouts[unit].size;
                if !mapped && pinned_remaining().is_none() && images[unit].read().unwrap().is_none() && !keep.load(Ordering::Relaxed) && streams[unit].load(Ordering::Relaxed)
                    && available_ram().is_some_and(|a| a >= size as u64 + KEEP_RAM_FREE)
                {
                    match layouts[unit].map(&st) {
                        Ok(Some(img)) => {
                            img.read_in();
                            let mut held = images[unit].write().unwrap();
                            if held.is_none() {
                                *held = Some(img);
                                mapped = true;
                            }
                        }
                        Ok(None) => {}
                        Err(e) => {
                            if done_tx.send((unit, generation, Err(e))).is_err() {
                                break;
                            }
                            continue;
                        }
                    }
                }
                if mapped {
                    if staging.current(generation) && done_tx.send((unit, generation, Ok(None))).is_err() {
                        break;
                    }
                    continue;
                }
                let Some((buf, event)) = staging.take(generation) else { continue };
                let r = (|| -> Result<Option<PinnedBuf>> {
                    if let Some(e) = event {
                        e.sync()?;
                    }
                    let mut buf = match buf {
                        Some(b) => b,
                        None => PinnedBuf::alloc(max_size)?,
                    };
                    let mut held = images[unit].write().unwrap();
                    match held.as_mut().map(|img| img.bytes()) {
                        Some(Some(b)) => buf.as_mut_slice()[..size].copy_from_slice(&b[..size]),
                        Some(None) => layouts[unit].pack(&st, &mut buf.as_mut_slice()[..size])?,
                        None => {
                            layouts[unit].pack(&st, &mut buf.as_mut_slice()[..size])?;
                            // a streamed unit is only worth holding pinned: from pageable memory it would pass through here again
                            let cache = keep.load(Ordering::Relaxed);
                            let img = if cache && pinned_remaining().is_none() {
                                Some(Image::new(size))
                            } else if cache || (streams[unit].load(Ordering::Relaxed)
                                && available_ram().is_some_and(|a| a >= size as u64 + KEEP_RAM_FREE))
                            {
                                PinnedBuf::try_pinned(size).ok().flatten().map(Image::Pinned)
                            } else {
                                None
                            };
                            if let Some(mut img) = img {
                                img.bytes().unwrap()[..size].copy_from_slice(&buf.as_mut_slice()[..size]);
                                *held = Some(img);
                                layouts[unit].evict(&st);
                            }
                        }
                    }
                    Ok(Some(buf))
                })();
                // nobody waits for a stale unit, and a parked set wants its memory back
                if r.is_err() || !staging.current(generation) {
                    staging.put((None, None));
                    if r.is_ok() {
                        continue;
                    }
                }
                if done_tx.send((unit, generation, r)).is_err() {
                    break;
                }
            }));
        }
        let total: usize = layouts.iter().map(|l| l.size).sum();
        eprintln!("[{name}] {n} units, {:.2} GB: {} resident, {} streamed via {} slots, read on use", total as f64 / 1e9, plan.resident, streamed.len(), slots.len());
        let lazy = Lazy { st, images, keep, streams, stage_only: false, keep_staged: false, maker: None, want, done, staging, staged: HashMap::new(), asked: HashSet::new(), filled: vec![false; n], generation: 0, readers };
        Ok(WeightSet { name: name.to_string(), layouts, stores, rewritten: vec![false; n], streamed, slot_of: HashMap::new(), next_rank: 0, rr: 0, slots, copy: Stream::new()?, lazy: Some(lazy), comfy, patcher: None, copied_bytes: 0 })
    }

    /// Move a lazy set to `p`, freeing VRAM before taking any. What leaves VRAM is read again on use,
    /// LoRA bakes included. The compute stream must be idle. Keeps everything if `p` is the current plan.
    pub fn replan(&mut self, p: Plan) -> Result<()> {
        if self.comfy.is_some() {
            // a plan to run is ComfyUI's load_models_gpu; a plan to park leaves it to the budget
            if p.resident > 0 || p.slots > 0 {
                return self.prioritize();
            }
            if let Some(l) = self.lazy.as_ref().filter(|l| (l.stage_only || pinned_remaining().is_some()) && l.asked.is_empty()) {
                self.copy.sync()?;
                l.staging.empty();
            }
            return Ok(());
        }
        let n = self.len();
        if self.resident() == p.resident.min(n) && self.slots.len() == p.slots {
            return Ok(());
        }
        self.copy.sync()?;
        for s in &mut self.stores {
            s.dev = None;
        }
        self.slots.clear();
        // streamed units spread between resident ones, so each copy overlaps compute
        let streamed = p.streamed(self.layouts.iter().map(|l| l.size));
        for i in (0..n).filter(|i| streamed.binary_search(i).is_err()) {
            self.stores[i].dev = Some(DevBuf::alloc(self.layouts[i].size)?);
        }
        let max_size = self.layouts.iter().map(|l| l.size).max().unwrap_or(0);
        for _ in 0..p.slots {
            self.slots.push(Slot { buf: DevBuf::alloc(max_size)?, unit: None, ready: Event::new()?, free: Event::new()?, released: true, patched: false });
        }
        self.streamed = streamed;
        if let Some(l) = &mut self.lazy {
            l.filled.iter_mut().for_each(|f| *f = false);
        }
        eprintln!("[{}] {} units in VRAM, {} streamed via {} slots", self.name, self.resident(), self.streamed.len(), self.slots.len());
        self.restart_ring()?;
        if let (true, Some(l)) = (self.stores.iter().all(|s| s.dev.is_none()) && self.slots.is_empty(), &self.lazy) {
            while let Ok((_, _, r)) = l.done.try_recv() {
                if matches!(r, Ok(Some(_))) {
                    l.staging.put((None, None));
                }
            }
            l.staging.empty();
        }
        Ok(())
    }

    /// Take a set that will not run for a while out of the process.
    pub fn evict(&self) {
        if let Some(l) = &self.lazy {
            self.layouts.iter().for_each(|u| u.evict(&l.st));
        }
    }

    /// As [`Self::evict`], for the units held in host memory since a LoRA rewrote them.
    pub fn evict_rewritten(&self) {
        if let Some(l) = &self.lazy {
            self.layouts.iter().zip(&self.rewritten).filter(|(_, r)| **r).for_each(|(u, _)| u.evict(&l.st));
        }
    }

    /// Keep what is read in host memory, so a lazy set that returns needs no second trip to the file.
    pub fn keep_images(&self) {
        if let Some(l) = &self.lazy {
            l.keep.store(true, Ordering::Relaxed);
        }
    }

    /// For a set that runs once per prompt. Its units are held in pinned RAM from their first read, while RAM allows:
    /// the file cache doesn't reliably keep what was read through the mapping, and reading it again costs a trip to
    /// the disk. Under ComfyUI's memory management it is streamed rather than faulted into VRAM while the models
    /// don't fit there together ([`comfy_memory::set_transient`]).
    pub fn once_per_prompt(&self) {
        if let Some(l) = &self.lazy {
            l.streams.iter().for_each(|s| s.store(true, Ordering::Relaxed));
        }
        if let Some(c) = &self.comfy {
            comfy_memory::set_transient(c.id, true);
        }
    }

    /// Keep streamed blocks directly from staging. This avoids a second trip to
    /// the file when the reader got ahead of the VRAM residency decision.
    pub(crate) fn keep_staged_blocks(&mut self) {
        if let Some(l) = &mut self.lazy {
            l.keep_staged = true;
            l.maker.get_or_insert_with(|| {
                let (make, sizes) = mpsc::channel::<usize>();
                let staging = l.staging.clone();
                (make, std::thread::spawn(move || sizes.iter().for_each(|size| staging.make(size))))
            });
        }
    }

    /// A lazy denoiser under a pin limit competes with a lazy prompt encoder for the same buffers.
    pub(crate) fn shares_pin_budget_with(&self, other: &Self) -> bool {
        self.lazy.is_some() && other.lazy.is_some() && pinned_remaining().is_some()
    }

    /// Before encoding, leave the frequently used model's file pages room in RAM.
    /// If both weights won't fit, use only the reader's staging buffers for this pass.
    /// Already cached or rewritten units remain valid.
    pub(crate) fn leave_ram_for(&mut self, repeated: usize) {
        let Some(l) = &mut self.lazy else { return };
        let bytes: usize = self.layouts.iter().map(|u| u.size).sum();
        let needed = (bytes as u64).saturating_add(repeated as u64).saturating_add(KEEP_RAM_FREE);
        let stage_only = repeated > 0 && (pinned_remaining().is_some_and(|free| free < bytes.saturating_add(repeated))
            || available_ram().is_some_and(|free| free < needed));
        if l.stage_only != stage_only {
            l.stage_only = stage_only;
            l.streams.iter().for_each(|s| s.store(!stage_only, Ordering::Relaxed));
            if stage_only {
                eprintln!("[{}] staging one pass to leave RAM for the denoiser", self.name);
            }
        }
    }

    /// Before and after a run that goes through a [`Self::once_per_prompt`] set many times (writing text): while `on`, its
    /// units take VRAM from the models that ran before it. They stay there until another model needs the room.
    pub fn run_often(&mut self, on: bool) -> Result<()> {
        let Some(c) = &self.comfy else { return Ok(()) };
        comfy_memory::set_transient(c.id, !on);
        if on {
            self.prioritize()?;
        }
        Ok(())
    }

    /// True when `unit`'s image can go to VRAM as it is.
    fn has_direct(&self, unit: usize) -> bool {
        self.lazy.as_ref().is_some_and(|l| matches!(&*l.images[unit].read().unwrap(), Some(Image::Pinned(_) | Image::Mapped { .. })))
    }

    /// `unit`'s image as the pieces that go to VRAM as they are, each (offset in the unit, address, bytes).
    fn direct(&self, unit: usize) -> Option<Vec<(usize, usize, usize)>> {
        match &*self.lazy.as_ref()?.images[unit].read().unwrap() {
            Some(Image::Pinned(p)) => Some(vec![(0, p.ptr() as usize, self.layouts[unit].size)]),
            Some(Image::Mapped { parts, .. }) => Some(parts.clone()),
            _ => None,
        }
    }

    /// Copy `unit`'s pieces to `dst` on the copy stream.
    fn copy_direct(&mut self, unit: usize, parts: &[(usize, usize, usize)], dst: *mut c_void) -> Result<Event> {
        for &(off, src, len) in parts {
            // SAFETY: the parts lie in the unit's page-locked mapping, which outlives the copy stream's work on it
            unsafe { memcpy_h2d((dst as *mut u8).add(off).cast(), src as *const u8, len, &self.copy) }?;
        }
        let done = Event::new()?;
        done.record(&self.copy)?;
        self.copied_bytes += self.layouts[unit].size;
        Ok(done)
    }

    /// True when `unit`'s data will have to come from the host.
    fn needs_data(&self, unit: usize) -> bool {
        let Some(l) = &self.lazy else { return false };
        if let Some(c) = &self.comfy {
            return !comfy_memory::holds(c.id, unit);
        }
        if self.stores[unit].dev.is_some() { !l.filled[unit] } else { !self.slot_of.contains_key(&unit) }
    }

    /// Ask the readers for the units after `unit`, as far as the staging buffers go.
    fn read_ahead(&mut self, unit: usize) -> Result<()> {
        let n = self.len();
        let mut ahead = 0;
        // A staged encoder stops at its last layer. Wrapping around would read
        // the start again and keep staging buffers pinned throughout sampling.
        let count = if self.lazy.as_ref().unwrap().stage_only || pinned_remaining().is_some() { n - unit } else { n };
        for j in 0..count {
            let v = (unit + j) % n;
            if ahead == STAGING - 1 {
                break;
            }
            if self.needs_data(v) && !self.has_direct(v) {
                ahead += 1;
                let l = self.lazy.as_mut().unwrap();
                // A skipped or out-of-order layer may still have a ticket. Leave one free
                // for fill() to request the current layer even if all predictions missed.
                if l.asked.len() >= STAGING - 1 {
                    break;
                }
                if l.asked.insert(v) {
                    l.want.send((v, l.generation))?;
                }
            }
        }
        Ok(())
    }

    /// Copy `unit` from its staging buffer to `dst` on the copy stream. Blocks until it is read.
    fn fill(&mut self, unit: usize, dst: *mut c_void) -> Result<Event> {
        let size = self.layouts[unit].size;
        // what the readers were asked for is on its way through staging, whatever became of its image
        let direct = if self.lazy.as_ref().unwrap().asked.contains(&unit) { None } else { self.direct(unit) };
        if let Some(parts) = direct {
            return self.copy_direct(unit, &parts, dst);
        }
        let l = self.lazy.as_mut().unwrap();
        if l.asked.insert(unit) {
            l.want.send((unit, l.generation))?;
        }
        while !l.staged.contains_key(&unit) {
            let (u, generation, r) = l.done.recv()?;
            if generation != l.generation {
                if let Ok(Some(buf)) = r {
                    l.staging.put((Some(buf), None));
                }
                continue;
            }
            match r {
                Ok(buf) => { l.staged.insert(u, buf); }
                Err(e) => {
                    // The reader has returned the ticket. Never wait for this response again.
                    l.reset_requests();
                    return Err(e);
                }
            }
        }
        let buf = l.staged.remove(&unit).unwrap();
        l.asked.remove(&unit);
        let Some(buf) = buf else {
            let parts = self.direct(unit).context("a unit left its mapping while it was read")?;
            return self.copy_direct(unit, &parts, dst);
        };
        // Only the compute thread knows that this unit streamed. Keep its
        // pinned buffer instead of registering the mapping on the second pass.
        // Charge the full staging allocation, including padding, to the RAM budget, and those being made with it.
        let making = l.staging.making.load(Ordering::SeqCst);
        if l.keep_staged && buf.is_pinned() && l.streams[unit].load(Ordering::Relaxed)
            // Leave room to replace this staging buffer before retaining it as a cache.
            && pinned_remaining().is_none_or(|free| free >= (making + 1) * buf.size().next_multiple_of(4096))
            && available_ram().is_some_and(|free| free >= (making + 1) as u64 * buf.size() as u64 + KEEP_RAM_FREE)
            && l.images[unit].read().unwrap().is_none()
        {
            let (src, staged) = (buf.ptr() as usize, buf.size());
            *l.images[unit].write().unwrap() = Some(Image::Pinned(buf));
            self.layouts[unit].evict(&l.st);
            // another buffer, if a unit that nobody asked for yet will need one
            let more = (0..self.len()).any(|v| !self.lazy.as_ref().unwrap().asked.contains(&v) && self.needs_data(v) && !self.has_direct(v));
            let l = self.lazy.as_ref().unwrap();
            match &l.maker {
                Some((make, _)) if more => {
                    l.staging.making.fetch_add(1, Ordering::SeqCst);
                    make.send(staged)?;
                }
                _ => l.staging.put((None, None)),
            }
            return self.copy_direct(unit, &[(0, src, size)], dst);
        }
        // SAFETY: `buf` goes back to the staging pool with the copy's event, so it isn't reused early
        let transfer = (|| {
            let done = Event::new()?;
            unsafe { memcpy_h2d(dst, buf.ptr(), size, &self.copy) }?;
            done.record(&self.copy)?;
            Ok((Event::new_like(&done, &self.copy)?, done))
        })();
        let (reuse, done) = match transfer {
            Ok(events) => events,
            Err(e) => {
                let _ = self.copy.sync();
                l.staging.put((None, None));
                return Err(e);
            }
        };
        l.staging.put((Some(buf), Some(reuse)));
        self.copied_bytes += size;
        Ok(done)
    }

    pub fn len(&self) -> usize {
        self.layouts.len()
    }

    /// Number of units held in VRAM.
    pub fn resident(&self) -> usize {
        if let Some(c) = &self.comfy {
            return comfy_memory::resident(c.id).0;
        }
        self.stores.iter().filter(|s| s.dev.is_some()).count()
    }

    /// VRAM held by this set (resident units + streaming slots).
    pub fn vram_bytes(&self) -> usize {
        if let Some(c) = &self.comfy {
            return comfy_memory::resident(c.id).1;
        }
        let res: usize = self.stores.iter().filter_map(|s| s.dev.as_ref()).map(|d| d.size()).sum();
        res + self.slots.iter().map(|s| s.buf.size()).sum::<usize>()
    }

    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Move the residency boundary to `r` units (the first `r` in VRAM, the rest streamed through
    /// `nslots` ring slots). Frees VRAM before allocating it. The compute stream must be idle.
    pub fn set_resident(&mut self, r: usize, nslots: usize, st: &SafeTensors) -> Result<()> {
        if self.comfy.is_some() {
            return Ok(());
        }
        let t0 = Instant::now();
        let n = self.len();
        let r = r.min(n);
        if self.lazy.is_some() {
            // no host copies to move units with: they are read again
            return self.replan(Plan { resident: r, slots: if r < n { nslots.min(n - r).max(1) } else { 0 } });
        }
        let before = self.resident();
        self.copy.sync()?;
        // demote: make sure a host copy exists, then release the VRAM
        for i in r..n {
            if self.stores[i].dev.is_some() {
                if self.stores[i].host.is_none() {
                    let mut b = PinnedBuf::alloc(self.layouts[i].size)?;
                    if self.rewritten[i] {
                        self.stores[i].dev.as_ref().unwrap().download(0, b.as_mut_slice(), &self.copy)?;
                    } else {
                        self.layouts[i].pack(st, b.as_mut_slice())?;
                    }
                    self.stores[i].host = Some(b);
                }
                self.stores[i].dev = None;
            }
        }
        let want_slots = if r < n { nslots.min(n - r).max(1) } else { 0 };
        if self.slots.len() > want_slots {
            self.slots.clear();
        }
        // promote from the pinned copy
        for i in 0..r {
            if self.stores[i].dev.is_none() {
                let d = DevBuf::alloc(self.layouts[i].size)?;
                let h = self.stores[i].host.as_ref().unwrap();
                d.upload_pinned(0, h, 0, h.size(), &self.copy)?;
                self.copied_bytes += h.size();
                self.stores[i].dev = Some(d);
            }
        }
        self.copy.sync()?;
        let max_size = self.layouts.iter().map(|l| l.size).max().unwrap_or(0);
        while self.slots.len() < want_slots {
            self.slots.push(Slot { buf: DevBuf::alloc(max_size)?, unit: None, ready: Event::new()?, free: Event::new()?, released: true, patched: false });
        }
        self.streamed = (r..n).collect();
        self.restart_ring()?;
        if before != r {
            eprintln!("[{}] residency {before} -> {r} units in VRAM ({} streamed via {} slots) in {:.0} ms",
                self.name, n - r, self.slots.len(), t0.elapsed().as_secs_f64() * 1e3);
        }
        Ok(())
    }

    /// Forget what the ring holds. Compute and copy streams must be idle.
    pub fn restart_ring(&mut self) -> Result<()> {
        if let Some(l) = &mut self.lazy {
            l.reset_requests();
        }
        self.slot_of.clear();
        for s in &mut self.slots {
            s.unit = None;
            s.released = true;
        }
        self.rr = 0;
        self.next_rank = 0;
        self.prefetch_initial()
    }

    /// The next unit wanted is `unit`, not the one after the last: a model that runs some of its blocks again as a group
    /// (Refrain) goes back to the first of them. Only the legacy ring reads ahead in a fixed order.
    pub fn seek(&mut self, unit: usize) -> Result<()> {
        if self.comfy.is_some() || self.streamed.len() <= self.slots.len() {
            return Ok(());
        }
        // What compute has used was released with an event the next copy into that slot waits for. The rest was only
        // read ahead, on the copy stream itself.
        self.slot_of.clear();
        for s in &mut self.slots {
            s.unit = None;
            s.released = true;
        }
        // `unit` itself may be resident: read on from the first streamed one after it
        self.next_rank = self.streamed.iter().position(|&u| u >= unit).unwrap_or(0);
        self.prefetch_initial()
    }

    /// Wait for the copies in flight, so units can be rewritten.
    pub fn quiesce(&self) -> Result<()> {
        self.copy.sync()
    }

    /// `unit`'s bytes in RAM, and whether they were ever rewritten. A lazy set packs its image from the file now if it
    /// has none, as [`Self::write`] would on the unit's first change. None for a unit with no copy in RAM.
    pub fn unit_image(&mut self, unit: usize) -> Result<Option<(*const u8, bool)>> {
        let rewritten = self.rewritten[unit];
        if let Some(l) = &self.lazy {
            // a patch couldn't be taken back out of a weight that is converted on every read: refuse it before it is made
            for (name, _) in self.layouts[unit].tensors(&l.st)?.iter().filter(|(n, _)| l.st.is_made(n)) {
                l.st.bytes(name)?;
            }
            let mut image = l.images[unit].write().unwrap();
            if !matches!(&*image, Some(Image::Pinned(_) | Image::Plain(_))) {
                let mut b = Image::new(self.layouts[unit].size);
                self.layouts[unit].pack_parallel(&l.st, &mut b.bytes().unwrap()[..self.layouts[unit].size])?;
                *image = Some(b);
            }
            return Ok(image.as_mut().unwrap().bytes().map(|b| (b.as_ptr() as *const u8, rewritten)));
        }
        Ok(self.stores[unit].host.as_ref().map(|h| (h.ptr() as *const u8, rewritten)))
    }

    /// Have `patcher` change units as they get to VRAM, in place of the one before it. `changed` are the units whose result
    /// differs from what it was, whose copies in VRAM are let go. The compute and copy streams must be idle; call
    /// [`Self::restart_ring`] when done.
    pub(crate) fn set_patcher(&mut self, patcher: Option<Box<dyn Patcher>>, changed: &[usize]) -> Result<()> {
        anyhow::ensure!(self.lazy.is_some(), "{}: only a set that is read on use is patched on use", self.name);
        self.patcher = patcher;
        for &unit in changed {
            if let Some(c) = &self.comfy {
                comfy_memory::mark_stale(c.id, unit)?;
            }
            self.lazy.as_mut().unwrap().filled[unit] = false;
        }
        Ok(())
    }

    /// Whether `unit` is changed on its way to VRAM, by [`Self::set_patcher`]'s.
    pub(crate) fn is_patched_on_use(&self, unit: usize) -> bool {
        self.patcher.as_ref().is_some_and(|p| p.changes(unit))
    }

    /// The VRAM that changing units on their way takes, beside the activations.
    pub(crate) fn patch_scratch(&self) -> usize {
        self.patcher.as_ref().map_or(0, |p| p.scratch())
    }

    /// `unit` has been copied to `base`, which `compute` already waits for.
    fn patch_arrived(&self, unit: usize, base: *mut c_void, compute: &Stream) -> Result<()> {
        match &self.patcher {
            Some(p) if p.changes(unit) => p.patch(unit, base, compute),
            _ => Ok(()),
        }
    }

    /// Whether `unit` has tensors that are converted each time they are read, which can't be rewritten in RAM and restored.
    pub(crate) fn is_converted_on_read(&self, unit: usize) -> Result<bool> {
        let Some(l) = &self.lazy else { return Ok(false) };
        Ok(self.layouts[unit].tensors(&l.st)?.iter().any(|(n, _)| l.st.is_made(n)))
    }

    /// RAM that rewriting part of `unit` takes: its whole image, where a lazy set has none of its own yet.
    pub(crate) fn bytes_to_rewrite(&self, unit: usize) -> usize {
        match &self.lazy {
            Some(l) if !matches!(&*l.images[unit].read().unwrap(), Some(Image::Pinned(_) | Image::Plain(_))) => self.layouts[unit].size,
            _ => 0,
        }
    }

    /// Copy `len` bytes of `src` over every copy of `unit`. Call [`Self::restart_ring`] when done.
    fn write(&mut self, unit: usize, off: usize, src: &DevBuf, len: usize, st: &Stream) -> Result<()> {
        self.rewritten[unit] = true;
        if let Some(c) = &self.comfy {
            comfy_memory::write(c.id, unit, off, src, len, st)?;
        }
        if let Some(l) = &self.lazy {
            let mut image = l.images[unit].write().unwrap();
            // a rewritten unit is no longer what the file holds
            if !matches!(&*image, Some(Image::Pinned(_) | Image::Plain(_))) {
                let mut b = Image::new(self.layouts[unit].size);
                self.layouts[unit].pack_parallel(&l.st, &mut b.bytes().unwrap()[..self.layouts[unit].size])?;
                *image = Some(b);
            }
            src.download(0, &mut image.as_mut().unwrap().bytes().unwrap()[off..off + len], st)?;
            if let (Some(d), true) = (&self.stores[unit].dev, l.filled[unit]) {
                memcpy_d2d(d.at(off), src.ptr(), len, st)?;
            }
            return Ok(());
        }
        let store = &mut self.stores[unit];
        if let Some(d) = &store.dev {
            memcpy_d2d(d.at(off), src.ptr(), len, st)?;
        }
        if let Some(h) = &mut store.host {
            src.download(0, &mut h.as_mut_slice()[off..off + len], st)?;
        }
        Ok(())
    }

    /// Copy the next streamed unit (cyclic execution order) into the next ring slot, if that
    /// slot has been released. Returns false when the ring is full.
    fn issue_next(&mut self) -> Result<bool> {
        let ns = self.slots.len();
        if ns == 0 || self.streamed.is_empty() {
            bail!("{}: streaming requires a running weight set with a slot and a streamed unit", self.name);
        }
        let si = self.rr;
        if !self.slots[si].released {
            return Ok(false);
        }
        let unit = self.streamed[self.next_rank];
        // the slot's previous occupant must be finished on the compute stream
        self.copy.wait(&self.slots[si].free)?;
        if let Some(l) = &self.lazy {
            l.streams[unit].store(!l.stage_only, Ordering::Relaxed);
            let dst = self.slots[si].buf.ptr();
            self.fill(unit, dst)?;
        } else {
            let h = self.stores[unit].host.as_ref().expect("streamed unit without host copy");
            self.slots[si].buf.upload_pinned(0, h, 0, h.size(), &self.copy)?;
            self.copied_bytes += h.size();
        }
        let slot = &mut self.slots[si];
        slot.ready.record(&self.copy)?;
        if let Some(old) = slot.unit.replace(unit) {
            self.slot_of.remove(&old);
        }
        slot.released = false;
        slot.patched = false;
        self.slot_of.insert(unit, si);
        self.rr = (self.rr + 1) % ns;
        self.next_rank = (self.next_rank + 1) % self.streamed.len();
        Ok(true)
    }

    fn prefetch_initial(&mut self) -> Result<()> {
        if self.lazy.is_some() {
            return Ok(());
        }
        while !self.slots.is_empty() && self.issue_next()? {
            if self.slot_of.len() == self.streamed.len() {
                break;
            }
        }
        Ok(())
    }

    /// Device base pointer of `unit`, making `compute` wait for its copy if it is streamed.
    pub fn acquire(&mut self, unit: usize, compute: &Stream) -> Result<*mut c_void> {
        if self.comfy.is_some() {
            return self.comfy_acquire(unit, compute);
        }
        if self.lazy.is_some() {
            self.read_ahead(unit)?;
            if self.stores[unit].dev.is_some() && self.needs_data(unit) {
                let dst = self.stores[unit].dev.as_ref().unwrap().ptr();
                let done = self.fill(unit, dst)?;
                compute.wait(&done)?;
                self.patch_arrived(unit, dst, compute)?;
                self.lazy.as_mut().unwrap().filled[unit] = true;
            }
        }
        if let Some(d) = &self.stores[unit].dev {
            return Ok(d.ptr());
        }
        while !self.slot_of.contains_key(&unit) {
            if !self.issue_next()? {
                bail!("{}: unit {unit} requested out of order while all slots are busy", self.name);
            }
        }
        let si = self.slot_of[&unit];
        compute.wait(&self.slots[si].ready)?;
        let base = self.slots[si].buf.ptr();
        if !self.slots[si].patched {
            if let Err(e) = self.patch_arrived(unit, base, compute) {
                // part of it may be changed already, so it is copied again before the next try
                self.slot_of.remove(&unit);
                let slot = &mut self.slots[si];
                slot.free.record(compute)?;
                (slot.unit, slot.released) = (None, true);
                return Err(e);
            }
            self.slots[si].patched = true;
        }
        Ok(base)
    }

    /// Mark `unit` finished on `compute`; freed slots are refilled with upcoming units.
    pub fn release(&mut self, unit: usize, compute: &Stream) -> Result<()> {
        if let Some(c) = &mut self.comfy {
            if let Some(&h) = c.held.get(&unit) {
                c.drop_hold(unit, h, Some(compute))?;
                c.held.remove(&unit);
            }
            return Ok(());
        }
        if let Some(&si) = self.slot_of.get(&unit) {
            self.slots[si].free.record(compute)?;
            self.slots[si].released = true;
            if self.streamed.len() > self.slots.len() {
                if self.lazy.is_none() {
                    while self.issue_next()? {}
                }
            }
        }
        Ok(())
    }

    /// The model is loaded for a node, as ComfyUI's `load_models_gpu`: top priority, and every unit may come back into
    /// VRAM. Anything still held from a failed run is let go. Does nothing under `--legacy-offload`.
    pub fn prioritize(&mut self) -> Result<()> {
        let Some(c) = &mut self.comfy else { return Ok(()) };
        // Keep failed and unvisited holds visible for the next cleanup attempt.
        while let Some((&u, &h)) = c.held.iter().next() {
            c.drop_hold(u, h, None)?;
            c.held.remove(&u);
        }
        comfy_memory::prioritize(c.id)
    }

    /// Copy `unit` from the host to `dst` on the copy stream; returns the copy's event.
    fn copy_unit(&mut self, unit: usize, dst: *mut c_void) -> Result<Event> {
        if self.lazy.is_some() {
            return self.fill(unit, dst);
        }
        let size = self.layouts[unit].size;
        let h = self.stores[unit].host.as_ref().context("streamed unit without host copy")?;
        // SAFETY: the store's host copy lives as long as the store
        unsafe { memcpy_h2d(dst, h.ptr(), size, &self.copy) }?;
        let done = Event::new()?;
        done.record(&self.copy)?;
        self.copied_bytes += size;
        Ok(done)
    }

    /// `acquire` under ComfyUI's policy: fault the unit into VRAM, else copy it into a cast buffer.
    fn comfy_acquire(&mut self, unit: usize, compute: &Stream) -> Result<*mut c_void> {
        let id = self.comfy.as_ref().unwrap().id;
        comfy_memory::ensure_active(id)?;
        if self.lazy.is_some() {
            self.read_ahead(unit)?;
        }
        let (ptr, hold, valid) = match comfy_memory::fault(id, unit)? {
            Some((ptr, valid)) => (ptr, None, valid),
            None => {
                if let Some(l) = &self.lazy {
                    l.streams[unit].store(!l.stage_only, Ordering::Relaxed);
                }
                let (idx, ptr) = comfy_memory::cast_take(self.layouts[unit].size, &self.copy)?;
                (ptr, Some(idx), false)
            }
        };
        let mut reservation = Reservation { id, unit, cast: hold, committed: false };
        if !valid {
            let done = self.copy_unit(unit, ptr)?;
            compute.wait(&done)?;
            self.patch_arrived(unit, ptr, compute)?;
            if hold.is_none() {
                comfy_memory::mark_valid(id, unit)?;
            }
        }
        let c = self.comfy.as_mut().unwrap();
        if let Some(&old) = c.held.get(&unit) {
            // acquired again without a release: the earlier use is over on this stream
            c.drop_hold(unit, old, Some(compute))?;
        }
        c.held.insert(unit, hold);
        reservation.committed = true;
        Ok(ptr)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_staging_retires_the_request_before_retry() -> Result<()> {
        crate::cuda::init(0)?;
        let path = std::env::temp_dir().join(format!("offload_error_{}.bin", std::process::id()));
        std::fs::write(&path, [2u64.to_le_bytes().as_slice(), b"{}"].concat())?;
        let file = Arc::new(SafeTensors::open(&path)?);
        let mut layout = Layout::new();
        layout.push("test", Src::Raw(vec!["missing".into()]), 16)?;
        let mut weights = WeightSet::lazy("test", file, vec![layout], Plan { resident: 0, slots: 0 }, 1)?;
        let out = DevBuf::alloc(16)?;
        for generation in 1..=2 {
            let error = weights.fill(0, out.ptr()).err().expect("missing tensor was packed");
            assert!(format!("{error:#}").contains("missing tensor"));
            let lazy = weights.lazy.as_ref().unwrap();
            assert_eq!(lazy.generation, generation);
            assert!(lazy.asked.is_empty() && lazy.staged.is_empty());
            assert_eq!(lazy.staging.tickets.lock().unwrap().len(), STAGING);
        }
        drop(weights);
        std::fs::remove_file(path)?;
        Ok(())
    }

    #[test]
    fn staged_prompt_and_repeated_blocks_survive_multiple_passes() -> Result<()> {
        crate::cuda::init(0)?;
        let st = Stream::new()?;
        let path = std::env::temp_dir().join(format!("offload_test_{}.safetensors", std::process::id()));
        std::fs::write(&path, [2u64.to_le_bytes().as_slice(), b"{}"].concat())?;
        let file = Arc::new(SafeTensors::open(&path)?);
        let layouts: Vec<_> = (0..9).map(|i| {
            let mut layout = Layout::new();
            layout.bytes("test", vec![i as u8; 256 + 16 * i]);
            layout
        }).collect();
        let out = DevBuf::alloc(512)?;
        for encoder in [true, false] {
            let mut weights = WeightSet::lazy("test", file.clone(), layouts.clone(), Plan { resident: 0, slots: 0 }, 1)?;
            if encoder {
                weights.once_per_prompt();
                weights.leave_ram_for(usize::MAX);
            } else {
                weights.keep_staged_blocks();
            }
            for _ in 0..2 {
                weights.replan(Plan { resident: 0, slots: 2 })?;
                for (i, layout) in layouts.iter().enumerate() {
                    let src = weights.acquire(i, &st)?;
                    memcpy_d2d(out.ptr(), src, layout.size, &st)?;
                    weights.release(i, &st)?;
                    let mut bytes = vec![0; layout.size];
                    out.download(0, &mut bytes, &st)?;
                    assert!(bytes.iter().all(|&b| b == i as u8));
                }
                let lazy = weights.lazy.as_ref().unwrap();
                if !encoder && available_ram().is_some_and(|free| free > KEEP_RAM_FREE + (1 << 30)) {
                    // kept from the first pass on
                    assert!(lazy.images.iter().all(|img| matches!(&*img.read().unwrap(), Some(Image::Pinned(_)))));
                }
                if lazy.stage_only {
                    assert!(lazy.asked.is_empty());
                    assert!(lazy.images.iter().all(|img| img.read().unwrap().is_none()));
                }
            }
            if encoder {
                weights.leave_ram_for(0);
                let lazy = weights.lazy.as_ref().unwrap();
                assert!(!lazy.stage_only);
                assert!(lazy.streams.iter().all(|s| s.load(Ordering::Relaxed)));
            }
            weights.replan(Plan { resident: 0, slots: 0 })?;
            // a parked set holds no staging buffer, one that was still being made included
            let staging = &weights.lazy.as_ref().unwrap().staging;
            let tickets = staging.tickets.lock().unwrap();
            assert!(staging.making.load(Ordering::SeqCst) == 0 && tickets.len() <= STAGING && tickets.iter().all(|t| t.0.is_none()));
        }
        drop(file);
        std::fs::remove_file(path)?;
        Ok(())
    }
}
