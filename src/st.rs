//! Read-only safetensors access over a memory map (files are never copied or modified).

use anyhow::{anyhow, bail, Context, Result};
use half::{bf16, f16};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

#[cfg(windows)]
#[link(name = "kernel32")]
extern "system" {
    fn VirtualUnlock(addr: *const std::ffi::c_void, size: usize) -> i32;
}

#[cfg(windows)]
#[link(name = "ntdll")]
extern "system" {
    fn NtSetInformationThread(thread: isize, class: u32, info: *const std::ffi::c_void, len: u32) -> i32;
    #[cfg(test)]
    fn NtQueryInformationThread(thread: isize, class: u32, info: *mut std::ffi::c_void, len: u32, returned: *mut u32) -> i32;
}

#[cfg(not(windows))]
extern "C" {
    fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
    // glibc has no ioprio_set or ioprio_get to link to: the two are raw syscalls, and the kernel has them on x86 only
    #[cfg(target_arch = "x86_64")]
    fn syscall(num: i64, ...) -> i64;
}

#[cfg(all(not(windows), target_arch = "x86_64"))]
const SYS_IOPRIO_SET: i64 = 251;
#[cfg(all(not(windows), target_arch = "x86_64", test))]
const SYS_IOPRIO_GET: i64 = 252;

/// The calling thread's reads from disk, page faults on a mapping included, wait for everyone else's from now on. A
/// model is tens of gigabytes, and read at normal priority from the drive that holds the pagefile it freezes the
/// desktop until it is in. With nothing else reading, it loads as fast.
pub fn read_in_background() {
    #[cfg(windows)]
    {
        // ThreadIoPriority, IoPriorityVeryLow: what Windows gives its own background work
        const THREAD_IO_PRIORITY: u32 = 22;
        let very_low: u32 = 0;
        // -2 is the calling thread
        unsafe { NtSetInformationThread(-2, THREAD_IO_PRIORITY, (&very_low as *const u32).cast(), 4) };
    }
    #[cfg(not(windows))]
    {
        // Linux: the idle class of the calling thread, 0 (ioprio_set's value is the class above its 13 bits)
        const IOPRIO_WHO_PROCESS: i32 = 1;
        const IOPRIO_CLASS_IDLE: i32 = 3;
        #[cfg(target_arch = "x86_64")]
        unsafe { syscall(SYS_IOPRIO_SET, IOPRIO_WHO_PROCESS, 0i32, IOPRIO_CLASS_IDLE << 13) };
    }
}

/// Take `len` bytes of a file mapping at `ptr` out of this process' working set. They stay in the file cache, and the
/// pages stay unlocked where the OS needs that.
///
/// # Safety
/// `ptr` must point to `len` mapped bytes.
unsafe fn release_pages(ptr: *const std::ffi::c_void, len: usize) {
    #[cfg(windows)]
    // on pages that aren't locked this reports failure and does what we want, as documented
    unsafe { VirtualUnlock(ptr, len) };
    #[cfg(not(windows))]
    // the pages leave the process' page tables and stay in the page cache
    unsafe { madvise(ptr as *mut std::ffi::c_void, len, 4 /* MADV_DONTNEED */) };
}

/// A mapping is page-locked in pieces of this size ([`SafeTensors::pin`]).
const PIN_CHUNK: usize = 64 << 20;

/// Bring `len` mapped bytes at `ptr` into this process from the file, on the calling thread and at its I/O priority.
///
/// # Safety
/// `ptr` must point to `len` readable bytes, such as part of a live mapping.
pub unsafe fn read_in(ptr: *const u8, len: usize) {
    let mut sum = 0u8;
    for o in (0..len).step_by(4096) {
        sum = sum.wrapping_add(unsafe { ptr.add(o).read_volatile() });
    }
    std::hint::black_box(sum);
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dt {
    F64,
    F32,
    F16,
    BF16,
    I8,
    /// float8_e4m3fn
    F8,
    /// float8_e5m2
    F8E5,
    /// float8_e8m0fnu, a bare exponent
    F8E8,
    U8,
    Bool,
    I16,
    I32,
    I64,
}

impl Dt {
    pub fn size(self) -> usize {
        match self {
            Dt::F64 | Dt::I64 => 8,
            Dt::F32 | Dt::I32 => 4,
            Dt::F16 | Dt::BF16 | Dt::I16 => 2,
            Dt::I8 | Dt::U8 | Dt::F8 | Dt::F8E5 | Dt::F8E8 | Dt::Bool => 1,
        }
    }
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub dtype: Dt,
    pub shape: Vec<usize>,
    /// Which of the model's files holds it.
    pub file: usize,
    pub start: usize,
    pub len: usize,
}

fn storage_bytes(shape: &[usize], dtype: Dt) -> Result<usize> {
    shape.iter().try_fold(dtype.size(), |size, &dim| size.checked_mul(dim))
        .with_context(|| format!("tensor size overflow for {dtype:?} {shape:?}"))
}

impl TensorInfo {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

#[derive(Default)]
pub struct SafeTensors {
    mmaps: Vec<Arc<memmap2::Mmap>>,
    pub tensors: HashMap<String, TensorInfo>,
    /// The `__metadata__` strings of the files, merged.
    pub metadata: HashMap<String, String>,
    /// Each layer's quantization, where the metadata holds it in place of `comfy_quant` tensors ([`crate::formats`]).
    pub quant: HashMap<String, serde_json::Value>,
    /// The pieces of each mapping page-locked for the device, as (file, piece).
    pinned: Mutex<HashSet<(usize, usize)>>,
    /// The mappings [`SafeTensors::add_memory`] made, which no file backs: letting go of their pages loses them on Linux.
    in_memory: HashSet<usize>,
    /// The tensors that are converted each time they are read ([`crate::formats::int8_within`]).
    made: HashMap<String, crate::formats::Made>,
}

impl Drop for SafeTensors {
    fn drop(&mut self) {
        let held = self.pinned.get_mut().unwrap_or_else(|e| e.into_inner());
        if held.is_empty() {
            return;
        }
        // copies from the mapping must be over before its pages are let go
        let _ = crate::cuda::device_sync();
        for (file, piece) in held.drain() {
            crate::cuda::host_unregister(unsafe { self.mmaps[file].as_ptr().add(piece * PIN_CHUNK) });
        }
    }
}

/// The stem, digits and shard count of a shard's file name, `stem-00001-of-00002.safetensors`.
fn shard_name(name: &str) -> Option<(&str, usize, usize)> {
    let rest = name.strip_suffix(".safetensors")?;
    let (head, count) = rest.rsplit_once("-of-")?;
    let (stem, index) = head.rsplit_once('-')?;
    if index.len() != count.len() || !index.bytes().all(|b| b.is_ascii_digit()) || !count.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let width = count.len();
    let count = count.parse().ok()?;
    let index: usize = index.parse().ok()?;
    (1..=count).contains(&index).then_some((stem, width, count))
}

/// The first shard of the model `path` is a shard of (`name-00001-of-00002.safetensors`), or `path` itself.
pub fn first_shard(path: &Path) -> PathBuf {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    match shard_name(name) {
        Some((stem, width, count)) => path.with_file_name(format!("{stem}-{:0width$}-of-{count:0width$}.safetensors", 1)),
        None => path.to_path_buf(),
    }
}

/// The length of a safetensors file's header, from the file's first 8 bytes and its size. A file that can't hold it, or a
/// header past safetensors' own limit, is an error, so nothing allocates or reads by a damaged length.
pub fn header_len(first: [u8; 8], file_len: u64) -> Result<usize> {
    const MAX: u64 = 100_000_000;
    let n = u64::from_le_bytes(first);
    if first.starts_with(b"PK\x03\x04") || first[0] == 0x80 && first[1] <= 5 && n > MAX {
        bail!("a PyTorch pickle file (.ckpt, .pt, .pth or .bin), which this backend doesn't read, as one can run code: use the model's \
            .safetensors file, or convert it");
    }
    if first.starts_with(b"GGUF") {
        bail!("a GGUF file, which this backend doesn't read: use a .safetensors file");
    }
    if file_len < 8 || n > MAX || n > file_len - 8 {
        bail!("a header of {n} bytes in a file of {file_len}: damaged, or not a safetensors file");
    }
    Ok(n as usize)
}

/// The detector and the loader must see the same keys. Decoding straight to a
/// JSON object silently replaces the first definition of a repeated tensor.
pub fn parse_header(bytes: &[u8]) -> Result<serde_json::Map<String, serde_json::Value>> {
    use serde::de::{Deserializer, Error, MapAccess, Visitor};

    struct Header;
    impl<'de> Visitor<'de> for Header {
        type Value = serde_json::Map<String, serde_json::Value>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a safetensors header object")
        }

        fn visit_map<A: MapAccess<'de>>(self, mut entries: A) -> std::result::Result<Self::Value, A::Error> {
            let mut header = serde_json::Map::new();
            while let Some(name) = entries.next_key::<String>()? {
                if header.contains_key(&name) {
                    return Err(A::Error::custom(format!("duplicate safetensors key {name}")));
                }
                header.insert(name, entries.next_value()?);
            }
            Ok(header)
        }
    }

    let mut decoder = serde_json::Deserializer::from_slice(bytes);
    let header = decoder.deserialize_map(Header)?;
    decoder.end()?;
    Ok(header)
}

impl SafeTensors {
    /// Keep reading the same mappings after a capped loader returns. No checkpoint bytes are
    /// copied. Under a pin limit neither view registers file pages, so no registrations are shared.
    pub(crate) fn streaming_view(&self) -> Self {
        debug_assert!(crate::cuda::pinned_remaining().is_some());
        self.overlaid()
    }

    /// The same mappings under a list of tensors of its own, for [`Self::add_memory`] to replace some: no tensor is copied.
    pub(crate) fn overlaid(&self) -> Self {
        Self { mmaps: self.mmaps.clone(), tensors: self.tensors.clone(), metadata: self.metadata.clone(), quant: self.quant.clone(),
            pinned: Default::default(), in_memory: self.in_memory.clone(), made: self.made.clone() }
    }

    /// One safetensors file.
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
        Self::from_file(&file).with_context(|| format!("reading {}", path.display()))
    }

    /// Map the same open file whose metadata the caller checked, even if its
    /// path has since been replaced. The file cursor does not move.
    pub fn from_file(file: &File) -> Result<Self> {
        let mut st = Self::default();
        st.add_file(file)?;
        crate::formats::canonical(&mut st);
        Ok(st)
    }

    /// A model's safetensors files: `path`, and when it is one shard of several (`name-00001-of-00002.safetensors`),
    /// every other shard beside it.
    pub fn open_shards(path: &Path) -> Result<Self> {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        let Some((stem, width, count)) = shard_name(name) else { return Self::open(path) };
        let mut st = Self::default();
        for i in 1..=count {
            let p = path.with_file_name(format!("{stem}-{i:0width$}-of-{count:0width$}.safetensors"));
            let file = File::open(&p).with_context(|| format!("opening {}", p.display()))?;
            st.add_file(&file).with_context(|| format!("reading {}", p.display()))?;
        }
        crate::formats::canonical(&mut st);
        Ok(st)
    }

    fn add_file(&mut self, file: &File) -> Result<()> {
        let mmap = unsafe { memmap2::Mmap::map(file)? };
        let fi = self.mmaps.len();
        let first = mmap.first_chunk::<8>().context("too short for a safetensors file")?;
        let n = header_len(*first, mmap.len() as u64)?;
        let header = parse_header(&mmap[8..8 + n])?;
        let base = 8 + n;
        for (k, v) in header {
            if k == "__metadata__" {
                for (mk, mv) in v.as_object().into_iter().flatten() {
                    if let Some(s) = mv.as_str() {
                        self.metadata.insert(mk.clone(), s.to_string());
                    }
                }
                continue;
            }
            let dtype = match v["dtype"].as_str().unwrap_or("") {
                "F64" => Dt::F64,
                "F32" => Dt::F32,
                "F16" => Dt::F16,
                "BF16" => Dt::BF16,
                "I8" => Dt::I8,
                "U8" => Dt::U8,
                "F8_E4M3" => Dt::F8,
                "F8_E5M2" => Dt::F8E5,
                "F8_E8M0" => Dt::F8E8,
                "BOOL" => Dt::Bool,
                "I16" => Dt::I16,
                "I32" => Dt::I32,
                "I64" => Dt::I64,
                d => bail!("unsupported dtype {d} for {k}"),
            };
            let list = |key: &str| -> Option<Vec<usize>> { v[key].as_array()?.iter().map(|x| Some(x.as_u64()? as usize)).collect() };
            let shape = list("shape").with_context(|| format!("no shape for {k}"))?;
            let Some(&[a, b]) = list("data_offsets").as_deref() else { bail!("no data offsets for {k}") };
            if a > b {
                bail!("data offsets {a} to {b} for {k}");
            }
            if b > mmap.len() - base {
                bail!("{k} ends {} bytes past the end of the file, which is cut short (an unfinished download?)", b - (mmap.len() - base));
            }
            let expected = storage_bytes(&shape, dtype).with_context(|| format!("tensor {k}"))?;
            if b - a != expected {
                bail!("{k}: {dtype:?} {shape:?} needs {expected} bytes, found {}", b - a);
            }
            if let Some(previous) = self.tensors.get(&k) {
                bail!("duplicate tensor {k} in shards {} and {}", previous.file + 1, fi + 1);
            }
            self.tensors.insert(k, TensorInfo { dtype, shape, file: fi, start: base + a, len: b - a });
        }
        self.mmaps.push(Arc::new(mmap));
        Ok(())
    }

    /// Name rows `first..first + rows` of `name` (along its first axis) as the tensor `as_name`, without copying.
    pub fn alias_rows(&mut self, name: &str, as_name: &str, first: usize, rows: usize) -> Result<()> {
        self.bytes(name)?;
        let i = self.info(name)?.clone();
        let count = i.shape.first().copied().filter(|&d| d != 0).with_context(|| format!("{name}: no rows"))?;
        if first > count || rows > count - first {
            bail!("{name}: {rows} rows from {first} of {count}");
        }
        let row = i.len / count;
        let mut shape = i.shape.clone();
        shape[0] = rows;
        self.tensors.insert(as_name.to_string(), TensorInfo { shape, start: i.start + first * row, len: rows * row, ..i });
        Ok(())
    }

    /// Add tensors held in RAM rather than in a file, each `(name, dtype, shape)`, replacing any of the same name once
    /// all are filled. `fill` writes each one's bytes in order and still sees the tensors it replaces.
    pub fn add_memory(&mut self, tensors: Vec<(String, Dt, Vec<usize>)>, mut fill: impl FnMut(&Self, &str, &mut [u8]) -> Result<()>)
        -> Result<()> {
        let mut infos = Vec::with_capacity(tensors.len());
        let mut end = 0usize;
        for (name, dtype, shape) in tensors {
            let start = end.checked_next_multiple_of(256).context("tensor alignment overflow")?;
            let len = storage_bytes(&shape, dtype)?;
            end = start.checked_add(len).context("tensor storage overflow")?;
            infos.push((name, TensorInfo { dtype, shape, file: self.mmaps.len(), start, len }));
        }
        let mut m = memmap2::MmapMut::map_anon(end.max(1))?;
        for (name, i) in &infos {
            fill(self, name, &mut m[i.start..i.start + i.len])?;
        }
        self.in_memory.insert(self.mmaps.len());
        self.mmaps.push(Arc::new(m.make_read_only()?));
        for (name, _) in &infos {
            self.made.remove(name);
        }
        self.tensors.extend(infos);
        Ok(())
    }

    /// Have the tensor `name` be what `made` gives each time it is read, which takes no RAM between two reads.
    pub(crate) fn make(&mut self, name: String, dtype: Dt, shape: Vec<usize>, made: crate::formats::Made) -> Result<()> {
        let len = storage_bytes(&shape, dtype)?;
        // no mapping holds it
        self.tensors.insert(name.clone(), TensorInfo { dtype, shape, file: usize::MAX, start: 0, len });
        self.made.insert(name, made);
        Ok(())
    }

    /// Whether a tensor is converted each time it is read, so that [`Self::bytes`] can't give it.
    pub(crate) fn is_made(&self, name: &str) -> bool {
        self.made.contains_key(name)
    }

    /// A tensor's bytes written to `dst`, converted if it is one of [`Self::make`]'s.
    pub fn read_into(&self, name: &str, dst: &mut [u8]) -> Result<()> {
        let len = self.info(name)?.len;
        if dst.len() != len {
            bail!("{name}: {} bytes for a tensor of {len}", dst.len());
        }
        match self.made.get(name) {
            Some(m) => m.read_into(dst),
            None => {
                dst.copy_from_slice(self.bytes(name)?);
                Ok(())
            }
        }
    }

    pub fn info(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors.get(name).ok_or_else(|| anyhow!("missing tensor {name}"))
    }

    pub fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        let i = self.info(name)?;
        if self.is_made(name) {
            return Err(crate::lora::Unsupported(format!("patching {name}: its model doesn't fit in RAM as int8, so its weights are converted each time \
                they are read. Use an int8 ConvRot file, or a machine with more RAM")).into());
        }
        Ok(&self.mmaps[i.file][i.start..i.start + i.len])
    }

    /// Take a tensor's pages out of this process. They stay in the file cache, so a later read costs
    /// a soft fault per page rather than a disk read: not for tensors read again on every step. Tensors held in RAM
    /// ([`SafeTensors::add_memory`]) stay, except on Windows, which can page them out.
    pub fn evict(&self, name: &str) {
        if let Some(m) = self.made.get(name) {
            return m.evict();
        }
        if let Ok(i) = self.info(name) {
            if cfg!(not(windows)) && self.in_memory.contains(&i.file) {
                return;
            }
            // page-locked pieces are held for the device
            let held = self.pinned.lock().unwrap();
            if i.len == 0 || (i.start / PIN_CHUNK..=(i.start + i.len - 1) / PIN_CHUNK).any(|c| held.contains(&(i.file, c))) {
                return;
            }
            drop(held);
            let m = &self.mmaps[i.file];
            let (start, end) = (i.start & !4095, (i.start + i.len).next_multiple_of(4096).min(m.len()));
            unsafe { release_pages(m[start..end].as_ptr().cast(), end - start) };
        }
    }

    /// Page-lock a tensor's bytes where they are in the mapping, so that copies of them to the device need no page-locked
    /// copy in RAM: the file cache's pages are the only ones. They stay locked until the file is dropped. Returns the
    /// tensor as the runs of bytes to copy, each (address, bytes): a copy can't cross from one locked piece into the
    /// next. None when the driver refuses, which leaves what was locked before as it was.
    pub fn pin(&self, name: &str) -> Option<Vec<(usize, usize)>> {
        let i = self.info(name).ok()?;
        if self.is_made(name) {
            return None;
        }
        if i.len == 0 {
            return Some(Vec::new());
        }
        let m = &self.mmaps[i.file];
        // the last page is mapped whole
        let end = m.len().next_multiple_of(4096);
        let mut held = self.pinned.lock().unwrap();
        for c in i.start / PIN_CHUNK..=(i.start + i.len - 1) / PIN_CHUNK {
            if held.contains(&(i.file, c)) {
                continue;
            }
            let (a, b) = (c * PIN_CHUNK, ((c + 1) * PIN_CHUNK).min(end));
            if crate::cuda::host_register(unsafe { m.as_ptr().add(a) }, b - a, true).is_err() {
                return None;
            }
            held.insert((i.file, c));
        }
        let (mut runs, mut at, end) = (Vec::new(), i.start, i.start + i.len);
        while at < end {
            let stop = ((at / PIN_CHUNK + 1) * PIN_CHUNK).min(end);
            runs.push((m.as_ptr() as usize + at, stop - at));
            at = stop;
        }
        Some(runs)
    }

    /// Tensor as f32 values, first rounded through bf16 when `via_bf16` (ComfyUI keeps the
    /// non-quantized parameters of these models in bf16).
    pub fn f32_vec(&self, name: &str, via_bf16: bool) -> Result<Vec<f32>> {
        let i = self.info(name)?;
        let b = self.bytes(name)?;
        let v: Vec<f32> = match i.dtype {
            Dt::F64 => b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap()) as f32).collect(),
            Dt::F32 => b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect(),
            Dt::F16 => b.chunks_exact(2).map(|c| f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            Dt::BF16 => b.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            d => bail!("{name}: not a float tensor ({d:?})"),
        };
        Ok(if via_bf16 { v.into_iter().map(|x| bf16::from_f32(x).to_f32()).collect() } else { v })
    }

    /// Tensor converted to bf16 little-endian bytes.
    pub fn bf16_bytes(&self, name: &str) -> Result<Vec<u8>> {
        let mut out = vec![0u8; self.packed_len(name, Dt::BF16)?];
        self.bf16_into(name, &mut out)?;
        Ok(out)
    }

    /// [`Self::bf16_bytes`] written straight to `dst`, with no vector of floats in between: whole models load
    /// through here.
    pub fn bf16_into(&self, name: &str, dst: &mut [u8]) -> Result<()> {
        let i = self.info(name)?;
        let b = self.bytes(name)?;
        if dst.len() != storage_bytes(&i.shape, Dt::BF16)? {
            bail!("{name}: {} bytes for {} bf16 values", dst.len(), i.numel());
        }
        match i.dtype {
            Dt::BF16 => dst.copy_from_slice(b),
            Dt::F64 => {
                for (o, c) in dst.chunks_exact_mut(2).zip(b.chunks_exact(8)) {
                    o.copy_from_slice(&bf16::from_f32(f64::from_le_bytes(c.try_into().unwrap()) as f32).to_le_bytes());
                }
            }
            Dt::F32 => {
                for (o, c) in dst.chunks_exact_mut(2).zip(b.chunks_exact(4)) {
                    o.copy_from_slice(&bf16::from_f32(f32::from_le_bytes([c[0], c[1], c[2], c[3]])).to_le_bytes());
                }
            }
            Dt::F16 => {
                for (o, c) in dst.chunks_exact_mut(2).zip(b.chunks_exact(2)) {
                    o.copy_from_slice(&bf16::from_f32(f16::from_le_bytes([c[0], c[1]]).to_f32()).to_le_bytes());
                }
            }
            d => bail!("{name}: not a float tensor ({d:?})"),
        }
        Ok(())
    }

    /// Byte length of a tensor once packed in `dt`.
    pub fn packed_len(&self, name: &str, dt: Dt) -> Result<usize> {
        storage_bytes(&self.info(name)?.shape, dt)
    }
}

pub fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; v.len() * 4];
    for (o, x) in out.chunks_exact_mut(4).zip(v) {
        o.copy_from_slice(&x.to_le_bytes());
    }
    out
}

/// `v` rounded to bf16, as little-endian bytes for an upload.
pub fn bf16_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; v.len() * 2];
    for (o, x) in out.chunks_exact_mut(2).zip(v) {
        o.copy_from_slice(&bf16::from_f32(*x).to_le_bytes());
    }
    out
}

/// `v` rounded to f16, as little-endian bytes for an upload.
pub fn f16_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; v.len() * 2];
    for (o, x) in out.chunks_exact_mut(2).zip(v) {
        o.copy_from_slice(&f16::from_f32(*x).to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shards_name_their_first() {
        let first = |p: &str| first_shard(Path::new(p)).to_string_lossy().replace('\\', "/");
        assert_eq!(first("m/Beers/model-00002-of-00002.safetensors"), "m/Beers/model-00001-of-00002.safetensors");
        assert_eq!(first("m/x-003-of-120.safetensors"), "m/x-001-of-120.safetensors");
        assert_eq!(first("m/model.safetensors"), "m/model.safetensors");
        assert_eq!(first("m/v2-of-3.safetensors"), "m/v2-of-3.safetensors");
        for invalid in ["m/x-00-of-03.safetensors", "m/x-03-of-02.safetensors", "m/x-00-of-00.safetensors"] {
            assert_eq!(first(invalid), invalid);
        }
    }

    /// The error of opening a file of these bytes.
    fn refusal(test: &str, bytes: &[u8]) -> String {
        let path = std::env::temp_dir().join(format!("st_{test}_{}.safetensors", std::process::id()));
        std::fs::write(&path, bytes).unwrap();
        let e = SafeTensors::open(&path).err().map(|e| format!("{e:#}"));
        std::fs::remove_file(&path).unwrap();
        e.unwrap_or_else(|| panic!("{test} opened"))
    }

    /// A file with one tensor `x` of this header entry, and `data` bytes after the header.
    fn file(entry: &str, data: usize) -> Vec<u8> {
        let h = format!(r#"{{"x": {entry}}}"#);
        [(h.len() as u64).to_le_bytes().as_slice(), h.as_bytes(), &vec![0; data]].concat()
    }

    #[test]
    fn duplicate_keys_and_trailing_data_are_errors() {
        let err = parse_header(br#"{"x": {}, "\u0078": {}}"#).unwrap_err();
        assert!(err.to_string().contains("duplicate safetensors key x"));
        assert!(parse_header(br#"{"x": {}}{}"#).is_err());
        assert!(parse_header(b"[]").is_err());
        assert!(parse_header(b"{}   ").unwrap().is_empty());
        assert!(header_len([0; 8], 7).is_err());
        for (first, name) in [(*b"PK\x03\x04\0\0\x08\x08", "pickle"), (*b"\x80\x02\x8a\x0al\xfc\x9cF", "pickle"), (*b"GGUF\x03\0\0\0", "GGUF")] {
            assert!(header_len(first, 1 << 30).unwrap_err().to_string().contains(name));
        }
        // a header of 640 bytes starts with 0x80 too
        assert_eq!(header_len(640u64.to_le_bytes(), 1 << 20).unwrap(), 640);
    }

    #[test]
    fn shards_do_not_overwrite_each_others_tensors() {
        let shard = |i| std::env::temp_dir().join(format!("test_st_{}-{i:02}-of-02.safetensors", std::process::id()));
        let bytes = file(r#"{"dtype": "U8", "shape": [1], "data_offsets": [0, 1]}"#, 1);
        for i in [1, 2] {
            std::fs::write(shard(i), &bytes).unwrap();
        }
        let result = SafeTensors::open_shards(&shard(2)).err().map(|e| format!("{e:#}"));
        for i in [1, 2] {
            std::fs::remove_file(shard(i)).unwrap();
        }
        assert!(result.unwrap().contains("duplicate tensor x in shards 1 and 2"));
    }

    #[test]
    fn damaged_files_are_errors() {
        assert!(refusal("text", b"not a safetensors file").contains("damaged"));
        assert!(refusal("short", b"abc").contains("too short"));
        let mut huge = vec![0u8; 64];
        huge[..8].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(refusal("huge", &huge).contains("damaged"));
        for len in [4, 12] {
            let entry = format!(r#"{{"dtype":"F32","shape":[2],"data_offsets":[0,{len}]}}"#);
            assert!(refusal("bytes", &file(&entry, len)).contains("needs 8 bytes"));
        }
        assert_eq!(storage_bytes(&[], Dt::F32).unwrap(), 4);
        assert_eq!(storage_bytes(&[3, 0], Dt::F32).unwrap(), 0);
        assert!(storage_bytes(&[usize::MAX, 2], Dt::F32).is_err());
        let whole = file(r#"{"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}"#, 16);
        assert!(refusal("header", &whole[..20]).contains("damaged"));
        let m = refusal("cut", &whole[..whole.len() - 6]);
        assert!(m.contains("x ends 6 bytes past the end") && m.contains("st_cut"), "{m}");
        assert!(refusal("no_shape", &file(r#"{"dtype": "F32", "data_offsets": [0, 0]}"#, 0)).contains("no shape"));
        assert!(refusal("no_offsets", &file(r#"{"dtype": "F32", "shape": [], "data_offsets": [0]}"#, 0)).contains("no data offsets"));
        assert!(refusal("backwards", &file(r#"{"dtype": "F32", "shape": [], "data_offsets": [8, 4]}"#, 16)).contains("8 to 4"));
    }

    #[test]
    fn scalar_and_empty_tensors_open_but_cannot_supply_rows() {
        for (label, shape, len) in [("scalar", "[]", 4), ("empty", "[0, 8]", 0)] {
            let path = std::env::temp_dir().join(format!("st_{label}_{}.bin", std::process::id()));
            let entry = format!(r#"{{"dtype":"F32","shape":{shape},"data_offsets":[0,{len}]}}"#);
            std::fs::write(&path, file(&entry, len)).unwrap();
            let mut st = SafeTensors::open(&path).unwrap();
            assert_eq!(st.bytes("x").unwrap().len(), len);
            assert!(st.alias_rows("x", "invalid", 0, 1).is_err());
            drop(st);
            std::fs::remove_file(path).unwrap();
        }
    }

    #[test]
    fn tensors_in_memory_survive_eviction() {
        let path = std::env::temp_dir().join(format!("st_memory_{}.safetensors", std::process::id()));
        std::fs::write(&path, file(r#"{"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}"#, 16)).unwrap();
        let mut st = SafeTensors::open(&path).unwrap();
        st.add_memory(vec![("y".into(), Dt::I8, vec![3, 8192])], |_, _, out| {
            out.fill(7);
            Ok(())
        }).unwrap();
        // two that share a page: letting one go must not touch the other
        st.add_memory(vec![("a".into(), Dt::I8, vec![1, 256]), ("b".into(), Dt::I8, vec![1, 256])], |_, _, out| {
            out.fill(9);
            Ok(())
        }).unwrap();
        st.evict("x");
        st.evict("y");
        st.evict("a");
        assert!(st.bytes("x").unwrap().iter().all(|&b| b == 0));
        assert!(st.bytes("b").unwrap().iter().all(|&b| b == 9));
        assert!(st.bytes("y").unwrap().iter().all(|&b| b == 7));
        drop(st);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_prefix_is_taken_off() {
        let path = std::env::temp_dir().join(format!("st_prefix_{}.safetensors", std::process::id()));
        let f = |at: usize| serde_json::json!({"dtype": "F32", "shape": [4], "data_offsets": [at, at + 16]});
        let layers = r#"{"layers": {"net.shared_block_modulation": {"format": "a"}, "x": {"format": "b"}}}"#;
        let header = serde_json::json!({"net.shared_block_modulation.weight": f(0), "net.x.weight": f(16), "vae.x.weight": f(32),
            "__metadata__": {"_quantization_metadata": layers}}).to_string();
        std::fs::write(&path, [(header.len() as u64).to_le_bytes().as_slice(), header.as_bytes(), &[0; 48]].concat()).unwrap();
        let st = SafeTensors::open(&path).unwrap();
        let mut names: Vec<&str> = st.tensors.keys().map(String::as_str).collect();
        names.sort();
        assert_eq!(names, ["shared_block_modulation.weight", "vae.x.weight", "x.weight"]);
        // the layers' formats follow, named with the prefix or without
        assert_eq!((&st.quant["shared_block_modulation"]["format"], &st.quant["x"]["format"]), (&"a".into(), &"b".into()));
        drop(st);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn a_whole_file_opens() {
        let path = std::env::temp_dir().join(format!("st_whole_{}.safetensors", std::process::id()));
        std::fs::write(&path, file(r#"{"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}"#, 16)).unwrap();
        let st = SafeTensors::open(&path).unwrap();
        assert_eq!((st.info("x").unwrap().shape.as_slice(), st.bytes("x").unwrap().len()), ([2, 2].as_slice(), 16));
        drop(st);
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    #[cfg(windows)]
    fn a_reader_thread_gets_very_low_io_priority() {
        std::thread::spawn(|| {
            let io_priority = || {
                let (mut v, mut n) = (u32::MAX, 0u32);
                let status = unsafe { super::NtQueryInformationThread(-2, 22, (&mut v as *mut u32).cast(), 4, &mut n) };
                assert_eq!(status, 0);
                v
            };
            assert_eq!(io_priority(), 2, "a new thread reads at normal priority");
            super::read_in_background();
            assert_eq!(io_priority(), 0);
        })
        .join()
        .unwrap();
    }

    #[test]
    #[cfg(all(not(windows), target_arch = "x86_64"))]
    fn a_reader_thread_gets_very_low_io_priority() {
        // Linux: the class is the priority's high bits; the kernel's ioprio may be ignored by the system's scheduler,
        // but the call itself is what this checks
        std::thread::spawn(|| {
            let class = || unsafe { syscall(SYS_IOPRIO_GET, 1i32, 0i32) } >> 13;
            assert_ne!(class(), 3, "a new thread reads at its process' priority");
            super::read_in_background();
            assert_eq!(class(), 3);
        })
        .join()
        .unwrap();
    }
}
