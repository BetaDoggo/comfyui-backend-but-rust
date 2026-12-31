//! Parsed checkpoint headers used by the family detectors. Only the length and
//! header are read. The catalog and this cache agree on what counts as a change.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::Result;
use serde_json::Value;
use swarm_engine_api::handles::ModelFileStamp;

struct Entry<T> {
    path: PathBuf,
    stamp: ModelFileStamp,
    bytes: usize,
    value: Arc<T>,
}

struct State<T> {
    generation: u64,
    entries: Vec<Entry<T>>,
}

// Bound both file count and source JSON bytes. Parsed values take more memory.
// Least recently used first. File I/O and JSON parsing happen outside the lock.
pub(super) struct Cache<T> {
    state: Mutex<State<T>>,
    max_entries: usize,
    max_bytes: usize,
}

impl<T> Cache<T> {
    pub(super) const fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self { state: Mutex::new(State { generation: 0, entries: Vec::new() }), max_entries, max_bytes }
    }

    pub(super) fn clear(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.generation = state.generation.wrapping_add(1);
        let old = std::mem::take(&mut state.entries);
        drop(state);
        drop(old);
    }

    /// Load a summary from the same open file that provided its cache stamp.
    pub(super) fn load(&self, path: &Path, read: impl FnOnce(&mut File, u64) -> Result<(T, usize)>) -> Result<Arc<T>> {
        let mut file = File::open(path)?;
        let meta = file.metadata()?;
        let stamp = ModelFileStamp::from(&meta);
        let cacheable = meta.modified().is_ok() && self.max_entries > 0;
        let generation = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if cacheable {
                if let Some(i) = state.entries.iter().position(|e| e.path == path && e.stamp == stamp) {
                    let hit = state.entries.remove(i);
                    let value = hit.value.clone();
                    state.entries.push(hit);
                    return Ok(value);
                }
            }
            state.generation
        };

        let (value, bytes) = read(&mut file, meta.len())?;
        let value = Arc::new(value);
        if cacheable && bytes <= self.max_bytes {
            // Drop evicted JSON trees after unlocking. A large header can have
            // thousands of nested values and unrelated readers need not wait.
            let mut evicted = Vec::new();
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            // A read started before an explicit unload must not repopulate the cache.
            if state.generation != generation {
                return Ok(value);
            }
            let entries = &mut state.entries;
            if let Some(i) = entries.iter().position(|e| e.path == path) {
                evicted.push(entries.remove(i));
            }
            let mut used: usize = entries.iter().map(|e| e.bytes).sum();
            while entries.len() >= self.max_entries || used > self.max_bytes - bytes {
                let old = entries.remove(0);
                used -= old.bytes;
                evicted.push(old);
            }
            entries.push(Entry { path: path.to_owned(), stamp, bytes, value: value.clone() });
        }
        Ok(value)
    }
}

impl Cache<Value> {
    fn read(&self, path: &Path) -> Result<Arc<Value>> {
        self.load(path, |file, len| {
            let mut first = [0; 8];
            file.read_exact(&mut first)?;
            let bytes = diffusion::st::header_len(first, len)?;
            let mut json = vec![0; bytes];
            file.read_exact(&mut json)?;
            let mut header = diffusion::st::parse_header(&json)?;
            // the names the loaders see
            for (k, bare) in diffusion::formats::unprefixed(header.keys()) {
                let v = header.remove(&k).unwrap();
                header.insert(bare, v);
            }
            Ok((Value::Object(header), bytes))
        })
    }
}

static CACHE: Cache<Value> = Cache::new(32, 32 << 20);

pub(crate) fn clear_header_cache() {
    CACHE.clear();
}

pub(crate) fn read_header(path: &Path) -> Result<Arc<Value>> {
    CACHE.read(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fixture(PathBuf);
    impl Fixture {
        fn new(name: &str, header: &[u8]) -> Self {
            let path = std::env::temp_dir().join(format!("header_{name}_{}.bin", std::process::id()));
            std::fs::write(&path, [(header.len() as u64).to_le_bytes().as_slice(), header].concat()).unwrap();
            Self(path)
        }
    }
    impl Drop for Fixture {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn hits_refresh_recency_and_oversized_headers_bypass_the_cache() {
        let a = Fixture::new("a", b"{}");
        let b = Fixture::new("b", b"{}");
        let c = Fixture::new("c", b"{}");
        let big = Fixture::new("big", b"{}   ");
        for cache in [Cache::new(2, 100), Cache::new(10, 4)] {
            let first = cache.read(&a.0).unwrap();
            let second = cache.read(&b.0).unwrap();
            assert!(Arc::ptr_eq(&first, &cache.read(&a.0).unwrap()));
            cache.read(&c.0).unwrap();
            assert!(Arc::ptr_eq(&first, &cache.read(&a.0).unwrap()));
            assert!(!Arc::ptr_eq(&second, &cache.read(&b.0).unwrap()));
        }
        let cache = Cache::new(1, 4);
        let first = cache.read(&a.0).unwrap();
        let large = cache.read(&big.0).unwrap();
        assert!(!Arc::ptr_eq(&large, &cache.read(&big.0).unwrap()));
        assert!(Arc::ptr_eq(&first, &cache.read(&a.0).unwrap()));
    }

    #[cfg(unix)]
    #[test]
    fn replacement_with_same_size_and_timestamp_invalidates_detection() {
        let a = Fixture::new("before", br#"{"x":1}"#);
        let b = Fixture::new("after", br#"{"x":2}"#);
        let cache = Cache::new(2, 100);
        assert_eq!(cache.read(&a.0).unwrap()["x"], 1);
        let time = std::fs::metadata(&a.0).unwrap().modified().unwrap();
        File::options().write(true).open(&b.0).unwrap().set_modified(time).unwrap();
        std::fs::rename(&b.0, &a.0).unwrap();
        assert_eq!(std::fs::metadata(&a.0).unwrap().modified().unwrap(), time);
        assert_eq!(cache.read(&a.0).unwrap()["x"], 2);
    }

    #[test]
    fn failed_or_invalidated_reads_are_not_cached() -> Result<()> {
        let f = Fixture::new("summary", b"{}");
        let cache = Cache::<usize>::new(4, 64);
        assert!(cache.load(&f.0, |_, _| anyhow::bail!("read failure")).is_err());
        let old = cache.load(&f.0, |_, _| {
            cache.clear();
            Ok((1, 8))
        })?;
        assert_eq!(*old, 1);
        let new = cache.load(&f.0, |_, _| Ok((2, 8)))?;
        assert_eq!(*new, 2);
        assert!(Arc::ptr_eq(&new, &cache.load(&f.0, |_, _| panic!("unexpected re-read"))?));
        Ok(())
    }

    #[test]
    fn explicit_unload_forgets_even_unchanged_files() {
        let a = Fixture::new("unload", b"{}");
        let first = read_header(&a.0).unwrap();
        clear_header_cache();
        assert!(!Arc::ptr_eq(&first, &read_header(&a.0).unwrap()));
    }

    #[test]
    fn detector_rejects_ambiguous_keys() {
        let bad = Fixture::new("duplicates", br#"{"x":1,"x":2}"#);
        assert!(read_header(&bad.0).unwrap_err().to_string().contains("duplicate safetensors key x"));
    }
}
