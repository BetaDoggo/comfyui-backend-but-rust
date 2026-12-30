//! Inputs and retention policy for the shared CUDA object cache.
use std::collections::{hash_map::DefaultHasher, BTreeMap, BTreeSet};
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime};

/// Read each unit once, even when several nvcc commands compile different parts.
pub(super) struct Inputs {
    source: Vec<u8>,
    headers: BTreeMap<PathBuf, Vec<u8>>,
}

impl Inputs {
    pub(super) fn read(file: &Path, dirs: &[PathBuf]) -> Self {
        let source = std::fs::read(file).unwrap();
        let mut headers = BTreeMap::new();
        let mut seen = BTreeSet::from([file.canonicalize().unwrap()]);
        let mut pending = includes(file, &source, dirs);
        while let Some(path) = pending.pop() {
            // Keep the original path in the key, but recognize cycles through ../ and symlinks.
            if headers.contains_key(&path) || !seen.insert(path.canonicalize().unwrap()) {
                continue;
            }
            let data = std::fs::read(&path).unwrap();
            pending.extend(includes(&path, &data, dirs));
            headers.insert(path, data);
        }
        Self { source, headers }
    }

    pub(super) fn key(&self, base: &DefaultHasher, args: &[String]) -> u64 {
        let mut hash = base.clone();
        args.hash(&mut hash);
        self.source.hash(&mut hash);
        for (path, data) in &self.headers {
            path.hash(&mut hash);
            data.hash(&mut hash);
        }
        hash.finish()
    }
}

/// Include conditional headers too. External header trees are fingerprinted separately.
fn includes(file: &Path, text: &[u8], dirs: &[PathBuf]) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    for line in String::from_utf8_lossy(text).lines() {
        let Some(rest) = line.trim_start().strip_prefix('#') else { continue };
        let Some(rest) = rest.trim_start().strip_prefix("include") else { continue };
        let rest = rest.trim();
        let close = match rest.chars().next() {
            Some('"') => '"',
            Some('<') => '>',
            _ => continue,
        };
        let Some(name) = rest[1..].split(close).next() else { continue };
        // nvcc looks next to the including file first for "", then in the -I folders
        let here = (close == '"').then(|| file.parent().unwrap().to_path_buf());
        let Some(path) = here.iter().chain(dirs).map(|d| d.join(name)).find(|p| p.is_file()) else { continue };
        paths.push(path);
    }
    paths
}

// Cargo uses both build/package-hash/out and build/package/hash/out.
pub(super) fn object_cache(out: &Path) -> PathBuf {
    out.ancestors().find(|p| p.file_name().is_some_and(|s| s == "build"))
        .and_then(|p| p.parent()?.parent()).unwrap_or(out).join("cuda-objs")
}

pub(super) fn compiler_key(path: &Path, args: &[&str], hash: &mut DefaultHasher) {
    println!("cargo:rerun-if-changed={}", path.display());
    path.hash(hash);
    let version = Command::new(path).args(args).output().unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    // MSVC writes its version to stderr.
    version.stdout.hash(hash);
    version.stderr.hash(hash);
}

pub(super) fn header_key(dir: &Path, hash: &mut DefaultHasher, seen: &mut BTreeSet<PathBuf>) {
    if !seen.insert(dir.canonicalize().unwrap()) {
        return;
    }
    let mut paths: Vec<_> = std::fs::read_dir(dir).unwrap().map(|entry| entry.unwrap().path()).collect();
    paths.sort();
    for path in paths {
        path.hash(hash);
        if path.is_dir() {
            header_key(&path, hash, seen);
        } else if path.is_file() {
            std::fs::read(&path).unwrap().hash(hash);
        }
    }
}

/// Drop stale objects and temporary files left by interrupted builds.
pub(super) fn prune(cache: &Path, objs: &[PathBuf], obj_ext: &str) {
    let current: std::collections::HashSet<_> = objs.iter().filter_map(|o| o.file_name()).map(|n| n.to_owned()).collect();
    let week = Duration::from_secs(7 * 24 * 3600);
    for e in std::fs::read_dir(cache).unwrap().flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        let keyed = |n: &str| n.rsplit_once('-').is_some_and(|(_, k)| k.len() == 16 && k.chars().all(|c| c.is_ascii_hexdigit()));
        let ours = name.strip_suffix(&format!(".{obj_ext}")).is_some_and(keyed)
            || name.strip_suffix(".tmp").and_then(|n| n.rsplit_once('.')).is_some_and(|(stem, pid)| keyed(stem) && pid.parse::<u32>().is_ok());
        let unused = e.metadata().and_then(|m| m.modified()).ok()
            .and_then(|t| SystemTime::now().duration_since(t).ok())
            .is_some_and(|age| age > week);
        if ours && unused && !current.contains(&e.file_name()) {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn compiler_update_at_the_same_path_changes_the_key() {
        let key = |command: &str| {
            let mut hash = DefaultHasher::new();
            compiler_key(Path::new("/bin/sh"), &["-c", command], &mut hash);
            hash.finish()
        };
        let before = key("echo version1");
        assert_eq!(before, key("echo version1"));
        assert_ne!(before, key("echo version2"));
        assert_ne!(before, key("echo version1 >&2"));
    }

    #[test]
    fn dirty_external_headers_change_the_key() {
        let root = std::env::temp_dir().join(format!("cuda-header-key-{}", std::process::id()));
        std::fs::create_dir_all(root.join("nested")).unwrap();
        let hash = || {
            let mut hash = DefaultHasher::new();
            header_key(&root, &mut hash, &mut BTreeSet::new());
            hash.finish()
        };
        let file = root.join("nested/header.cuh");
        std::fs::write(&file, "value1").unwrap();
        let before = hash();
        assert_eq!(before, hash());
        std::fs::write(&file, "value2").unwrap();
        assert_ne!(before, hash());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn shared_cache_for_both_layouts() {
        for path in ["target/debug/build/diffusion-abc/out", "target/release/build/diffusion/abc/out"] {
            assert_eq!(object_cache(Path::new(path)), Path::new("target/cuda-objs"));
        }
    }

    #[test]
    fn transitive_local_headers_and_alias_cycles() {
        let root = std::env::temp_dir().join(format!("cuda-local-key-{}", std::process::id()));
        std::fs::create_dir_all(root.join("sub")).unwrap();
        let source = root.join("unit.cu");
        std::fs::write(&source, "#include <sub/a.h>").unwrap();
        std::fs::write(root.join("sub/a.h"), "#include \"b.h\"").unwrap();
        let nested = root.join("sub/b.h");
        std::fs::write(&nested, "#include \"../sub/a.h\"").unwrap();
        let read = || Inputs::read(&source, std::slice::from_ref(&root));
        let base = DefaultHasher::new();
        let inputs = read();
        assert_eq!(inputs.headers.len(), 2);
        let before = inputs.key(&base, &[]);
        assert_eq!(before, read().key(&base, &[]));
        assert_ne!(before, inputs.key(&base, &["-DOTHER".into()]));
        std::fs::write(&nested, "changed").unwrap();
        assert_ne!(before, read().key(&base, &[]));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn pruning_only_removes_old_unused_build_files() {
        let root = std::env::temp_dir().join(format!("cuda-prune-{}", std::process::id()));
        std::fs::create_dir_all(&root).unwrap();
        let old = SystemTime::now() - Duration::from_secs(8 * 24 * 3600);
        let stale = root.join("kernels-0123456789abcdef.o");
        let tmp = root.join("gemm.part3-0123456789abcdef.123.tmp");
        let current = root.join("used-0123456789abcdef.o");
        let user = root.join("notes.tmp");
        let recent = root.join("other-0123456789abcdef.o");
        for path in [&stale, &tmp, &current, &user] {
            std::fs::File::create(path).unwrap().set_modified(old).unwrap();
        }
        std::fs::File::create(&recent).unwrap();
        prune(&root, std::slice::from_ref(&current), "o");
        assert!(!stale.exists() && !tmp.exists());
        assert!(current.exists() && user.exists() && recent.exists());
        std::fs::remove_dir_all(root).unwrap();
    }
}
