//! Compiles csrc/*.cu with nvcc into a static library.
//!
//! Environment overrides:
//!   CUDA_PATH       CUDA toolkit root (default: C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0, where the CUDA
//!                   installer puts it; on Linux $CUDA_HOME, else /usr/local/cuda)
//!   CUTLASS_DIR     CUTLASS checkout (default: ref/comfy-kitchen/third_party/cutlass)
//!   FLASH_ATTN_DIR  flash-attention checkout (default: ref/comfy-kitchen/third_party/flash-attention)
//!   CUDA_ARCH       the compute capabilities to build for, "120", "75" or "75,120" (default: the GPU's own, else 120).
//!                   Kernels take the paths that GPU has: below sm_80 the int8 GEMM goes through cuBLASLt and a dequant
//!                   epilogue, convolutions run in fp16 and attention that would be FlashAttention-2 is exact in f32.
//!
//!   KERNEL_LINEINFO set: keep source lines in the kernels, for Nsight Compute's source view
//!
//! Compiled units go to `<target>/cuda-objs`, keyed by everything that goes into them: the nvcc command, the source and
//! the local headers it includes. Every profile, `cargo clippy` and the server crates' builds share them, and only a unit
//! whose inputs changed is compiled again. Objects stay for a week after their last use, so going back to an earlier
//! source, CUDA_ARCH or KERNEL_LINEINFO finds them again.
//!
//! Windows x64 needs MSVC; Linux needs gcc and binutils. Linux also links libstdc++ for CUTLASS's host code, and gives
//! the binaries an rpath to the toolkit's lib folder, so libcublasLt is found without LD_LIBRARY_PATH.

use std::collections::hash_map::DefaultHasher;
use std::collections::BTreeSet;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime};

/// The comfy-kitchen commit the kernels are built and tested against (README, Quick start), and the CUTLASS and
/// flash-attention commits it pins as submodules.
const COMFY_KITCHEN_COMMIT: &str = "f8b7e97a1418d2e529bd5405fbf86312be198ae6";
const CUTLASS_COMMIT: &str = "d4b4b494c3c51bf6507e7ab09fbafd1e9fa94f39";
const FLASH_ATTN_COMMIT: &str = "979702c87a8713a8e0a5e9fee122b90d2ef13be5";

/// Whether the build is for Windows: what Cargo tells the build script about the target, which a cross-build keeps
/// apart from the host this runs on.
fn windows() -> bool {
    std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows")
}
/// What `CUDA_ARCH` is when there is no GPU to ask and none is given.
const DEFAULT_ARCH: &str = "120";
/// The compute capabilities whose block-scaled FP4 MMA attn_fp4.cu and gemm_fp4.cu use.
const FP4_ARCHS: [&str; 2] = ["120", "121"];

/// The commit checked out in `dir`, when it is a git checkout.
fn git_head(dir: &Path) -> Option<String> {
    let o = Command::new("git").arg("-C").arg(dir).args(["rev-parse", "HEAD"]).output().ok()?;
    o.status.success().then(|| String::from_utf8_lossy(&o.stdout).trim().to_string())
}

fn env_path(var: &str, default: PathBuf) -> PathBuf {
    println!("cargo:rerun-if-env-changed={var}");
    std::env::var_os(var).map(PathBuf::from).unwrap_or(default)
}

/// The compute capabilities to build for: `CUDA_ARCH`, else the first GPU's as nvcc's own device query reports it
/// (what `nvcc -arch=native` reads), else the default.
fn gpu_archs(cuda: &Path, windows: bool) -> Vec<String> {
    let digits = |s: &str| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit());
    if let Some(a) = std::env::var_os("CUDA_ARCH") {
        let archs: Vec<String> = a.to_string_lossy().split([',', ' ', ';']).map(str::trim).filter(|s| !s.is_empty())
            .map(str::to_string).collect();
        assert!(!archs.is_empty() && archs.iter().all(|a| digits(a)), "CUDA_ARCH lists compute capabilities, such as \"120\" or \"75,120\"");
        return archs;
    }
    let query = cuda.join("bin").join(if windows { "__nvcc_device_query.exe" } else { "__nvcc_device_query" });
    let first = Command::new(&query).output().ok()
        .and_then(|o| o.status.success().then(|| String::from_utf8_lossy(&o.stdout).lines().next().unwrap_or("").trim().to_string()))
        .filter(|a| digits(a));
    first.map_or_else(|| vec![DEFAULT_ARCH.to_string()], |a| vec![a])
}

/// Adds the headers in `dirs` that `file` includes, and theirs in turn, to `found`. Includes under an `#if` count too,
/// which at worst compiles a unit again for nothing. External header trees are fingerprinted once per build.
fn local_includes(file: &Path, dirs: &[PathBuf], found: &mut BTreeSet<PathBuf>) {
    let text = std::fs::read(file).unwrap();
    for line in String::from_utf8_lossy(&text).lines() {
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
        if found.insert(path.clone()) {
            local_includes(&path, dirs, found);
        }
    }
}

// Cargo uses both build/package-hash/out and build/package/hash/out.
fn object_cache(out: &Path) -> PathBuf {
    out.ancestors().find(|p| p.file_name().is_some_and(|s| s == "build"))
        .and_then(|p| p.parent()?.parent()).unwrap_or(out).join("cuda-objs")
}

fn compiler_key(path: &Path, args: &[&str], hash: &mut DefaultHasher) {
    println!("cargo:rerun-if-changed={}", path.display());
    path.hash(hash);
    let version = Command::new(path).args(args).output().unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    // MSVC writes its version to stderr.
    version.stdout.hash(hash);
    version.stderr.hash(hash);
}

fn header_key(dir: &Path, hash: &mut DefaultHasher, seen: &mut BTreeSet<PathBuf>) {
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

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let cache = object_cache(&out);
    std::fs::create_dir_all(&cache).unwrap();
    let csrc = root.join("csrc");
    println!("cargo:rerun-if-changed=csrc");

    let windows = windows();
    let cuda = env_path("CUDA_PATH", if windows {
        PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0")
    } else {
        std::env::var_os("CUDA_HOME").map_or_else(|| PathBuf::from("/usr/local/cuda"), PathBuf::from)
    });
    let cutlass = env_path("CUTLASS_DIR", root.join("ref/comfy-kitchen/third_party/cutlass"));
    let flash = env_path("FLASH_ATTN_DIR", root.join("ref/comfy-kitchen/third_party/flash-attention"));
    let archs = gpu_archs(&cuda, windows);
    // the newest of them, as csrc/common.cuh's HAS_SM80 reads it
    let max_arch = archs.iter().filter_map(|a| a.parse::<u32>().ok()).max().unwrap_or(0);
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    let flash_src = flash.join("csrc/flash_attn/src");
    let lib_dir = cuda.join(if windows { "lib/x64" } else { "lib64" });
    assert!(cutlass.join("include/cutlass/cutlass.h").exists(), "CUTLASS not found at {}", cutlass.display());
    assert!(flash_src.join("flash.h").exists(), "flash-attention not found at {}", flash.display());

    let (nvcc, host_flags) = if windows {
        let cl = cc::windows_registry::find_tool("x86_64-pc-windows-msvc", "cl.exe").expect("MSVC cl.exe not found");
        let cl_dir = cl.path().parent().unwrap().to_path_buf();
        (
            (cuda.join("bin/nvcc.exe"), Some(cl), cl_dir),
            "-Xcompiler=/MD,/O2,/Zc:__cplusplus,/Zc:preprocessor,/EHsc,/bigobj".to_string(),
        )
    } else {
        ((cuda.join("bin/nvcc"), None, PathBuf::new()), "-Xcompiler=-O2,-fPIC".to_string())
    };
    let (nvcc, cl, cl_dir) = nvcc;

    // Object cache key, with each unit's command, source and local headers added below
    let mut base_hash = DefaultHasher::new();
    compiler_key(&nvcc, &["--version"], &mut base_hash);
    if let Some(cl) = &cl {
        compiler_key(cl.path(), &[], &mut base_hash);
    } else {
        for var in ["PATH", "NVCC_CCBIN", "NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"] {
            println!("cargo:rerun-if-env-changed={var}");
            std::env::var_os(var).hash(&mut base_hash);
        }
        let path = std::env::var_os("PATH").unwrap_or_default();
        let host = std::env::var("NVCC_CCBIN").unwrap_or_else(|_| "gcc".into());
        for name in [host.as_str(), "g++"] {
            if let Some(bin) = std::env::split_paths(&path).map(|dir| dir.join(name)).find(|p| p.is_file()) {
                compiler_key(&bin, &["--version"], &mut base_hash);
            }
        }
    }
    let lineinfo = std::env::var_os("KERNEL_LINEINFO").is_some();
    println!("cargo:rerun-if-env-changed=KERNEL_LINEINFO");
    // A different CUTLASS or flash-attention means different headers, so it rebuilds every unit that uses them; and
    // anything but the tested commits gets a warning.
    for (name, dir, want) in [("CUTLASS", &cutlass, CUTLASS_COMMIT), ("flash-attention", &flash, FLASH_ATTN_COMMIT)] {
        let head = git_head(dir);
        if let Some(h) = head.as_deref().filter(|h| *h != want) {
            let at = dir.display();
            println!("cargo:warning={name} at {at} is at {h}, not the tested {want} (comfy-kitchen {COMFY_KITCHEN_COMMIT}): see the README's Quick start");
        }
        head.hash(&mut base_hash);
    }

    // The FP4 units take the arch-specific target (`sm_120a`, whose block-scaled FP4 MMA they need) for the
    // architectures that have one, and compile without their kernels for the others.
    let any_fp4_arch = archs.iter().any(|a| FP4_ARCHS.contains(&a.as_str()));

    struct Unit {
        src: PathBuf,
        fast_math: bool,
        quiet: bool,
        /// Built for the arch-specific target (sm_120a), whose block-scaled FP4 MMA it needs, when one of the
        /// architectures has it
        arch_specific: bool,
    }
    let units = vec![
        Unit { src: csrc.join("kernels.cu"), fast_math: false, quiet: false, arch_specific: false },
        Unit { src: csrc.join("gemm.cu"), fast_math: false, quiet: true, arch_specific: false },
        Unit { src: csrc.join("h3.cu"), fast_math: false, quiet: false, arch_specific: false },
        Unit { src: csrc.join("trellis.cu"), fast_math: false, quiet: false, arch_specific: false },
        Unit { src: csrc.join("triposplat.cu"), fast_math: false, quiet: false, arch_specific: false },
        Unit { src: csrc.join("birefnet.cu"), fast_math: false, quiet: false, arch_specific: false },
        Unit { src: csrc.join("qwen21.cu"), fast_math: false, quiet: false, arch_specific: false },
        Unit { src: csrc.join("sensenova.cu"), fast_math: false, quiet: false, arch_specific: false },
        Unit { src: csrc.join("nemotron.cu"), fast_math: false, quiet: false, arch_specific: false },
        Unit { src: csrc.join("beers.cu"), fast_math: false, quiet: false, arch_specific: false },
        Unit { src: csrc.join("wegen2.cu"), fast_math: false, quiet: false, arch_specific: false },
        Unit { src: csrc.join("textgen.cu"), fast_math: false, quiet: false, arch_specific: false },
        Unit { src: csrc.join("tipo.cu"), fast_math: false, quiet: false, arch_specific: false },
        Unit { src: csrc.join("ming.cu"), fast_math: false, quiet: false, arch_specific: false },
        Unit { src: csrc.join("seedvr.cu"), fast_math: false, quiet: false, arch_specific: false },
        Unit { src: csrc.join("relayvsr.cu"), fast_math: false, quiet: false, arch_specific: false },
        Unit { src: csrc.join("steppe.cu"), fast_math: false, quiet: false, arch_specific: false },
        Unit { src: csrc.join("snapref_moss.cu"), fast_math: false, quiet: false, arch_specific: false },
        Unit { src: csrc.join("refrain.cu"), fast_math: false, quiet: false, arch_specific: false },
        Unit { src: csrc.join("isnetis.cu"), fast_math: false, quiet: false, arch_specific: false },
        Unit { src: csrc.join("sd.cu"), fast_math: false, quiet: true, arch_specific: false },
        Unit { src: csrc.join("vendor/w6a8_requant.cu"), fast_math: false, quiet: true, arch_specific: false },
        Unit { src: csrc.join("attn.cu"), fast_math: true, quiet: true, arch_specific: false },
        Unit { src: csrc.join("vendor/cutlass_gemm_int8.cu"), fast_math: false, quiet: true, arch_specific: false },
        Unit { src: csrc.join("attn_int8.cu"), fast_math: false, quiet: false, arch_specific: false },
        Unit { src: csrc.join("wddm.cu"), fast_math: false, quiet: false, arch_specific: false },
        Unit { src: csrc.join("vendor/sage/sage_attn_launcher.cu"), fast_math: true, quiet: true, arch_specific: false },
        Unit { src: csrc.join("vendor/sage/quant_qk_int8.cu"), fast_math: true, quiet: true, arch_specific: false },
        Unit { src: csrc.join("vendor/sage/quant_v_int8.cu"), fast_math: true, quiet: true, arch_specific: false },
        Unit { src: csrc.join("sparse_attn.cu"), fast_math: false, quiet: false, arch_specific: false },
        Unit { src: csrc.join("sol3_attn.cu"), fast_math: false, quiet: false, arch_specific: false },
        Unit { src: csrc.join("spark_attn.cu"), fast_math: false, quiet: false, arch_specific: false },
        Unit { src: csrc.join("attn_fp4.cu"), fast_math: true, quiet: false, arch_specific: true },
        Unit { src: csrc.join("gemm_fp4.cu"), fast_math: false, quiet: false, arch_specific: true },
    ];
    // comfy-kitchen's Sol-Attn kernels with Spark-H3's patch, built with its flags
    let mut units = units;
    for f in [
        "sol_attn", "sol_attn_exact", "sol_attn_preprocess", "sol_attn_producer", "sol_attn_route", "sol_attn_token", "sol_attn_vtranspose",
        "spark_block_tail", "spark_carrier_reblock", "spark_reweight",
    ] {
        units.push(Unit { src: csrc.join(format!("vendor/sage/{f}.cu")), fast_math: true, quiet: true, arch_specific: false });
    }

    // Units compiled as several objects, one per define, so their kernels compile in parallel. The source picks its share
    // of the kernels by the define.
    let parts: &[(&str, &[&str])] = &[
        ("vendor/cutlass_gemm_int8.cu", &[
            "CUTLASS_INT8_PART=0", "CUTLASS_INT8_PART=1", "CUTLASS_INT8_PART=2",
            "CUTLASS_INT8_PART=3", "CUTLASS_INT8_PART=4", "CUTLASS_INT8_PART=5",
        ]),
        ("vendor/sage/sage_attn_launcher.cu", &["SAGE_HEAD_DIM=64", "SAGE_HEAD_DIM=128", "SAGE_HEAD_DIM=256"]),
    ];

    let local_dirs = [csrc.clone(), csrc.join("compat"), csrc.join("vendor"), csrc.join("vendor/sage")];
    let mut includes = local_dirs.to_vec();
    includes.extend([cutlass.join("include"), cutlass.join("tools/util/include"), flash_src.clone()]);
    let obj_ext = if windows { "obj" } else { "o" };

    let mut seen = BTreeSet::new();
    for dir in includes[local_dirs.len()..].iter().chain([&cuda.join("include")]) {
        if dir.is_dir() {
            println!("cargo:rerun-if-changed={}", dir.display());
            header_key(dir, &mut base_hash, &mut seen);
        }
    }
    let mut jobs = Vec::new();
    let mut objs = Vec::new();
    for u in units {
        let rel = u.src.strip_prefix(&csrc).unwrap().to_string_lossy().replace('\\', "/");
        let defines: Vec<Option<&str>> = match parts.iter().find(|p| p.0 == rel) {
            Some((_, d)) => d.iter().map(|d| Some(*d)).collect(),
            None => vec![None],
        };
        let mut headers = BTreeSet::new();
        local_includes(&u.src, &local_dirs, &mut headers);
        let source = std::fs::read(&u.src).unwrap();
        for (part, define) in defines.into_iter().enumerate() {
            let mut args: Vec<String> = vec!["-c".into(), u.src.display().to_string()];
            args.extend(["-O3", "-std=c++17", "--expt-relaxed-constexpr", "--expt-extended-lambda", "-DNDEBUG",
                "-D_USE_MATH_DEFINES"].map(String::from));
            for a in &archs {
                let a_suffix = if u.arch_specific && FP4_ARCHS.contains(&a.as_str()) { "a" } else { "" };
                args.push(format!("-gencode=arch=compute_{a}{a_suffix},code=sm_{a}{a_suffix}"));
            }
            if u.arch_specific && any_fp4_arch {
                args.push("-DFP4_ATTN".into());
            }
            args.push(format!("-DCUDA_MAX_ARCH={max_arch}"));
            if rel == "gemm.cu" && archs.iter().any(|a| a == "75") {
                args.push("-DFUSED_INT8_SM75".into());
            }
            args.push(host_flags.clone());
            args.extend(["-DCOMFY_HAVE_CUTLASS", "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
                "-U__CUDA_NO_HALF2_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__"].map(String::from));
            if u.fast_math {
                args.push("--use_fast_math".into());
            }
            if lineinfo {
                args.push("-lineinfo".into());
            }
            if u.quiet {
                args.push("-w".into());
            }
            if let Some(d) = define {
                args.push(format!("-D{d}"));
            }
            for i in &includes {
                args.push(format!("-I{}", i.display()));
            }

            let mut h = base_hash.clone();
            args.hash(&mut h);
            source.hash(&mut h);
            for p in &headers {
                p.hash(&mut h);
                std::fs::read(p).unwrap().hash(&mut h);
            }
            let key = h.finish();
            let mut stem = u.src.file_stem().unwrap().to_string_lossy().to_string();
            if define.is_some() {
                stem = format!("{stem}.part{part}");
            }
            let obj = cache.join(format!("{stem}-{key:016x}.{obj_ext}"));
            objs.push(obj.clone());
            if obj.exists() {
                // last used now, for the pruning below; an object another build has open just keeps its old time
                let _ = std::fs::File::options().write(true).open(&obj).and_then(|f| f.set_modified(SystemTime::now()));
                continue;
            }
            // written under another name, then renamed: a build running beside this one never links half an object
            let tmp = cache.join(format!("{stem}-{key:016x}.{}.tmp", std::process::id()));
            // On Windows nvcc would otherwise run vcvars64.bat, which breaks on unusual PATH entries; a clean, ready
            // MSVC environment (cl.exe on PATH, INCLUDE/LIB set) skips that step. Elsewhere it gets the environment as
            // it is, which is where the driver's libcuda and the host compiler are configured.
            let mut cmd = Command::new(&nvcc);
            if let Some(cl) = &cl {
                cmd.env_clear();
                for var in ["SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "TEMP", "TMP", "USERPROFILE", "PROGRAMDATA", "ALLUSERSPROFILE",
                    "LOCALAPPDATA", "APPDATA", "NUMBER_OF_PROCESSORS"] {
                    if let Some(v) = std::env::var_os(var) {
                        cmd.env(var, v);
                    }
                }
                cmd.env("PATH", format!(r"{};C:\Windows\System32;{}", cl_dir.display(), cuda.join("bin").display()));
                for (k, v) in cl.get_envs() {
                    if !k.eq_ignore_ascii_case("PATH") {
                        cmd.env(k, v);
                    }
                }
            }
            cmd.args(&args).arg("-o").arg(&tmp);
            let name = match define {
                Some(d) => format!("{rel} ({d})"),
                None => rel.clone(),
            };
            jobs.push(move || {
                let t = std::time::Instant::now();
                let o = cmd.output().expect("failed to run nvcc");
                if o.status.success() && std::fs::rename(&tmp, &obj).is_err() {
                    // Another build may have completed the same unit.
                    assert!(obj.exists(), "couldn't move {} to {}", tmp.display(), obj.display());
                }
                let _ = std::fs::remove_file(&tmp);
                (name, o, t.elapsed())
            });
        }
    }

    // Large template instantiations can consume several GiB each. Respect lower Cargo job limits.
    let limit = std::env::var("NUM_JOBS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).clamp(1, 4);
    let workers = limit.min(jobs.len());
    let jobs = std::sync::Mutex::new(jobs.into_iter());
    let failed = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                let next = jobs.lock().unwrap().next();
                let Some(job) = next else { break };
                let (name, o, dt) = job();
                if o.status.success() {
                    println!("cargo:warning=compiled {name} in {:.0}s", dt.as_secs_f64());
                } else {
                    failed.store(true, std::sync::atomic::Ordering::Relaxed);
                    eprintln!("nvcc failed for {name}:\n{}\n{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
                }
            });
        }
    });
    if failed.into_inner() {
        panic!("CUDA compilation failed (architectures {})", archs.join(", "));
    }
    // Drop objects, and leftovers of killed builds, that no build has used for a week
    let current: std::collections::HashSet<_> = objs.iter().filter_map(|o| o.file_name()).map(|n| n.to_owned()).collect();
    let week = Duration::from_secs(7 * 24 * 3600);
    for e in std::fs::read_dir(&cache).unwrap().flatten() {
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

    let lib = out.join(if windows { "gpu_kernels.lib" } else { "libgpu_kernels.a" });
    if windows {
        let lib_tool = cc::windows_registry::find_tool("x86_64-pc-windows-msvc", "lib.exe").expect("lib.exe not found");
        let mut cmd = lib_tool.to_command();
        cmd.arg("/nologo").arg(format!("/OUT:{}", lib.display()));
        for o in &objs {
            cmd.arg(o);
        }
        let st = cmd.status().expect("lib.exe failed to start");
        assert!(st.success(), "lib.exe failed");
    } else {
        // a fresh archive each time: members are named after their sources, and old ones would stay beside the new
        let _ = std::fs::remove_file(&lib);
        let ar = std::env::var_os("AR").unwrap_or_else(|| "ar".into());
        let st = Command::new(&ar).arg("crs").arg(&lib).args(&objs).status().unwrap_or_else(|e| panic!("{} failed to start: {e}", ar.to_string_lossy()));
        assert!(st.success(), "{} failed", ar.to_string_lossy());
    }

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=gpu_kernels");
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=static=cudart_static");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=cuda");
    if !windows {
        // CUTLASS's and the kernels' host code is C++
        println!("cargo:rustc-link-lib=dylib=stdc++");
        // libcublasLt from this toolkit, wherever it was unpacked
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", lib_dir.display());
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
}
