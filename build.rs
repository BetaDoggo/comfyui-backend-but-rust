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
use std::hash::Hash;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::SystemTime;

#[path = "build_support/cache.rs"]
mod cache;
use cache::{compiler_key, header_key, object_cache};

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

struct Unit {
    src: &'static str,
    fast_math: bool,
    quiet: bool,
    arch_specific: bool,
    // One object per define. An empty slice builds the entire unit once.
    parts: &'static [&'static str],
}

const fn unit(src: &'static str) -> Unit {
    Unit { src, fast_math: false, quiet: false, arch_specific: false, parts: &[] }
}

const UNITS: &[Unit] = &[
    unit("kernels.cu"),
    Unit { quiet: true, ..unit("gemm.cu") },
    unit("h3.cu"),
    unit("trellis.cu"),
    unit("triposplat.cu"),
    unit("birefnet.cu"),
    unit("qwen21.cu"),
    unit("sensenova.cu"),
    unit("nemotron.cu"),
    unit("beers.cu"),
    unit("wegen2.cu"),
    unit("textgen.cu"),
    unit("tipo.cu"),
    unit("ming.cu"),
    unit("seedvr.cu"),
    unit("relayvsr.cu"),
    unit("steppe.cu"),
    unit("snapref_moss.cu"),
    unit("refrain.cu"),
    unit("dreamlite2.cu"),
    unit("isnetis.cu"),
    unit("magi2.cu"),
    unit("ltx.cu"),
    Unit { quiet: true, ..unit("sd.cu") },
    Unit { quiet: true, ..unit("vendor/w6a8_requant.cu") },
    Unit { fast_math: true, quiet: true, ..unit("attn.cu") },
    Unit {
        quiet: true,
        parts: &[
            "CUTLASS_INT8_PART=0", "CUTLASS_INT8_PART=1", "CUTLASS_INT8_PART=2",
            "CUTLASS_INT8_PART=3", "CUTLASS_INT8_PART=4", "CUTLASS_INT8_PART=5",
        ],
        ..unit("vendor/cutlass_gemm_int8.cu")
    },
    unit("attn_int8.cu"),
    unit("wddm.cu"),
    Unit {
        fast_math: true,
        quiet: true,
        parts: &["SAGE_HEAD_DIM=64", "SAGE_HEAD_DIM=128", "SAGE_HEAD_DIM=256"],
        ..unit("vendor/sage/sage_attn_launcher.cu")
    },
    Unit { fast_math: true, quiet: true, ..unit("vendor/sage/quant_qk_int8.cu") },
    Unit { fast_math: true, quiet: true, ..unit("vendor/sage/quant_v_int8.cu") },
    unit("sparse_attn.cu"),
    unit("sol3_attn.cu"),
    unit("spark_attn.cu"),
    Unit { fast_math: true, arch_specific: true, ..unit("attn_fp4.cu") },
    Unit { arch_specific: true, ..unit("gemm_fp4.cu") },
    // Sol-Attn and Spark-H3 use the upstream fast math flags.
    Unit { fast_math: true, quiet: true, ..unit("vendor/sage/sol_attn.cu") },
    Unit { fast_math: true, quiet: true, ..unit("vendor/sage/sol_attn_exact.cu") },
    Unit { fast_math: true, quiet: true, ..unit("vendor/sage/sol_attn_preprocess.cu") },
    Unit { fast_math: true, quiet: true, ..unit("vendor/sage/sol_attn_producer.cu") },
    Unit { fast_math: true, quiet: true, ..unit("vendor/sage/sol_attn_route.cu") },
    Unit { fast_math: true, quiet: true, ..unit("vendor/sage/sol_attn_token.cu") },
    Unit { fast_math: true, quiet: true, ..unit("vendor/sage/sol_attn_vtranspose.cu") },
    Unit { fast_math: true, quiet: true, ..unit("vendor/sage/spark_block_tail.cu") },
    Unit { fast_math: true, quiet: true, ..unit("vendor/sage/spark_carrier_reblock.cu") },
    Unit { fast_math: true, quiet: true, ..unit("vendor/sage/spark_reweight.cu") },
];

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let cache = object_cache(&out);
    std::fs::create_dir_all(&cache).unwrap();
    let csrc = root.join("csrc");
    println!("cargo:rerun-if-changed=csrc");
    println!("cargo:rerun-if-changed=build_support");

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
    for u in UNITS {
        let rel = u.src;
        let src = csrc.join(rel);
        let inputs = cache::Inputs::read(&src, &local_dirs);
        for part in 0..u.parts.len().max(1) {
            let define = u.parts.get(part);
            let mut args: Vec<String> = vec!["-c".into(), src.display().to_string()];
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

            let key = inputs.key(&base_hash, &args);
            let mut stem = src.file_stem().unwrap().to_string_lossy().to_string();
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
                None => rel.to_owned(),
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

    assert!(compile(jobs), "CUDA compilation failed (architectures {})", archs.join(", "));
    cache::prune(&cache, &objs, obj_ext);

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
        println!("cargo:rerun-if-env-changed=AR");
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

fn compile(jobs: Vec<impl FnOnce() -> (String, std::process::Output, std::time::Duration) + Send>) -> bool {
    // Large template instantiations can consume several GiB each. Respect lower Cargo job limits.
    let limit = std::env::var("NUM_JOBS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(1).clamp(1, 4);
    // Cargo buffers build-script output until exit. Only the interactive build scripts
    // request a live counter. Keep Cargo diagnostics when there is no console.
    use std::io::Write;
    let total = jobs.len();
    let console = if cfg!(windows) { "CONOUT$" } else { "/dev/tty" };
    let mut output = std::env::var_os("COMFY_RUST_BUILD_PROGRESS")
        .and_then(|_| std::fs::OpenOptions::new().write(true).open(console).ok());
    if let Some(out) = &mut output {
        if total == 0 {
            let _ = writeln!(out, "CUDA kernels are up to date.");
        } else {
            let _ = writeln!(out, "CUDA [0/{total}] compiling kernels");
        }
    }
    let progress = std::sync::Mutex::new((output, 0usize));
    let workers = limit.min(total);
    let jobs = std::sync::Mutex::new(jobs.into_iter());
    let failed = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| while !failed.load(std::sync::atomic::Ordering::Relaxed) {
                let next = jobs.lock().unwrap().next();
                let Some(job) = next else { break };
                let (name, o, dt) = job();
                if o.status.success() {
                    let mut state = progress.lock().unwrap();
                    let (output, done) = &mut *state;
                    *done += 1;
                    let seconds = dt.as_secs_f64();
                    if let Some(out) = output {
                        let _ = writeln!(out, "CUDA [{done}/{total}] {name} ({seconds:.0}s)");
                    } else {
                        println!("cargo:warning=compiled {name} in {seconds:.0}s");
                    }
                } else {
                    failed.store(true, std::sync::atomic::Ordering::Relaxed);
                    eprintln!("nvcc failed for {name}:\n{}\n{}", String::from_utf8_lossy(&o.stdout), String::from_utf8_lossy(&o.stderr));
                }
            });
        }
    });
    !failed.into_inner()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernel_sources_and_parts_are_unique() {
        // This test target is declared in tests/host/Cargo.toml.
        let csrc = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../csrc");
        let mut paths = BTreeSet::new();
        for u in UNITS {
            assert!(csrc.join(u.src).is_file(), "missing {}", u.src);
            assert!(paths.insert(u.src), "duplicate {}", u.src);
            assert_eq!(u.parts.iter().collect::<BTreeSet<_>>().len(), u.parts.len(), "duplicate part in {}", u.src);
        }
    }
}
