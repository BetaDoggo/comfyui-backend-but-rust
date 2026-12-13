//! Compiles csrc/*.cu with nvcc into a static library.
//!
//! Environment overrides:
//!   CUDA_PATH       CUDA toolkit root (default: C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0;
//!                   the CUDA installer sets it)
//!   CUTLASS_DIR     CUTLASS checkout (default: ref/comfy-kitchen/third_party/cutlass)
//!   FLASH_ATTN_DIR  flash-attention checkout (default: ref/comfy-kitchen/third_party/flash-attention)
//!   CUDA_ARCH       e.g. "120" (default 120)
//!
//!   KERNEL_LINEINFO set: keep source lines in the kernels, for Nsight Compute's source view
//!
//! Compiled units go to `<target>/cuda-objs`, keyed by everything that goes into them: the nvcc command, the source and
//! the local headers it includes. Every profile, `cargo clippy` and the server crates' builds share them, and only a unit
//! whose inputs changed is compiled again. Objects stay for a week after their last use, so going back to an earlier
//! source, CUDA_ARCH or KERNEL_LINEINFO finds them again.

use std::collections::hash_map::DefaultHasher;
use std::collections::BTreeSet;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{Duration, SystemTime};

const TARGET: &str = "x86_64-pc-windows-msvc";

/// The comfy-kitchen commit the kernels are built and tested against (README, Quick start), and the CUTLASS and
/// flash-attention commits it pins as submodules.
const COMFY_KITCHEN_COMMIT: &str = "f8b7e97a1418d2e529bd5405fbf86312be198ae6";
const CUTLASS_COMMIT: &str = "d4b4b494c3c51bf6507e7ab09fbafd1e9fa94f39";
const FLASH_ATTN_COMMIT: &str = "979702c87a8713a8e0a5e9fee122b90d2ef13be5";

/// The commit checked out in `dir`, when it is a git checkout.
fn git_head(dir: &Path) -> Option<String> {
    let o = Command::new("git").arg("-C").arg(dir).args(["rev-parse", "HEAD"]).output().ok()?;
    o.status.success().then(|| String::from_utf8_lossy(&o.stdout).trim().to_string())
}

fn env_path(var: &str, default: PathBuf) -> PathBuf {
    println!("cargo:rerun-if-env-changed={var}");
    std::env::var_os(var).map(PathBuf::from).unwrap_or(default)
}

/// Adds the headers in `dirs` that `file` includes, and theirs in turn, to `found`. Includes under an `#if` count too,
/// which at worst compiles a unit again for nothing. Headers outside `dirs` (CUDA, CUTLASS, flash-attention) are keyed
/// by their version instead.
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

fn main() {
    let root = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    // OUT_DIR is <target>/<profile>/build/diffusion-<hash>/out
    let cache = out.ancestors().nth(4).map_or_else(|| out.clone(), |t| t.join("cuda-objs"));
    std::fs::create_dir_all(&cache).unwrap();
    let csrc = root.join("csrc");
    println!("cargo:rerun-if-changed=csrc");

    let cuda = env_path("CUDA_PATH", PathBuf::from(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0"));
    let cutlass = env_path("CUTLASS_DIR", root.join("ref/comfy-kitchen/third_party/cutlass"));
    let flash = env_path("FLASH_ATTN_DIR", root.join("ref/comfy-kitchen/third_party/flash-attention"));
    let arch = std::env::var("CUDA_ARCH").unwrap_or_else(|_| "120".into());
    println!("cargo:rerun-if-env-changed=CUDA_ARCH");
    let flash_src = flash.join("csrc/flash_attn/src");
    assert!(cutlass.join("include/cutlass/cutlass.h").exists(), "CUTLASS not found at {}", cutlass.display());
    assert!(flash_src.join("flash.h").exists(), "flash-attention not found at {}", flash.display());

    let cl = cc::windows_registry::find_tool(TARGET, "cl.exe").expect("MSVC cl.exe not found");
    let cl_dir = cl.path().parent().unwrap().to_path_buf();
    let nvcc = cuda.join("bin/nvcc.exe");

    // Object cache key, with each unit's command, source and local headers added below
    let mut base_hash = DefaultHasher::new();
    nvcc.hash(&mut base_hash);
    cl.path().hash(&mut base_hash);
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

    struct Unit {
        src: PathBuf,
        fast_math: bool,
        quiet: bool,
        /// Built for the arch-specific target (sm_120a), whose block-scaled FP4 MMA it needs, when CUDA_ARCH has one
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
        Unit { src: csrc.join("snapref_moss.cu"), fast_math: false, quiet: false, arch_specific: false },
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

    let mut handles = Vec::new();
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
            // only sm_120 and sm_121 have the FP4 MMA attn_fp4.cu and gemm_fp4.cu use; for any other arch it builds
            // without it
            if u.arch_specific && (arch == "120" || arch == "121") {
                args.push(format!("-gencode=arch=compute_{arch}a,code=sm_{arch}a"));
                args.push("-DFP4_ATTN".into());
            } else {
                args.push(format!("-gencode=arch=compute_{arch},code=sm_{arch}"));
            }
            args.push("-Xcompiler=/MD,/O2,/Zc:__cplusplus,/Zc:preprocessor,/EHsc,/bigobj".into());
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
            let obj = cache.join(format!("{stem}-{key:016x}.obj"));
            if obj.exists() {
                // last used now, for the pruning below; an object another build has open just keeps its old time
                let _ = std::fs::File::options().write(true).open(&obj).and_then(|f| f.set_modified(SystemTime::now()));
                handles.push((obj, None));
                continue;
            }
            // written under another name, then renamed: a build running beside this one never links half an object
            let tmp = cache.join(format!("{stem}-{key:016x}.{}.tmp", std::process::id()));
            // nvcc would otherwise run vcvars64.bat, which breaks on unusual PATH entries; a clean,
            // ready MSVC environment (cl.exe on PATH, INCLUDE/LIB set) skips that step.
            let mut cmd = Command::new(&nvcc);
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
            cmd.args(&args).arg("-o").arg(&tmp);
            let name = match define {
                Some(d) => format!("{rel} ({d})"),
                None => rel.clone(),
            };
            handles.push((
                obj.clone(),
                Some(std::thread::spawn(move || {
                    let t = std::time::Instant::now();
                    let o = cmd.output().expect("failed to run nvcc");
                    let ok = o.status.success();
                    if ok && std::fs::rename(&tmp, &obj).is_err() {
                        // another build finished the same unit first
                        assert!(obj.exists(), "couldn't move {} to {}", tmp.display(), obj.display());
                    }
                    let _ = std::fs::remove_file(&tmp);
                    (name, o, t.elapsed())
                })),
            ));
        }
    }

    let mut objs = Vec::new();
    let mut failed = false;
    for (obj, h) in handles {
        if let Some(h) = h {
            let (name, o, dt) = h.join().unwrap();
            if o.status.success() {
                println!("cargo:warning=compiled {name} in {:.0}s", dt.as_secs_f64());
            } else {
                failed = true;
                eprintln!("nvcc failed for {name}:\n{}\n{}", String::from_utf8_lossy(&o.stdout),
                    String::from_utf8_lossy(&o.stderr));
            }
        }
        objs.push(obj);
    }
    if failed {
        panic!("CUDA compilation failed");
    }
    // Drop objects, and leftovers of killed builds, that no build has used for a week
    let current: std::collections::HashSet<_> = objs.iter().filter_map(|o| o.file_name()).map(|n| n.to_owned()).collect();
    let week = Duration::from_secs(7 * 24 * 3600);
    for e in std::fs::read_dir(&cache).unwrap().flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        let keyed = |n: &str| n.rsplit_once('-').is_some_and(|(_, k)| k.len() == 16 && k.chars().all(|c| c.is_ascii_hexdigit()));
        let ours = name.ends_with(".tmp") || name.strip_suffix(".obj").is_some_and(keyed);
        let unused = e.metadata().and_then(|m| m.modified()).ok()
            .and_then(|t| SystemTime::now().duration_since(t).ok())
            .is_some_and(|age| age > week);
        if ours && unused && !current.contains(&e.file_name()) {
            let _ = std::fs::remove_file(e.path());
        }
    }

    let lib_tool = cc::windows_registry::find_tool(TARGET, "lib.exe").expect("lib.exe not found");
    let lib = out.join("gpu_kernels.lib");
    let mut cmd = lib_tool.to_command();
    cmd.arg("/nologo").arg(format!("/OUT:{}", lib.display()));
    for o in &objs {
        cmd.arg(o);
    }
    let st = cmd.status().expect("lib.exe failed to start");
    assert!(st.success(), "lib.exe failed");

    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=gpu_kernels");
    println!("cargo:rustc-link-search=native={}", cuda.join("lib/x64").display());
    println!("cargo:rustc-link-lib=static=cudart_static");
    println!("cargo:rustc-link-lib=dylib=cublasLt");
    println!("cargo:rustc-link-lib=dylib=cuda");
}
