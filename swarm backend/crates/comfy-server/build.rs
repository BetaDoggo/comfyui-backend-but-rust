// Link arguments from diffusion's build script only reach its own binaries.
// Give the Linux server the same toolkit search path, even outside SwarmUI.
fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if !cfg!(feature = "native") || std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("linux") {
        return;
    }
    for var in ["CUDA_PATH", "CUDA_HOME"] {
        println!("cargo:rerun-if-env-changed={var}");
    }
    let cuda = std::env::var_os("CUDA_PATH")
        .or_else(|| std::env::var_os("CUDA_HOME"))
        .unwrap_or_else(|| "/usr/local/cuda".into());
    let lib = std::path::PathBuf::from(cuda).join("lib64");
    if let Ok(dir) = lib.canonicalize() {
        println!("cargo:rustc-link-arg=-Wl,-rpath,{}", dir.display());
    }
    println!("cargo:rustc-link-arg=-Wl,-rpath,$ORIGIN/../../ref/cuda/lib64");
}
