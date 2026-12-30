//! Run in a dedicated process because the selected profile lasts for the process lifetime.
use anyhow::Result;
use diffusion::{
    calibration,
    cuda::{self, DevBuf, Stream},
    ffi::*,
};
use std::{fs, process::Command};

#[test]
#[ignore = "requires a CUDA GPU and runs the full synthetic calibration"]
fn calibrated_projection_matches_normal_dispatch() -> Result<()> {
    let path = std::env::temp_dir().join(format!("diffusion-gpu-test-{}.json", std::process::id()));
    let status = Command::new(env!("CARGO_BIN_EXE_diffusion")).arg("--benchmark-gpu").arg(&path).status()?;
    assert!(status.success());
    let mut profile: serde_json::Value = serde_json::from_slice(&fs::read(&path)?)?;
    // Exercise the override even on cards where the heuristic already won every shape.
    // Force a candidate that the benchmark has compared byte-for-byte with the default.
    // A noisy candidate can be discarded during confirmation, so find a surviving one.
    let first = profile["projections"]
        .as_array_mut()
        .unwrap()
        .iter_mut()
        .find(|p| p["tiles_ms"][0][1].is_number())
        .expect("no alternative tile was available");
    let dim = |key: &str| first[key].as_i64().unwrap();
    let (m, n, k) = (dim("m"), dim("n"), dim("k"));
    first["tiles_ms"][0][1] = (first["default_ms"].as_f64().unwrap() * 0.1).into();
    fs::write(&path, serde_json::to_vec(&profile)?)?;

    cuda::init(0)?;
    let st = Stream::new()?;
    let data = DevBuf::alloc((m.max(n) * k) as usize)?;
    data.upload(0, &vec![1; data.size()], &st)?;
    let scales = DevBuf::alloc(m.max(n) as usize * 4)?;
    scales.upload(0, &1f32.to_le_bytes().repeat(m.max(n) as usize), &st)?;
    let out = DevBuf::alloc((m * n * 2) as usize)?;
    let project = || -> Result<Vec<u8>> {
        let mut bytes = vec![0; out.size()];
        out.upload(0, &bytes, &st)?;
        ok(
            unsafe {
                gpu_int8_gemm(
                    data.ptr(),
                    data.ptr(),
                    scales.ptr(),
                    scales.ptr(),
                    null(),
                    out.ptr(),
                    m,
                    n,
                    k,
                    DT_BF16,
                    st.raw(),
                )
            },
            "test projection",
        )?;
        out.download(0, &mut bytes, &st)?;
        Ok(bytes)
    };
    let baseline = project()?;
    assert!(baseline.chunks_exact(2).all(|p| p == half::bf16::from_f32(k as f32).to_le_bytes()));
    let result = calibration::install(&path);
    fs::remove_file(path)?;
    result?;
    assert!(project()? == baseline);
    Ok(())
}
