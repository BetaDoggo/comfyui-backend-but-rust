//! Opt-in GPU calibration. The benchmark runs in a separate CLI invocation. Generation only reads a profile.
mod bench;
mod policy;

use crate::cuda;
use anyhow::{ensure, Context, Result};
use policy::{Device, Profile, Tile};
use std::{
    io::{Read, Write},
    path::Path,
    sync::OnceLock,
};

extern "C" {
    fn gpu_calibration_device(name: *mut u8, uuid: *mut u8, sms: *mut i32, driver: *mut i32) -> i32;
    fn gpu_set_tile_lookup(lookup: extern "C" fn(i64, i64, i64) -> i32);
}

fn device() -> Result<Device> {
    let (mut name, mut id, mut sms, mut driver_api) = ([0u8; 256], [0u8; 16], 0, 0);
    cuda::check(
        unsafe { gpu_calibration_device(name.as_mut_ptr(), id.as_mut_ptr(), &mut sms, &mut driver_api) },
        "query calibration device",
    )?;
    let name = String::from_utf8_lossy(&name).trim_end_matches('\0').to_string();
    let uuid = id.iter().map(|b| format!("{b:02x}")).collect();
    Ok(Device { name, uuid, sms, driver_api, cc: cuda::device_cc()? })
}

static TILES: OnceLock<Vec<Tile>> = OnceLock::new();
extern "C" fn lookup(m: i64, n: i64, k: i64) -> i32 {
    TILES.get().and_then(|tiles| tiles.iter().find(|t| t.matches(m, n, k))).map_or(-1, |t| t.config)
}

pub struct Recommendations {
    pub fp16_shortcuts: Option<bool>,
    pub attention: &'static str,
}

/// Call once before creating any generators. No profile means no change to dispatch.
pub fn install(path: &Path) -> Result<Recommendations> {
    let mut data = Vec::new();
    std::fs::File::open(path)
        .with_context(|| format!("open GPU profile {}", path.display()))?
        .take(65537)
        .read_to_end(&mut data)?;
    ensure!(data.len() <= 65536, "oversized GPU profile");
    let profile: Profile = serde_json::from_slice(&data).context("invalid GPU profile")?;
    let tiles = profile.validate(&device()?)?;
    let count = tiles.len();
    TILES.set(tiles).map_err(|_| anyhow::anyhow!("GPU profile already installed"))?;
    if count > 0 {
        unsafe { gpu_set_tile_lookup(lookup) };
    }
    eprintln!("GPU profile {}: {count} INT8 tile overrides on {}", path.display(), profile.device.name);
    Ok(profile.recommendations())
}

impl Profile {
    fn recommendations(&self) -> Recommendations {
        Recommendations {
            fp16_shortcuts: self.shortcuts(),
            attention: if self.flash_ms < 0.95 * self.int8_attention_ms { "flash" } else { "int8" },
        }
    }
}

/// Run only in the dedicated benchmark process. Never replace an existing user file.
pub fn benchmark(path: &Path) -> Result<()> {
    ensure!(!path.try_exists()?, "output already exists: {}. Choose a new GPU profile filename", path.display());
    cuda::init(0)?;
    let device = device()?;
    ensure!(!policy::configs(device.cc).is_empty(), "GPU calibration needs sm_75 or sm_80 and newer");
    println!("{} (sm_{}, {} SMs)", device.name, device.cc, device.sms);
    let profile = bench::run(device)?;
    let tiles = profile.validate(&profile.device)?;
    let choices = profile.recommendations();
    println!("{} INT8 tile overrides. Attention suggestion for this shape: --attention {}", tiles.len(), choices.attention);
    if let Some(on) = choices.fp16_shortcuts {
        println!("Turing shortcut suggestion: --{}fp16-shortcuts", if on { "" } else { "no-" });
    }
    let data = serde_json::to_vec_pretty(&profile)?;
    let mut file = std::fs::File::create_new(path).with_context(|| format!("create GPU profile {}", path.display()))?;
    file.write_all(&data)?;
    file.sync_all()?;
    println!("Saved {}. Use --gpu-profile <path> to enable tile selection.", path.display());
    Ok(())
}
