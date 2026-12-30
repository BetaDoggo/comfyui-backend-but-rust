//! Profile format and selection rules. A file contains measurements, never launch instructions.
use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

pub const VERSION: u32 = 2;
pub const ROWS: &[i64] = &[512, 2048, 4096, 4120];
pub const PROJECTIONS: &[(i64, i64)] = &[(2048, 2048), (6144, 2048), (8192, 2048), (9216, 3072), (12288, 4096)];
pub const TURING: &[i32] = &[128, 256];
pub const CUTLASS: &[i32] = &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13];

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Device {
    pub name: String,
    pub uuid: String,
    pub cc: i32,
    pub sms: i32,
    pub driver_api: i32,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub version: u32,
    pub device: Device,
    pub fp16_ms: f64,
    pub bf16_ms: f64,
    pub shortcut_ms: Option<f64>,
    pub flash_ms: f64,
    pub int8_attention_ms: f64,
    pub conv_ms: f64,
    pub upload_ms: f64,
    pub projections: Vec<Projection>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Projection {
    pub m: i64,
    pub n: i64,
    pub k: i64,
    pub default_ms: f64,
    pub tiles_ms: Vec<(i32, f64)>,
}

pub fn configs(cc: i32) -> &'static [i32] {
    match cc {
        75 => TURING,
        80.. => CUTLASS,
        _ => &[],
    }
}

fn valid(ms: f64) -> bool {
    ms.is_finite() && ms > 0.0
}

impl Projection {
    // Keep the default for marginal wins. Only consider kernels that passed the byte comparison.
    pub fn winner(&self) -> Option<i32> {
        self.tiles_ms.iter().filter(|(_, ms)| *ms < self.default_ms * 0.95).min_by(|a, b| a.1.total_cmp(&b.1)).map(|p| p.0)
    }
}

#[derive(Debug)]
pub struct Tile {
    pub m: i64,
    pub n: i64,
    pub k: i64,
    pub config: i32,
}

impl Tile {
    pub fn matches(&self, m: i64, n: i64, k: i64) -> bool {
        // Only generalize the prompt tail within the same 128-row block.
        n == self.n && k == self.k && (m == self.m || (self.config >= 128 && self.m == 4120 && (4097..=4224).contains(&m)))
    }
}

impl Profile {
    pub fn validate(&self, device: &Device) -> Result<Vec<Tile>> {
        ensure!(self.version == VERSION, "outdated GPU profile, recalibrate");
        ensure!(self.device == *device, "GPU profile doesn't match this device or CUDA driver API, recalibrate");
        let allowed = configs(device.cc);
        ensure!(!allowed.is_empty(), "unsupported GPU profile architecture");
        ensure!(self.shortcut_ms.is_some() == (device.cc == 75), "incompatible FP16 shortcut measurement");
        ensure!(
            [self.fp16_ms, self.bf16_ms, self.flash_ms, self.int8_attention_ms, self.conv_ms, self.upload_ms]
                .into_iter()
                .chain(self.shortcut_ms)
                .all(valid),
            "invalid benchmark timing"
        );
        let mut shapes = std::collections::HashSet::new();
        let mut tiles = Vec::new();
        for p in &self.projections {
            ensure!(
                ROWS.contains(&p.m) && PROJECTIONS.contains(&(p.n, p.k)) && shapes.insert((p.m, p.n, p.k)),
                "unknown or duplicate projection"
            );
            ensure!(valid(p.default_ms), "invalid default timing");
            let mut seen = std::collections::HashSet::new();
            for &(config, ms) in &p.tiles_ms {
                ensure!(allowed.contains(&config) && seen.insert(config) && valid(ms), "invalid tile measurement");
            }
            if let Some(config) = p.winner() {
                tiles.push(Tile { m: p.m, n: p.n, k: p.k, config });
            }
        }
        ensure!(shapes.len() == ROWS.len() * PROJECTIONS.len(), "incomplete GPU profile");
        Ok(tiles)
    }

    pub fn shortcuts(&self) -> Option<bool> {
        self.shortcut_ms.map(|t| t < self.bf16_ms * 0.95)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample() -> Profile {
        Profile {
            version: VERSION,
            device: Device { name: "test".into(), uuid: "a".into(), cc: 75, sms: 30, driver_api: 13000 },
            fp16_ms: 0.5,
            bf16_ms: 1.0,
            shortcut_ms: Some(0.7),
            flash_ms: 1.0,
            int8_attention_ms: 0.6,
            conv_ms: 1.0,
            upload_ms: 2.0,
            projections: ROWS
                .iter()
                .flat_map(|&m| {
                    PROJECTIONS.iter().map(move |&(n, k)| Projection {
                        m,
                        n,
                        k,
                        default_ms: 1.0,
                        tiles_ms: vec![(128, 0.99), (256, 0.95)],
                    })
                })
                .collect(),
        }
    }

    #[test]
    fn only_clear_wins_for_known_shapes() {
        let mut p = sample();
        assert!(p.validate(&p.device).unwrap().is_empty());
        let proj = p.projections.iter_mut().find(|v| v.m == 4120).unwrap();
        proj.tiles_ms = vec![(128, 0.85), (256, 0.7)];
        let tiles = p.validate(&p.device).unwrap();
        assert_eq!(tiles.len(), 1);
        assert_eq!(tiles[0].config, 256);
        assert!(tiles[0].matches(4160, 2048, 2048));
        assert!(!tiles[0].matches(4096, 2048, 2048));
        assert!(!tiles[0].matches(4225, 2048, 2048));
        assert!(!tiles[0].matches(4120, 2048, 4096));
        assert_eq!(p.shortcuts(), Some(true));
        p.shortcut_ms = Some(0.98);
        assert_eq!(p.shortcuts(), Some(false));
    }

    #[test]
    fn reject_foreign_stale_and_invalid_measurements() {
        let mut p = sample();
        let other = sample();
        p.device.uuid = "b".into();
        assert!(p.validate(&other.device).is_err());
        p.version += 1;
        assert!(p.validate(&p.device).is_err());
        p.version = VERSION;
        p.projections[0].tiles_ms[0] = (0, 0.1);
        assert!(p.validate(&p.device).is_err());
        p.projections[0].tiles_ms[0] = (128, f64::NAN);
        assert!(p.validate(&p.device).is_err());
        p.projections.remove(0);
        assert!(p.validate(&p.device).is_err());
    }

    #[test]
    fn newer_gpus_use_cutlass_and_leave_precision_alone() {
        let mut p = sample();
        p.device.cc = 89;
        p.shortcut_ms = None;
        assert!(p.validate(&p.device).is_err());
        for proj in &mut p.projections {
            proj.tiles_ms = vec![(0, 0.8)];
        }
        assert_eq!(p.validate(&p.device).unwrap()[0].config, 0);
        assert_eq!(p.shortcuts(), None);
    }
}
