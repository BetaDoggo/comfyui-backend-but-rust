//! Validate byte counts and picture sizes before allocating or initializing CUDA.
use anyhow::{bail, ensure, Result};

pub(super) fn reserve_bytes(mib: usize) -> Result<usize> {
    // The memory planner uses signed byte deltas.
    ensure!(mib <= (isize::MAX as usize >> 20), "--reserve-vram is too large ({mib} MiB)");
    Ok(mib << 20)
}

/// Any size is allowed that the kernels can count: they take `int`, so a larger area would wrap instead of running out of
/// memory.
pub(super) fn check_size(width: usize, height: usize, multiple: usize) -> Result<()> {
    if multiple == 0 || width == 0 || height == 0 || width % multiple != 0 || height % multiple != 0 {
        bail!("width and height must be positive multiples of {multiple}");
    }
    if width.checked_mul(height).is_none_or(|area| area > i32::MAX as usize) {
        bail!("{width}x{height} has more pixels than a 32-bit count holds");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dimensions_must_fit_without_wrapping() {
        check_size(1024, 512, 16).unwrap();
        check_size(2912, 4256, 32).unwrap();
        assert!(check_size(65536, 32768, 16).is_err());
        assert!(check_size(usize::MAX - 15, 16, 16).is_err());
        assert!(check_size(0, 16, 16).is_err());
        assert!(check_size(17, 16, 16).is_err());
    }

    #[test]
    fn reserves_fit_signed_byte_counts() {
        assert_eq!(reserve_bytes(0).unwrap(), 0);
        assert_eq!(reserve_bytes(512).unwrap(), 512 << 20);
        assert!(reserve_bytes((isize::MAX as usize >> 20) + 1).is_err());
        assert!(reserve_bytes(usize::MAX).is_err());
    }
}
