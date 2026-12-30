//! Validate byte and pixel counts before allocating or initializing CUDA.
use anyhow::{bail, ensure, Result};

pub(super) fn reserve_bytes(mib: usize) -> Result<usize> {
    // The memory planner uses signed byte deltas.
    ensure!(mib <= (isize::MAX as usize >> 20), "--reserve-vram is too large ({mib} MiB)");
    Ok(mib << 20)
}

pub(super) fn check_size(width: usize, height: usize, multiple: usize, max_pixels: usize) -> Result<()> {
    if multiple == 0 || width == 0 || height == 0 || width % multiple != 0 || height % multiple != 0 {
        bail!("width and height must be positive multiples of {multiple}");
    }
    if width.checked_mul(height).is_none_or(|area| area > max_pixels) {
        bail!("{width}x{height} exceeds the {max_pixels} pixel limit");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dimensions_must_fit_without_wrapping() {
        check_size(1024, 512, 16, 1024 * 512).unwrap();
        assert!(check_size(1024, 512, 16, 1024 * 512 - 1).is_err());
        assert!(check_size(usize::MAX - 15, 16, 16, usize::MAX).is_err());
        assert!(check_size(0, 16, 16, 256).is_err());
        assert!(check_size(17, 16, 16, 512).is_err());
    }

    #[test]
    fn reserves_fit_signed_byte_counts() {
        assert_eq!(reserve_bytes(0).unwrap(), 0);
        assert_eq!(reserve_bytes(512).unwrap(), 512 << 20);
        assert!(reserve_bytes((isize::MAX as usize >> 20) + 1).is_err());
        assert!(reserve_bytes(usize::MAX).is_err());
    }
}
