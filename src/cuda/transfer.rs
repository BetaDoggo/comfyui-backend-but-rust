//! Byte ranges shared by host tests and CUDA transfers.
use anyhow::Result;

pub(super) fn check_range(offset: usize, len: usize, size: usize) -> Result<()> {
    anyhow::ensure!(offset <= size && len <= size - offset, "copy of {len} bytes at {offset} exceeds {size} bytes");
    Ok(())
}

/// Copy packed host rows to or from a pitched device buffer. The final row
/// only needs room for the payload, even when the first row starts mid-pitch.
pub(super) fn check_rows(offset: usize, pitch: usize, width: usize, rows: usize, size: usize) -> Result<()> {
    anyhow::ensure!(width <= pitch, "row width {width} exceeds pitch {pitch}");
    let span = if rows == 0 || width == 0 {
        0
    } else {
        (rows - 1).checked_mul(pitch).and_then(|n| n.checked_add(width))
            .ok_or_else(|| anyhow::anyhow!("row copy size overflow"))?
    };
    check_range(offset, span, size)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checked_ranges_allow_empty_tail_and_reject_wraparound() {
        check_range(4, 0, 4).unwrap();
        assert!(check_range(usize::MAX, 2, 4).is_err());
        assert!(check_range(1, usize::MAX, 4).is_err());
    }

    #[test]
    fn pitched_rows_end_at_last_payload_byte() {
        check_rows(4, 12, 8, 3, 36).unwrap();
        assert!(check_rows(4, 12, 8, 3, 35).is_err());
        assert!(check_rows(0, 7, 8, 1, 8).is_err());
        check_rows(1, 8, 8, 3, 25).unwrap();
        assert!(check_rows(1, 8, 8, 3, 24).is_err());
    }

    #[test]
    fn empty_rows_and_overflow() {
        check_rows(4, 1, 1, 0, 4).unwrap();
        check_rows(4, usize::MAX, 0, 3, 4).unwrap();
        assert!(check_rows(5, 1, 1, 0, 4).is_err());
        assert!(check_rows(0, usize::MAX, 1, 2, usize::MAX).is_err());
        assert!(check_rows(0, usize::MAX, 1, 3, usize::MAX).is_err());
        assert!(check_rows(usize::MAX, 1, 1, 1, usize::MAX).is_err());
    }
}
