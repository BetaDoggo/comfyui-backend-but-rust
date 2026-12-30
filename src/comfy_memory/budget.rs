//! DynamicVRAM accounting, independent of the CUDA driver.
//! Signed intermediates must fit several full-width byte counts, even when a
//! reserve is larger than capacity or an allocation is larger than free VRAM.

/// aimdo's headrooms on Windows: under the DXCore budget, under NVML's free memory, under CUDA's.
const WDDM_BUDGET_HEADROOM: i128 = 512 << 20;
const NVML_BUDGET_HEADROOM: i128 = 512 << 20;
const CUDA_BUDGET_HEADROOM: i128 = 96 << 20;

pub(super) enum FreeMemory {
    Nvml(usize),
    Cuda(usize),
}

pub(super) struct Budget {
    pub capacity: usize,
    pub headroom: usize,
    driver_limit: i128,
}

impl Budget {
    pub fn new(capacity: usize, headroom: usize) -> Self {
        Self { capacity, headroom, driver_limit: capacity as i128 }
    }

    /// Translate device-wide free bytes into a limit on this process at poll time.
    /// Until the next poll, every allocation and release updates usage against it.
    pub fn update(&mut self, usage: usize, process_budget: usize, free: Option<FreeMemory>) {
        let process_limit = process_budget as i128 - WDDM_BUDGET_HEADROOM;
        let spare = match free {
            Some(FreeMemory::Nvml(n)) => n as i128 - NVML_BUDGET_HEADROOM,
            Some(FreeMemory::Cuda(n)) => n as i128 - CUDA_BUDGET_HEADROOM,
            None => {
                self.driver_limit = process_limit;
                return;
            }
        };
        self.driver_limit = process_limit.min(usage as i128 + spare);
    }

    /// The watermark policy only uses the card capacity and the configured reserve.
    pub fn surplus(&self, usage: usize, size: usize) -> i128 {
        self.capacity as i128 - self.headroom as i128 - usage as i128 - size as i128
    }

    /// How much to evict before allocating. Zero means the request fits.
    pub fn deficit(&self, usage: usize, size: usize) -> usize {
        let driver = usage as i128 + size as i128 - self.driver_limit;
        driver.max(-self.surplus(usage, size)).clamp(0, usize::MAX as i128) as usize
    }
}

/// The order a model's units give up VRAM in, last first: run-order indices sorted by their reversed bits. Whatever
/// the watermark, the units above it are then spread through the model instead of being its tail. A streamed unit's
/// copy takes about as long whatever the image size, so when a block computes faster than it copies (small images,
/// or a model with large blocks) a run of streamed blocks waits for every copy, while streamed blocks between
/// resident ones copy during those blocks' compute.
pub(super) fn spread_order(n: usize) -> Vec<usize> {
    let bits = usize::BITS - n.saturating_sub(1).leading_zeros();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&u| if bits == 0 { 0 } else { u.reverse_bits() >> (usize::BITS - bits) });
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: usize = 1 << 20;

    #[test]
    fn device_pressure_tracks_allocations_and_releases_between_polls() {
        let mut b = Budget::new(8192 * MB, 256 * MB);
        b.update(1024 * MB, b.capacity, Some(FreeMemory::Nvml(600 * MB)));
        assert_eq!(b.deficit(1024 * MB, 88 * MB), 0);
        assert_eq!(b.deficit(1024 * MB, 89 * MB), MB);
        assert_eq!(b.deficit(1200 * MB, 0), 88 * MB);
        assert_eq!(b.deficit(512 * MB, 600 * MB), 0);
        b.update(512 * MB, b.capacity, Some(FreeMemory::Cuda(80 * MB)));
        assert_eq!(b.deficit(512 * MB, 0), 16 * MB);
        b.update(512 * MB, b.capacity, None);
        assert_eq!(b.deficit(512 * MB, 0), 0);
    }

    #[test]
    fn tighter_of_process_budget_and_reserve_wins() {
        let mut b = Budget::new(8192 * MB, 256 * MB);
        b.update(0, 4096 * MB, None);
        assert_eq!(b.deficit(3584 * MB, 1), 1);
        assert_eq!(b.surplus(3584 * MB, 0), 4352 * MB as i128);
        b.headroom = 6000 * MB;
        assert_eq!(b.deficit(3584 * MB, 1), 1392 * MB + 1);
    }

    #[test]
    fn extreme_byte_counts_never_reverse_memory_pressure() {
        let mut b = Budget::new(8192 * MB, isize::MAX as usize);
        b.update(usize::MAX, usize::MAX, Some(FreeMemory::Nvml(usize::MAX)));
        assert!(b.surplus(4096 * MB, MB) < 0);
        assert!(b.deficit(4096 * MB, MB) > 0);
        assert_eq!(b.deficit(usize::MAX, usize::MAX), usize::MAX);
    }

    #[test]
    fn streamed_units_are_spread_at_every_watermark() {
        for n in [0usize, 1, 2, 5, 28, 35, 50] {
            let order = spread_order(n);
            let mut seen = order.clone();
            seen.sort();
            assert_eq!(seen, (0..n).collect::<Vec<_>>());
            // with up to half the units streamed, no two of them are neighbours in run order
            for streamed in 1..=n / 2 {
                let mut s = order[n - streamed..].to_vec();
                s.sort();
                assert!(s.windows(2).all(|w| w[1] - w[0] >= 2), "{n} units, {streamed} streamed: {s:?}");
            }
        }
        assert_eq!(spread_order(8), [0, 4, 2, 6, 1, 5, 3, 7]);
    }
}
