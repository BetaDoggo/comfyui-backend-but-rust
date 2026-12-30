//! Residency decisions for the legacy planner. No device or checkpoint required.
#[derive(Debug, PartialEq, Eq)]
pub struct Plan {
    pub resident: usize,
    pub slots: usize,
}

pub(super) fn plan_sizes(sizes: impl ExactSizeIterator<Item = usize> + Clone, budget: usize, slots: usize) -> Plan {
    let n = sizes.len();
    if sizes.clone().try_fold(budget, usize::checked_sub).is_some() {
        return Plan { resident: n, slots: 0 };
    }
    // A running set needs at least one slot even when the requested budget is zero.
    // Zero slots is reserved for a parked set or one that's entirely resident.
    let slots = slots.clamp(1, n);
    let largest = sizes.clone().max().unwrap_or(0);
    let mut room = budget.saturating_sub(largest.saturating_mul(slots));
    let mut resident = 0;
    for size in sizes {
        let Some(left) = room.checked_sub(size) else { break };
        room = left;
        resident += 1;
    }
    Plan { resident, slots: slots.min(n - resident) }
}

impl Plan {
    /// Lazy sets interleave transfers with computation. The plan budgets for the
    /// resident prefix, so fall back to that prefix if spreading costs more.
    pub(super) fn streamed(&self, sizes: impl ExactSizeIterator<Item = usize>) -> Vec<usize> {
        let n = sizes.len();
        let out = n.saturating_sub(self.resident);
        let mut streamed = Vec::with_capacity(out);
        let mut prefix = 0u128;
        let mut spread = 0u128;
        let mut cursor = 0;
        for (i, size) in sizes.enumerate() {
            if i < self.resident {
                prefix += size as u128;
            }
            // Equivalent to comparing floor((i + 1) * out / n) with floor(i * out / n).
            if cursor >= n - out {
                cursor -= n - out;
                streamed.push(i);
            } else {
                cursor += out;
                spread += size as u128;
            }
        }
        if spread > prefix {
            return (self.resident..n).collect();
        }
        streamed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_partial_residency_needs_a_ring() {
        assert_eq!(plan_sizes([].into_iter(), 0, 2), Plan { resident: 0, slots: 0 });
        assert_eq!(plan_sizes([3, 5, 2].into_iter(), 10, 2), Plan { resident: 3, slots: 0 });
        assert_eq!(plan_sizes([4; 4].into_iter(), 12, 0), Plan { resident: 2, slots: 1 });
        assert_eq!(plan_sizes([4; 4].into_iter(), 12, 2), Plan { resident: 1, slots: 2 });
        assert_eq!(plan_sizes([4; 4].into_iter(), 0, 2), Plan { resident: 0, slots: 2 });
    }

    #[test]
    fn totals_and_slot_bytes_cannot_wrap_into_the_budget() {
        let sizes = [usize::MAX, 2];
        let p = plan_sizes(sizes.into_iter(), usize::MAX, usize::MAX);
        assert_eq!(p, Plan { resident: 0, slots: 2 });
    }

    #[test]
    fn lazy_placement_respects_the_planned_bytes() {
        let sizes = [1, 1, 8, 8];
        let p = plan_sizes(sizes.into_iter(), 10, 1);
        assert_eq!(p, Plan { resident: 2, slots: 1 });
        assert_eq!(p.streamed(sizes.into_iter()), [2, 3]);
        assert_eq!(p.streamed([8, 8, 1, 1].into_iter()), [1, 3]);
    }

    #[test]
    fn uniform_blocks_keep_the_original_overlap_schedule() {
        for n in 0..=96 {
            for resident in 0..=n {
                let p = Plan { resident, slots: 0 };
                let out = n - resident;
                let expected: Vec<_> = (0..n).filter(|i| (i + 1) * out / n > i * out / n).collect();
                assert_eq!(p.streamed(std::iter::repeat_n(4, n)), expected);
            }
        }
    }
}
