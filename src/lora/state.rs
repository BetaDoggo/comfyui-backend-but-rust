//! Host-side bookkeeping for in-place LoRA updates.
use anyhow::Result;
use std::collections::BTreeMap;
use std::path::PathBuf;

/// A LoRA this engine can't apply as written. The message is for the user.
#[derive(Debug)]
pub struct Unsupported(pub String);

impl std::fmt::Display for Unsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Unsupported {}

#[derive(Clone, Debug, PartialEq)]
pub struct Lora {
    pub path: PathBuf,
    pub strength: f32,
}

/// Tensor names relative to the model prefix, reported only after a successful update.
#[derive(Default, Debug)]
pub(crate) struct Changes {
    baked: Vec<String>,
    restored: Vec<String>,
}

impl Changes {
    pub(crate) fn names(&self) -> impl Iterator<Item = &str> {
        self.baked.iter().chain(&self.restored).map(String::as_str)
    }

    pub(crate) fn counts(&self) -> (usize, usize) {
        (self.baked.len(), self.restored.len())
    }
}

/// What is currently baked into a model.
#[derive(Default)]
pub struct State {
    stack: Vec<Lora>,
    dirty: bool,
    /// Each tensor that may differ from the file. A missing signature means an interrupted write.
    baked: BTreeMap<String, Option<String>>,
}

impl State {
    pub(crate) fn matches(&self, loras: &[Lora]) -> bool {
        !self.dirty && self.stack == loras
    }

    /// A failed change must not make a retry look like a cache hit, even for an empty stack.
    pub(crate) fn invalidate_stack(&mut self) {
        self.dirty = true;
    }

    /// A new weight set starts from the file. Other stores still carry their baked patches.
    pub(crate) fn forget_store(&mut self, prefix: &str) {
        self.baked.retain(|name, _| !name.starts_with(prefix));
        self.invalidate_stack();
    }

    /// Publish signatures only after the caller has completed all writes, synchronization and ring restarts.
    /// On error the old and new names must both be known so even an empty retry can restore every touched tensor.
    pub(crate) fn update(
        &mut self,
        loras: &[Lora],
        desired: BTreeMap<String, String>,
        apply: impl FnOnce(&[String], &[String]) -> Result<()>,
    ) -> Result<Changes> {
        let restore: Vec<_> = self.baked.keys().filter(|k| !desired.contains_key(*k)).cloned().collect();
        let bake: Vec<_> = desired.iter()
            .filter(|(k, sig)| self.baked.get(*k).and_then(Option::as_ref) != Some(*sig))
            .map(|(k, _)| k.clone())
            .collect();
        self.invalidate_stack();
        for name in restore.iter().chain(&bake) {
            self.baked.insert(name.clone(), None);
        }
        apply(&restore, &bake)?;
        self.baked = desired.into_iter().map(|(k, sig)| (k, Some(sig))).collect();
        self.stack = loras.to_vec();
        self.dirty = false;
        Ok(Changes { baked: bake, restored: restore })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stack() -> Vec<Lora> {
        vec![Lora { path: "adapter".into(), strength: 0.75 }]
    }

    fn signatures() -> BTreeMap<String, String> {
        BTreeMap::from([("blocks.4".into(), "a".into()), ("refiner.blocks.0".into(), "b".into())])
    }

    fn loaded() -> State {
        let mut state = State::default();
        assert_eq!(state.update(&stack(), signatures(), |_, _| Ok(())).unwrap().counts(), (2, 0));
        assert!(state.matches(&stack()));
        state
    }

    #[test]
    fn rebuilding_h3_blocks_keeps_refiner_patches() {
        let mut state = loaded();
        state.forget_store("blocks.");
        assert!(!state.matches(&stack()));
        let changes = state.update(&stack(), signatures(), |restore, bake| {
            assert!(restore.is_empty());
            assert_eq!(bake, ["blocks.4"]);
            Ok(())
        }).unwrap();
        assert_eq!(changes.counts(), (1, 0));
        assert_eq!(changes.names().collect::<Vec<_>>(), ["blocks.4"]);
    }

    #[test]
    fn second_restore_failure_requires_repair_even_for_the_old_stack() {
        let mut state = loaded();
        let mut weights = signatures();
        let failure = state.update(&[], BTreeMap::new(), |restore, _| {
            assert_eq!(restore.len(), 2);
            weights.remove(&restore[0]);
            anyhow::bail!("second restore failed");
        });
        assert!(failure.is_err());
        assert!(!state.matches(&stack()) && !state.matches(&[]));
        assert_ne!(weights, signatures());
        let original = signatures();
        state.update(&stack(), original.clone(), |_, bake| {
            for key in bake {
                weights.insert(key.clone(), original[key].clone());
            }
            Ok(())
        }).unwrap();
        assert_eq!(weights, original);
        assert!(state.matches(&stack()));
    }

    #[test]
    fn failed_replacement_or_sync_never_publishes_partial_signatures() {
        for fail_before_sync in [true, false] {
            let mut state = loaded();
            let mut weights = signatures();
            let mut scales = weights.clone();
            let replacement = BTreeMap::from([("blocks.4".into(), "changed".into()), ("new".into(), "c".into())]);
            let error = state.update(&stack(), replacement.clone(), |restore, bake| {
                for key in restore {
                    weights.remove(key);
                    scales.remove(key);
                }
                for key in bake {
                    weights.insert(key.clone(), replacement[key].clone());
                    if fail_before_sync && key == "new" {
                        anyhow::bail!("scale write failed");
                    }
                    scales.insert(key.clone(), replacement[key].clone());
                }
                anyhow::bail!("final synchronization failed");
            });
            assert!(error.is_err());
            assert_eq!(weights != scales, fail_before_sync);
            assert!(!state.matches(&stack()) && !state.matches(&[]));
            let changes = state.update(&[], BTreeMap::new(), |restore, _| {
                for key in restore {
                    weights.remove(key);
                    scales.remove(key);
                }
                Ok(())
            }).unwrap();
            assert_eq!(changes.counts(), (0, 3));
            assert!(changes.names().any(|t| t == "new"));
            assert!(weights.is_empty() && scales.is_empty());
            assert!(state.matches(&[]));
        }
    }
}
