//! LoRAs matched to a model's tensors, for weights that don't sit in a [`Store`](crate::offload::Store) as the file has them.
use super::{add_patches, decode, encode, file_label, load_patches, model_keys, names, Arch, Lora, Patch, State, Way};
use crate::cuda::{DevBuf, Stream};
use crate::st::{Dt, SafeTensors};
use crate::ffi::DT_F16;
use anyhow::{ensure, Context, Result};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

/// Every patch of a stack of LoRAs on a model. It holds the files' mappings, not their tensors.
pub struct Patches {
    pub(super) arch: Arch,
    pub(super) prefix: String,
    pub(super) files: Vec<SafeTensors>,
    /// By the tensor's name after the prefix, in the LoRAs' order.
    pub(super) want: BTreeMap<String, Vec<Patch>>,
}

/// `v` of `rows` x `cols` with the two swapped.
fn transposed(v: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    (0..cols).flat_map(|c| (0..rows).map(move |r| v[r * cols + c])).collect()
}

impl Patches {
    /// `loras` on the tensors of `st` after `prefix` that `pick` takes. A module of no tensor here is reported, except a text
    /// encoder's, as a file can hold several encoders'.
    pub fn read(arch: Arch, st: &SafeTensors, prefix: &str, loras: &[Lora], pick: &dyn Fn(&str) -> bool) -> Result<Self> {
        let (tensors, map) = model_keys(arch, st, prefix);
        let files = loras.iter().map(|l| names::open(arch, &l.path)).collect::<Result<Vec<_>>>()?;
        let mut want: BTreeMap<String, Vec<Patch>> = BTreeMap::new();
        for (i, l) in loras.iter().enumerate() {
            let name = file_label(&l.path);
            let (patches, ignored) = load_patches(&files[i], i, &name, l.strength, arch, &map, &tensors).with_context(|| format!("reading {name}"))?;
            if ignored > 0 && !arch.is_text_encoder() {
                eprintln!("[lora] {name}: {ignored} modules not loaded (no such key in this model)");
            }
            for (t, p) in patches.into_iter().filter(|(t, _)| pick(t)) {
                want.entry(t).or_default().push(p);
            }
        }
        Ok(Patches { arch, prefix: prefix.to_string(), files, want })
    }

    /// What each tensor's patches are, for [`State`] to tell a change by.
    pub(super) fn signatures(&self, loras: &[Lora]) -> BTreeMap<String, String> {
        let one = |p: &Patch| format!("{}|{}|{:?}|{:?}|{:?}", loras[p.file].path.display(), p.strength, p.rows, p.way, p.op);
        self.want.iter().map(|(t, patches)| (t.clone(), patches.iter().map(one).collect::<Vec<_>>().join(";"))).collect()
    }

    /// The names, after the prefix, of the tensors they change.
    pub fn tensors(&self) -> impl Iterator<Item = &str> {
        self.want.keys().map(String::as_str)
    }

    /// Patch `w`, which holds `tensor` of `shape` in the dtype ComfyUI patches this model in.
    pub fn add_to(&self, tensor: &str, w: &DevBuf, shape: &[usize], st: &Stream) -> Result<()> {
        let Some(patches) = self.want.get(tensor) else { return Ok(()) };
        let rows = shape.first().copied().unwrap_or(1).max(1);
        let per_row = shape.iter().product::<usize>() / rows;
        add_patches(w, self.arch.dtype(), rows, per_row, shape.iter().skip(2).product(), patches, &self.files, tensor, st)
    }

    /// `st` with the tensors that `pick` takes patched, in RAM and rounded to the dtype ComfyUI holds them in. The others are
    /// the file's, and the RAM goes with the view: a loader that reads a part at a time takes one a part.
    pub fn overlay(&self, st: &SafeTensors, pick: &dyn Fn(&str) -> bool, s0: &Stream) -> Result<SafeTensors> {
        let (dt, held) = (self.arch.dtype(), self.arch.held());
        let mut out = st.overlaid();
        let mut list = Vec::new();
        for t in self.tensors().filter(|t| pick(t)) {
            let name = format!("{}{t}", self.prefix);
            list.push((name.clone(), if held == DT_F16 { Dt::F16 } else { Dt::BF16 }, st.info(&name)?.shape.clone()));
        }
        if list.is_empty() {
            return Ok(out);
        }
        out.add_memory(list, |src, name, dst| {
            let tensor = &name[self.prefix.len()..];
            let mut shape = src.info(name)?.shape.clone();
            let turn = self.want[tensor].iter().any(|p| p.way == Way::Transposed);
            if dt == held && !turn {
                let w = super::upload(&super::held_bytes(src, name, dt)?, s0)?;
                self.add_to(tensor, &w, &shape, s0)?;
                return w.download(0, dst, s0);
            }
            let mut v = decode(held, &encode(held, &src.f32_vec(name, false)?));
            if turn {
                ensure!(shape.len() == 2, "{name}: {shape:?} isn't a matrix");
                v = transposed(&v, shape[0], shape[1]);
                shape.swap(0, 1);
            }
            let bytes = encode(dt, &v);
            let w = super::upload(&bytes, s0)?;
            self.add_to(tensor, &w, &shape, s0)?;
            let mut bytes = bytes;
            w.download(0, &mut bytes, s0)?;
            let mut v = decode(dt, &bytes);
            if turn {
                v = transposed(&v, shape[0], shape[1]);
            }
            dst.copy_from_slice(&encode(held, &v));
            Ok(())
        })?;
        Ok(out)
    }
}

/// Bring weights that their loader transforms to `loras`: `load` gets the patches and the names, after the prefix, of the
/// tensors that differ from what is loaded, those to restore included, and loads what holds them again. Returns true if any
/// changed. Only tensors that `pick` takes are looked at.
#[allow(clippy::too_many_arguments)]
pub fn rebuild(arch: Arch, st: &SafeTensors, prefix: &str, state: &mut State, loras: &[Lora], pick: &dyn Fn(&str) -> bool, s0: &Stream,
    load: impl FnOnce(&Patches, &[String]) -> Result<()>) -> Result<bool> {
    if state.matches(loras) {
        return Ok(false);
    }
    let t0 = Instant::now();
    let patches = Patches::read(arch, st, prefix, loras, pick)?;
    let changes = state.update(loras, patches.signatures(loras), |restore, bake| {
        let changed = [restore, bake].concat();
        if changed.is_empty() {
            return Ok(());
        }
        s0.sync()?;
        load(&patches, &changed)?;
        s0.sync()
    })?;
    let (baked, restored) = changes.counts();
    if baked + restored > 0 {
        eprintln!("[lora] {} LoRAs: {baked} tensors patched, {restored} restored in {:.2}s", loras.len(), t0.elapsed().as_secs_f64());
    }
    Ok(baked + restored > 0)
}

/// Whether a LoRA file has modules for a text encoder, by the names every trainer starts them with.
pub fn names_text_encoder(path: &Path) -> Result<bool> {
    let file = SafeTensors::open(path)?;
    let any = super::module_names(&file).iter().any(|m| m.starts_with("lora_te") || m.starts_with("text_encoder"));
    Ok(any)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turning_a_matrix_twice_gives_it_back() {
        let v = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let t = transposed(&v, 2, 3);
        assert_eq!(t, [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
        assert_eq!(transposed(&t, 3, 2), v);
    }
}
