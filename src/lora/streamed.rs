//! LoRAs on a model whose patched weights don't fit in RAM: its file stays mapped as it is, and each block is patched in
//! VRAM after every copy of it there, by the same code as [`Model::bake`](super::Model::bake) and so to the same bits. It costs
//! that work once an evaluation for each block that doesn't stay in VRAM, and RAM only for the LoRAs.
use super::{add_patches, bytes_of, elem, file_label, requantize, requantize_w6, upload, Arch, Factor, Lora, Model, Op, Patch, Weight};
use crate::cuda::{memcpy_d2d, DevBuf, Stream};
use crate::ffi::{off, DT_BF16};
use crate::offload::{available_ram, Patcher, Store, Stored};
use crate::st::{Dt, SafeTensors};
use anyhow::{anyhow, Result};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::c_void;
use std::sync::Arc;

/// RAM to leave free beside rewritten weights.
const MARGIN: u64 = 2 << 30;
/// A unit of a model's weights: its store, and its number there.
pub(super) type Unit = (usize, usize);

/// What a unit says of how its weights can change.
#[derive(Clone, Copy, Debug)]
pub(super) struct Need {
    /// RAM for its rewritten weights
    bytes: usize,
    /// It is patched on use already
    streamed: bool,
    /// Its weights have no form in RAM to patch
    converted: bool,
}

/// The units to patch on use, of those that change: all that need RAM when there isn't enough for them together. One that is
/// patched on use stays so, as the copy in RAM that it would need was too much before.
fn choose(units: &BTreeMap<Unit, Need>, free: Option<u64>) -> BTreeSet<Unit> {
    let bytes: u64 = units.values().filter(|n| !n.streamed && !n.converted).map(|n| n.bytes as u64).sum();
    let short = bytes > 0 && free.is_some_and(|f| f < bytes + MARGIN);
    units.iter().filter(|(_, n)| n.streamed || n.converted || short && n.bytes > 0).map(|(u, _)| *u).collect()
}

/// How a tensor of a unit is patched there.
enum What {
    /// int8 ConvRot with its row scales at this offset
    Int8 { scale: usize },
    /// 6-bit codes, with the offsets of both of their scales
    W6 { rel: usize, channel: usize },
    Bf16,
    /// Patched beforehand: the small tensors, norms and biases
    Done(Vec<u8>),
}

struct Job {
    tensor: String,
    at: usize,
    shape: Weight,
    patches: Vec<Patch>,
    what: What,
}

/// A store's units that are patched on use.
struct Streamed {
    arch: Arch,
    files: Arc<Vec<SafeTensors>>,
    units: HashMap<usize, Vec<Job>>,
    scratch: usize,
}

impl Patcher for Streamed {
    fn patch(&self, unit: usize, base: *mut c_void, st: &Stream) -> Result<()> {
        for j in self.units.get(&unit).into_iter().flatten() {
            let at = off(base, j.at);
            match &j.what {
                What::Int8 { scale } => requantize(self.arch, &j.tensor, at, off(base, *scale), j.shape, &j.patches, &self.files, st)?,
                What::W6 { rel, channel } => requantize_w6(self.arch, &j.tensor, at, off(base, *rel), off(base, *channel), j.shape, &j.patches, &self.files, st)?,
                What::Bf16 => {
                    let w = DevBuf::alloc_async(j.shape.values() * 2, st)?;
                    memcpy_d2d(w.ptr(), at, w.size(), st)?;
                    add_patches(&w, DT_BF16, j.shape.rows, j.shape.per_row, j.shape.kernel, &j.patches, &self.files, &j.tensor, st)?;
                    memcpy_d2d(at, w.ptr(), w.size(), st)?;
                }
                What::Done(bytes) => memcpy_d2d(at, upload(bytes, st)?.ptr(), bytes.len(), st)?,
            }
        }
        Ok(())
    }

    fn changes(&self, unit: usize) -> bool {
        self.units.contains_key(&unit)
    }

    fn scratch(&self) -> usize {
        self.scratch
    }
}

/// The tensors of its file that a patch reads.
fn reads(op: &Op) -> Vec<&String> {
    fn factor(f: &Factor) -> Vec<&String> {
        match f {
            Factor::Full(a) => vec![a],
            Factor::Pair(a, b, c) => [a, b].into_iter().chain(c).collect(),
        }
    }
    match op {
        Op::Lora { up, down, mid, dora, .. } => [up, down].into_iter().chain(mid).chain(dora).collect(),
        Op::Loha { w1, w2, tucker, dora, .. } => [&w1.0, &w1.1, &w2.0, &w2.1].into_iter().chain(tucker.iter().flat_map(|t| [&t.0, &t.1])).chain(dora).collect(),
        Op::Lokr { w1, w2, dora, .. } => factor(w1).into_iter().chain(factor(w2)).chain(dora).collect(),
        Op::Glora { a, b, dora, .. } => [&a.0, &a.1, &b.0, &b.1].into_iter().chain(dora).collect(),
        Op::Oft { blocks, dora, .. } => [blocks].into_iter().chain(dora).collect(),
        Op::Boft { blocks, rescale, dora, .. } => [blocks].into_iter().chain(rescale).chain(dora).collect(),
        Op::Diff(a) | Op::Set(a) | Op::SetLeft(a) => vec![a],
        Op::SetQuant(a, b) => vec![a, b],
    }
}

/// `file` with the tensors `names` in bf16, in RAM: converting float32 factors again on every step would cost more than adding
/// them. The file itself where they already are bf16, or where there is no room for them.
fn in_bf16(file: &SafeTensors, names: &BTreeSet<&String>) -> Result<SafeTensors> {
    let mut out = file.overlaid();
    let mut list = Vec::new();
    for n in names {
        let i = file.info(n)?;
        if matches!(i.dtype, Dt::F32 | Dt::F16) {
            list.push((n.to_string(), Dt::BF16, i.shape.clone()));
        }
    }
    let bytes: usize = list.iter().map(|(_, _, shape)| shape.iter().product::<usize>() * 2).sum();
    if list.is_empty() || available_ram().is_some_and(|free| free < bytes as u64 + MARGIN / 2) {
        return Ok(out);
    }
    out.add_memory(list.clone(), |src, name, dst| src.bf16_into(name, dst))?;
    list.iter().for_each(|(n, ..)| file.evict(n));
    Ok(out)
}

impl Model<'_> {
    /// The units that `changed` tensors are in, and which of them to patch on use.
    pub(super) fn streamed_units<'t>(&self, changed: impl Iterator<Item = &'t String>, free: Option<u64>) -> Result<(BTreeSet<Unit>, BTreeSet<Unit>)> {
        let mut units = BTreeMap::new();
        for tensor in changed {
            self.place(tensor)?;
            for &(store, unit, _) in &self.places[tensor] {
                if units.contains_key(&(store, unit)) {
                    continue;
                }
                let need = match &self.stores[store] {
                    Store::Set(w) => Need { bytes: w.bytes_to_rewrite(unit), streamed: w.is_patched_on_use(unit), converted: w.is_converted_on_read(unit)? },
                    Store::Buf(..) => Need { bytes: 0, streamed: false, converted: false },
                };
                units.insert((store, unit), need);
            }
        }
        let streamed = choose(&units, free);
        Ok((units.into_keys().collect(), streamed))
    }

    /// Patch `streamed` units on use from now on, beside those that already are, each with all of its patches in `want`.
    /// `changed` are the units where these differ from before.
    pub(super) fn patch_on_use(&mut self, changed: &BTreeSet<Unit>, streamed: &BTreeSet<Unit>, want: &BTreeMap<String, Vec<Patch>>, files: &[SafeTensors], loras: &[Lora],
        st: &Stream) -> Result<()> {
        let on_use: BTreeSet<Unit> = self.stores.iter().enumerate().flat_map(|(i, s)| {
            let Store::Set(w) = s else { return Vec::new() };
            (0..w.len()).filter(|&u| w.is_patched_on_use(u) || streamed.contains(&(i, u))).map(|u| (i, u)).collect::<Vec<_>>()
        }).collect();
        if on_use.is_empty() {
            return Ok(());
        }
        let mut units: BTreeMap<Unit, Vec<Job>> = BTreeMap::new();
        for (tensor, patches) in want {
            let Some(places) = self.places.get(tensor).filter(|p| p.iter().any(|p| on_use.contains(&(p.0, p.1)))).cloned() else { continue };
            for (i, &(store, unit, p)) in places.iter().enumerate().filter(|(_, p)| on_use.contains(&(p.0, p.1))) {
                // a tensor that is in a unit twice has its scales there twice, in the same order
                let nth = places[..i].iter().filter(|q| (q.0, q.1) == (store, unit)).count();
                let beside = |name: String| -> Result<usize> {
                    let all = self.places.get(&name).into_iter().flatten().filter(|q| (q.0, q.1) == (store, unit));
                    all.map(|q| q.2.off).nth(nth).ok_or_else(|| anyhow!("{tensor}: no {name} beside it"))
                };
                let mut shape = self.weight(tensor)?;
                let what = match p.kind {
                    Stored::Raw => {
                        let stem = tensor.strip_suffix(".weight").ok_or_else(|| anyhow!("{tensor}: not a weight"))?;
                        if self.is_w6(stem) {
                            shape = self.w6_weight(tensor, stem)?;
                            What::W6 { rel: beside(format!("{stem}.weight_s_rel"))?, channel: beside(format!("{stem}.weight_s_channel"))? }
                        } else {
                            What::Int8 { scale: beside(format!("{stem}.weight_scale"))? }
                        }
                    }
                    Stored::Bf16 if self.arch.dtype() == DT_BF16 => What::Bf16,
                    _ => What::Done(self.patched_floats(tensor, p.kind, patches, files, st)?),
                };
                let patches = if matches!(what, What::Done(_)) { Vec::new() } else { patches.clone() };
                units.entry((store, unit)).or_default().push(Job { tensor: tensor.clone(), at: p.off, shape, patches, what });
            }
        }
        let kept = (0..files.len()).map(|i| {
            let names = units.values().flatten().flat_map(|j| &j.patches).filter(|p| p.file == i).flat_map(|p| reads(&p.op)).collect();
            if self.arch.dtype() == DT_BF16 { in_bf16(&files[i], &names) } else { Ok(files[i].overlaid()) }
        }).collect::<Result<Vec<_>>>()?;
        let files = Arc::new(kept);

        let (count, tensors) = (units.len(), units.values().map(Vec::len).sum::<usize>());
        let stores: HashSet<usize> = on_use.iter().map(|u| u.0).collect();
        let mut by_store: HashMap<usize, HashMap<usize, Vec<Job>>> = HashMap::new();
        for ((store, unit), jobs) in units {
            by_store.entry(store).or_default().insert(unit, jobs);
        }
        for store in stores {
            let units = by_store.remove(&store).unwrap_or_default();
            // the weight and a patch's product in the dtype they are added in; the factors are small beside them
            let scratch = units.values().flatten().map(|j| 2 * j.shape.values() * elem(self.arch.dtype())).max().unwrap_or(0);
            let differ: Vec<usize> = changed.iter().filter(|u| u.0 == store && on_use.contains(u)).map(|u| u.1).collect();
            let Store::Set(w) = &mut self.stores[store] else { continue };
            let patcher = (!units.is_empty()).then(|| Box::new(Streamed { arch: self.arch, files: files.clone(), units, scratch }) as Box<dyn Patcher>);
            w.set_patcher(patcher, &differ)?;
        }
        if count > 0 {
            let names: Vec<String> = loras.iter().map(|l| file_label(&l.path)).collect();
            eprintln!("[lora] {}: {tensors} tensors in {count} blocks are patched each time they are copied to VRAM, as RAM can't hold them patched", names.join(", "));
        }
        Ok(())
    }

    /// What [`Model::bake`] stores for a tensor of floats: `tensor` patched, in the form of `kind`.
    pub(super) fn patched_floats(&self, tensor: &str, kind: Stored, patches: &[Patch], files: &[SafeTensors], st: &Stream) -> Result<Vec<u8>> {
        let (dt, shape) = (self.arch.dtype(), self.weight(tensor)?);
        let w = upload(&bytes_of(self.st, &self.file_name(tensor), dt)?, st)?;
        add_patches(&w, dt, shape.rows, shape.per_row, shape.kernel, patches, files, tensor, st)?;
        let mut b = vec![0u8; shape.values() * elem(dt)];
        w.download(0, &mut b, st)?;
        let v = super::decode(dt, &b);
        Ok(match kind {
            Stored::F32(add) => crate::st::f32_bytes(&v.iter().map(|x| x + add).collect::<Vec<_>>()).to_vec(),
            _ => super::encode(DT_BF16, &v),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::offload::{Layout, Plan, WeightSet};
    use crate::st::bf16_bytes;
    use std::path::PathBuf;

    const GB: usize = 1 << 30;

    #[test]
    fn blocks_stream_when_they_dont_fit_together() {
        let need = |bytes| Need { bytes, streamed: false, converted: false };
        let units = BTreeMap::from([((0, 0), need(GB)), ((0, 1), need(GB)), ((1, 0), need(0))]);
        let free = |gb: usize| Some((gb * GB) as u64);
        assert!(choose(&units, free(4)).is_empty() && choose(&units, None).is_empty());
        // one whose copy in RAM is already there is rewritten in it
        assert_eq!(choose(&units, free(3)), BTreeSet::from([(0, 0), (0, 1)]));
        let units = BTreeMap::from([((0, 0), Need { streamed: true, ..need(GB) }), ((0, 1), Need { converted: true, ..need(GB) }), ((0, 2), need(GB))]);
        assert_eq!(choose(&units, free(64)), BTreeSet::from([(0, 0), (0, 1)]));
        assert_eq!(choose(&units, free(3)), BTreeSet::from([(0, 0), (0, 1)]));
        assert_eq!(choose(&units, free(2)).len(), 3);
    }

    /// Numbers with no pattern to them, in -1..1.
    fn noise(n: usize, seed: u32) -> Vec<f32> {
        (0..n as u32).map(|i| ((i.wrapping_add(seed).wrapping_mul(2_654_435_761) >> 8) & 0xffff) as f32 / 32768.0 - 1.0).collect()
    }

    fn lora_file(tensors: &[(&str, [usize; 2], Vec<f32>)]) -> PathBuf {
        let (mut header, mut data) = (Vec::new(), Vec::new());
        for (name, [a, b], v) in tensors {
            let from = data.len();
            data.extend_from_slice(&crate::st::f32_bytes(v));
            header.push(format!("\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{a},{b}],\"data_offsets\":[{from},{}]}}", data.len()));
        }
        let json = format!("{{{}}}", header.join(","));
        let path = std::env::temp_dir().join(format!("diffusion-lora-streamed-{}.safetensors", std::process::id()));
        std::fs::write(&path, [&(json.len() as u64).to_le_bytes()[..], json.as_bytes(), &data].concat()).unwrap();
        path
    }

    /// A block's bytes come out the same rewritten in RAM and patched on use, and are the file's again without the LoRA.
    #[test]
    fn streamed_blocks_equal_baked_ones() -> Result<()> {
        crate::cuda::init(0)?;
        crate::ffi::ok(unsafe { crate::ffi::gpu_blas_init(64 << 20) }, "cublasLt init")?;
        const N: usize = 512;
        let name = |i: usize, part: &str| format!("transformer_blocks.{i}.attn.to_q.{part}");
        let mut file = SafeTensors::default();
        let list = (0..3).flat_map(|i| [(name(i, "weight"), Dt::I8, vec![N, N]), (name(i, "weight_scale"), Dt::F32, vec![N, 1]), (name(i, "bias"), Dt::BF16, vec![N])]).collect();
        file.add_memory(list, |_, name, dst| {
            let bytes = match name.rsplit('.').next() {
                Some("weight") => noise(N * N, 1).iter().map(|v| (v * 127.0) as i8 as u8).collect(),
                Some("weight_scale") => crate::st::f32_bytes(&vec![0.01; N]).to_vec(),
                _ => bf16_bytes(&noise(N, 2)),
            };
            dst.copy_from_slice(&bytes);
            Ok(())
        })?;
        let file = Arc::new(file);
        let layouts = (0..3).map(|i| {
            let mut l = Layout::new();
            l.raw(&file, "w", &[name(i, "weight")])?;
            l.raw(&file, "s", &[name(i, "weight_scale")])?;
            l.f32(&file, "b", &name(i, "bias"), 0.0)?;
            Ok(l)
        }).collect::<Result<Vec<_>>>()?;
        let path = lora_file(&[("transformer_blocks.1.attn.to_q.lora_up.weight", [N, 4], noise(N * 4, 3)), ("transformer_blocks.1.attn.to_q.lora_down.weight", [4, N], noise(4 * N, 4)),
            ("transformer_blocks.1.attn.to_q.diff_b", [N, 1], noise(N, 5))]);
        let loras = [Lora { path: path.clone(), strength: 0.5 }];
        let st = Stream::new()?;
        let mut sets = Vec::new();
        for streamed in [false, true] {
            let mut ws = WeightSet::lazy("test", file.clone(), layouts.clone(), Plan { resident: 0, slots: 2 }, 1)?;
            let mut state = super::super::State::default();
            let mut read = |loras: &[Lora]| -> Result<Vec<Vec<u8>>> {
                let stores = vec![Store::Set(&mut ws)];
                super::super::apply_with(Arch::QwenImage, &file, "", stores, &mut state, loras, &|_| false, Some(if streamed { 0 } else { u64::MAX / 2 }), &st)?;
                assert_eq!(ws.is_patched_on_use(1), streamed && !loras.is_empty());
                let mut out = Vec::new();
                // the second round finds units in slots, and copies others again
                for unit in [0, 1, 2, 0, 1, 2] {
                    let base = ws.acquire(unit, &st)?;
                    let d = DevBuf::alloc_async(ws.layouts[unit].size, &st)?;
                    memcpy_d2d(d.ptr(), base, d.size(), &st)?;
                    let l = &ws.layouts[unit];
                    let mut all = vec![0u8; d.size()];
                    d.download(0, &mut all, &st)?;
                    out.push(["w", "s", "b"].iter().flat_map(|k| all[l.off(k)..l.off(k) + l.size_of(k)].to_vec()).collect());
                    ws.release(unit, &st)?;
                }
                Ok(out)
            };
            // a block read before its LoRA can stay in RAM, where there is enough of it, and is then rewritten there
            let before = if streamed { None } else { Some(read(&[])?) };
            sets.push((before, read(&loras)?, read(&[])?));
        }
        let _ = std::fs::remove_file(path);
        let [(clean, baked, unbaked), (_, patched, restored)] = &sets[..] else { unreachable!() };
        assert!(baked == patched && unbaked == restored && clean.as_ref() == Some(restored));
        assert!(restored[1] != patched[1] && restored[0] == patched[0] && patched[1] == patched[4]);
        Ok(())
    }
}
