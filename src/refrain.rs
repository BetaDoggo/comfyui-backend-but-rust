//! Refrain (https://huggingface.co/0ppxnhximxr/Refrain): 28 of Anima-2.9B's 40 blocks, some of them run again, with
//! SnapRef's reference pictures built in, as its ComfyUI node runs it.
//!
//! One file holds the backbone and two *routes*, each a set of trained corrections over it:
//!
//! * **Main**: twelve blocks spread over the depth run once, twice or three times in a row (one, two or three
//!   *passes*).
//! * **Duo**, for two characters: blocks 8 to 19 run as a group, once per pass.
//!
//! So a model evaluation is a list of [`Visit`]s, 28, 40 or 52 of them. Every visit adds the route's small `base_lora` to
//! the output projections. A block that can repeat also adds a *depth code* to its modulation's input, by its visit and
//! the number of passes. A first visit runs the adapter's LoRAs, as SnapRef's do. A repeated one runs none of them: it
//! has its own second modulation layer, and a gate and a LoRA on each output projection. On Main, a repeated visit that
//! reads pictures also runs a *reader*, which moves each token and head between attention over the image and the
//! pictures together and over the image alone.
//!
//! The pictures run through the same visits, once per generation, and every visit keeps its own keys and values.
//!
//! The file becomes an ordinary 28-block Anima in RAM ([`prepare`]), so the text encoder, LoRAs, int8 weights and
//! streaming are Anima's. The model code is in [`crate::anima`].

use crate::cuda::{DevBuf, Stream};
use crate::ffi::PM;
use crate::snapref::{Mat, Module};
use crate::st::{f32_bytes, Dt, SafeTensors};
use anyhow::{anyhow, bail, Result};
use half::bf16;
use std::collections::HashMap;

/// The backbone's blocks.
pub const BLOCKS: usize = 28;
/// The slots of the 40-block model that repeat the block before them on Main.
const INSERTED: [usize; 12] = [2, 5, 8, 11, 14, 17, 21, 24, 27, 30, 33, 36];
/// Slots 20 to 31 repeat Duo's middle twelve blocks, and slots from 32 on are its last eight.
const DUO_REPEATS: std::ops::Range<usize> = 20..32;
const DUO_FIRST: usize = 8;
/// Passes the node offers, and its default.
pub const PASSES: std::ops::RangeInclusive<usize> = 1..=3;
pub const DEFAULT_PASSES: usize = 2;
/// Most pictures (`MAX_REFERENCES`).
pub const MAX_REFERENCES: usize = 8;
/// RoPE frame of the pictures (`ref_t`).
pub const REF_T: f32 = 10.0;
/// The picture's most megapixels (`encode_image`).
pub const MEGAPIXELS: f64 = 1.0;
/// Beside other roles, a style picture is read from this slot on (`reads_reference`).
const STYLE_FROM: usize = 14;
/// Values an FP8 file's scale covers (`codec.BLOCK`).
const FP8_GROUP: usize = 128;
const WIDTH: usize = crate::anima::WIDTH;
const HEADS: usize = 16;
/// Rows of the mode embedding, and columns of the reader's `role`.
const MODES: [&str; 5] = ["cs", "char", "style", "duo", "mix"];
/// The output projections, which every correction acts on.
const OUTS: [(Module, &str); 3] =
    [(Module::SelfOut, "self_attn__output_proj"), (Module::CrossOut, "cross_attn__output_proj"), (Module::Mlp2, "mlp__layer2")];

/// Which set of corrections runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Route {
    Main,
    /// Two characters.
    Duo,
}

impl Route {
    fn prefix(self) -> &'static str {
        match self {
            Route::Main => "main.",
            Route::Duo => "duo.",
        }
    }

    /// The route a mode of [`route`] runs on.
    pub fn of(mode: &str) -> Self {
        if mode == "duo" { Route::Duo } else { Route::Main }
    }
}

/// One run of a block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Visit {
    pub block: usize,
    /// Its place in the 40-call schedule the corrections were trained in, the same for a third visit as for the second.
    pub slot: usize,
    /// 0 for the block's first visit, 1 and 2 for repeats.
    pub visit: usize,
    /// The block can repeat, so it takes a depth code, at one pass too.
    coded: bool,
}

/// The block that Main's slot `slot` runs (`ORIGINAL`).
fn main_block(slot: usize) -> usize {
    let kept = if INSERTED.contains(&slot) { slot - 1 } else { slot };
    kept - INSERTED.iter().filter(|&&i| i < kept).count()
}

/// The visits of one model evaluation, in order (`schedule.slots`).
pub fn schedule(route: Route, passes: usize) -> Vec<Visit> {
    let mut out = Vec::new();
    match route {
        Route::Main => {
            for slot in 0..40 {
                let block = main_block(slot);
                let coded = INSERTED.contains(&slot) || INSERTED.contains(&(slot + 1));
                if INSERTED.contains(&slot) {
                    out.extend((1..passes).map(|visit| Visit { block, slot, visit, coded }));
                } else {
                    out.push(Visit { block, slot, visit: 0, coded });
                }
            }
        }
        Route::Duo => {
            let middle = DUO_FIRST..DUO_FIRST + DUO_REPEATS.len();
            out.extend((0..middle.end).map(|b| Visit { block: b, slot: b, visit: 0, coded: middle.contains(&b) }));
            for visit in 1..passes {
                out.extend(DUO_REPEATS.map(|slot| Visit { block: slot - DUO_REPEATS.start + DUO_FIRST, slot, visit, coded: true }));
            }
            out.extend((middle.end..BLOCKS).map(|b| Visit { block: b, slot: b + 12, visit: 0, coded: false }));
        }
    }
    out
}

/// The node's `route`: the mode the pictures are read in (`cs`, `char`, `style`, `mix`, or `duo` for two characters), and
/// each picture's place in the request and role, characters before styles. `roles` are `cs`, `char` or `style`, and all
/// `mode` unless that is `mix`.
pub fn route(roles: &[&str], mode: &str, two_characters: bool) -> Result<(String, Vec<(usize, String)>)> {
    if !["cs", "char", "style", "mix"].contains(&mode) {
        bail!("Refrain: unknown reference mode {mode} (cs, char, style or mix)");
    }
    if roles.is_empty() || roles.len() > MAX_REFERENCES {
        bail!("Refrain takes 1 to {MAX_REFERENCES} pictures ({} given; an IMAGE batch counts every picture in it)", roles.len());
    }
    if let Some(r) = roles.iter().find(|r| !["cs", "char", "style"].contains(r)) {
        bail!("Refrain: unknown picture role {r} (cs, char or style)");
    }
    let styles = roles.iter().enumerate().filter(|(_, r)| **r == "style").map(|(i, _)| (i, "style".to_string()));
    let characters = roles.iter().enumerate().filter(|(_, r)| **r != "style");
    if two_characters && mode != "style" {
        let n = characters.clone().count();
        if n != 2 {
            bail!("Refrain: two characters needs exactly two character pictures, one per person ({n} given). Set the others to \
                style in Mix, or turn it off for several views of one person.");
        }
        let people = characters.map(|(i, r)| (i, if *r == "cs" { "duo" } else { "char_duo" }.to_string()));
        return Ok(("duo".into(), people.chain(styles).collect()));
    }
    let ordered = characters.map(|(i, r)| (i, r.to_string())).chain(styles).collect();
    // pictures of one role in Mix are read as that role's own mode
    let one = roles.iter().all(|r| *r == roles[0]);
    Ok((if mode == "mix" && one { roles[0] } else { mode }.to_string(), ordered))
}

/// The first slot that reads a picture of `role` in `mode`.
pub fn first_slot(mode: &str, role: &str) -> usize {
    if role == "style" && matches!(mode, "mix" | "duo") { STYLE_FROM } else { 0 }
}

/// Two characters side by side (the node's Placement): in the visits it covers, each side of the image reads its own
/// character's picture, and every style picture. Attention within the image stays whole.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Placement {
    /// The first character is on the right.
    pub first_right: bool,
    /// Where the sides meet, from the left edge: 0.25 to 0.75.
    pub divider: f64,
    /// Every visit, or the middle twelve blocks' only.
    pub all_blocks: bool,
}

impl Placement {
    pub fn check(&self) -> Result<()> {
        if !(0.25..=0.75).contains(&self.divider) {
            bail!("Refrain: the divider is {} (0.25 to 0.75)", self.divider);
        }
        Ok(())
    }

    /// The first token column of the right side in an image `width` tokens wide, if `slot` splits.
    pub fn cut(&self, slot: usize, width: usize) -> Option<usize> {
        if width < 2 || !(self.all_blocks || (DUO_FIRST..DUO_REPEATS.end).contains(&slot)) {
            return None;
        }
        Some(((width as f64 * self.divider).round_ties_even() as usize).clamp(1, width - 1))
    }

    /// The character picture (0 or 1) that side `side` (0 left, 1 right) reads.
    pub fn character(&self, side: usize) -> usize {
        side ^ self.first_right as usize
    }
}

/// Whether these are a Refrain file's tensors.
pub fn is_refrain(has: impl Fn(&str) -> bool) -> bool {
    has("shared.net.blocks.0.mlp.layer1.weight") && has("main.depth.visit") && has("duo.depth.visit")
}

/// `float8_e4m3fn` times a float32 scale per [`FP8_GROUP`] values, as bf16 (`codec.dequant`).
fn dequant(q: &[u8], scales: &[f32], out: &mut [u8]) {
    let table: Vec<f32> = (0..=255u8).map(crate::snapref::e4m3).collect();
    for ((q, s), out) in q.chunks_exact(FP8_GROUP).zip(scales).zip(out.chunks_exact_mut(FP8_GROUP * 2)) {
        for (q, out) in q.iter().zip(out.chunks_exact_mut(2)) {
            out.copy_from_slice(&bf16::from_f32(table[*q as usize] * s).to_le_bytes());
        }
    }
}

/// An FP8 tensor's scales: `<group>.scale.<name>` for `<group>.<name>`.
fn fp8_scales(st: &SafeTensors, key: &str) -> Result<Vec<f32>> {
    let (group, name) = key.split_once('.').ok_or_else(|| anyhow!("{key}: unexpected key"))?;
    let s = st.f32_vec(&format!("{group}.scale.{name}"), false)?;
    if s.len() * FP8_GROUP != st.info(key)?.numel() {
        bail!("{key}: {} FP8 scales", s.len());
    }
    Ok(s)
}

/// Name the backbone as Anima's files do (`net.blocks.0` to `27`), an FP8 file's weights read as bf16. The routes keep
/// their names.
pub fn prepare(st: &mut SafeTensors) -> Result<()> {
    let fp8: Vec<(String, Dt, Vec<usize>)> = st.tensors.iter().filter(|(k, i)| k.starts_with("shared.net.") && i.dtype == Dt::F8)
        .map(|(k, i)| (k.clone(), Dt::BF16, i.shape.clone())).collect();
    if !fp8.is_empty() {
        let t0 = std::time::Instant::now();
        let n = fp8.len();
        st.add_memory(fp8, |st, key, dst| {
            let (q, scales) = (st.bytes(key)?, fp8_scales(st, key)?);
            let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
            let groups = scales.len().div_ceil(threads).max(1);
            std::thread::scope(|sc| {
                for ((q, s), d) in q.chunks(groups * FP8_GROUP).zip(scales.chunks(groups)).zip(dst.chunks_mut(groups * FP8_GROUP * 2)) {
                    sc.spawn(move || dequant(q, s, d));
                }
            });
            st.evict(key);
            Ok(())
        })?;
        eprintln!("[refrain] {n} FP8 weights read as bf16 in {:.1}s", t0.elapsed().as_secs_f64());
    }
    let mut renamed = HashMap::with_capacity(st.tensors.len());
    for (key, info) in std::mem::take(&mut st.tensors) {
        let name = match key.strip_prefix("shared.net.") {
            Some(rest) => match rest.strip_prefix("blocks.").and_then(|r| r.split_once('.')) {
                Some((slot, module)) => {
                    let slot: usize = slot.parse().map_err(|_| anyhow!("{key}: bad block index"))?;
                    if slot >= 40 || INSERTED.contains(&slot) {
                        bail!("{key}: not one of the blocks Refrain keeps");
                    }
                    format!("net.blocks.{}.{module}", main_block(slot))
                }
                None => format!("net.{rest}"),
            },
            None => key,
        };
        renamed.insert(name, info);
    }
    st.tensors = renamed;
    let n = crate::anima::n_blocks(st)?;
    if n != BLOCKS {
        bail!("a Refrain file with {n} blocks instead of {BLOCKS}");
    }
    Ok(())
}

/// A matrix's values as bf16 bits, its rows and columns.
fn matrix(st: &SafeTensors, key: &str) -> Result<(Vec<u16>, usize, usize)> {
    let i = st.info(key)?;
    let &[rows, cols] = i.shape.as_slice() else { bail!("{key}: expected a matrix, got shape {:?}", i.shape) };
    let bits = |b: &[u8]| b.chunks_exact(2).map(|c| u16::from_le_bytes([c[0], c[1]])).collect();
    let values = match i.dtype {
        Dt::BF16 => bits(st.bytes(key)?),
        Dt::F8 => {
            let mut b = vec![0u8; i.numel() * 2];
            dequant(st.bytes(key)?, &fp8_scales(st, key)?, &mut b);
            bits(&b)
        }
        Dt::F32 => st.f32_vec(key, false)?.iter().map(|v| bf16::from_f32(*v).to_bits()).collect(),
        d => bail!("{key}: unsupported dtype {d:?}"),
    };
    Ok((values, rows, cols))
}

fn u16_bytes(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// A device buffer being filled on the host.
#[derive(Default)]
struct Host(Vec<u8>);

impl Host {
    fn push(&mut self, b: &[u8]) -> usize {
        let at = self.0.len().next_multiple_of(256);
        self.0.resize(at, 0);
        self.0.extend_from_slice(b);
        at
    }

    fn upload(&self, s0: &Stream) -> Result<DevBuf> {
        let d = DevBuf::alloc(self.0.len().max(1))?;
        d.upload(0, &self.0, s0)?;
        s0.sync()?;
        Ok(d)
    }
}

/// One LoRA of a projection: the keys of each part's down and up matrices, and what its up is multiplied by.
struct Lora {
    parts: Vec<(String, String)>,
    scale: f32,
}

/// Several LoRAs on one projection as one of their summed rank: their down matrices stacked, their up matrices side by
/// side. The sum of their deltas in one bf16 rounding, where the node adds them one after another.
fn stack(st: &SafeTensors, host: &mut Host, loras: &[Lora]) -> Result<Mat> {
    let parts = loras[0].parts.len();
    let (mut down_all, mut up_at) = (Vec::new(), [0usize; 3]);
    let (mut rank, mut k, mut n) = (0, 0, 0);
    for p in 0..parts {
        let loaded = loras.iter().map(|l| {
            let (down, r, kk) = matrix(st, &l.parts[p].0)?;
            let (mut up, nn, r2) = matrix(st, &l.parts[p].1)?;
            if r != r2 {
                bail!("{}: mismatched LoRA shapes", l.parts[p].0);
            }
            if l.scale != 1.0 {
                up.iter_mut().for_each(|v| *v = bf16::from_f32(bf16::from_bits(*v).to_f32() * l.scale).to_bits());
            }
            Ok((down, up, r, kk, nn))
        }).collect::<Result<Vec<_>>>()?;
        let total: usize = loaded.iter().map(|l| l.2).sum();
        if p == 0 {
            (rank, k, n) = (total, loaded[0].3, loaded[0].4);
        }
        if total != rank || loaded.iter().any(|l| (l.3, l.4) != (k, n)) {
            bail!("{}: mismatched LoRA shapes", loras[0].parts[p].0);
        }
        let mut up = Vec::with_capacity(n * rank);
        for row in 0..n {
            for (_, u, r, _, _) in &loaded {
                up.extend_from_slice(&u[row * r..(row + 1) * r]);
            }
        }
        up_at[p] = host.push(&u16_bytes(&up));
        for (down, ..) in &loaded {
            down_all.extend_from_slice(down);
        }
    }
    Ok(Mat { down: host.push(&u16_bytes(&down_all)), up: up_at, parts, rank, k, n, scale: 1.0 })
}

/// The adapter branches a first visit runs, after `base_lora`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Branches {
    /// None: no pictures.
    Base,
    /// The image, beside pictures.
    Target,
    /// The image while it reads two characters.
    TargetDuo,
    /// A picture as character, or character and style.
    Reference,
    ReferenceStyle,
    /// A picture of one of two characters.
    ReferenceDuo,
}

impl Branches {
    /// The branches that encode a picture of `role`.
    pub fn of_role(role: &str) -> Self {
        match role {
            "style" => Branches::ReferenceStyle,
            "duo" | "char_duo" => Branches::ReferenceDuo,
            _ => Branches::Reference,
        }
    }

    fn names(self) -> &'static [&'static str] {
        match self {
            Branches::Base => &[],
            Branches::Target => &["tgt"],
            Branches::TargetDuo => &["tgt", "branch__duo_tgt"],
            Branches::Reference => &["ref"],
            Branches::ReferenceStyle => &["ref", "branch__style"],
            Branches::ReferenceDuo => &["ref", "branch__duo_ref"],
        }
    }
}

/// The LoRAs of every block's first visit, in VRAM.
pub struct First {
    pub branches: Branches,
    pub buf: DevBuf,
    mats: HashMap<(usize, Module), Mat>,
    pub max_rank: usize,
}

impl First {
    pub fn load(st: &SafeTensors, route: Route, branches: Branches, s0: &Stream) -> Result<Self> {
        let p = route.prefix();
        let modules: [(Module, &[&str]); 6] = [
            (Module::SelfQkv, &["self_attn__q_proj", "self_attn__k_proj", "self_attn__v_proj"]),
            (Module::SelfOut, &["self_attn__output_proj"]),
            (Module::CrossQ, &["cross_attn__q_proj"]),
            (Module::CrossOut, &["cross_attn__output_proj"]),
            (Module::Mlp1, &["mlp__layer1"]),
            (Module::Mlp2, &["mlp__layer2"]),
        ];
        let (mut host, mut mats, mut max_rank) = (Host::default(), HashMap::new(), 0);
        for b in 0..BLOCKS {
            for (module, names) in modules {
                let mut loras = Vec::new();
                if OUTS.iter().any(|(m, _)| *m == module) {
                    let root = format!("{p}base_lora.{b}__{}", names[0]);
                    loras.push(Lora { parts: vec![(format!("{root}_down"), format!("{root}_up"))], scale: 1.0 });
                }
                for branch in branches.names() {
                    let roots: Vec<String> = names.iter().map(|m| format!("{p}adapter.{branch}__blocks__{b}__{m}")).collect();
                    match roots.iter().filter(|r| st.has(&format!("{r}__down"))).count() {
                        0 => {}
                        n if n == roots.len() => {
                            loras.push(Lora { parts: roots.iter().map(|r| (format!("{r}__down"), format!("{r}__up"))).collect(), scale: 1.0 })
                        }
                        _ => bail!("{}: some but not all of the projections run together", roots[0]),
                    }
                }
                if !loras.is_empty() {
                    let mat = stack(st, &mut host, &loras)?;
                    max_rank = max_rank.max(mat.rank);
                    mats.insert((b, module), mat);
                }
            }
        }
        Ok(First { branches, buf: host.upload(s0)?, mats, max_rank })
    }
}

/// Where a repeated slot's own weights are in [`Loops::buf`].
struct Repeat {
    /// bf16 [3 * 6144, 256]: the three modulations' second layers, as the blocks' `w_mod_2`
    modulation: usize,
    /// f32 [3]: the output projections' gates
    gates: usize,
    mats: [Mat; 3],
    /// Main's reader: `location` (bf16 [16, 2048]), `time` (f32 [16, 2048]) and `role` (f32 [16, 5])
    reader: Option<[usize; 3]>,
}

/// A route's visits at a number of passes, and what they need besides the blocks and [`First`], in VRAM.
pub struct Loops {
    pub route: Route,
    pub passes: usize,
    pub visits: Vec<Visit>,
    pub buf: DevBuf,
    /// f32 [2048] per visit that takes one
    codes: Vec<Option<usize>>,
    repeats: HashMap<usize, Repeat>,
    /// bf16 [4, 2048]
    modes: usize,
    /// i32 0, 1, 2: the rows [`Loops::gates`] go to
    rows: usize,
    pub max_rank: usize,
}

/// A repeated visit's reader, in VRAM.
pub struct Reader {
    pub location: PM,
    pub time: PM,
    pub role: PM,
}

impl Loops {
    pub fn load(st: &SafeTensors, route: Route, passes: usize, s0: &Stream) -> Result<Self> {
        if !PASSES.contains(&passes) {
            bail!("Refrain runs 1, 2 or 3 passes, not {passes}");
        }
        let p = route.prefix();
        let visits = schedule(route, passes);
        let mut host = Host::default();
        let floats = |key: String, n: usize| -> Result<Vec<f32>> {
            let v = st.f32_vec(&key, false)?;
            if v.len() != n {
                bail!("{key}: {} values, not {n}", v.len());
            }
            Ok(v)
        };
        let table = |name: &str| floats(format!("{p}depth.{name}"), BLOCKS * 3 * WIDTH);
        let (total, visit) = (table("total")?, table("visit")?);
        let codes = visits.iter().map(|v| v.coded.then(|| {
            let row = |t: &[f32], i: usize| t[(v.block * 3 + i) * WIDTH..][..WIDTH].to_vec();
            let code: Vec<f32> = row(&total, passes - 1).iter().zip(row(&visit, v.visit)).map(|(a, b)| a + b).collect();
            host.push(&f32_bytes(&code))
        })).collect();
        let (mut repeats, mut max_rank) = (HashMap::new(), 0);
        for v in visits.iter().filter(|v| v.visit == 1) {
            let root = format!("{p}repeat.{}__", v.slot);
            let mut modulation = Vec::new();
            for m in ["self_attn", "cross_attn", "mlp"] {
                let key = format!("{root}adaln_modulation_{m}__2__weight");
                let (w, rows, cols) = matrix(st, &key)?;
                if (rows, cols) != (3 * WIDTH, 256) {
                    bail!("{key}: shape [{rows}, {cols}]");
                }
                modulation.extend(w);
            }
            let (mut gates, mut mats) = (Vec::new(), Vec::new());
            for (_, name) in OUTS {
                let gate = floats(format!("{root}{name}_gate"), 1)?[0];
                if !gate.is_normal() {
                    bail!("{root}{name}_gate is {gate}");
                }
                // gate * (W a + base a) + up down a = gate * (W a + base a + (up / gate) down a), and the gate joins the
                // modulation's, so that the residual stays one operation
                let base = format!("{p}base_lora.{}__{name}", v.block);
                let mat = stack(st, &mut host, &[
                    Lora { parts: vec![(format!("{base}_down"), format!("{base}_up"))], scale: 1.0 },
                    Lora { parts: vec![(format!("{root}{name}_down"), format!("{root}{name}_up"))], scale: 1.0 / gate },
                ])?;
                max_rank = max_rank.max(mat.rank);
                gates.push(gate);
                mats.push(mat);
            }
            let reader = match route {
                Route::Main => {
                    let r = format!("{p}repeat.reader_{}_", v.slot);
                    let (location, rows, cols) = matrix(st, &format!("{r}location"))?;
                    if (rows, cols) != (HEADS, WIDTH) {
                        bail!("{r}location: shape [{rows}, {cols}]");
                    }
                    let time = floats(format!("{r}time"), HEADS * WIDTH)?;
                    let role = floats(format!("{r}role"), HEADS * MODES.len())?;
                    Some([host.push(&u16_bytes(&location)), host.push(&f32_bytes(&time)), host.push(&f32_bytes(&role))])
                }
                Route::Duo => None,
            };
            let mats: [Mat; 3] = mats.try_into().map_err(|_| anyhow!("three output projections"))?;
            repeats.insert(v.slot, Repeat { modulation: host.push(&u16_bytes(&modulation)), gates: host.push(&f32_bytes(&gates)), mats, reader });
        }
        let (modes, rows, cols) = matrix(st, &format!("{p}adapter.mode_embed"))?;
        if (rows, cols) != (4, WIDTH) {
            bail!("{p}adapter.mode_embed: shape [{rows}, {cols}]");
        }
        let modes = host.push(&u16_bytes(&modes));
        let rows = host.push(&[0i32, 1, 2].iter().flat_map(|r| r.to_le_bytes()).collect::<Vec<u8>>());
        Ok(Loops { route, passes, buf: host.upload(s0)?, visits, codes, repeats, modes, rows, max_rank })
    }

    /// Visit `i`'s depth code (f32), if it takes one.
    pub fn code(&self, i: usize) -> Option<PM> {
        self.codes[i].map(|at| self.buf.at(at))
    }

    fn repeat(&self, i: usize) -> Option<&Repeat> {
        let v = self.visits[i];
        if v.visit == 0 { None } else { self.repeats.get(&v.slot) }
    }

    /// The second modulation layers of visit `i`, if it is a repeat: the block's own otherwise.
    pub fn modulation(&self, i: usize) -> Option<PM> {
        self.repeat(i).map(|r| self.buf.at(r.modulation))
    }

    /// The factors on visit `i`'s three modulation gates (f32) and the rows they go to (i32), if it is a repeat.
    pub fn gates(&self, i: usize) -> Option<(PM, PM)> {
        self.repeat(i).map(|r| (self.buf.at(r.gates), self.buf.at(self.rows)))
    }

    /// The LoRA on a projection in visit `i`, and the buffer it is in.
    pub fn mat<'a>(&'a self, first: &'a First, i: usize, module: Module) -> Option<(&'a DevBuf, &'a Mat)> {
        match self.repeat(i) {
            Some(r) => OUTS.iter().position(|(m, _)| *m == module).map(|j| (&self.buf, &r.mats[j])),
            None => first.mats.get(&(self.visits[i].block, module)).map(|m| (&first.buf, m)),
        }
    }

    /// Visit `i`'s reader, if it has one.
    pub fn reader(&self, i: usize) -> Option<Reader> {
        let [l, t, r] = self.repeat(i)?.reader?;
        Some(Reader { location: self.buf.at(l), time: self.buf.at(t), role: self.buf.at(r) })
    }

    /// The mode embedding a picture of `role` is encoded with (`char_duo`: `char`'s).
    pub fn mode_embed(&self, role: &str) -> Result<PM> {
        let role = if role == "char_duo" { "char" } else { role };
        let i = MODES[..4].iter().position(|m| *m == role).ok_or_else(|| anyhow!("Refrain: unknown picture role {role}"))?;
        Ok(self.buf.at(self.modes + i * WIDTH * 2))
    }
}

/// The reader's column for a mode of [`route`].
pub fn reader_slot(mode: &str) -> Result<usize> {
    MODES.iter().position(|m| *m == mode).ok_or_else(|| anyhow!("Refrain: unknown reference mode {mode}"))
}

/// Columns of the reader's `role`.
pub const READER_ROLES: usize = MODES.len();

#[cfg(test)]
mod tests {
    use super::*;

    fn blocks(route: Route, passes: usize) -> Vec<usize> {
        schedule(route, passes).iter().map(|v| v.block).collect()
    }

    #[test]
    fn schedules_like_the_node() {
        // schedule.slots() of the node, mapped through ORIGINAL and CENTRAL
        for route in [Route::Main, Route::Duo] {
            assert_eq!(blocks(route, 1), (0..28).collect::<Vec<_>>());
            assert_eq!([1, 2, 3].map(|p| schedule(route, p).len()), [28, 40, 52]);
        }
        assert_eq!(blocks(Route::Main, 2)[..12], [0, 1, 1, 2, 3, 3, 4, 5, 5, 6, 7, 7]);
        assert_eq!(blocks(Route::Main, 3)[..8], [0, 1, 1, 1, 2, 3, 3, 3]);
        let duo: Vec<usize> = (0..20).chain(8..20).chain(8..20).chain(20..28).collect();
        assert_eq!(blocks(Route::Duo, 3), duo);
        let slots: Vec<usize> = schedule(Route::Duo, 2).iter().map(|v| v.slot).collect();
        assert_eq!(slots, (0..40).collect::<Vec<_>>());
    }

    #[test]
    fn only_blocks_that_can_repeat_take_a_code() {
        for route in [Route::Main, Route::Duo] {
            for passes in PASSES {
                let v = schedule(route, passes);
                let repeating: Vec<usize> = schedule(route, 2).iter().filter(|v| v.visit == 1).map(|v| v.block).collect();
                assert!(v.iter().all(|v| v.coded == repeating.contains(&v.block)), "{route:?} at {passes}");
            }
        }
    }

    #[test]
    fn routes_like_the_node() {
        let order = |r: &[&str], m: &str, duo: bool| route(r, m, duo).map(|(m, o)| (m, o.into_iter().map(|(i, r)| format!("{i}{r}")).collect::<Vec<_>>().join(" ")));
        assert_eq!(order(&["cs", "cs"], "cs", false).unwrap(), ("cs".into(), "0cs 1cs".into()));
        assert_eq!(order(&["style", "char", "cs"], "mix", false).unwrap(), ("mix".into(), "1char 2cs 0style".into()));
        assert_eq!(order(&["style", "style"], "mix", false).unwrap(), ("style".into(), "0style 1style".into()));
        assert_eq!(order(&["char", "style", "cs"], "mix", true).unwrap(), ("duo".into(), "0char_duo 2duo 1style".into()));
        // style reads no character, so two characters does nothing there
        assert_eq!(order(&["style"], "style", true).unwrap().0, "style");
        assert!(order(&["cs"], "cs", true).is_err());
        assert!(order(&["char", "char", "char"], "mix", true).is_err());
        assert!(order(&["cs"; 9], "cs", false).is_err());
    }

    #[test]
    fn style_starts_late_only_beside_characters() {
        assert_eq!([first_slot("mix", "style"), first_slot("duo", "style"), first_slot("style", "style"), first_slot("mix", "char")], [14, 14, 0, 0]);
    }

    #[test]
    fn placement_splits_like_the_node() {
        let p = Placement { first_right: false, divider: 0.5, all_blocks: false };
        assert_eq!([p.cut(7, 76), p.cut(8, 76), p.cut(31, 76), p.cut(32, 76)], [None, Some(38), Some(38), None]);
        assert_eq!(Placement { all_blocks: true, ..p }.cut(0, 76), Some(38));
        // Python rounds halves to even: round(4.5) = 4
        assert_eq!(p.cut(8, 9), Some(4));
        assert_eq!(p.cut(8, 1), None);
        assert_eq!([p.character(0), p.character(1)], [0, 1]);
        assert_eq!(Placement { first_right: true, ..p }.character(0), 1);
        assert!(Placement { divider: 0.8, ..p }.check().is_err());
    }

    #[test]
    fn fp8_groups_scale_apart() {
        // 1.0 and -1.0 in e4m3, a scale per 128 values
        let q: Vec<u8> = [0x38u8, 0xb8].iter().cycle().take(256).copied().collect();
        let mut out = vec![0u8; 512];
        dequant(&q, &[0.5, 2.0], &mut out);
        let v: Vec<f32> = out.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect();
        assert_eq!((v[0], v[1], v[127], v[128], v[255]), (0.5, -0.5, -0.5, 2.0, -2.0));
    }
}
