//! The names LoRA files use for each family's tensors, as `comfy.lora.model_lora_keys_unet` and `model_lora_keys_clip` map
//! them. A family needs a list of modules in another naming, usually diffusers', and the prefixes it is found under; the
//! names after its own tensors come from [`generic`].
use super::{Arch, Target, Unsupported, Way};
use crate::st::SafeTensors;
use anyhow::{Context, Result};
use std::collections::HashMap;
use std::path::Path;

type Map = HashMap<String, Target>;
/// Modules under another name.
type Modules = Vec<(String, Target)>;

/// The LoRA names of the families whose modules are listed here, or `None` for another.
pub(super) fn key_map(arch: Arch, keys: &[(String, usize)]) -> Option<Map> {
    let model = Tensors::new(keys);
    let mut map = Map::new();
    match arch {
        Arch::ZImage => {
            generic(&mut map, &model, &[]);
            add(&mut map, &model, zimage(&model), &["diffusion_model.", "transformer.", ""], &["lycoris_"]);
        }
        Arch::Flux => {
            generic(&mut map, &model, &["base_model.model."]);
            add(&mut map, &model, flux(&model), &["transformer.", ""], &["lycoris_", "lora_transformer_"]);
            // the attention's part of a single block's projection
            let f = model.width("double_blocks.0.img_attn.qkv.weight");
            let qkv = model.blocks("single_blocks", "linear1").map(|b| (format!("{b}.linear1_qkv"), Target::rows(&format!("{b}.linear1.weight"), 0, 3 * f)));
            let qkv = qkv.collect();
            add(&mut map, &model, qkv, &["diffusion_model."], &[]);
        }
        Arch::Flux3 => {
            generic(&mut map, &model, &[]);
            let fused = keys.iter().filter_map(|(k, _)| k.strip_suffix(".qkv.weight"));
            let split = fused.flat_map(|b| model.thirds(&format!("{b}.qkv.weight"), ["q_proj", "k_proj", "v_proj"].map(|p| format!("{b}.{p}")))).collect();
            add(&mut map, &model, split, &["diffusion_model."], &["lora_unet_"]);
        }
        Arch::Sd3 => {
            generic(&mut map, &model, &[]);
            add(&mut map, &model, mmdit(&model), &["transformer.", "base_model.model."], &["lora_transformer_", "lycoris_"]);
        }
        Arch::QwenImage => {
            // its tensors have diffusers' names
            generic(&mut map, &model, &["transformer.", ""]);
            let own = keys.iter().filter_map(|(k, _)| Some((k.strip_suffix(".weight")?.to_string(), Target::whole(k)))).collect();
            add(&mut map, &model, own, &[], &["lycoris_"]);
        }
        Arch::Ideogram => generic(&mut map, &model, &[]),
        Arch::Unet => {
            const PARTS: [&str; 6] = ["input_blocks.", "middle_block.", "output_blocks.", "time_embed.", "label_emb.", "out."];
            let unet: Vec<(String, usize)> = keys.iter().filter(|(k, _)| PARTS.iter().any(|p| k.starts_with(p))).cloned().collect();
            let model = Tensors::new(&unet);
            generic(&mut map, &model, &[]);
            let modules = unet_modules(&model);
            // old diffusers files put the attention processor in the path
            let processor = modules.iter().map(|(n, t)| (n.replace(".to_", ".processor.to_"), t.clone()))
                .map(|(n, t)| (n.strip_suffix(".to_out.0").map(|b| format!("{b}.to_out")).unwrap_or(n), t)).collect();
            add(&mut map, &model, modules, &[], &["lora_unet_", "lycoris_"]);
            add(&mut map, &model, processor, &["", "unet."], &[]);
        }
        Arch::Clip { comfy, first } => clip(&mut map, &model, comfy, first),
        Arch::T5 { clip_l, clip_g } => {
            for (k, _) in keys {
                let Some(base) = k.strip_suffix(".weight") else { continue };
                let joined = base.replace('.', "_");
                map.insert(format!("text_encoders.t5xxl.transformer.{base}"), Target::whole(k));
                map.insert(format!("text_encoders.transformer.{base}"), Target::whole(k));
                // its place among the encoders; beside CLIP-L alone ComfyUI takes the third too
                let places = match (clip_l, clip_g) {
                    (true, false) => &[2, 3][..],
                    (true, true) => &[3],
                    (false, true) => &[2],
                    (false, false) => &[1],
                };
                for i in places {
                    map.insert(format!("lora_te{i}_{joined}"), Target::whole(k));
                }
            }
        }
        _ => return None,
    }
    Some(map)
}

/// A model's tensors with their row counts.
struct Tensors<'a> {
    rows: HashMap<&'a str, usize>,
}

impl<'a> Tensors<'a> {
    fn new(keys: &'a [(String, usize)]) -> Self {
        Tensors { rows: keys.iter().map(|(k, r)| (k.as_str(), *r)).collect() }
    }

    fn has(&self, name: &str) -> bool {
        self.rows.contains_key(name)
    }

    /// The width of a model from its packed q, k and v.
    fn width(&self, qkv: &str) -> usize {
        self.rows.get(qkv).map_or(0, |r| r / 3)
    }

    /// `{pre}.0`, `{pre}.1`, ... while they have a weight `module`.
    fn blocks<'b>(&'b self, pre: &'b str, module: &'b str) -> impl Iterator<Item = String> + 'b {
        (0..).map(move |i| format!("{pre}.{i}")).take_while(move |b| self.has(&format!("{b}.{module}.weight")))
    }

    /// `names` for the thirds of `tensor`'s rows.
    fn thirds(&self, tensor: &str, names: [String; 3]) -> Modules {
        let third = self.width(tensor);
        names.into_iter().enumerate().map(|(i, n)| (n, Target::rows(tensor, i * third, third))).collect()
    }
}

/// Every tensor under its own name: `lora_unet_` is kohya's, and a module goes without `.weight`, and with it `.scale`, as BFL
/// calls the weights of its norms. `more` are prefixes of whole module names that the family takes beside `diffusion_model.`.
fn generic(map: &mut Map, model: &Tensors, more: &[&str]) {
    for k in model.rows.keys() {
        match k.strip_suffix(".weight").or_else(|| k.strip_suffix("_norm.scale").map(|_| &k[..k.len() - ".scale".len()])) {
            Some(base) => {
                map.insert(format!("lora_unet_{}", base.replace('.', "_")), Target::whole(k));
                for p in ["diffusion_model."].iter().chain(more) {
                    map.insert(format!("{p}{base}"), Target::whole(k));
                }
            }
            None => {
                map.insert(format!("diffusion_model.{k}"), Target::whole(k));
            }
        }
    }
}

/// `modules` under each of the `dotted` prefixes as they are, and of the `joined` ones with underscores. Those the model
/// doesn't have are left out, so that a LoRA with one is reported.
fn add(map: &mut Map, model: &Tensors, modules: Modules, dotted: &[&str], joined: &[&str]) {
    for (name, to) in modules {
        if !model.rows.get(to.tensor.as_str()).is_some_and(|rows| to.rows.is_none_or(|(first, n)| n > 0 && first + n <= *rows)) {
            continue;
        }
        for p in dotted {
            map.insert(format!("{p}{name}"), to.clone());
        }
        for p in joined {
            map.insert(format!("{p}{}", name.replace('.', "_")), to.clone());
        }
    }
}

/// `comfy.utils.z_image_to_diffusers`.
fn zimage(model: &Tensors) -> Modules {
    let mut v = Modules::new();
    for part in ["layers", "context_refiner", "noise_refiner"] {
        for b in model.blocks(part, "attention.qkv") {
            v.extend(model.thirds(&format!("{b}.attention.qkv.weight"), ["q", "k", "v"].map(|p| format!("{b}.attention.to_{p}"))));
            for (d, c) in [("attention.norm_q", "attention.q_norm"), ("attention.norm_k", "attention.k_norm"), ("attention.to_out.0", "attention.out")]
                .into_iter().chain(["attention_norm1", "attention_norm2", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3", "ffn_norm1", "ffn_norm2",
                    "adaLN_modulation.0"].map(|x| (x, x)))
            {
                v.push((format!("{b}.{d}"), Target::whole(&format!("{b}.{c}.weight"))));
            }
        }
    }
    for (d, c) in [("all_final_layer.2-1.linear", "final_layer.linear"), ("all_final_layer.2-1.adaLN_modulation.1", "final_layer.adaLN_modulation.1"),
        ("all_x_embedder.2-1", "x_embedder"), ("cap_embedder.0", "cap_embedder.0"), ("cap_embedder.1", "cap_embedder.1"), ("t_embedder.mlp.0", "t_embedder.mlp.0"),
        ("t_embedder.mlp.2", "t_embedder.mlp.2")]
    {
        v.push((d.to_string(), Target::whole(&format!("{c}.weight"))));
    }
    v
}

/// `comfy.utils.flux_to_diffusers`, FLUX.2's names among them.
fn flux(model: &Tensors) -> Modules {
    let f = model.width("double_blocks.0.img_attn.qkv.weight");
    let mut v = Modules::new();
    // BFL's files call a norm's weight its scale
    let norm = |n: String| Target::whole(&[format!("{n}.scale"), format!("{n}.weight")][!model.has(&format!("{n}.scale")) as usize]);
    for (i, to) in model.blocks("double_blocks", "img_attn.qkv").enumerate() {
        let from = format!("transformer_blocks.{i}");
        v.extend(model.thirds(&format!("{to}.img_attn.qkv.weight"), ["to_q", "to_k", "to_v"].map(|p| format!("{from}.attn.{p}"))));
        v.extend(model.thirds(&format!("{to}.txt_attn.qkv.weight"), ["add_q_proj", "add_k_proj", "add_v_proj"].map(|p| format!("{from}.attn.{p}"))));
        for (d, c) in [("attn.to_out.0", "img_attn.proj"), ("norm1.linear", "img_mod.lin"), ("norm1_context.linear", "txt_mod.lin"), ("attn.to_add_out", "txt_attn.proj"),
            ("ff.net.0.proj", "img_mlp.0"), ("ff.net.2", "img_mlp.2"), ("ff_context.net.0.proj", "txt_mlp.0"), ("ff_context.net.2", "txt_mlp.2"),
            ("ff.linear_in", "img_mlp.0"), ("ff.linear_out", "img_mlp.2"), ("ff_context.linear_in", "txt_mlp.0"), ("ff_context.linear_out", "txt_mlp.2")]
        {
            v.push((format!("{from}.{d}"), Target::whole(&format!("{to}.{c}.weight"))));
        }
        for (d, c) in [("norm_q", "img_attn.norm.query_norm"), ("norm_k", "img_attn.norm.key_norm"), ("norm_added_q", "txt_attn.norm.query_norm"),
            ("norm_added_k", "txt_attn.norm.key_norm")]
        {
            v.push((format!("{from}.attn.{d}"), norm(format!("{to}.{c}"))));
        }
    }
    for (i, to) in model.blocks("single_blocks", "linear1").enumerate() {
        let from = format!("single_transformer_blocks.{i}");
        let one = format!("{to}.linear1.weight");
        for (j, p) in ["attn.to_q", "attn.to_k", "attn.to_v"].into_iter().enumerate() {
            v.push((format!("{from}.{p}"), Target::rows(&one, j * f, f)));
        }
        v.push((format!("{from}.proj_mlp"), Target::rows(&one, 3 * f, 4 * f)));
        for (d, c) in [("norm.linear", "modulation.lin"), ("proj_out", "linear2"), ("attn.to_qkv_mlp_proj", "linear1"), ("attn.to_out", "linear2")] {
            v.push((format!("{from}.{d}"), Target::whole(&format!("{to}.{c}.weight"))));
        }
        v.push((format!("{from}.attn.norm_q"), norm(format!("{to}.norm.query_norm"))));
        v.push((format!("{from}.attn.norm_k"), norm(format!("{to}.norm.key_norm"))));
    }
    for (d, c) in [("proj_out", "final_layer.linear"), ("x_embedder", "img_in"), ("context_embedder", "txt_in")] {
        v.push((d.to_string(), Target::whole(&format!("{c}.weight"))));
    }
    for (d, c) in [("timestep_embedder", "time_in"), ("text_embedder", "vector_in"), ("guidance_embedder", "guidance_in")] {
        v.push((format!("time_text_embed.{d}.linear_1"), Target::whole(&format!("{c}.in_layer.weight"))));
        v.push((format!("time_text_embed.{d}.linear_2"), Target::whole(&format!("{c}.out_layer.weight"))));
    }
    v.push(("norm_out.linear".into(), Target { way: Way::Swapped, ..Target::whole("final_layer.adaLN_modulation.1.weight") }));
    v
}

/// `comfy.utils.mmdit_to_diffusers`.
fn mmdit(model: &Tensors) -> Modules {
    let mut v = Modules::new();
    let swapped = |t: &str| Target { way: Way::Swapped, ..Target::whole(t) };
    let depth = model.blocks("joint_blocks", "x_block.attn.qkv").count();
    for i in 0..depth {
        let (from, to) = (format!("transformer_blocks.{i}"), format!("joint_blocks.{i}"));
        for (qkv, names) in [("x_block.attn", ["attn.to_q", "attn.to_k", "attn.to_v"]), ("context_block.attn", ["attn.add_q_proj", "attn.add_k_proj", "attn.add_v_proj"]),
            ("x_block.attn2", ["attn2.to_q", "attn2.to_k", "attn2.to_v"])]
        {
            v.extend(model.thirds(&format!("{to}.{qkv}.qkv.weight"), names.map(|n| format!("{from}.{n}"))));
        }
        for (d, c) in [("attn.to_add_out", "context_block.attn.proj"), ("ff_context.net.0.proj", "context_block.mlp.fc1"), ("ff_context.net.2", "context_block.mlp.fc2"),
            ("attn.norm_added_q", "context_block.attn.ln_q"), ("attn.norm_added_k", "context_block.attn.ln_k"), ("norm1.linear", "x_block.adaLN_modulation.1"),
            ("attn.to_out.0", "x_block.attn.proj"), ("attn.norm_q", "x_block.attn.ln_q"), ("attn.norm_k", "x_block.attn.ln_k"), ("attn2.to_out.0", "x_block.attn2.proj"),
            ("attn2.norm_q", "x_block.attn2.ln_q"), ("attn2.norm_k", "x_block.attn2.ln_k"), ("ff.net.0.proj", "x_block.mlp.fc1"), ("ff.net.2", "x_block.mlp.fc2")]
        {
            v.push((format!("{from}.{d}"), Target::whole(&format!("{to}.{c}.weight"))));
        }
        // the last block's text has a shift and a scale alone, which diffusers keeps the other way round
        let m = format!("{to}.context_block.adaLN_modulation.1.weight");
        v.push((format!("{from}.norm1_context.linear"), if i + 1 == depth { swapped(&m) } else { Target::whole(&m) }));
    }
    for (d, c) in [("context_embedder", "context_embedder"), ("time_text_embed.timestep_embedder.linear_1", "t_embedder.mlp.0"),
        ("time_text_embed.timestep_embedder.linear_2", "t_embedder.mlp.2"), ("pos_embed.proj", "x_embedder.proj"), ("time_text_embed.text_embedder.linear_1", "y_embedder.mlp.0"),
        ("time_text_embed.text_embedder.linear_2", "y_embedder.mlp.2"), ("proj_out", "final_layer.linear")]
    {
        v.push((d.into(), Target::whole(&format!("{c}.weight"))));
    }
    v.push(("norm_out.linear".into(), swapped("final_layer.adaLN_modulation.1.weight")));
    v
}

/// `comfy.utils.unet_to_diffusers`, with the UNet's shape read from its tensors.
fn unet_modules(model: &Tensors) -> Modules {
    let mut v = Modules::new();
    let has = |m: &str| model.has(&format!("{m}.weight"));
    let mut put = |d: String, c: String| v.push((d, Target::whole(&format!("{c}.weight"))));
    const RES: [(&str, &str); 6] = [("conv1", "in_layers.2"), ("time_emb_proj", "emb_layers.1"), ("conv2", "out_layers.3"), ("conv_shortcut", "skip_connection"),
        ("norm1", "in_layers.0"), ("norm2", "out_layers.0")];
    const BLOCK: [&str; 13] = ["norm1", "norm2", "norm3", "attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0", "attn2.to_q", "attn2.to_k", "attn2.to_v",
        "attn2.to_out.0", "ff.net.0.proj", "ff.net.2"];
    let res = |d: String, c: String, put: &mut dyn FnMut(String, String)| RES.iter().for_each(|(x, y)| put(format!("{d}.{x}"), format!("{c}.{y}")));
    let attention = |d: String, c: String, put: &mut dyn FnMut(String, String)| {
        ["proj_in", "proj_out", "norm"].iter().for_each(|x| put(format!("{d}.{x}"), format!("{c}.{x}")));
        for t in (0..).take_while(|t| has(&format!("{c}.transformer_blocks.{t}.attn1.to_q"))) {
            BLOCK.iter().for_each(|x| put(format!("{d}.transformer_blocks.{t}.{x}"), format!("{c}.transformer_blocks.{t}.{x}")));
        }
    };
    let transformer = |c: &str| has(&format!("{c}.transformer_blocks.0.attn1.to_q"));
    // blocks of the same width down the UNet, and then each level's count
    let (mut level, mut i) = (0, 0);
    let mut counts = Vec::new();
    for n in 1.. {
        let c = format!("input_blocks.{n}");
        if has(&format!("{c}.0.op")) {
            put(format!("down_blocks.{level}.downsamplers.0.conv"), format!("{c}.0.op"));
            counts.push(i);
            (level, i) = (level + 1, 0);
        } else if has(&format!("{c}.0.in_layers.0")) {
            res(format!("down_blocks.{level}.resnets.{i}"), format!("{c}.0"), &mut put);
            if transformer(&format!("{c}.1")) {
                attention(format!("down_blocks.{level}.attentions.{i}"), format!("{c}.1"), &mut put);
            }
            i += 1;
        } else {
            break;
        }
    }
    counts.push(i);
    attention("mid_block.attentions.0".into(), "middle_block.1".into(), &mut put);
    for (i, n) in [0, 2].into_iter().enumerate() {
        res(format!("mid_block.resnets.{i}"), format!("middle_block.{n}"), &mut put);
    }
    let mut n = 0;
    for (level, count) in counts.iter().rev().enumerate() {
        for i in 0..count + 1 {
            let c = format!("output_blocks.{n}");
            res(format!("up_blocks.{level}.resnets.{i}"), format!("{c}.0"), &mut put);
            let crossed = transformer(&format!("{c}.1"));
            if crossed {
                attention(format!("up_blocks.{level}.attentions.{i}"), format!("{c}.1"), &mut put);
            }
            if i == *count {
                put(format!("up_blocks.{level}.upsamplers.0.conv"), format!("{c}.{}.conv", 1 + crossed as usize));
            }
            n += 1;
        }
    }
    for (d, c) in [("class_embedding.linear_1", "label_emb.0.0"), ("class_embedding.linear_2", "label_emb.0.2"), ("add_embedding.linear_1", "label_emb.0.0"),
        ("add_embedding.linear_2", "label_emb.0.2"), ("conv_in", "input_blocks.0.0"), ("conv_norm_out", "out.0"), ("conv_out", "out.2"),
        ("time_embedding.linear_1", "time_embed.0"), ("time_embedding.linear_2", "time_embed.2")]
    {
        put(d.into(), c.into());
    }
    v
}

/// A CLIP encoder's names, which are transformers' whichever way the file has it: SDXL's second encoder is usually
/// OpenCLIP's, with q, k and v in one tensor.
fn clip(map: &mut Map, model: &Tensors, comfy: &str, first: bool) {
    let open = model.has("transformer.resblocks.0.attn.in_proj_weight");
    let width = model.width("transformer.resblocks.0.attn.in_proj_weight");
    let mut modules = Modules::new();
    let blocks = if open { "transformer.resblocks" } else { "text_model.encoder.layers" };
    for (i, b) in model.blocks(blocks, if open { "ln_1" } else { "layer_norm1" }).enumerate() {
        let mut put = |name: &str, to: Target| modules.push((format!("text_model.encoder.layers.{i}.{name}"), to));
        for (j, p) in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"].into_iter().enumerate() {
            put(p, if open { Target::rows(&format!("{b}.attn.in_proj_weight"), j * width, width) } else { Target::whole(&format!("{b}.{p}.weight")) });
        }
        for (d, c) in [("self_attn.out_proj", "attn.out_proj"), ("mlp.fc1", "mlp.c_fc"), ("mlp.fc2", "mlp.c_proj"), ("layer_norm1", "ln_1"), ("layer_norm2", "ln_2")] {
            put(d, Target::whole(&format!("{b}.{}.weight", if open { c } else { d })));
        }
    }
    // kohya's and diffusers' names have the projections of the blocks alone
    let (te, diffusers): (&[&str], &str) = match (comfy, first) {
        ("clip_g", false) => (&["lora_te2_"], "text_encoder_2."),
        ("clip_g", true) => (&["lora_te_", "lora_prior_te_"], "text_encoder."),
        _ => (&["lora_te_", "lora_te1_"], "text_encoder."),
    };
    let projections = modules.iter().filter(|(n, _)| !n.contains(".layer_norm")).cloned().collect();
    add(map, model, projections, &[diffusers], te);
    for (d, c) in [("text_model.embeddings.token_embedding", "token_embedding.weight"), ("text_model.embeddings.position_embedding", "positional_embedding"),
        ("text_model.final_layer_norm", "ln_final.weight")]
    {
        modules.push((d.into(), Target::whole(&if open { c.to_string() } else { format!("{d}.weight") })));
    }
    // OpenCLIP's is a matrix to multiply by, and ComfyUI turns it
    let projection = if open { Target { way: Way::Transposed, ..Target::whole("text_projection") } } else { Target::whole("text_projection.weight") };
    add(map, model, vec![("text_projection".into(), projection.clone())], &[], if comfy == "clip_g" { &["lora_te2_", "lora_prior_te_"] } else { &["lora_te1_"] });
    modules.push(("text_projection".into(), projection));
    add(map, model, modules, &[&format!("text_encoders.{comfy}.transformer.")], &[]);
}

/// A LoRA file, with its tensors renamed as `comfy.lora_convert` renames those of some trainers.
pub(super) fn open(arch: Arch, path: &Path) -> Result<SafeTensors> {
    let mut st = SafeTensors::open(path)?;
    if arch == Arch::Flux {
        convert_flux(&mut st).with_context(|| format!("reading {}", super::file_label(path)))?;
    }
    Ok(st)
}

fn convert_flux(st: &mut SafeTensors) -> Result<()> {
    if st.has("img_in.lora_A.weight") && st.has("single_blocks.0.norm.key_norm.scale") {
        return Err(Unsupported("Black Forest Labs' control LoRAs (Canny and Depth), which widen the model's inputs for a control image".into()).into());
    }
    // `convert_uso_lora`
    if st.has("single_blocks.37.processor.qkv_lora.up.weight") && st.has("double_blocks.18.processor.qkv_lora2.up.weight") {
        st.tensors = std::mem::take(&mut st.tensors).into_iter().map(|(k, i)| (uso_name(&k), i)).collect();
    }
    Ok(())
}

fn uso_name(k: &str) -> String {
    let renamed = [(".down.weight", ".lora_down.weight"), (".up.weight", ".lora_up.weight"), (".qkv_lora2.", ".txt_attn.qkv."), (".qkv_lora1.", ".img_attn.qkv."),
        (".proj_lora1.", ".img_attn.proj."), (".proj_lora2.", ".txt_attn.proj."), (".qkv_lora.", ".linear1_qkv."), (".proj_lora.", ".linear2."), (".processor.", ".")]
        .iter().fold(k.to_string(), |k, (from, to)| k.replace(from, to));
    format!("diffusion_model.{renamed}")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map(arch: Arch, keys: &[(&str, usize)]) -> Map {
        key_map(arch, &keys.iter().map(|(k, r)| (k.to_string(), *r)).collect::<Vec<_>>()).unwrap()
    }

    #[test]
    fn zimage_takes_diffusers_names_and_slices() {
        let m = map(Arch::ZImage, &[("layers.0.attention.qkv.weight", 11520), ("layers.0.attention.out.weight", 3840), ("context_refiner.0.attention.qkv.weight", 11520),
            ("layers.0.feed_forward.w3.weight", 10240), ("layers.0.adaLN_modulation.0.weight", 15360), ("x_embedder.weight", 3840), ("x_pad_token", 1)]);
        for p in ["diffusion_model.", "transformer.", ""] {
            assert_eq!(m[&format!("{p}layers.0.attention.to_k")], Target::rows("layers.0.attention.qkv.weight", 3840, 3840));
        }
        assert_eq!(m["lycoris_context_refiner_0_attention_to_v"], Target::rows("context_refiner.0.attention.qkv.weight", 7680, 3840));
        assert_eq!(m["diffusion_model.layers.0.attention.to_out.0"], Target::whole("layers.0.attention.out.weight"));
        assert_eq!(m["lora_unet_layers_0_attention_qkv"], Target::whole("layers.0.attention.qkv.weight"));
        assert_eq!(m["lora_unet_layers_0_feed_forward_w3"], Target::whole("layers.0.feed_forward.w3.weight"));
        assert_eq!(m["transformer.all_x_embedder.2-1"], Target::whole("x_embedder.weight"));
        assert_eq!(m["transformer.layers.0.adaLN_modulation.0"], Target::whole("layers.0.adaLN_modulation.0.weight"));
        // not one of kohya's names, and not in this file
        assert!(!m.contains_key("lora_unet_layers_0_attention_to_q") && !m.contains_key("transformer.layers.0.feed_forward.w1"));
    }

    const FLUX1: [(&str, usize); 11] = [("double_blocks.0.img_attn.qkv.weight", 9216), ("double_blocks.0.txt_attn.qkv.weight", 9216), ("double_blocks.0.img_mlp.0.weight", 12288),
        ("double_blocks.0.img_mod.lin.weight", 18432), ("double_blocks.0.img_attn.norm.key_norm.scale", 128), ("single_blocks.0.linear1.weight", 21504),
        ("single_blocks.0.linear1.bias", 21504), ("single_blocks.0.linear2.weight", 3072), ("single_blocks.0.modulation.lin.weight", 9216),
        ("final_layer.adaLN_modulation.1.weight", 6144), ("guidance_in.in_layer.weight", 3072)];

    #[test]
    fn flux_takes_every_naming() {
        let m = map(Arch::Flux, &FLUX1);
        for p in ["transformer.", ""] {
            assert_eq!(m[&format!("{p}transformer_blocks.0.attn.to_v")], Target::rows("double_blocks.0.img_attn.qkv.weight", 6144, 3072));
            assert_eq!(m[&format!("{p}single_transformer_blocks.0.attn.to_k")], Target::rows("single_blocks.0.linear1.weight", 3072, 3072));
            assert_eq!(m[&format!("{p}single_transformer_blocks.0.proj_mlp")], Target::rows("single_blocks.0.linear1.weight", 9216, 12288));
            assert_eq!(m[&format!("{p}single_transformer_blocks.0.proj_out")], Target::whole("single_blocks.0.linear2.weight"));
        }
        for p in ["lycoris_", "lora_transformer_"] {
            assert_eq!(m[&format!("{p}transformer_blocks_0_attn_add_q_proj")], Target::rows("double_blocks.0.txt_attn.qkv.weight", 0, 3072));
        }
        for p in ["diffusion_model.", "base_model.model."] {
            assert_eq!(m[&format!("{p}double_blocks.0.img_mlp.0")], Target::whole("double_blocks.0.img_mlp.0.weight"));
            assert_eq!(m[&format!("{p}double_blocks.0.img_attn.norm.key_norm")], Target::whole("double_blocks.0.img_attn.norm.key_norm.scale"));
        }
        assert_eq!(m["transformer.transformer_blocks.0.attn.norm_k"], Target::whole("double_blocks.0.img_attn.norm.key_norm.scale"));
        assert_eq!(m["lora_unet_double_blocks_0_img_mod_lin"], Target::whole("double_blocks.0.img_mod.lin.weight"));
        assert_eq!(m["diffusion_model.single_blocks.0.linear1_qkv"], Target::rows("single_blocks.0.linear1.weight", 0, 9216));
        assert_eq!(m["transformer.time_text_embed.guidance_embedder.linear_1"], Target::whole("guidance_in.in_layer.weight"));
        // BFL's own name is as stored, and diffusers' has the halves the other way round
        assert_eq!(m["diffusion_model.final_layer.adaLN_modulation.1"].way, Way::Same);
        assert_eq!(m["transformer.norm_out.linear"].way, Way::Swapped);
        // a slice of the weight is the same slice of the bias
        assert_eq!(super::super::bias_of(&m["transformer.single_transformer_blocks.0.attn.to_k"]), Target::rows("single_blocks.0.linear1.bias", 3072, 3072));
    }

    #[test]
    fn flux2_takes_its_fused_names() {
        let m = map(Arch::Flux, &[("double_blocks.0.img_attn.qkv.weight", 9216), ("double_blocks.0.img_mlp.0.weight", 18432), ("single_blocks.0.linear1.weight", 27648),
            ("single_blocks.0.linear2.weight", 3072)]);
        assert_eq!(m["transformer.single_transformer_blocks.0.attn.to_qkv_mlp_proj"], Target::whole("single_blocks.0.linear1.weight"));
        assert_eq!(m["transformer.single_transformer_blocks.0.attn.to_out"], Target::whole("single_blocks.0.linear2.weight"));
        assert_eq!(m["transformer.transformer_blocks.0.ff.linear_in"], Target::whole("double_blocks.0.img_mlp.0.weight"));
        // its blocks have no modulation of their own, so such a module is reported as not loaded
        assert!(!m.contains_key("transformer.transformer_blocks.0.norm1.linear"));
    }

    #[test]
    fn uso_names_become_bfls() {
        assert_eq!(uso_name("single_blocks.3.processor.qkv_lora.up.weight"), "diffusion_model.single_blocks.3.linear1_qkv.lora_up.weight");
        assert_eq!(uso_name("double_blocks.3.processor.proj_lora2.down.weight"), "diffusion_model.double_blocks.3.txt_attn.proj.lora_down.weight");
    }

    #[test]
    fn sd3_takes_diffusers_names_and_slices() {
        let m = map(Arch::Sd3, &[("joint_blocks.0.x_block.attn.qkv.weight", 4608), ("joint_blocks.0.x_block.attn2.qkv.weight", 4608),
            ("joint_blocks.0.context_block.attn.qkv.weight", 4608), ("joint_blocks.0.context_block.adaLN_modulation.1.weight", 9216),
            ("joint_blocks.0.x_block.mlp.fc1.weight", 6144), ("joint_blocks.1.x_block.attn.qkv.weight", 4608), ("joint_blocks.1.context_block.attn.qkv.weight", 4608),
            ("joint_blocks.1.context_block.adaLN_modulation.1.weight", 3072), ("x_embedder.proj.weight", 1536), ("final_layer.adaLN_modulation.1.weight", 3072)]);
        for p in ["transformer.", "base_model.model."] {
            assert_eq!(m[&format!("{p}transformer_blocks.0.attn.to_k")], Target::rows("joint_blocks.0.x_block.attn.qkv.weight", 1536, 1536));
        }
        for p in ["lora_transformer_", "lycoris_"] {
            assert_eq!(m[&format!("{p}transformer_blocks_1_attn_add_v_proj")], Target::rows("joint_blocks.1.context_block.attn.qkv.weight", 3072, 1536));
        }
        assert_eq!(m["transformer.transformer_blocks.0.attn2.to_q"], Target::rows("joint_blocks.0.x_block.attn2.qkv.weight", 0, 1536));
        assert_eq!(m["transformer.transformer_blocks.0.ff.net.0.proj"], Target::whole("joint_blocks.0.x_block.mlp.fc1.weight"));
        assert_eq!(m["transformer.pos_embed.proj"], Target::whole("x_embedder.proj.weight"));
        assert_eq!(m["lora_unet_joint_blocks_0_x_block_mlp_fc1"], Target::whole("joint_blocks.0.x_block.mlp.fc1.weight"));
        // the last block's text and the last layer have two parts, swapped; BFL-style names are as stored
        let way = |k: &str| m[k].way;
        assert_eq!((way("transformer.transformer_blocks.0.norm1_context.linear"), way("transformer.transformer_blocks.1.norm1_context.linear")), (Way::Same, Way::Swapped));
        assert_eq!((way("transformer.norm_out.linear"), way("diffusion_model.final_layer.adaLN_modulation.1")), (Way::Swapped, Way::Same));
        // 3.5's later blocks have no second attention
        assert!(!m.contains_key("transformer.transformer_blocks.1.attn2.to_q"));
    }

    #[test]
    fn qwen_image_takes_diffusers_names_as_stored() {
        let m = map(Arch::QwenImage, &[("transformer_blocks.0.attn.to_out.0.weight", 3072), ("transformer_blocks.0.img_mod.1.weight", 18432)]);
        let to = Target::whole("transformer_blocks.0.attn.to_out.0.weight");
        for n in ["transformer_blocks.0.attn.to_out.0", "transformer.transformer_blocks.0.attn.to_out.0", "diffusion_model.transformer_blocks.0.attn.to_out.0",
            "lora_unet_transformer_blocks_0_attn_to_out_0", "lycoris_transformer_blocks_0_attn_to_out_0"]
        {
            assert_eq!(m[n], to);
        }
        assert_eq!(Arch::QwenImage.module("transformer_blocks.0.img_mod.1"), "diffusion_model.transformer_blocks.0.img_mod.1");
    }

    #[test]
    fn flux3_splits_fused_blocks() {
        let m = map(Arch::Flux3, &[("single_blocks.1.qkv.weight", 12288), ("txt_mode_blocks.0.q_proj.weight", 4096)]);
        let to = Target::rows("single_blocks.1.qkv.weight", 8192, 4096);
        assert_eq!((&m["diffusion_model.single_blocks.1.v_proj"], &m["lora_unet_single_blocks_1_v_proj"]), (&to, &to));
        assert_eq!(m["diffusion_model.txt_mode_blocks.0.q_proj"], Target::whole("txt_mode_blocks.0.q_proj.weight"));
    }

    /// SD 1.5's blocks, and SDXL's, as `unet_to_diffusers` numbers them.
    #[test]
    fn unet_names_follow_the_shape() {
        let unet = |downs: &[usize], crossed: &dyn Fn(usize) -> bool, ups: usize, up_at: &[(usize, usize)], up_crossed: &dyn Fn(usize) -> bool| -> Vec<(String, usize)> {
            let mut k = vec!["input_blocks.0.0".to_string(), "middle_block.0.in_layers.0".into(), "middle_block.1.transformer_blocks.0.attn1.to_q".into(),
                "middle_block.2.in_layers.2".into(), "first_stage_model.out.0".into()];
            let transformer = |b: String| [format!("{b}.proj_in"), format!("{b}.transformer_blocks.0.attn1.to_q"), format!("{b}.transformer_blocks.0.attn2.to_out.0")];
            for n in 1..9 + (downs.len() > 2) as usize * 3 {
                if downs.contains(&n) {
                    k.push(format!("input_blocks.{n}.0.op"));
                    continue;
                }
                k.extend([format!("input_blocks.{n}.0.in_layers.0"), format!("input_blocks.{n}.0.in_layers.2")]);
                if crossed(n) {
                    k.extend(transformer(format!("input_blocks.{n}.1")));
                }
            }
            for n in 0..ups {
                k.extend([format!("output_blocks.{n}.0.in_layers.0"), format!("output_blocks.{n}.0.in_layers.2")]);
                if up_crossed(n) {
                    k.extend(transformer(format!("output_blocks.{n}.1")));
                }
            }
            k.extend(up_at.iter().map(|(n, j)| format!("output_blocks.{n}.{j}.conv")));
            k.into_iter().map(|k| (format!("{k}.weight"), 320)).collect()
        };
        let sd15 = key_map(Arch::Unet, &unet(&[3, 6, 9], &|n| n < 9, 12, &[(2, 1), (5, 2), (8, 2)], &|n| n > 2)).unwrap();
        let sdxl = key_map(Arch::Unet, &unet(&[3, 6], &|n| n > 3, 9, &[(2, 2), (5, 2)], &|n| n < 6)).unwrap();
        for (m, name, tensor) in [(&sd15, "lora_unet_down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q", "input_blocks.4.1.transformer_blocks.0.attn1.to_q"),
            (&sd15, "lora_unet_up_blocks_1_attentions_2_proj_in", "output_blocks.5.1.proj_in"),
            (&sd15, "lora_unet_up_blocks_3_resnets_0_conv1", "output_blocks.9.0.in_layers.2"),
            (&sd15, "lora_unet_up_blocks_0_upsamplers_0_conv", "output_blocks.2.1.conv"),
            (&sd15, "lora_unet_up_blocks_2_upsamplers_0_conv", "output_blocks.8.2.conv"),
            (&sd15, "lycoris_down_blocks_2_downsamplers_0_conv", "input_blocks.9.0.op"),
            (&sd15, "lora_unet_mid_block_resnets_1_conv1", "middle_block.2.in_layers.2"),
            (&sdxl, "lora_unet_down_blocks_2_attentions_1_transformer_blocks_0_attn2_to_out_0", "input_blocks.8.1.transformer_blocks.0.attn2.to_out.0"),
            (&sdxl, "lora_unet_up_blocks_0_attentions_0_transformer_blocks_0_attn1_to_q", "output_blocks.0.1.transformer_blocks.0.attn1.to_q"),
            (&sdxl, "lora_unet_output_blocks_0_1_transformer_blocks_0_attn1_to_q", "output_blocks.0.1.transformer_blocks.0.attn1.to_q"),
            (&sdxl, "unet.mid_block.attentions.0.transformer_blocks.0.attn1.processor.to_q", "middle_block.1.transformer_blocks.0.attn1.to_q"),
            (&sdxl, "down_blocks.1.attentions.0.transformer_blocks.0.attn2.processor.to_out", "input_blocks.4.1.transformer_blocks.0.attn2.to_out.0"),
            (&sdxl, "diffusion_model.input_blocks.0.0", "input_blocks.0.0"), (&sdxl, "unet.conv_in", "input_blocks.0.0")]
        {
            assert_eq!(m.get(name), Some(&Target::whole(&format!("{tensor}.weight"))), "{name}");
        }
        // the checkpoint's VAE isn't the UNet
        assert!(sdxl.keys().all(|k| !k.contains("first_stage")));
    }

    #[test]
    fn clips_take_kohyas_and_diffusers_names() {
        let hf = map(Arch::Clip { comfy: "clip_l", first: true }, &[("text_model.encoder.layers.0.layer_norm1.weight", 768), ("text_model.encoder.layers.0.self_attn.q_proj.weight", 768),
            ("text_model.encoder.layers.0.mlp.fc1.weight", 3072)]);
        for n in ["lora_te_text_model_encoder_layers_0_self_attn_q_proj", "lora_te1_text_model_encoder_layers_0_self_attn_q_proj",
            "text_encoder.text_model.encoder.layers.0.self_attn.q_proj", "text_encoders.clip_l.transformer.text_model.encoder.layers.0.self_attn.q_proj"]
        {
            assert_eq!(hf[n], Target::whole("text_model.encoder.layers.0.self_attn.q_proj.weight"));
        }
        let g = [("transformer.resblocks.0.ln_1.weight", 1280), ("transformer.resblocks.0.attn.in_proj_weight", 3840),
            ("transformer.resblocks.0.mlp.c_fc.weight", 5120), ("text_projection", 1280)];
        // without CLIP-L, bigG takes the first encoder's names
        let alone = map(Arch::Clip { comfy: "clip_g", first: true }, &g);
        assert!(alone.contains_key("lora_te_text_model_encoder_layers_0_mlp_fc1") && !alone.contains_key("lora_te2_text_model_encoder_layers_0_mlp_fc1"));
        assert!(alone.contains_key("lora_te2_text_projection"));
        let open = map(Arch::Clip { comfy: "clip_g", first: false }, &g);
        let v = &open["lora_te2_text_model_encoder_layers_0_self_attn_v_proj"];
        assert_eq!(*v, Target::rows("transformer.resblocks.0.attn.in_proj_weight", 2560, 1280));
        assert_eq!(super::super::bias_of(v), Target::rows("transformer.resblocks.0.attn.in_proj_bias", 2560, 1280));
        assert_eq!(open["text_encoder_2.text_model.encoder.layers.0.mlp.fc1"], Target::whole("transformer.resblocks.0.mlp.c_fc.weight"));
        assert_eq!(open["lora_te2_text_projection"].way, Way::Transposed);
        // the first encoder's modules aren't the second's
        assert!(!open.contains_key("lora_te1_text_model_encoder_layers_0_mlp_fc1") && !open.contains_key("lora_te_text_model_encoder_layers_0_mlp_fc1"));
    }

    #[test]
    fn t5s_place_follows_the_clips() {
        let key = [("encoder.block.0.layer.0.SelfAttention.q.weight", 4096)];
        let (flux, chroma) = (map(Arch::T5 { clip_l: true, clip_g: false }, &key), map(Arch::T5 { clip_l: false, clip_g: false }, &key));
        let places = |clip_l, clip_g| {
            let m = map(Arch::T5 { clip_l, clip_g }, &key);
            (1..4).filter(|i| m.contains_key(&format!("lora_te{i}_encoder_block_0_layer_0_SelfAttention_q"))).collect::<Vec<_>>()
        };
        assert_eq!([places(true, true), places(true, false), places(false, true), places(false, false)], [vec![3], vec![2, 3], vec![2], vec![1]]);
        assert!(flux.contains_key("lora_te2_encoder_block_0_layer_0_SelfAttention_q") && !flux.contains_key("lora_te1_encoder_block_0_layer_0_SelfAttention_q"));
        assert!(chroma.contains_key("lora_te1_encoder_block_0_layer_0_SelfAttention_q"));
        assert!(chroma.contains_key("text_encoders.t5xxl.transformer.encoder.block.0.layer.0.SelfAttention.q"));
    }
}
