//! `SnapRef`: ArcAnima's reference adapter for Anima (https://github.com/ArcAnima/SnapRef), as the
//! SwarmUI-SnapRef extension emits it. The node's inputs become a [`ModelPatch::SnapRef`]; the engine encodes the
//! pictures and runs the reference stream. `SnapRefMixSockets` (SnapRef (Mix)) is the node pack's Mix: character
//! pictures and style pictures together, each in its own mode. Both take `two_characters` (SnapRef v3 on): every
//! character picture is a different character, two at most, read in the node's two-character mode (`duo` for `cs`,
//! `char_duo` for `char`). `SnapRefMossAdvanced` is SnapRef Moss, the adapter for
//! MOSS Image, with the node from its own repository (ComfyUI-SnapRef-Moss).

use swarm_engine_api::{ModelFolder, ModelPatch, SnapRefMossPatch, SnapRefPatch, TextEncodeMode, TextEncodeRequest};

use super::loaders::resolve;
use super::{input_err, NodeError, NodeOutput, NodeRegistry};
use crate::env::ServerEnv;
use crate::schema::*;
use super::NodeInputs;
use crate::value::Value;

/// The node's `_adapter_files`: the LoRA folder's SnapRef files, or every file when none is named like one.
fn adapter_files(env: &ServerEnv) -> Vec<String> {
    let all = env.models.list(ModelFolder::Loras);
    let named: Vec<String> = all.iter().filter(|n| n.to_lowercase().contains("snapref") || n.contains("anima_ref_kv")).cloned().collect();
    if named.is_empty() { all } else { named }
}

/// The node's `TWO_CHARACTERS_TIP`.
const TWO_CHARACTERS_TIP: &str = "on: every picture is a DIFFERENT character, two at most (off: every picture is the same character). With one picture, the prompt describes the other character. Needs an adapter with a 2-character branch (SnapRef v3 or later); does nothing in Style";

/// The node's `check_duo`: `count` character pictures read with two characters on, in node mode `mode` (cs, char or
/// mix).
fn check_duo(count: usize, mode: &str) -> Result<(), NodeError> {
    if !["cs", "char", "mix"].contains(&mode) {
        return Err(input_err(format!("SnapRef: two characters is not available in mode {mode} (it works in: cs, char, mix). Turn it off or change the mode.")));
    }
    if count > DUO_MAX {
        return Err(input_err(format!("SnapRef: with two characters on, give one picture per character, {DUO_MAX} at most ({count} given). Several pictures of the same character work only with it off.")));
    }
    Ok(())
}

/// The node's `duo_mode`: the mode a character picture is read in with two characters on.
fn duo_mode(mode: &str) -> &str {
    match mode {
        "cs" => "duo",
        "char" => "char_duo",
        m => m,
    }
}

/// Two characters: one picture per character (`DUO_MAX`).
const DUO_MAX: usize = 2;

pub fn register(r: &mut NodeRegistry, env: &ServerEnv) {
    r.add(
        env,
        |env| {
            let weight = |n: &str, tip: &str| float(n, 1.0, 0.0, 2.0, 0.05).optional().tooltip(tip);
            NodeSchema::new("SnapRef", "SnapRef (Advanced)", "SnapRef")
                .input(link("model", "MODEL"))
                .input(link("clip", "CLIP").tooltip("encodes ref_caption for the reference stream"))
                .input(link("vae", "VAE"))
                .input(link("image", "IMAGE").tooltip("the reference (first image of the batch)"))
                .input(combo("adapter", &adapter_files(env)))
                .input(combo("mode", &["cs", "char", "style"]).tooltip("cs = character and style from the reference; char = character only (put artist tags in the prompt); style = only the art style of the picture (write the character and the scene in the prompt; needs an adapter with a style branch, e.g. snapref_v2s_pre or snapref_v3)"))
                .input(boolean("ref_in_uncond", false).tooltip("off (trained default): only the positive branch reads the reference, so CFG pushes toward it. on: weaker, closer to the prompt"))
                .input(float("ref_megapixels", 1.0, 0.25, 2.0, 0.05).tooltip("the reference is shrunk (never enlarged) to this area, aspect kept; trained at <= 1.0"))
                .input(float("strength", 0.0, -3.0, 3.0, 0.1).optional().tooltip("attention to the reference, log scale. 0 = as trained; +1 = about 2.7x more, -1 = about 2.7x less. Non-zero values make sampling about 1.3x slower"))
                .input(string("ref_caption", "", true).optional().tooltip("optional appearance tags of the reference (gender, solo, hair, eyes, outfit); no name or artist. Empty works."))
                .input(boolean("ref_guidance_on", false).optional().tooltip("separate reference guidance (one extra model call per step until ref_end). Puts the reference in both CFG branches and pushes from 'no reference' toward it by ref_guidance; ignores ref_in_uncond"))
                .input(float("ref_guidance", 4.5, 0.0, 15.0, 0.1).optional().tooltip("reference strength, separate from cfg. Equal to cfg = the same strength as with ref_guidance off (plus APG); above cfg = closer to the reference, below = closer to the prompt; 1 = no push"))
                .input(combo("correction", &["apg", "rescale", "none"]).optional().tooltip("keeps colors in check when ref_guidance is on"))
                .input(float("ref_end", 1.0, 0.0, 1.0, 0.01).optional().tooltip("last step with the extra call, as a fraction of the denoising; ~0.6 is faster"))
                .input(link("image_2", "IMAGE").optional().tooltip("another reference of the SAME character (e.g. full body when image is an upper-body shot). With two_characters on: the second character"))
                .input(link("image_3", "IMAGE").optional().tooltip("a third reference of the same character"))
                .input(boolean("use_batch", false).optional().tooltip("use every image of each IMAGE batch as a reference of the same character (off: only the first image of each input)"))
                .input(combo("multi_layout", &["separate", "stitch"]).optional().tooltip("several references: separate = each at ref_megapixels, encoded on its own (sharper, slower with more references); stitch = side by side in one ref_megapixels image (as Image Stitch, same speed as one reference)"))
                .input(weight("weight_1", "how much image (the first reference) counts; 1 = as trained. Only with several references in multi_layout separate. No speed cost"))
                .input(weight("weight_2", "how much image_2 counts (e.g. 0.4: mostly the first image, a little of this one); 0 = ignored"))
                .input(weight("weight_3", "how much image_3 counts"))
                .input(float("fidelity", 1.0, 0.0, 1.0, 0.05).optional().tooltip("1 = keep every detail of the picture; lower = follow the prompt more freely. Ignored when ref_in_uncond or ref_guidance_on is on"))
                .input(boolean("two_characters", false).optional().tooltip(TWO_CHARACTERS_TIP))
                // SwarmUI-SnapRef's copy of the node: two more references, after two_characters
                .input(link("image_4", "IMAGE").optional().tooltip("a fourth reference of the same character (style: of the same artist)"))
                .input(link("image_5", "IMAGE").optional().tooltip("a fifth reference of the same character (style: of the same artist)"))
                .input(weight("weight_4", "how much image_4 counts"))
                .input(weight("weight_5", "how much image_5 counts"))
                .output("MODEL", "MODEL")
        },
        |i, ctx| {
            let adapter = resolve(ctx.env, &[ModelFolder::Loras], i.string("adapter")?)?;
            let opt_float = |n: &str, d: f64| if i.get(n).is_none() { Ok(d) } else { i.float(n) };
            let opt_bool = |n: &str| if i.get(n).is_none() { Ok(false) } else { i.boolean(n) };
            let use_batch = opt_bool("use_batch")?;
            let stitch = i.opt_string("multi_layout")? == Some("stitch");
            // `duo_mode`: style reads no character, so the check does nothing there, as in the node
            let asked = i.string("mode")?;
            let mode = if opt_bool("two_characters")? { duo_mode(asked) } else { asked };
            if mode != asked {
                check_duo(0, asked)?;
                if stitch {
                    return Err(input_err("SnapRef: two_characters reads one picture per character; set multi_layout to separate"));
                }
            }
            // `_reference_images`: the first image of each input (every one with use_batch), weight-0 inputs dropped
            let mut references = Vec::new();
            for (name, weight) in [("image", "weight_1"), ("image_2", "weight_2"), ("image_3", "weight_3"), ("image_4", "weight_4"), ("image_5", "weight_5")] {
                let w = opt_float(weight, 1.0)?;
                let Some(img) = i.opt_image(name)? else { continue };
                if w <= 0.0 {
                    continue;
                }
                for f in 0..if use_batch { img.count } else { 1 } {
                    references.push((img.slice(f, 1), w));
                }
            }
            if references.is_empty() {
                return Err(input_err("SnapRef: every reference has weight 0"));
            }
            if mode != asked {
                check_duo(references.len(), asked)?;
            }
            let caption = i.opt_string("ref_caption")?.unwrap_or("").trim().to_string();
            let caption = ctx.engine.encode_text(&TextEncodeRequest { text_encoder: i.clip("clip")?.clone(), mode: TextEncodeMode::Plain { text: caption } })?;
            let ref_guidance = match opt_bool("ref_guidance_on")? {
                true => Some((opt_float("ref_guidance", 4.5)?, i.opt_string("correction")?.unwrap_or("apg").to_string(), opt_float("ref_end", 1.0)?)),
                false => None,
            };
            let mode = mode.to_string();
            let patch = SnapRefPatch {
                adapter,
                vae: i.vae("vae")?.clone(),
                caption,
                modes: vec![mode; references.len()],
                mix: false,
                references,
                ref_in_uncond: i.boolean("ref_in_uncond")?,
                ref_megapixels: i.float("ref_megapixels")?,
                strength: opt_float("strength", 0.0)?,
                fidelity: opt_float("fidelity", 1.0)?,
                stitch,
                ref_guidance,
            };
            Ok(NodeOutput::one(Value::Model(i.model("model")?.with_patch(ModelPatch::SnapRef(Box::new(patch))))))
        },
    );

    // mix.py's make_node
    r.add(
        env,
        |env| {
            let strength = |n: &str, tip: &str| float(n, 1.0, 0.0, 2.0, 0.05).tooltip(tip);
            NodeSchema::new("SnapRefMixSockets", "SnapRef (Mix)", "SnapRef")
                .describe("The character from one picture and the art style from another, in one generation. Connect character, style or both; an IMAGE batch counts every picture in it (eight pictures at most). Write only the scene in the prompt.")
                .input(link("model", "MODEL"))
                .input(link("clip", "CLIP"))
                .input(link("vae", "VAE"))
                .input(combo("adapter", &adapter_files(env)).tooltip("SnapRef weights (models/loras). Style pictures need an adapter with a style branch, e.g. snapref_v2s_pre or snapref_v3"))
                .input(combo("character_mode", &["Character", "Character & Style"]).tooltip("how the character pictures are read. Character: the character only, so the style pictures set the look (most style). Character & Style: the character with its own look; it stays closer to the picture and takes less from the style pictures"))
                .input(strength("character_strength", "how much the character pictures count, LINEAR: 1 = as trained, 0 = left out, 2 = twice"))
                .input(strength("style_strength", "how much the style pictures count, LINEAR: 1 = as trained, 0 = left out, 2 = twice"))
                .input(float("fidelity", 1.0, 0.0, 1.0, 0.05).tooltip("1 = keep every detail of the pictures; lower = follow the prompt more freely (e.g. to change the outfit)"))
                .input(link("character", "IMAGE").optional().tooltip("a picture of the character. Write only the scene in the prompt"))
                .input(link("character_2", "IMAGE").optional().tooltip("another picture of the SAME character (e.g. full body); with two_characters on, the second character"))
                .input(link("style", "IMAGE").optional().tooltip("a picture in the art style you want; its character is not taken. Without a character picture, write the character in the prompt"))
                .input(link("style_2", "IMAGE").optional().tooltip("another picture in the same art style"))
                .input(boolean("two_characters", false).optional().tooltip("on: character and character_2 are two DIFFERENT characters (one picture each). Needs an adapter with a 2-character branch (SnapRef v3 or later)"))
                .output("MODEL", "MODEL")
        },
        |i, ctx| {
            let character_mode = match i.string("character_mode")? {
                "Character" => "char",
                "Character & Style" => "cs",
                m => return Err(input_err(format!("SnapRef (Mix): character_mode {m}"))),
            };
            // every frame of each input, in socket order; a side of strength 0 is left out (mix_rules.pictures)
            let mut references = Vec::new();
            let mut modes = Vec::new();
            for (names, mode, strength) in [(["character", "character_2"], character_mode, "character_strength"), (["style", "style_2"], "style", "style_strength")] {
                let w = i.float(strength)?;
                for name in names {
                    let Some(img) = i.opt_image(name)? else { continue };
                    if w <= 0.0 {
                        continue;
                    }
                    for f in 0..img.count {
                        references.push((img.slice(f, 1), w));
                        modes.push(mode.to_string());
                    }
                }
            }
            let model = i.model("model")?;
            if references.is_empty() {
                return Ok(NodeOutput::one(Value::Model(model.clone())));
            }
            if references.len() > MIX_PICTURES {
                return Err(input_err(format!("SnapRef Mix: at most {MIX_PICTURES} pictures ({} given; an IMAGE batch counts every picture in it)", references.len())));
            }
            // `duo_pictures`: every character picture in its two-character mode, the style pictures as they are
            if i.get("two_characters").is_some() && i.boolean("two_characters")? {
                modes = modes.iter().map(|m| duo_mode(m).to_string()).collect();
                check_duo(modes.iter().filter(|m| *m != "style").count(), "mix")?;
            }
            let adapter = resolve(ctx.env, &[ModelFolder::Loras], i.string("adapter")?)?;
            // the reference stream's prompt is the empty one
            let caption = ctx.engine.encode_text(&TextEncodeRequest { text_encoder: i.clip("clip")?.clone(), mode: TextEncodeMode::Plain { text: String::new() } })?;
            let patch = SnapRefPatch {
                adapter,
                vae: i.vae("vae")?.clone(),
                caption,
                references,
                modes,
                mix: true,
                ref_in_uncond: false,
                ref_megapixels: 1.0,
                strength: 0.0,
                fidelity: i.float("fidelity")?,
                stitch: false,
                ref_guidance: None,
            };
            // one SnapRef reader per model: Mix replaces a SnapRef node earlier in the chain, as the node does
            let mut model = model.clone();
            if model.patches.iter().any(|p| matches!(p, ModelPatch::SnapRef(_))) {
                tracing::warn!("SnapRef (Mix): the model already carries a SnapRef node; Mix replaces it");
                model.patches.retain(|p| !matches!(p, ModelPatch::SnapRef(_)));
            }
            Ok(NodeOutput::one(Value::Model(model.with_patch(ModelPatch::SnapRef(Box::new(patch))))))
        },
    );
}

/// SnapRef Moss's `adapter_files`: its files in the LoRA folder, as `loras/<name>` (the node's own `models/snapref_moss`
/// folder isn't one of this server's).
fn moss_adapter_files(env: &ServerEnv) -> Vec<String> {
    let names: Vec<String> = env.models.list(ModelFolder::Loras).into_iter().filter(|n| {
        let base = n.rsplit(['/', '\\']).next().unwrap_or(n).to_lowercase();
        base.contains("snapref") && base.contains("moss")
    }).map(|n| format!("loras/{n}")).collect();
    if names.is_empty() { vec![MOSS_NO_ADAPTER.to_string()] } else { names }
}

const MOSS_NO_ADAPTER: &str = "put an adapter in models/snapref_moss";
/// SnapRef Moss's most pictures (`MAX_REFERENCES`).
const MOSS_PICTURES: usize = 4;

/// The node's `MODES` and its `mix_roles` default on the Advanced node (nodes.py).
const MOSS_MODES: [&str; 5] = ["Auto", "Character", "Style", "Character & Style", "Mix"];
const MOSS_DEFAULT_ROLES: &str = "char,style,char,char";

/// The node's `_mode_inputs` and `_branch_inputs`, appended in the node's order (after its existing widgets, which
/// ComfyUI saves by position). The SwarmUI-SnapRef extension looks for `mode` here to know the node reads v4.
fn moss_mode_inputs(s: NodeSchema) -> NodeSchema {
    s.input(combo("mode", &MOSS_MODES).optional().tooltip("Auto follows the adapter. SnapRef Moss v4 supports all four modes. Character & Style uses the same pictures. Mix lets each picture carry its own role."))
        .input(float("style_share", -1.0, -1.0, 1.0, 0.05).optional().tooltip("Legacy balance. Leave negative for independent strengths. Values from 0 to 1 override both controls for older workflows."))
}

fn moss_branch_inputs(s: NodeSchema) -> NodeSchema {
    let tip = |role: &str| format!("LINEAR {role} multiplier for Character & Style and Mix. 0 disables this role, 1 keeps full strength.");
    s.input(float("character_strength", 1.0, 0.0, 2.0, 0.05).optional().tooltip(&tip("character")))
        .input(float("style_strength", 1.0, 0.0, 2.0, 0.05).optional().tooltip(&tip("style")))
}

/// The node's `_apply`: its checks that need no adapter file. Returns (mode, style_share, mix_roles).
fn moss_mode(i: &NodeInputs) -> Result<(Option<String>, Option<f64>, Option<String>), NodeError> {
    // old workflows may have stored the upload button in the mode slot: the node reads that as Auto
    let mode = i.opt_string("mode")?.map(|m| (if m == "image" { "Auto" } else { m }).to_string());
    if let Some(m) = mode.as_deref().filter(|m| !MOSS_MODES.contains(m)) {
        return Err(input_err(format!("SnapRef Moss: unknown mode {m:?}")));
    }
    let opt_float = |n: &str| if i.get(n).is_none() { Ok(None) } else { i.float(n).map(Some) };
    let share = opt_float("style_share")?;
    if share.is_some_and(|s| !(-1.0..=1.0).contains(&s)) {
        return Err(input_err("SnapRef Moss: style_share must be between -1 and 1"));
    }
    for n in ["character_strength", "style_strength"] {
        if opt_float(n)?.is_some_and(|v| !(0.0..=2.0).contains(&v)) {
            return Err(input_err("SnapRef Moss: character and style strengths must be between 0 and 2"));
        }
    }
    Ok((mode, share, i.opt_string("mix_roles")?.map(str::to_string)))
}

/// `SnapRefMossAdvanced`: SnapRef Moss with IMAGE and MASK inputs.
pub fn register_moss(r: &mut NodeRegistry, env: &ServerEnv) {
    r.add(
        env,
        |env| {
            let weight = |n: &str| float(n, 1.0, 0.0, 2.0, 0.05).optional().tooltip("Picture weight on a LINEAR scale. Start at 1. Set to 0 to ignore this picture.");
            let mask = |i: usize| link(&format!("mask_{i}"), "MASK").optional().tooltip(&format!("mask of image_{i} as Load Image gives it: 1 = transparent or painted out. That part is not read (and, where fully masked, painted white)"));
            let mut s = NodeSchema::new("SnapRefMossAdvanced", "SnapRef Moss (Advanced)", "SnapRef Moss")
                .describe("SnapRef Moss with IMAGE / MASK inputs: one to four reference pictures, read as trained. Choose Character & Style, Character, Style or Mix (the last three need SnapRef Moss v4); Mix gives each picture a role.")
                .input(link("model", "MODEL"))
                .input(link("vae", "VAE"))
                .input(combo("adapter", &moss_adapter_files(env)).tooltip("SnapRef Moss adapter (models/snapref_moss)"))
                .input(link("image_1", "IMAGE").tooltip("a character reference (the first of a batch); shrunk to at most 0.5 megapixels as in training, never enlarged"))
                .input(float("strength", 1.0, 0.0, 2.0, 0.05).tooltip("How strongly the picture(s) are read, LINEAR: 1 = as trained, 0 = off (the model alone), up to 2."))
                .input(float("fidelity", 1.0, 0.0, 1.0, 0.05).tooltip("Start at 1. Lower values give the prompt more freedom to change the outfit. Very low values can weaken identity."))
                .input(combo("background", &["auto", "remove", "keep"]).tooltip("Character references only. Style reads the full picture. auto uses the character (the mask or transparency when there is one, else isnetis; without onnxruntime the whole picture, with a notice). remove: the same, but an error when no mask can be made. keep: the whole picture"));
            for i in 2..=MOSS_PICTURES {
                s = s.input(link(&format!("image_{i}"), "IMAGE").optional().tooltip("another character reference (the first of a batch)"));
            }
            for i in 1..=MOSS_PICTURES {
                s = s.input(mask(i));
            }
            for i in 1..=MOSS_PICTURES {
                s = s.input(weight(&format!("weight_{i}")));
            }
            s = moss_mode_inputs(s)
                .input(string("mix_roles", MOSS_DEFAULT_ROLES, false).optional().tooltip("Mix: each picture's role in input order, cs, char or style, such as char,style,style,style"))
                .input(boolean("multi_character", false).optional().tooltip("Use the embedded multi-person branch for two or more character references. Base and PRE1 always use one identity."));
            s = moss_branch_inputs(s);
            s.output("MODEL", "MODEL")
        },
        |i, ctx| {
            let model = i.model("model")?;
            let background = i.string("background")?;
            if !["auto", "remove", "keep"].contains(&background) {
                return Err(input_err("SnapRef Moss: background must be one of auto, remove, keep"));
            }
            let (mode, style_share, mix_roles) = moss_mode(i)?;
            let strength = i.float("strength")?;
            let opt_float = |n: &str| if i.get(n).is_none() { Ok(None) } else { i.float(n).map(Some) };
            let multi_character = i.get("multi_character").is_some() && i.boolean("multi_character")?;
            let mut references = Vec::new();
            for n in 1..=MOSS_PICTURES {
                let Some(img) = i.opt_image(&format!("image_{n}"))? else { continue };
                let w = if i.get(&format!("weight_{n}")).is_none() { 1.0 } else { i.float(&format!("weight_{n}"))? };
                if w <= 0.0 {
                    continue;
                }
                let mask = i.opt_mask(&format!("mask_{n}"))?.cloned();
                references.push((img.slice(0, 1), mask, w));
            }
            // the node passes the model through with no picture or strength 0
            if references.is_empty() || strength == 0.0 {
                tracing::info!("SnapRef Moss: {}: the model is passed through unchanged", if references.is_empty() { "no picture" } else { "strength 0" });
                return Ok(NodeOutput::one(Value::Model(model.clone())));
            }
            let name = i.string("adapter")?;
            if name == MOSS_NO_ADAPTER {
                return Err(input_err("SnapRef Moss: no adapter file. Put the SnapRef Moss .safetensors into the LoRA folder"));
            }
            let adapter = resolve(ctx.env, &[ModelFolder::Loras], name.strip_prefix("loras/").unwrap_or(name))?;
            let matte = (background != "keep").then(|| ctx.env.models.resolve(ModelFolder::BackgroundRemoval, "isnetis.onnx")).flatten();
            let patch = SnapRefMossPatch {
                adapter,
                vae: i.vae("vae")?.clone(),
                references,
                strength,
                fidelity: i.float("fidelity")?,
                background: background.to_string(),
                matte,
                mode,
                style_share,
                mix_roles,
                multi_character,
                character_strength: opt_float("character_strength")?,
                style_strength: opt_float("style_strength")?,
            };
            Ok(NodeOutput::one(Value::Model(model.with_patch(ModelPatch::SnapRefMoss(Box::new(patch))))))
        },
    );
}

/// Mix's most pictures (`mix_rules.MAX_PICTURES`).
const MIX_PICTURES: usize = 8;
