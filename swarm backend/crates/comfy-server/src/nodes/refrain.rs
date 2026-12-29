//! Refrain (https://huggingface.co/0ppxnhximxr/Refrain), the looped Anima model with SnapRef built in: its node pack's
//! `RefrainImages` and `RefrainPlacement`, with its inputs, and `RefrainPasses`, this server's own node for what the
//! pack's loader (`RefrainStudio`) sets as `loops`. The model itself loads as any other, or with its passes through
//! `RefrainSwarmLoader`, which our SwarmUI extension also gives ComfyUI, so that one workflow runs on both. The pack's
//! card nodes (`RefrainCards`, `RefrainSetup`), which pick files in ComfyUI's input folder, aren't ported.

use swarm_engine_api::{LoadCheckpoint, LoadDiffusionModel, ModelFolder, ModelPatch, RefrainImagesPatch, TextEncodeMode, TextEncodeRequest, WeightDtype};

use super::loaders::resolve;
use super::{input_err, NodeOutput, NodeRegistry};
use crate::env::ServerEnv;
use crate::schema::*;
use crate::value::Value;

/// `MAX_REFERENCES`.
const PICTURES: usize = 8;
/// The node's modes, and what the engine calls them; its last one is Character & Style with two characters.
const MODES: [(&str, &str); 5] =
    [("Character & Style", "cs"), ("Character", "char"), ("Style", "style"), ("Mix", "mix"), ("Two characters", "cs")];

/// `slot_key`: the first input of a kind has no number.
fn slot(name: &str, i: usize) -> String {
    if i == 0 { name.to_string() } else { format!("{name}_{}", i + 1) }
}

/// `mix_list`: a role per input, the first a character and the others styles where none (or no valid one) is given.
fn mix_roles(text: &str) -> [&'static str; PICTURES] {
    let given: Vec<String> = text.split(',').map(|r| r.trim().to_lowercase()).collect();
    std::array::from_fn(|i| match given.get(i).map(String::as_str) {
        Some("cs") => "cs",
        Some("char") => "char",
        Some("style") => "style",
        _ => if i == 0 { "char" } else { "style" },
    })
}

pub fn register(r: &mut NodeRegistry, env: &ServerEnv) {
    r.add_cacheable(
        env,
        |env| {
            let mut names: Vec<String> = [ModelFolder::Checkpoints, ModelFolder::DiffusionModels].iter().flat_map(|f| env.models.list(*f)).collect();
            names.sort();
            names.dedup();
            NodeSchema::new("RefrainSwarmLoader", "Refrain · Load for SwarmUI", "Refrain")
                .describe("Loads a Refrain checkpoint from the usual model folders, with its number of passes.")
                .input(combo("ckpt_name", &names))
                .input(int("passes", 2, 1, 3).tooltip("1, 2 or 3 passes are 28, 40 or 52 block runs per step."))
                .output("MODEL", "MODEL")
        },
        |i, ctx| {
            let (name, passes) = (i.string("ckpt_name")?, i.int("passes")?);
            if !(1..=3).contains(&passes) {
                return Err(input_err(format!("Refrain: {passes} passes (1 to 3)")));
            }
            let model = match ctx.env.models.resolve(ModelFolder::Checkpoints, name) {
                Some(file) => ctx.engine.load_checkpoint(&LoadCheckpoint { file })?.0,
                None => {
                    let file = resolve(ctx.env, &[ModelFolder::DiffusionModels], name)?;
                    ctx.engine.load_diffusion_model(&LoadDiffusionModel { file, weight_dtype: WeightDtype::Default })?
                }
            };
            Ok(NodeOutput::one(Value::Model(model.with_patch(ModelPatch::RefrainPasses { passes: passes as u32 }))))
        },
    );

    r.add(
        env,
        |_| {
            NodeSchema::new("RefrainPasses", "Refrain Passes", "Refrain")
                .describe("How often a Refrain model runs its repeating blocks. It runs them twice without this node.")
                .input(link("model", "MODEL"))
                .input(int("passes", 2, 1, 3).tooltip("1 / 2 / 3 passes give 28 / 40 / 52 block runs per step. Two is the balanced default"))
                .output("MODEL", "MODEL")
        },
        |i, _| {
            let passes = i.int("passes")?;
            if !(1..=3).contains(&passes) {
                return Err(input_err(format!("Refrain Passes: {passes} passes (1 to 3)")));
            }
            Ok(NodeOutput::one(Value::Model(i.model("model")?.with_patch(ModelPatch::RefrainPasses { passes: passes as u32 }))))
        },
    );

    r.add(
        env,
        |_| {
            let strength = |n: &str| float(n, 1.0, 0.0, 2.0, 0.05).tooltip("how much this input's pictures count: 1 = as trained, 0 = left out");
            let mut s = NodeSchema::new("RefrainImages", "Refrain Images", "Refrain")
                .describe("Connect IMAGE sockets or batches, up to eight active pictures. Mix roles follow sockets in order. A batch shares one role and strength. For two people use one picture each.")
                .input(link("model", "MODEL"))
                .input(link("clip", "CLIP"))
                .input(link("vae", "VAE"))
                .input(link("image", "IMAGE"))
                .input(combo("mode", &MODES.map(|(name, _)| name)))
                .input(strength("strength"))
                .input(strength("strength_2"))
                .input(float("fidelity", 1.0, 0.0, 1.0, 0.05).tooltip("1 = keep every detail of the pictures; lower = follow the prompt more freely"))
                .input(link("image_2", "IMAGE").optional());
            for i in 2..PICTURES {
                s = s.input(link(&slot("image", i), "IMAGE").optional()).input(strength(&slot("strength", i)).optional());
            }
            s.input(string("mix_roles", "char,style", false).optional().tooltip("Comma-separated role per socket: char, cs or style. Unspecified additional sockets default to style."))
                .input(boolean("two_characters", false).optional())
                .output("MODEL", "MODEL")
        },
        |i, ctx| {
            let asked = i.string("mode")?;
            let Some(&(_, mode)) = MODES.iter().find(|(name, _)| *name == asked) else {
                return Err(input_err(format!("Refrain Images: unknown mode {asked}")));
            };
            let two_characters = asked == "Two characters" || i.get("two_characters").is_some() && i.boolean("two_characters")?;
            let by_input = mix_roles(i.opt_string("mix_roles")?.unwrap_or(""));
            let (mut references, mut roles) = (Vec::new(), Vec::new());
            for (n, role) in by_input.iter().enumerate() {
                let name = slot("strength", n);
                let w = if i.get(&name).is_none() { 1.0 } else { i.float(&name)? };
                if !(0.0..=2.0).contains(&w) {
                    return Err(input_err(format!("Refrain Images: {name} is {w} (0 to 2)")));
                }
                let Some(img) = i.opt_image(&slot("image", n))?.filter(|_| w > 0.0) else { continue };
                for f in 0..img.count {
                    references.push((img.slice(f, 1), w));
                    roles.push(if mode == "mix" { role } else { mode }.to_string());
                }
            }
            // attaching new pictures replaces the ones before them
            let mut model = i.model("model")?.clone();
            model.patches.retain(|p| !matches!(p, ModelPatch::RefrainImages(_)));
            if references.is_empty() {
                return Ok(NodeOutput::one(Value::Model(model)));
            }
            if references.len() > PICTURES {
                return Err(input_err(format!("Refrain Images: at most {PICTURES} pictures ({} given; an IMAGE batch counts every picture in it)", references.len())));
            }
            let people = roles.iter().filter(|r| *r != "style").count();
            if two_characters && mode != "style" && people != 2 {
                return Err(input_err(format!("Refrain Images: two characters needs exactly two character pictures, one per person ({people} given). Set the others to style in Mix, or turn it off for several views of one person")));
            }
            let caption = ctx.engine.encode_text(&TextEncodeRequest { text_encoder: i.clip("clip")?.clone(), mode: TextEncodeMode::Plain { text: String::new() } })?;
            let patch = RefrainImagesPatch {
                vae: i.vae("vae")?.clone(),
                caption,
                references,
                roles,
                mode: mode.to_string(),
                two_characters: two_characters && mode != "style",
                fidelity: i.float("fidelity")?,
            };
            Ok(NodeOutput::one(Value::Model(model.with_patch(ModelPatch::RefrainImages(Box::new(patch))))))
        },
    );

    r.add(
        env,
        |_| {
            NodeSchema::new("RefrainPlacement", "Refrain Placement", "Refrain")
                .describe("Place this after Refrain Images with two characters. Each side reads its own reference while attention within the scene stays global. Use Free for overlapping or vertically stacked people.")
                .input(link("model", "MODEL"))
                .input(combo("layout", &["First on left", "First on right", "Free"]).tooltip("Choose which reference to assign to each side. Free restores unrestricted reference attention."))
                .input(float("divider", 0.5, 0.25, 0.75, 0.05).tooltip("Horizontal boundary measured from the left edge."))
                .input(combo("scope", &["Middle blocks", "All blocks"]).tooltip("Middle blocks separates the central 12 blocks at each visit. All blocks also separates the first and final eight."))
                .output("MODEL", "MODEL")
        },
        |i, _| {
            let mut model = i.model("model")?.clone();
            model.patches.retain(|p| !matches!(p, ModelPatch::RefrainPlacement { .. }));
            let layout = i.string("layout")?;
            if layout == "Free" {
                return Ok(NodeOutput::one(Value::Model(model)));
            }
            if !model.patches.iter().any(|p| matches!(p, ModelPatch::RefrainImages(r) if r.two_characters)) {
                return Err(input_err("Refrain Placement: connect it after Refrain Images with two characters on"));
            }
            let divider = i.float("divider")?;
            if !(0.25..=0.75).contains(&divider) {
                return Err(input_err(format!("Refrain Placement: divider is {divider} (0.25 to 0.75)")));
            }
            let patch = ModelPatch::RefrainPlacement { first_right: layout == "First on right", divider, all_blocks: i.string("scope")? == "All blocks" };
            Ok(NodeOutput::one(Value::Model(model.with_patch(patch))))
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mix_roles_fill_in_like_the_node() {
        assert_eq!(mix_roles("char,style")[..3], ["char", "style", "style"]);
        assert_eq!(mix_roles(" CS , char,x")[..4], ["cs", "char", "style", "style"]);
        assert_eq!(mix_roles("")[..2], ["char", "style"]);
    }

    #[test]
    fn slots_count_from_the_second() {
        assert_eq!([slot("image", 0), slot("image", 1), slot("strength", 7)], ["image", "image_2", "strength_8"]);
    }
}
