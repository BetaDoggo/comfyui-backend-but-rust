//! Model folder scanning and name resolution (the equivalent of ComfyUI's `folder_paths`).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::sync::{Arc, Mutex, OnceLock};
use swarm_engine_api::handles::ModelFileStamp;
use std::path::{Component, Path, PathBuf};

use swarm_engine_api::{ModelFile, ModelFolder, NVIDIA_VSR_MODEL};

const MODEL_EXTENSIONS: &[&str] = &["safetensors", "sft", "ckpt", "pt", "pth", "bin", "gguf", "engine", "onnx"];

/// Sub-folders searched under each model root, per ComfyUI folder key. Includes both
/// ComfyUI's names and SwarmUI's (`Stable-Diffusion`, `Lora`, `VAE`, `clip`, ...), matching
/// the `extra_model_paths` mapping SwarmUI writes for its self-started ComfyUI.
fn subfolders(folder: ModelFolder) -> &'static [&'static str] {
    match folder {
        ModelFolder::Checkpoints => &["checkpoints", "Stable-Diffusion", "Stable-diffusion"],
        // SwarmUI lists `Stable-Diffusion;tensorrt;diffusion_models;unet` as one model set and
        // sends diffusion-format models from any of them to `UNETLoader`.
        ModelFolder::DiffusionModels => &["diffusion_models", "unet", "Stable-Diffusion", "Stable-diffusion"],
        ModelFolder::TextEncoders => &["text_encoders", "clip", "CLIP"],
        ModelFolder::Vae => &["vae", "VAE"],
        ModelFolder::Loras => &["loras", "Lora", "LyCORIS"],
        ModelFolder::Embeddings => &["embeddings", "Embeddings"],
        ModelFolder::UpscaleModels => &["upscale_models", "ESRGAN", "RealESRGAN", "SwinIR", "upscale-models"],
        ModelFolder::LatentUpscaleModels => &["latent_upscale_models"],
        ModelFolder::ClipVision => &["clip_vision"],
        ModelFolder::ControlNet => &["controlnet", "ControlNet", "model_patches"],
        ModelFolder::Gligen => &["gligen"],
        ModelFolder::StyleModels => &["style_models"],
        // As SwarmUI configures its self-started ComfyUI: ControlNet folders hold model patches too.
        ModelFolder::ModelPatches => &["model_patches", "controlnet", "ControlNet"],
        ModelFolder::Yolov8 => &["yolov8"],
        ModelFolder::IpAdapter => &["ipadapter"],
        ModelFolder::TensorRt => &["tensorrt"],
        ModelFolder::BackgroundRemoval => &["background_removal"],
        ModelFolder::LatentTranslateModels => &["latent_translate_models"],
    }
}

/// The folders a key of a ComfyUI `extra_model_paths` file fills. Keys the server has no use for
/// (`hypernetworks`, `custom_nodes`, ...) fill none.
fn config_folders(key: &str) -> &'static [ModelFolder] {
    match key {
        // As in `subfolders`: SwarmUI sends diffusion-format models from its model folders to `UNETLoader`.
        "checkpoints" => &[ModelFolder::Checkpoints, ModelFolder::DiffusionModels],
        "diffusion_models" | "unet" => &[ModelFolder::DiffusionModels],
        "text_encoders" | "clip" => &[ModelFolder::TextEncoders],
        "vae" => &[ModelFolder::Vae],
        "loras" => &[ModelFolder::Loras],
        "embeddings" => &[ModelFolder::Embeddings],
        "upscale_models" => &[ModelFolder::UpscaleModels],
        "latent_upscale_models" => &[ModelFolder::LatentUpscaleModels],
        "clip_vision" => &[ModelFolder::ClipVision],
        "controlnet" => &[ModelFolder::ControlNet],
        "gligen" => &[ModelFolder::Gligen],
        "style_models" => &[ModelFolder::StyleModels],
        "model_patches" => &[ModelFolder::ModelPatches],
        "yolov8" => &[ModelFolder::Yolov8],
        "ipadapter" => &[ModelFolder::IpAdapter],
        "tensorrt" => &[ModelFolder::TensorRt],
        "background_removal" => &[ModelFolder::BackgroundRemoval],
        "latent_translate_models" => &[ModelFolder::LatentTranslateModels],
        _ => &[],
    }
}

/// The folders of one `extra_model_paths` file, read the way ComfyUI's `load_extra_path_config` does.
fn read_config(path: &Path) -> std::io::Result<Vec<(ModelFolder, PathBuf)>> {
    let bad = |e: serde_yaml::Error| std::io::Error::other(format!("{}: {e}", path.display()));
    let sections: BTreeMap<String, BTreeMap<String, serde_yaml::Value>> = serde_yaml::from_str(&std::fs::read_to_string(path)?).map_err(bad)?;
    let here = path.parent().unwrap_or(Path::new("")).to_path_buf();
    let mut out = Vec::new();
    for section in sections.values() {
        let base = section.get("base_path").and_then(|v| v.as_str()).map_or(here.clone(), |b| here.join(b));
        // SwarmUI doesn't know these folders, so its file has no key for them: look next to the others.
        for folder in [ModelFolder::BackgroundRemoval, ModelFolder::LatentTranslateModels] {
            if section.contains_key("base_path") && !section.contains_key(folder.comfy_key()) {
                out.push((folder, base.join(folder.comfy_key())));
            }
        }
        for (key, value) in section {
            for line in value.as_str().unwrap_or("").lines().map(str::trim).filter(|l| !l.is_empty()) {
                out.extend(config_folders(key).iter().map(|f| (*f, base.join(line))));
            }
        }
    }
    Ok(out)
}

#[derive(Clone, Debug)]
pub struct ModelPaths {
    roots: Vec<PathBuf>,
    snapshot: Option<Arc<Catalog>>,
    /// From `extra_model_paths` files, searched first.
    configured: Vec<(ModelFolder, PathBuf)>,
}

#[derive(Debug, Default)]
struct Catalog {
    names: HashMap<ModelFolder, OnceLock<Vec<String>>>,
    // Only execution needs a fingerprint across all folders for loader invalidation.
    generation: Option<u64>,
    resolved_files: Option<ResolvedFiles>,
}

// Only standalone files with explicit names qualify. Sharded models and
// implicit choices still need a fingerprint of the whole directory.
fn track_by_name(folder: ModelFolder) -> bool {
    matches!(folder, ModelFolder::Loras | ModelFolder::ClipVision | ModelFolder::ControlNet | ModelFolder::ModelPatches
        | ModelFolder::Vae | ModelFolder::UpscaleModels | ModelFolder::BackgroundRemoval | ModelFolder::LatentTranslateModels)
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Resolution {
    path: PathBuf,
    stamp: Option<ModelFileStamp>,
}

impl Resolution {
    fn from_file(file: &ModelFile) -> Self {
        Self { path: file.path.clone(), stamp: file.path.metadata().ok().map(|m| ModelFileStamp::from(&m)) }
    }
}

// Tracking must stay bounded even across a long series of unrelated jobs.
// On overflow invalidate at the next job boundary. Dropping an individual
// lookup could leave a resident model with an unchecked dependency.
const MAX_LOOKUPS: usize = 1024;

#[derive(Debug, Default)]
struct Lookups {
    entries: HashMap<(ModelFolder, String), Option<Resolution>>,
    overflow: bool,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct ResolvedFiles(Arc<Mutex<Lookups>>);

impl ResolvedFiles {
    fn record(&self, folder: ModelFolder, name: &str, file: Option<&ModelFile>) {
        let mut files = self.0.lock().unwrap();
        if files.overflow || name.len() > 64 * 1024 {
            files.overflow = true;
            return;
        }
        let full = files.entries.len() >= MAX_LOOKUPS;
        if let std::collections::hash_map::Entry::Vacant(entry) = files.entries.entry((folder, name.replace('\\', "/"))) {
            if full {
                files.overflow = true;
            } else {
                entry.insert(file.map(Resolution::from_file));
            }
        }
    }

    pub(crate) fn changed(&self, paths: &ModelPaths) -> bool {
        // Recheck misses too. A newly available first choice can displace a fallback.
        let files = self.0.lock().unwrap();
        files.overflow || files.entries.iter().any(|((folder, name), old)| {
            old.as_ref().is_some_and(|f| f.stamp.is_none())
                || paths.resolve_untracked(*folder, name).as_ref().map(Resolution::from_file) != *old
        })
    }

    pub(crate) fn clear(&self) {
        *self.0.lock().unwrap() = Lookups::default();
    }
}

impl ModelPaths {
    /// A partial schema request only needs the folders its nodes actually list.
    pub fn for_schema(&self) -> Self {
        if self.snapshot.is_some() {
            return self.clone();
        }
        let names = ModelFolder::ALL.into_iter().map(|f| (f, OnceLock::new())).collect();
        let catalog = Catalog { names, ..Default::default() };
        Self { snapshot: Some(Arc::new(catalog)), ..self.clone() }
    }

    /// Full catalog for execution. A directory can feed multiple folder keys.
    pub fn snapshot(&self) -> Self {
        self.catalog(None)
    }

    pub(crate) fn catalog(&self, resolved_files: Option<ResolvedFiles>) -> Self {
        if self.generation().is_some() {
            return self.clone();
        }
        let mut catalog = Catalog { resolved_files, ..Default::default() };
        let mut generation = DefaultHasher::new();
        let mut scanned = BTreeMap::new();
        for folder in ModelFolder::ALL {
            if track_by_name(folder) && catalog.resolved_files.is_some() {
                catalog.names.insert(folder, OnceLock::new());
                continue;
            }
            let mut names = BTreeSet::new();
            for dir in self.dirs(folder) {
                folder.hash(&mut generation);
                dir.hash(&mut generation);
                let files = scanned.entry(dir.clone()).or_insert_with(|| {
                    let mut files = BTreeSet::new();
                    walk(&dir, &dir, None, &mut files, &mut BTreeSet::new());
                    for file in &files {
                        file.hash(&mut generation);
                        if let Ok(meta) = dir.join(file).metadata() {
                            swarm_engine_api::handles::ModelFileStamp::from(&meta).hash(&mut generation);
                        }
                    }
                    files
                });
                names.extend(files.iter().filter(|f| is_model(folder, Path::new(f))).cloned());
            }
            catalog.names.insert(folder, OnceLock::from(names.into_iter().collect::<Vec<_>>()));
        }
        catalog.generation = Some(generation.finish());
        Self { snapshot: Some(Arc::new(catalog)), ..self.clone() }
    }

    pub fn generation(&self) -> Option<u64> {
        self.snapshot.as_ref().and_then(|s| s.generation)
    }

    pub fn new(roots: Vec<PathBuf>) -> Self {
        Self { roots, configured: Vec::new(), snapshot: None }
    }

    pub fn with_configs(roots: Vec<PathBuf>, configs: &[PathBuf]) -> std::io::Result<Self> {
        let mut configured = Vec::new();
        for path in configs {
            configured.extend(read_config(path)?);
        }
        Ok(Self { roots, configured, snapshot: None })
    }

    pub fn dirs(&self, folder: ModelFolder) -> Vec<PathBuf> {
        let mut out = Vec::new();
        for (_, p) in self.configured.iter().filter(|(f, _)| *f == folder) {
            // SwarmUI's YAML may name the other spelling on a case-sensitive filesystem.
            // Keep explicit directories first and don't expand an existing mapping.
            let mut dir = p.clone();
            if matches!(folder, ModelFolder::Checkpoints | ModelFolder::DiffusionModels) && !dir.is_dir() {
                match p.file_name().and_then(|s| s.to_str()) {
                    Some("Stable-Diffusion") => dir.set_file_name("Stable-diffusion"),
                    Some("Stable-diffusion") => dir.set_file_name("Stable-Diffusion"),
                    _ => {}
                }
            }
            if dir.is_dir() && !out.iter().any(|o: &PathBuf| same_dir(o, &dir)) {
                out.push(dir);
            }
        }
        for root in &self.roots {
            for sub in subfolders(folder) {
                let p = root.join(sub);
                // Windows is case-insensitive, so "clip" and "CLIP" are the same folder.
                if p.is_dir() && !out.iter().any(|o: &PathBuf| same_dir(o, &p)) {
                    out.push(p);
                }
            }
        }
        out
    }

    /// Sorted, de-duplicated model names (relative paths with `/`), like `folder_paths.get_filename_list`.
    pub fn list(&self, folder: ModelFolder) -> Vec<String> {
        if let Some(catalog) = &self.snapshot {
            return catalog.names[&folder].get_or_init(|| self.scan(folder)).clone();
        }
        self.scan(folder)
    }

    fn scan(&self, folder: ModelFolder) -> Vec<String> {
        let mut names = BTreeSet::new();
        for dir in self.dirs(folder) {
            walk(&dir, &dir, Some(folder), &mut names, &mut BTreeSet::new());
        }
        names.into_iter().collect()
    }

    /// Resolves a workflow model name to a file. Accepts `/` or `\` separators.
    pub fn resolve(&self, folder: ModelFolder, name: &str) -> Option<ModelFile> {
        let file = self.resolve_untracked(folder, name);
        if track_by_name(folder) {
            if let Some(files) = self.snapshot.as_ref().and_then(|s| s.resolved_files.as_ref()) {
                files.record(folder, name, file.as_ref());
            }
        }
        file
    }

    fn resolve_untracked(&self, folder: ModelFolder, name: &str) -> Option<ModelFile> {
        let normalized = name.replace('\\', "/");
        // Model names come from relative catalog entries, including for chat and TIPO.
        if !Path::new(&normalized).components().all(|c| matches!(c, Component::Normal(_) | Component::CurDir)) {
            return None;
        }
        for dir in self.dirs(folder) {
            let path = dir.join(&normalized);
            if path.is_file() {
                return Some(ModelFile { folder, name: normalized, path });
            }
        }
        None
    }
}

fn same_dir(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

/// True if `path` is a model of `folder`: a file with a model extension, or NVIDIA's RTX Video Super Resolution
/// library among the upscale models (but not the VFX runtime libraries beside it).
fn is_model(folder: ModelFolder, path: &Path) -> bool {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
    if folder == ModelFolder::UpscaleModels && name.eq_ignore_ascii_case(NVIDIA_VSR_MODEL) {
        return true;
    }
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| MODEL_EXTENSIONS.contains(&e.to_ascii_lowercase().as_str()))
}

fn walk(base: &Path, dir: &Path, folder: Option<ModelFolder>, out: &mut BTreeSet<String>, parents: &mut BTreeSet<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    let Ok(identity) = dir.canonicalize() else { return };
    if !parents.insert(identity.clone()) {
        return;
    }
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            walk(base, &path, folder, out, parents);
        } else if is_model(folder.unwrap_or(ModelFolder::UpscaleModels), &path) {
            if let Ok(rel) = path.strip_prefix(base) {
                out.insert(rel.to_string_lossy().replace('\\', "/"));
            }
        }
    }
    parents.remove(&identity);
}

#[cfg(test)]
mod tests {
    #[test]
    fn tracking_overflow_forces_a_refresh_without_losing_dependencies() {
        let files = ResolvedFiles::default();
        let paths = ModelPaths::new(vec![]);
        for i in 0..MAX_LOOKUPS {
            files.record(ModelFolder::Loras, &i.to_string(), None);
        }
        files.record(ModelFolder::Loras, "0", None);
        assert!(!files.changed(&paths));
        files.record(ModelFolder::Loras, "extra", None);
        assert!(files.changed(&paths));
        assert_eq!(files.0.lock().unwrap().entries.len(), MAX_LOOKUPS);
        files.clear();
        assert!(!files.changed(&paths));
    }

    #[test]
    fn checkpoint_spellings_in_roots_and_swarm_yaml() {
        let root = std::env::temp_dir().join(format!("model-case-{}", uuid::Uuid::new_v4()));
        let lower = root.join("Stable-diffusion");
        let upper = root.join("Stable-Diffusion");
        std::fs::create_dir_all(&lower).unwrap();
        std::fs::write(lower.join("lower.bin"), b"").unwrap();
        let yaml = root.join("models.yaml");
        std::fs::write(&yaml, "swarm:\n  checkpoints: Stable-Diffusion\n").unwrap();
        let configured = ModelPaths::with_configs(vec![], &[yaml]).unwrap();
        let paths = ModelPaths::new(vec![root.clone()]);
        for folder in [ModelFolder::Checkpoints, ModelFolder::DiffusionModels] {
            for source in [&configured, &paths] {
                assert_eq!(source.list(folder), ["lower.bin"]);
                assert!(source.resolve(folder, "lower.bin").is_some());
            }
        }
        std::fs::create_dir_all(&upper).unwrap();
        std::fs::write(upper.join("upper.bin"), b"").unwrap();
        for folder in [ModelFolder::Checkpoints, ModelFolder::DiffusionModels] {
            assert_eq!(paths.list(folder), ["lower.bin", "upper.bin"]);
            assert_eq!(paths.dirs(folder).len(), if same_dir(&upper, &lower) { 1 } else { 2 });
        }
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn tracked_lookups_follow_search_order_and_missing_files() {
        let root = std::env::temp_dir().join(format!("model-order-{}", uuid::Uuid::new_v4()));
        let a = root.join("a/clip_vision");
        let b = root.join("b/clip_vision");
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(&b).unwrap();
        let paths = ModelPaths::new(vec![root.join("a"), root.join("b")]);
        let files = ResolvedFiles::default();
        let env = paths.catalog(Some(files.clone()));
        let folder = ModelFolder::ClipVision;
        assert!(env.resolve(folder, "vision.bin").is_none());
        std::fs::write(b.join("vision.bin"), b"second").unwrap();
        assert!(files.changed(&paths));
        files.clear();
        assert_eq!(env.resolve(folder, "vision.bin").unwrap().path, b.join("vision.bin"));
        std::fs::write(a.join("other.bin"), b"other").unwrap();
        assert_eq!(env.generation(), paths.catalog(Some(files.clone())).generation());
        assert!(!files.changed(&paths));
        std::fs::write(a.join("vision.bin"), b"first").unwrap();
        assert!(files.changed(&paths));
        std::fs::remove_dir_all(root).unwrap();
    }

    use super::*;

    #[test]
    fn partial_schemas_only_scan_requested_folders_once() {
        let root = std::env::temp_dir().join(format!("schema-catalog-{}", uuid::Uuid::new_v4()));
        let dir = root.join("checkpoints");
        std::fs::create_dir_all(&dir).unwrap();
        let paths = ModelPaths::new(vec![root.clone()]);
        let view = paths.for_schema();
        let key = ModelFolder::Checkpoints;
        let catalog = view.snapshot.as_ref().unwrap();
        let scanned = || catalog.names.values().filter(|cell| cell.get().is_some()).count();
        assert_eq!(scanned(), 0);
        assert!(view.list(key).is_empty());
        let file = dir.join("new.bin");
        std::fs::write(&file, b"test").unwrap();
        assert!(view.clone().list(key).is_empty());
        assert_eq!(scanned(), 1);
        assert!(view.generation().is_none());
        let execution = view.snapshot();
        assert!(execution.generation().is_some());
        assert_eq!(execution.list(key), ["new.bin"]);
        assert_eq!(paths.for_schema().list(key), ["new.bin"]);
        assert!(paths.resolve(key, &file.to_string_lossy()).is_none());
        assert!(paths.resolve(key, "../checkpoints/new.bin").is_none());
        assert_eq!(paths.resolve(key, "new.bin").unwrap().path, file);
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn snapshot_tracks_root_precedence_and_file_changes() {
        let root = std::env::temp_dir().join(format!("model-catalog-{}", uuid::Uuid::new_v4()));
        let (a, b) = (root.join("a"), root.join("b"));
        let paths = ModelPaths::new(vec![a.clone(), b.clone()]);
        for dir in [&a, &b] {
            std::fs::create_dir_all(dir.join("Stable-Diffusion")).unwrap();
        }
        let key = ModelFolder::Checkpoints;
        let name = "sample.bin";
        let file = |dir: &Path| dir.join("Stable-Diffusion").join(name);
        std::fs::write(file(&b), b"test").unwrap();
        let first = paths.snapshot();
        assert_eq!(first.resolve(key, name).unwrap().path, file(&b));
        assert_eq!(first.generation(), paths.snapshot().generation());
        std::fs::write(file(&a), b"test").unwrap();
        let second = paths.snapshot();
        assert_eq!(first.list(key), second.list(key));
        assert_ne!(first.generation(), second.generation());
        assert_eq!(second.resolve(key, name).unwrap().path, file(&a));
        std::fs::write(file(&a), b"updated").unwrap();
        assert_ne!(second.generation(), paths.snapshot().generation());
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn reads_swarm_model_paths_file() {
        let root = std::env::temp_dir().join(format!("model-paths-{}", uuid::Uuid::new_v4()));
        for (dir, file) in [("one/Custom SD", "a.safetensors"), ("one/clip", "te.safetensors"), ("two/Custom SD", "b.safetensors")] {
            std::fs::create_dir_all(root.join(dir)).unwrap();
            std::fs::write(root.join(dir).join(file), b"").unwrap();
        }
        std::fs::create_dir_all(root.join("one/background_removal")).unwrap();
        std::fs::write(root.join("one/background_removal/birefnet.safetensors"), b"").unwrap();
        std::fs::create_dir_all(root.join("one/latent_translate_models")).unwrap();
        std::fs::write(root.join("one/latent_translate_models/steppe.safetensors"), b"").unwrap();
        let (one, two) = (root.join("one"), root.join("two"));
        // Laid out as ComfyUISelfStartBackend.EnsureComfyFile writes it, Windows paths included.
        let yaml = format!(
            "swarmui:\n    base_path: {}\n    is_default: true\n    checkpoints: |\n       Custom SD\n       missing\n    clip: |\n       clip\n    hypernetworks: |\n       hypernetworks\n\nswarmui2:\n    base_path: {}\n    \n    checkpoints: |\n       Custom SD\n    vae: \n\nswarmui_nodes:\n    custom_nodes: |\n       G:/nodes\n",
            one.display(),
            two.display()
        );
        let file = root.join("paths.yaml");
        std::fs::write(&file, yaml).unwrap();

        let paths = ModelPaths::with_configs(Vec::new(), &[file]).unwrap();
        assert_eq!(paths.list(ModelFolder::Checkpoints), ["a.safetensors", "b.safetensors"]);
        assert_eq!(paths.list(ModelFolder::DiffusionModels), ["a.safetensors", "b.safetensors"]);
        assert_eq!(paths.list(ModelFolder::TextEncoders), ["te.safetensors"]);
        assert!(paths.list(ModelFolder::Vae).is_empty());
        assert_eq!(paths.list(ModelFolder::BackgroundRemoval), ["birefnet.safetensors"]);
        assert_eq!(paths.list(ModelFolder::LatentTranslateModels), ["steppe.safetensors"]);
        assert_eq!(paths.resolve(ModelFolder::Checkpoints, "b.safetensors").unwrap().path, two.join("Custom SD/b.safetensors"));
        std::fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn lists_nvidia_vsr_among_upscalers_only() {
        let root = std::env::temp_dir().join(format!("model-paths-{}", uuid::Uuid::new_v4()));
        let vfx = root.join("upscale_models/nvidia-vfx");
        std::fs::create_dir_all(&vfx).unwrap();
        std::fs::create_dir_all(root.join("checkpoints")).unwrap();
        for f in ["nvngx_vsr.dll", "NVVideoEffects.dll", "cudart64_12.dll"] {
            std::fs::write(vfx.join(f), b"").unwrap();
        }
        std::fs::write(root.join("upscale_models/4x_test.pth"), b"").unwrap();
        std::fs::write(root.join("checkpoints/nvngx_vsr.dll"), b"").unwrap();
        let paths = ModelPaths::new(vec![root.clone()]);
        assert_eq!(paths.list(ModelFolder::UpscaleModels), ["4x_test.pth", "nvidia-vfx/nvngx_vsr.dll"]);
        assert!(paths.list(ModelFolder::Checkpoints).is_empty());
        assert_eq!(paths.resolve(ModelFolder::UpscaleModels, "nvidia-vfx\\nvngx_vsr.dll").unwrap().path, vfx.join("nvngx_vsr.dll"));
        std::fs::remove_dir_all(root).unwrap();
    }
}
