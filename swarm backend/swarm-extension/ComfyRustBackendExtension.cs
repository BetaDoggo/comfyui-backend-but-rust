using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using SwarmUI.Accounts;
using SwarmUI.WebAPI;
using System.Linq;
using FreneticUtilities.FreneticDataSyntax;
using Newtonsoft.Json.Linq;
using SwarmUI.Backends;
using SwarmUI.Builtin_ComfyUIBackend;
using SwarmUI.Core;
using SwarmUI.Text2Image;
using SwarmUI.Utils;

namespace KreaRust.ComfyRustBackend;

/// <summary>Adds a backend type that SwarmUI starts and stops itself, like its own ComfyUI self-start.
/// The stock type can't be used: it always runs ComfyUI's Python and pip setup, which this server has no use for.</summary>
public class ComfyRustBackendExtension : Extension
{
    public override void OnPreInit()
    {
        ScriptFiles.Add("Assets/update.js");
        ScriptFiles.Add("Assets/progress.js");
        StyleSheetFiles.Add("Assets/progress.css");
        StyleSheetFiles.Add("Assets/update.css");
        ExtensionName = "comfy-rust backend";
        Description = "Starts comfy-rust, the native Rust comfy-server, as a SwarmUI backend.";
        License = "GPL-3.0";
    }

    const string BackendID = "comfy_rust_selfstart";
    internal static string DefaultScript;
    internal static string LinkedCheckout;

    public override void OnInit()
    {
        // FilePath points into src/Extensions. Resolve the junction or symlink before
        // walking up to the scripts. A copied extension still accepts a manual path.
        var folder = new DirectoryInfo(Path.TrimEndingDirectorySeparator(Path.GetFullPath(FilePath)));
        if (folder.ResolveLinkTarget(true) is DirectoryInfo target)
        {
            LinkedCheckout = target.Parent.Parent?.FullName;
            DefaultScript = Path.Combine(target.Parent.FullName, OperatingSystem.IsWindows() ? "selfstart.bat" : "selfstart.sh");
        }
        Program.Backends.RegisterBackendType<ComfyRustSelfStartBackend>(BackendID, "comfy-rust Self-Starting", "The native Rust engine, automatically launched and managed by this UI server.", isStandard: true);
        // HyperFlow H3 Flash drops blocks, so SwarmUI's own MiniMax H3 check (which needs block 49) misses it.
        // As MiniMax H3's compat class it gets H3's workflow, references included.
        T2IModelClassSorter.Register(new() { ID = "minimax-h3/hyperflow", CompatClass = T2IModelClassSorter.CompatMiniMaxH3, Name = "HyperFlow H3 Flash", StandardWidth = 960, StandardHeight = 960, IsThisModelOfClass = (m, h) =>
        {
            bool has(string key) => h.ContainsKey(key) || h.ContainsKey($"diffusion_model.{key}") || h.ContainsKey($"model.diffusion_model.{key}");
            return has("video_patch_proj.weight") && has("audio_patch_proj.weight") && has("endpoint_time_embedder.proj_in.weight");
        }});
        API.RegisterAPICall(BackendUpdate.ComfyRustRebuildBackend, true, Permissions.ManageExtensions);
        API.RegisterAPICall(BackendUpdate.ComfyRustCalibrateGPU, true, Permissions.ManageExtensions);
        API.RegisterAPICall(BackendUpdate.ComfyRustRollbackBackend, true, Permissions.ManageExtensions);
        API.RegisterAPICall(BackendUpdate.ComfyRustUpdateStatus, false, Permissions.ManageExtensions);
        RegisterMingTextEncoder();
        RegisterRiflex();
        RegisterIdeogram();
        Program.ModelPathsChangedEvent += OnModelPathsChanged;
    }

    // Backends.Load runs between OnInit and OnPreLaunch. Only the installer requests
    // creation. Removing a backend later, or disabling an existing one, must stick.
    public override void OnPreLaunch()
    {
        string request = Path.Combine(Program.DataDir, ".comfy-rust-add-backend");
        var handler = Program.Backends;
        if (!File.Exists(request) || !Path.GetFullPath(handler.SaveFilePath).Equals(
            Path.GetFullPath(Path.Combine(Program.DataDir, "Backends.fds")), OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal))
        {
            return;
        }
        try
        {
            if (!handler.AllBackends.Values.Any(b => b.AbstractBackend is ComfyRustSelfStartBackend))
            {
                if (!File.Exists(DefaultScript))
                {
                    Logs.Warning("Cannot find the comfy-rust launcher. Add comfy-rust Self-Starting under Server > Backends and set Start Script.");
                    return;
                }
                // Save serializes loaded backends only. Never lose entries skipped by
                // SwarmUI (e.g. a missing extension) when creating the first backend.
                if (File.Exists(handler.SaveFilePath))
                {
                    var saved = FDSUtility.ReadFile(handler.SaveFilePath);
                    if (saved is null || saved.GetRootKeys().Any(key => !int.TryParse(key, out int id)
                        || !handler.AllBackends.TryGetValue(id, out var entry)
                        || entry.BackType.ID != saved.GetSection(key).GetString("type")))
                    {
                        Logs.Warning("Some saved SwarmUI backends did not load. Skipping automatic comfy-rust setup to preserve them.");
                        return;
                    }
                }
                var added = handler.AddNewOfType(handler.BackendTypes[BackendID]);
                added.AbstractBackend.Title = "comfy-rust";
                handler.Save();
                Logs.Info($"Added comfy-rust Self-Starting backend #{added.ID}.");
            }
            File.Delete(request);
        }
        catch (Exception ex)
        {
            Logs.Error($"Could not finish comfy-rust setup. Check Server > Backends. {ex.ReadableString()}");
        }
    }

    /// <summary>The feature a backend has when it lists the MiniMaxH3RIFLEx node: comfy-rust, not ComfyUI. It also marks
    /// comfy-rust for the Ideogram step.</summary>
    public const string RiflexFeature = "comfy_rust_riflex";

    /// <summary>RIFLEx Frequency: when switched on, MiniMax H3 clips get comfy-rust's MiniMaxH3RIFLEx node.</summary>
    public static T2IRegisteredParam<int> RiflexFrequency;

    /// <summary>RIFLEx (arXiv 2502.15894) for MiniMax H3 clips longer than the model's own, on the comfy-rust backend.</summary>
    static void RegisterRiflex()
    {
        ComfyUIBackendExtension.NodeToFeatureMap["MiniMaxH3RIFLEx"] = RiflexFeature;
        RiflexFrequency = T2IParamTypes.Register<int>(new("RIFLEx Frequency", "RIFLEx, for MiniMax H3 clips longer than the model's own (about 14 seconds).\n"
            + "Slows one of the position encoding's time frequencies so that its period covers the whole clip, which keeps long clips from looping back on themselves.\n"
            + "Below about 339 frames nothing changes. 8 is the frequency H3's longest clips span; change it only to experiment.",
            "8", Min: 0, Max: 15, Step: 1, Toggleable: true, FeatureFlag: RiflexFeature, Group: T2IParamTypes.GroupAdvancedVideo, OrderPriority: 20, DoNotPreview: true
            ));
        // after H3's sigma shift (in the loader) and context windows (-4)
        WorkflowGenerator.AddModelGenStep(g =>
        {
            if (!g.UserInput.TryGet(RiflexFrequency, out int k) || !g.IsMiniMaxH3())
            {
                return;
            }
            if (!g.Features.Contains(RiflexFeature))
            {
                throw new SwarmUserErrorException("RIFLEx Frequency needs the comfy-rust backend, which has the MiniMaxH3RIFLEx node.");
            }
            string riflex = g.CreateNode("MiniMaxH3RIFLEx", new JObject()
            {
                ["model"] = g.LoadingModel,
                ["k"] = k
            });
            g.LoadingModel = [riflex, 0];
        }, -3.5);
    }

    /// <summary>The feature a backend has when it lists Ideogram 4.6's own nodes: comfy-rust, or a ComfyUI with them.</summary>
    public const string IdeogramFeature = "ideogram46_nodes";

    /// <summary>Ideogram Magic Prompt: the prompt goes through Ideogram46MagicPrompt, with the magic prompt LoRA on the text
    /// encoder, and the JSON caption it writes is what gets encoded.</summary>
    public static T2IRegisteredParam<bool> IdeogramMagicPrompt;

    /// <summary>The metadata key the magic prompt's caption is saved under.</summary>
    const string MagicPromptMetaKey = "ideogram_magic_prompt";

    /// <summary>What the magic prompt LoRA's file name has in it.</summary>
    const string MagicPromptLora = "ideogram_4.6_magic_prompt";

    /// <summary>Ideogram 4.6 in SwarmUI's own graph: SwarmUI sends the Prompt Images as <c>ReferenceLatent</c>s and to the
    /// text encoder, picks the 4.6 schedule for <c>ideogram4</c>, and adds <c>Ideogram46Snapback</c> under Model Specific
    /// Enhancements. On comfy-rust this takes the images back off the text encoder, and adds Ideogram Magic Prompt, which
    /// SwarmUI doesn't have.</summary>
    static void RegisterIdeogram()
    {
        ComfyUIBackendExtension.NodeToFeatureMap["Ideogram46MagicPrompt"] = IdeogramFeature;
        ComfyUIBackendExtension.NodeToFeatureMap["Ideogram46Snapback"] = IdeogramFeature;
        // SwarmUI would save the caption as custom_ideogram_magic_prompt; under its own key, it reads better
        ComfyUIAPIAbstractBackend.AltCustomMetadataHandlers.Add((input, key, value) =>
        {
            if (key != MagicPromptMetaKey)
            {
                return false;
            }
            input.ExtraMeta[MagicPromptMetaKey] = value.Trim();
            return true;
        });
        IdeogramMagicPrompt = T2IParamTypes.Register<bool>(new("Ideogram Magic Prompt", "Ideogram 4.6: rewrite the prompt as the JSON caption the model reads, with the magic prompt LoRA on its text encoder.\n"
            + "With Prompt Images it writes an edit's instruction caption. The caption is written again for each seed.\n"
            + $"Needs the LoRA '{MagicPromptLora}' from Ideogram's Hugging Face repository in your LoRA folder, and the int8 Qwen3-VL 8B text encoder.",
            "false", IgnoreIf: "false", FeatureFlag: IdeogramFeature, Group: T2IParamTypes.GroupAdvancedSampling, OrderPriority: 30
            ));
        WorkflowGenerator.AddStep(g =>
        {
            if (!g.IsIdeogram4() || !g.UserInput.Get(IdeogramMagicPrompt, false))
            {
                return;
            }
            if (!g.Features.Contains(IdeogramFeature))
            {
                throw new SwarmUserErrorException("Ideogram Magic Prompt needs a backend with the Ideogram46MagicPrompt node, such as comfy-rust.");
            }
            if (g.UserInput.Get(T2IParamTypes.Prompt, "").Contains("<bbox", StringComparison.OrdinalIgnoreCase))
            {
                throw new SwarmUserErrorException("Ideogram Magic Prompt writes its own caption, without boxes. Remove the boxes, or turn the magic prompt off.");
            }
            T2IModel lora = Program.T2IModelSets["LoRA"].ListModelsFor(g.UserInput.SourceSession).FirstOrDefault(m => m.Name.Contains(MagicPromptLora, StringComparison.OrdinalIgnoreCase))
                ?? throw new SwarmUserErrorException($"Ideogram Magic Prompt needs the magic prompt LoRA (qwen3vl_8b_{MagicPromptLora}_lora_bf16.safetensors, from Ideogram's Hugging Face repository) in your LoRA folder.");
            g.UserInput.TryGet(T2IParamTypes.PromptImages, out List<Image> images);
            images ??= [];
            Dictionary<string, JArray> written = [];
            foreach (string encoder in PositiveEncoders(g))
            {
                JObject inputs = (JObject)g.Workflow[encoder]["inputs"];
                if (inputs["prompt"] is not JValue { Type: JTokenType.String } text || inputs["clip"] is not JArray clip)
                {
                    continue;
                }
                string prompt = $"{text}";
                // one caption a prompt: a refiner's encode of the same words shares it
                if (!written.TryGetValue(prompt, out JArray caption))
                {
                    string withLora = g.CreateNode("LoraLoader", new JObject()
                    {
                        ["model"] = g.CurrentModel.Path,
                        ["clip"] = clip,
                        ["lora_name"] = lora.ToString(g.ModelFolderFormat),
                        ["strength_model"] = 0.0,
                        ["strength_clip"] = 1.0
                    });
                    JObject magic = new()
                    {
                        ["clip"] = new JArray(withLora, 1),
                        ["prompt"] = prompt,
                        ["seed"] = Math.Max(0, g.UserInput.Get(T2IParamTypes.Seed, 0L))
                    };
                    if (images.Count == 0)
                    {
                        magic["width"] = g.UserInput.GetImageWidth();
                        magic["height"] = g.UserInput.GetImageHeight();
                    }
                    for (int i = 0; i < images.Count; i++)
                    {
                        magic[$"images.image{i + 1}"] = g.GetPromptImage(false, false, i);
                    }
                    caption = [g.CreateNode("Ideogram46MagicPrompt", magic), 0];
                    written[prompt] = caption;
                    // the caption into the image's metadata, shown with its parameters; the main prompt's only
                    if (written.Count == 1)
                    {
                        g.CreateNode("SwarmAddSaveMetadataWS", new JObject()
                        {
                            ["key"] = MagicPromptMetaKey,
                            ["value"] = new JArray(caption)
                        });
                    }
                }
                inputs["prompt"] = new JArray(caption);
            }
        }, 998);
        // Ideogram 4.6 reads its text encoder text-only, as its own pipeline runs it: edits come from the reference latents.
        // A picture in the text encoder's prompt too keeps edits from taking (a restyle or a sign's new text doesn't
        // happen). After every stage has encoded its prompts, the images come off the text encodes on comfy-rust, unless
        // Text Encoded Image asks for a size.
        WorkflowGenerator.AddStep(g =>
        {
            if (!g.IsIdeogram4() || !g.Features.Contains(RiflexFeature) || g.UserInput.Get(ComfyUIBackendExtension.TextEncodedImage, "auto") is "small" or "large")
            {
                return;
            }
            foreach (JProperty node in g.Workflow.Properties().ToList())
            {
                if ($"{node.Value["class_type"]}" != "SwarmTextEncodeAdvanced" || node.Value["inputs"] is not JObject inputs || inputs["images"] is not JArray images)
                {
                    continue;
                }
                inputs.Remove("images");
                PruneUnused(g, images);
            }
        }, 999);
    }

    /// <summary>Removes the node <paramref name="link"/> points at, and the nodes only it read, once nothing reads them.</summary>
    static void PruneUnused(WorkflowGenerator g, JArray link)
    {
        if (link is null || link.Count != 2 || g.Workflow[$"{link[0]}"] is not JObject node)
        {
            return;
        }
        string id = $"{link[0]}";
        bool used = g.Workflow.Properties().Any(n => n.Value["inputs"] is JObject inputs && inputs.Properties().Any(p => p.Value is JArray l && l.Count == 2 && $"{l[0]}" == id));
        if (used)
        {
            return;
        }
        g.Workflow.Remove(id);
        if (node["inputs"] is JObject inputs)
        {
            foreach (JProperty input in inputs.Properties())
            {
                if (input.Value is JArray l && l.Count == 2)
                {
                    PruneUnused(g, l);
                }
            }
        }
    }

    /// <summary>The text encode nodes the samplers' positive prompts come from, through any conditioning nodes between.</summary>
    static List<string> PositiveEncoders(WorkflowGenerator g)
    {
        HashSet<string> found = [];
        foreach (JProperty node in g.Workflow.Properties())
        {
            if (node.Value["inputs"] is not JObject inputs || inputs["positive"] is not JArray link)
            {
                continue;
            }
            string id = $"{link[0]}";
            for (int depth = 0; depth < 64 && g.Workflow[id] is JObject at; depth++)
            {
                if ($"{at["class_type"]}" == "SwarmTextEncodeAdvanced")
                {
                    found.Add(id);
                    break;
                }
                if (at["inputs"]?["conditioning"] is not JArray next)
                {
                    break;
                }
                id = $"{next[0]}";
            }
        }
        return [.. found];
    }

    const string Ming01Encoder = "ming_image_0.1_ling_mini_2.0_int8_convrot.safetensors", Ming02Encoder = "ming_image_0.2_ling_mini_2.0_int8_convrot.safetensors";

    /// <summary>SwarmUI gives every Ming-Image model the 0.1 text encoder, but each version has its own: their parts after
    /// the language model differ. For a 0.2 model, its encoder takes the 0.1 one's place, and the 0.1 one isn't downloaded.</summary>
    static void RegisterMingTextEncoder()
    {
        static bool isMing02(WorkflowGenerator g) => g.IsMingImage() && g.FinalLoadedModel.Name.Contains("0.2");
        // before the loader asks for the 0.1 encoder
        WorkflowGenerator.AddModelGenStep(g =>
        {
            if (!g.IsMingImage())
            {
                return;
            }
            if (isMing02(g))
            {
                WorkflowGenerator.ClipModelsValid.TryAdd(Ming01Encoder, Ming01Encoder);
            }
            else if (!Program.T2IModelSets["Clip"].Models.ContainsKey(Ming01Encoder))
            {
                WorkflowGenerator.ClipModelsValid.TryRemove(Ming01Encoder, out _);
            }
        }, -100);
        // after it, before LoRAs and other users of the encoder
        WorkflowGenerator.AddModelGenStep(g =>
        {
            if (!isMing02(g) || g.LoadingClip is null || g.Workflow[$"{g.LoadingClip[0]}"]?["inputs"] is not JObject inputs || $"{inputs["clip_name"]}" != Ming01Encoder)
            {
                return;
            }
            inputs["clip_name"] = new WorkflowGenerator.ModelLoadHelpers(g).RequireClipModel(Ming02Encoder, $"https://huggingface.co/Comfy-Org/Ming-Image/resolve/main/text_encoders/{Ming02Encoder}", "ea4403f8b20a46585273e277ea3ce505e0b96469e0b6ff3e9884654691fd9310", null);
        }, -99);
    }

    public void OnModelPathsChanged()
    {
        ComfyUISelfStartBackend.IsComfyModelFileEmitted = false;
        foreach (ComfyRustSelfStartBackend backend in Program.Backends.RunningBackendsOfType<ComfyRustSelfStartBackend>())
        {
            if (backend.IsEnabled)
            {
                Program.Backends.ReloadBackend(backend.BackendData).Wait(Program.GlobalProgramCancel);
            }
        }
    }
}

public class ComfyRustSelfStartBackend : ComfyUIAPIAbstractBackend
{
    public class ComfyRustSelfStartSettings : AutoConfiguration
    {
        [ConfigComment("Leave blank to use the linked extension's launcher. For a copy, set the full path to selfstart.bat or selfstart.sh in the repository's 'swarm backend' folder.")]
        public string StartScript = "";

        [ConfigComment("Any arguments to add to the server launch, such as '--ffmpeg <path>' or '--reserve-vram 512'.")]
        public string ExtraArgs = "";

        [ConfigComment("Memory policy. Automatic sizes the VRAM reserve for this GPU. DynamicVRAM uses the server default. ExtraArgs overrides the corresponding controls.")]
        [ManualSettingsOptions(Impl = null, Vals = ["auto", "dynamic", "legacy"], ManualNames = ["Automatic (GPU capacity)", "DynamicVRAM", "Legacy offload"])]
        public string MemoryPolicy = "auto";

        [ConfigComment("VRAM to leave available for the desktop, in MiB. -1 follows MemoryPolicy. ExtraArgs takes priority.")]
        public int ReserveVRAM = -1;

        [ConfigComment("Maximum page-locked system RAM in MiB. -1 uses the launcher default, 0 disables pinning.")]
        public int MaxPinnedRAM = -1;

        [ConfigComment("Seconds idle before releasing weights to RAM. 0 keeps them resident, -1 follows the server environment.")]
        public int IdleReleaseSeconds = 300;

        [ConfigComment("Optional absolute path to a calibration JSON for the selected GPU. Leave blank for built-in GPU defaults.")]
        public string GPUProfile = "";

        [ConfigComment("Use the calibrated attention choice from GPUProfile. Requires a matching profile.")]
        public bool ProfileAttention = false;

        [ConfigComment("GPU default enables FP16 shortcuts on Turing. Profile requires a calibrated Turing profile. Shortcuts can change rounding.")]
        [ManualSettingsOptions(Impl = null, Vals = ["auto", "on", "off", "profile"], ManualNames = ["GPU default", "Enabled", "Disabled", "From profile"])]
        public string FP16Shortcuts = "auto";

        [ConfigComment("Whether to send latent previews while sampling.")]
        public bool EnablePreviews = false;

        [ConfigComment("Show the current generation stage and estimated time remaining on the preview. Turn off to use SwarmUI's standard progress bar.")]
        public bool AdvancedProgress = true;

        [ConfigComment("Whether to run bf16 checkpoints (Anima, MOSS Image) in their original precision.\nBy default they are quantized to int8 as they load: half the VRAM and faster (about 2.5 times on MOSS Image), at a small cost in quality. Int8 checkpoints run as stored either way. Restart the backend after changing it.")]
        public bool NoQuant = false;

        [ConfigComment("Whether to use faster paths whose images aren't byte-identical to the default ones.\nAnima's int8 cross-attention skips the prompt's padding (exact in the math, about 3% faster per step), and int8 MOSS Image blocks use a fast activation (about 3% faster). Images change slightly, about as much as switching the attention backend does. Restart the backend after changing it.")]
        public bool Lossy = false;

        [ConfigComment("Which GPU to use, if multiple are available.\nShould be a single number, like '0'.")]
        public string GPU_ID = "0";

        [ConfigComment("How many extra requests may queue up on this backend while one is processing.")]
        public int OverQueue = 1;

        [ConfigComment("If checked, if the backend crashes it will automatically restart.\nIf false, if the backend crashes it will sit in an errored state until manually restarted.")]
        public bool AutoRestart = true;
    }

    public ComfyRustSelfStartSettings Settings => SettingsRaw as ComfyRustSelfStartSettings;

    public Process RunningProcess;

    public int Port;

#if SWARM_ABSTRACT_API_ADDRESS
    public override string APIAddress => WebAddress;
#endif

    public override string WebAddress => $"http://localhost:{Port}";

    public override bool CanIdle => false;

    public override int OverQueue => Settings.OverQueue;

    internal string Launcher
    {
        get
        {
            string custom = Settings.StartScript.Trim().Trim('"', '\'');
            return string.IsNullOrWhiteSpace(custom) ? ComfyRustBackendExtension.DefaultScript : custom;
        }
    }

    // ExtraArgs may already contain flags from older installations. Match a
    // complete flag (including --flag=value), never a substring of a path.
    internal static string LaunchOptions(ComfyRustSelfStartSettings s)
    {
        string extra = s.ExtraArgs.Trim();
        var flags = extra.Split((char[])null, StringSplitOptions.RemoveEmptyEntries)
            .Where(x => x.StartsWith("--")).Select(x => x.Split('=')[0]).ToHashSet();
        bool Has(params string[] names) => names.Any(flags.Contains);
        List<string> args = [extra];
        void Add(string flag, bool enabled)
        {
            if (enabled && !Has(flag)) args.Add(flag);
        }
        void Limit(string flag, int value)
        {
            if (Has(flag)) return;
            if (value < -1) throw new ArgumentException($"{flag} requires -1 or a nonnegative number.");
            if (value >= 0) args.Add($"{flag} {value}");
        }
        bool explicitPolicy = Has("--auto-vram", "--legacy-offload", "--comfy-memory-mode");
        if (!Has("--auto-vram")) Limit("--reserve-vram", s.ReserveVRAM);
        if (!explicitPolicy)
        {
            if (s.MemoryPolicy == "auto") Add("--auto-vram", s.ReserveVRAM == -1 && !Has("--reserve-vram"));
            else if (s.MemoryPolicy == "legacy") args.Add("--legacy-offload");
            else if (s.MemoryPolicy != "dynamic") throw new ArgumentException("Choose a valid MemoryPolicy.");
        }
        Limit("--max-pinned-ram", s.MaxPinnedRAM);
        Limit("--idle-release-secs", s.IdleReleaseSeconds);
        string profile = s.GPUProfile.Trim();
        if (!Has("--gpu-profile") && profile.Length > 0)
        {
            if (profile.IndexOfAny(['"', '\r', '\n']) >= 0 || !Path.IsPathFullyQualified(profile) || !File.Exists(profile))
                throw new ArgumentException("Select an existing absolute GPUProfile path without quotes.");
            args.Add($"--gpu-profile \"{profile}\"");
        }
        if (!Has("--fp16-shortcuts", "--fp16-shortcut", "--no-fp16-shortcuts", "--auto-fp16-shortcuts"))
        {
            switch (s.FP16Shortcuts)
            {
                case "auto": break;
                case "on": args.Add("--fp16-shortcuts"); break;
                case "off": args.Add("--no-fp16-shortcuts"); break;
                case "profile": args.Add("--auto-fp16-shortcuts"); break;
                default: throw new ArgumentException("Choose a valid FP16Shortcuts mode.");
            }
        }
        Add("--auto-attention", s.ProfileAttention && !Has("--override-attention", "--fp4-yolo"));
        if (!Has("--gpu-profile") && profile.Length == 0 && (args.Contains("--auto-attention") || args.Contains("--auto-fp16-shortcuts")))
            throw new ArgumentException("Select a GPUProfile to use calibrated attention or FP16 shortcuts.");
        Add("--live-previews", s.EnablePreviews);
        Add("--no-quant", s.NoQuant);
        Add("--lossy", s.Lossy);
        return string.Join(" ", args).Trim();
    }

    // SwarmUI converts the Comfy socket into percentages. Keep a short label
    // with that same batch's progress, without forwarding raw prompts or paths.
    internal static string StageLabel(string stage) => stage switch
    {
        "load_model" or "CheckpointLoaderSimple" or "UNETLoader" => "Loading model",
        "load_text_encoder" or "CLIPLoader" or "DualCLIPLoader" => "Loading encoder",
        "VAELoader" => "Loading VAE",
        "upscale" or "ImageUpscaleWithModel" => "Upscaling",
        "SeedVR2Preprocess" => "Preparing SeedVR",
        "SeedVR2Conditioning" => "Conditioning SeedVR",
        "SeedVR2PostProcessing" => "Finishing SeedVR",
        "apply_loras" or "LoraLoader" or "LoraLoaderModelOnly" => "Applying LoRAs",
        "encode_prompt" or "CLIPTextEncode" or "SwarmTextEncodeAdvanced" => "Encoding prompt",
        "encode_image" or "encode_pictures" or "VAEEncode" or "VAEEncodeTiled" => "Encoding image",
        "encode_video" => "Encoding video",
        "encode_audio" => "Encoding audio",
        "place_model" => "Preparing model",
        "sample" or "KSampler" or "KSamplerAdvanced" or "SwarmKSampler" or "SamplerCustom" or "SamplerCustomAdvanced" => "Sampling",
        "decode_image" or "VAEDecode" or "VAEDecodeTiled" => "Decoding image",
        "decode_video" => "Decoding video",
        "SaveImage" or "SwarmSaveImageWS" or "SwarmSaveAnimationWS" => "Saving",
        _ => ""
    };

    // Learn only from completed jobs. A per-backend bounded history keeps
    // timing independent of other GPUs and never stores prompt text.
    readonly record struct TimingKey(string Model, int Width, int Height, int Steps, int Batch, int Frames);
    readonly Dictionary<TimingKey, double> durations = [];

    internal static double Remaining(double prior, double elapsed, double sinceFirst, double first, double fraction)
    {
        // Ignore model loading and first-step setup when estimating step time.
        if (sinceFirst > 0 && fraction > first && fraction < 1)
        {
            double sampling = sinceFirst * (1 - fraction) / (fraction - first);
            double historical = Math.Max(0, prior - elapsed);
            return historical > sampling ? sampling + Math.Min(sampling, (historical - sampling) * .25) : sampling;
        }
        return Math.Max(0, prior - elapsed);
    }

    public override async Task GenerateLive(T2IParamInput user_input, string batchId, Action<object> takeOutput)
    {
        if (!Settings.AdvancedProgress)
        {
            await base.GenerateLive(user_input, batchId, takeOutput);
            return;
        }
        string node = "", label = "";
        float overall = 0;
        var key = new TimingKey(user_input.Get(T2IParamTypes.Model)?.Name ?? "", user_input.GetImageWidth(),
            user_input.GetImageHeight(), user_input.Get(T2IParamTypes.Steps), user_input.Get(T2IParamTypes.BatchSize, 1),
            user_input.Get(T2IParamTypes.VideoFrames, 0));
        double prior;
        lock (durations) durations.TryGetValue(key, out prior);
        var clock = new Stopwatch();
        double first = 0, firstAt = 0;
        bool completed = false;
        void ReadStage(string kind, byte[] bytes)
        {
            if (kind != "comfy_websocket" || bytes.Length > 4096 || bytes.Length == 0 || bytes[0] != '{') return;
            try
            {
                using var frame = System.Text.Json.JsonDocument.Parse(bytes);
                var root = frame.RootElement;
                if (!root.TryGetProperty("data", out var data) || !root.TryGetProperty("type", out var type)) return;
                switch (type.GetString())
                {
                    case "executing":
                        first = 0;
                        node = label = data.TryGetProperty("class_type", out var cls) ? StageLabel(cls.GetString()) : "";
                        break;
                    case "progress":
                    case "comfy_rust_stage":
                        label = data.TryGetProperty("stage", out var stage) ? StageLabel(stage.GetString()) : node;
                        break;
                    case "execution_start":
                        clock.Restart();
                        node = label = "";
                        break;
                    case "execution_success":
                        completed = true;
                        clock.Stop();
                        break;
                    case "executed":
                        node = label = "";
                        break;
                }
            }
            catch (System.Text.Json.JsonException) { }
            catch (InvalidOperationException) { }
        }
        user_input.ReceiveRawBackendData += ReadStage;
        try
        {
            await base.GenerateLive(user_input, batchId, output =>
            {
                if (output is JObject progress && progress["overall_percent"] is JToken percent)
                {
                    // A sampler can load weights and encode several prompts before step one.
                    overall = Math.Clamp(Math.Max(overall, percent.Value<float>()), 0f, 1f);
                    progress["overall_percent"] = overall;
                    progress["comfy_rust_stage"] = label;
                    double elapsed = clock.Elapsed.TotalSeconds;
                    double fraction = label == "Sampling" ? progress.Value<double>("current_percent") : 0;
                    if (fraction > 0 && fraction < 1 && (first == 0 || fraction < first))
                    {
                        first = fraction;
                        firstAt = elapsed;
                    }
                    double remaining = Remaining(prior, elapsed, elapsed - firstAt, first, fraction);
                    if (clock.IsRunning && remaining >= 1 && label.Length > 0 && label != "Saving")
                        progress["comfy_rust_eta"] = Math.Ceiling(remaining);
                }
                takeOutput(output);
            });
            if (completed && !user_input.InterruptToken.IsCancellationRequested && key.Model.Length > 0)
            {
                lock (durations)
                {
                    if (durations.Count >= 128 && !durations.ContainsKey(key)) durations.Remove(durations.Keys.First());
                    double seconds = clock.Elapsed.TotalSeconds;
                    durations[key] = durations.TryGetValue(key, out double old) ? .6 * seconds + .4 * old : seconds;
                }
            }
        }
        finally
        {
            user_input.ReceiveRawBackendData -= ReadStage;
        }
    }

    internal static string MediaOptions(string extra, string root, string swarmFFmpeg)
    {
        if (extra.Split((char[])null, StringSplitOptions.RemoveEmptyEntries).Any(x => x == "--ffmpeg" || x.StartsWith("--ffmpeg="))) return "";
        string path = swarmFFmpeg;
        if (path != "ffmpeg" && root != null)
        {
            string dir = Path.Combine(root, "ref", "ffmpeg", "imageio_ffmpeg", "binaries");
            if (Directory.Exists(dir))
                path = Directory.EnumerateFiles(dir, OperatingSystem.IsWindows() ? "ffmpeg-win*.exe" : "ffmpeg-linux*").FirstOrDefault() ?? swarmFFmpeg;
        }
        if (string.IsNullOrWhiteSpace(path) || path == "ffmpeg") return "";
        if (path.Contains('"')) throw new ArgumentException("FFmpeg path contains a quote.");
        return $" --ffmpeg \"{Path.GetFullPath(path)}\"";
    }

    public override async Task Init()
    {
        AddLoadStatus("Starting init...");
        // The same model paths file SwarmUI gives ComfyUI, covering every model root and folder setting.
        new ComfyUISelfStartBackend() { AbstractBackendData = AbstractBackendData }.EnsureComfyFile();
        string script = Launcher;
        if (!File.Exists(script))
        {
            AddLoadStatus($"Cannot find launcher '{script}'. Set Start Script to the full path of selfstart.bat or selfstart.sh in the repository's 'swarm backend' folder.");
            Status = BackendStatus.ERRORED;
            return;
        }
        string modelPaths = Path.GetFullPath($"{Program.DataDir}/comfy-auto-model.yaml");
        string args;
        try
        {
            args = $"{LaunchOptions(Settings)} --port {{PORT}} --extra-model-paths-config \"{modelPaths}\"";
            args += MediaOptions(Settings.ExtraArgs, ComfyRustBackendExtension.LinkedCheckout, Utilities.FfmegLocation.Value);
        }
        catch (ArgumentException ex)
        {
            AddLoadStatus(ex.Message);
            Status = BackendStatus.ERRORED;
            return;
        }
        AddLoadStatus("Starting self-start comfy-rust process...");
        await NetworkBackendUtils.DoSelfStart(script, this, $"ComfyRust-{BackendData.ID}", $"backend-{BackendData.ID}", Settings.GPU_ID, args, InitInternal, (p, r) => { Port = p; RunningProcess = r; }, Settings.AutoRestart);
    }

    public override async Task Shutdown()
    {
        await base.Shutdown();
        try
        {
            if (RunningProcess is null || RunningProcess.HasExited)
            {
                return;
            }
            Logs.Info($"Shutting down self-start comfy-rust backend (port={Port}) process #{RunningProcess.Id}...");
            Utilities.KillProcess(RunningProcess, 10);
        }
        catch (Exception ex)
        {
            Logs.Error($"Error stopping comfy-rust backend process: {ex.ReadableString()}");
        }
    }
}
