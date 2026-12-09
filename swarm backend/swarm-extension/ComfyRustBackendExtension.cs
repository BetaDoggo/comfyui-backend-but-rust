using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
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
        ExtensionName = "comfy-rust backend";
        Description = "Starts comfy-rust, the native Rust comfy-server, as a SwarmUI backend.";
        License = "GPL-3.0";
    }

    public override void OnInit()
    {
        Program.Backends.RegisterBackendType<ComfyRustSelfStartBackend>("comfy_rust_selfstart", "comfy-rust Self-Starting", "The native Rust engine, automatically launched and managed by this UI server.", isStandard: true);
        // HyperFlow H3 Flash drops blocks, so SwarmUI's own MiniMax H3 check (which needs block 49) misses it.
        // As MiniMax H3's compat class it gets H3's workflow, references included.
        T2IModelClassSorter.Register(new() { ID = "minimax-h3/hyperflow", CompatClass = T2IModelClassSorter.CompatMiniMaxH3, Name = "HyperFlow H3 Flash", StandardWidth = 960, StandardHeight = 960, IsThisModelOfClass = (m, h) =>
        {
            bool has(string key) => h.ContainsKey(key) || h.ContainsKey($"diffusion_model.{key}") || h.ContainsKey($"model.diffusion_model.{key}");
            return has("video_patch_proj.weight") && has("audio_patch_proj.weight") && has("endpoint_time_embedder.proj_in.weight");
        }});
        RegisterMingTextEncoder();
        RegisterRiflex();
        RegisterIdeogram();
        Program.ModelPathsChangedEvent += OnModelPathsChanged;
    }

    /// <summary>The feature a backend has when it lists the MiniMaxH3RIFLEx node: comfy-rust, not ComfyUI.</summary>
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

    /// <summary>Ideogram Snapback: an edit's decoded image goes through Ideogram46Snapback against the first prompt image.</summary>
    public static T2IRegisteredParam<bool> IdeogramSnapback;

    /// <summary>The metadata key the magic prompt's caption is saved under.</summary>
    const string MagicPromptMetaKey = "ideogram_magic_prompt";

    /// <summary>What the magic prompt LoRA's file name has in it.</summary>
    const string MagicPromptLora = "ideogram_4.6_magic_prompt";

    /// <summary>Ideogram 4.6's reference limits, as its own pipeline checks them: a reference token covers 32x32 pixels.</summary>
    const int IdeogramRefTokenSide = 32, IdeogramMaxRefTokens = 20480, IdeogramMaxRefPixels = 4096 * 4096, IdeogramMinRefSide = 256;

    /// <summary>Ideogram 4.6 edits from reference latents, the images it reads in its sequence. SwarmUI's graph gives an
    /// Ideogram model's Prompt Images to the text encoder only, which the engine refuses and Ideogram's own pipeline never
    /// does, and no <c>ReferenceLatent</c>. On comfy-rust, each Prompt Image instead goes through VAE Encode into a
    /// <c>ReferenceLatent</c> on both prompts, in order (the first is the image being edited), at Ideogram's 32 pixel grid
    /// and within its limits.</summary>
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
        IdeogramSnapback = T2IParamTypes.Register<bool>(new("Ideogram Snapback", "Ideogram 4.6 edits: put back the pixels the edit didn't change from the first Prompt Image, so they don't drift over repeated edits.\n"
            + "An edit that changes the whole image only a little, such as a subtle restyle, can be partly undone. Only applies when the output is the first image's size, or that size floored to multiples of 32.",
            "true", IgnoreIf: "true", FeatureFlag: IdeogramFeature, Group: T2IParamTypes.GroupAdvancedSampling, OrderPriority: 31
            ));
        // before the references (999), which prune the text encoders' image loads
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
        WorkflowGenerator.AddStep(g =>
        {
            if (!g.IsIdeogram4() || !g.UserInput.Get(IdeogramSnapback, true) || !g.Features.Contains(IdeogramFeature)
                || !g.UserInput.TryGet(T2IParamTypes.PromptImages, out List<Image> images) || images.Count == 0)
            {
                return;
            }
            JArray reference = g.GetPromptImage(false, false, 0);
            List<string> decodes = [.. g.Workflow.Properties().Where(n => $"{n.Value["class_type"]}" is "VAEDecode" or "VAEDecodeTiled").Select(n => n.Name)];
            foreach (string decode in decodes)
            {
                string snap = g.CreateNode("Ideogram46Snapback", new JObject()
                {
                    ["image"] = new JArray(decode, 0),
                    ["reference"] = reference
                });
                Relink(g, decode, [snap, 0], [snap]);
            }
        }, 998);
        // after every stage has encoded its prompts, before YABBE's last step
        WorkflowGenerator.AddStep(g =>
        {
            if (!g.IsIdeogram4() || !g.Features.Contains(IdeogramFeature) || !g.UserInput.TryGet(T2IParamTypes.PromptImages, out List<Image> images) || images.Count == 0)
            {
                return;
            }
            List<string> encoders = [.. g.Workflow.Properties().Where(n => $"{n.Value["class_type"]}" == "SwarmTextEncodeAdvanced"
                && n.Value["inputs"] is JObject inputs && inputs["images"] is JArray).Select(n => n.Name)];
            if (encoders.Count == 0)
            {
                return;
            }
            // With Smart Image Prompt Resizing (on by default), each image goes to the output's area, up or down, as SwarmUI
            // sizes other models' prompt images. Without it, Ideogram's own pipeline: only shrunk past its largest area.
            // Either way, each side goes down to the 32 pixel grid.
            bool smart = g.UserInput.Get(T2IParamTypes.SmartImagePromptResizing, true);
            double outputArea = (double)g.UserInput.GetImageWidth() * g.UserInput.GetImageHeight();
            List<JArray> latents = [];
            int tokens = 0;
            for (int i = 0; i < images.Count; i++)
            {
                (int width, int height) = images[i].GetResolution();
                double area = (double)width * height;
                double scale = Math.Min(smart ? Math.Sqrt(outputArea / area) : 1.0, Math.Sqrt(IdeogramMaxRefPixels / area));
                int w = (int)(width * scale) / IdeogramRefTokenSide * IdeogramRefTokenSide, h = (int)(height * scale) / IdeogramRefTokenSide * IdeogramRefTokenSide;
                if (w < IdeogramMinRefSide || h < IdeogramMinRefSide || Math.Max(w, h) > 6 * Math.Min(w, h))
                {
                    string why = smart ? "at the output's size" : "with Smart Image Prompt Resizing off, which keeps them at their own size";
                    throw new SwarmUserErrorException($"Ideogram 4.6 takes prompt images with sides of at least {IdeogramMinRefSide} pixels and shapes up to 6:1. Image {i + 1}, {width}x{height}, comes to {w}x{h} {why}.");
                }
                tokens += w / IdeogramRefTokenSide * (h / IdeogramRefTokenSide);
                JArray image = g.GetPromptImage(false, false, i);
                if (w != width || h != height)
                {
                    image = [g.CreateNode("ImageScale", new JObject()
                    {
                        ["image"] = image,
                        ["width"] = w,
                        ["height"] = h,
                        ["crop"] = "disabled",
                        ["upscale_method"] = "lanczos"
                    }), 0];
                }
                latents.Add([g.CreateVAEEncode(g.CurrentVae.Path, image), 0]);
            }
            if (tokens > IdeogramMaxRefTokens)
            {
                throw new SwarmUserErrorException($"Ideogram 4.6's prompt images come to {tokens} reference tokens, past its {IdeogramMaxRefTokens}: use fewer or smaller images.");
            }
            foreach (string encoder in encoders)
            {
                JObject inputs = (JObject)g.Workflow[encoder]["inputs"];
                JArray oldImages = (JArray)inputs["images"];
                inputs.Remove("images");
                JArray cond = [encoder, 0];
                HashSet<string> chain = [];
                foreach (JArray latent in latents)
                {
                    string node = g.CreateNode("ReferenceLatent", new JObject()
                    {
                        ["conditioning"] = cond,
                        ["latent"] = latent
                    });
                    chain.Add(node);
                    cond = [node, 0];
                }
                // everything that read the text encode reads the references' conditioning instead
                Relink(g, encoder, cond, chain);
                PruneUnused(g, oldImages);
            }
        }, 999);
    }

    /// <summary>Points every input that reads output 0 of <paramref name="from"/> at <paramref name="to"/> instead, except
    /// in the nodes <paramref name="skip"/> names.</summary>
    static void Relink(WorkflowGenerator g, string from, JArray to, HashSet<string> skip)
    {
        foreach (JProperty node in g.Workflow.Properties().Where(n => !skip.Contains(n.Name)))
        {
            if (node.Value["inputs"] is not JObject inputs)
            {
                continue;
            }
            foreach (JProperty input in inputs.Properties())
            {
                if (input.Value is JArray link && link.Count == 2 && $"{link[0]}" == from && link[1].Type == JTokenType.Integer && (int)link[1] == 0)
                {
                    input.Value = new JArray(to);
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
        [ConfigComment("The location of 'selfstart.bat' in the repository's 'swarm backend' folder.")]
        public string StartScript = "";

        [ConfigComment("Any arguments to add to the server launch, such as '--ffmpeg <path>', '--reserve-vram 512' or '--max-side 2048'.")]
        public string ExtraArgs = "";

        [ConfigComment("Whether to send latent previews while sampling.")]
        public bool EnablePreviews = false;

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

    public override string APIAddress => $"http://localhost:{Port}";

    public override string WebAddress => $"http://localhost:{Port}";

    public override bool CanIdle => false;

    public override int OverQueue => Settings.OverQueue;

    public override async Task Init()
    {
        AddLoadStatus("Starting init...");
        // The same model paths file SwarmUI gives ComfyUI, covering every model root and folder setting.
        new ComfyUISelfStartBackend() { AbstractBackendData = AbstractBackendData }.EnsureComfyFile();
        Settings.StartScript = Settings.StartScript.Trim(' ', '"', '\'', '\n', '\r', '\t');
        if (string.IsNullOrWhiteSpace(Settings.StartScript))
        {
            AddLoadStatus("Start script is empty, cannot load.");
            Status = BackendStatus.DISABLED;
            return;
        }
        string modelPaths = Path.GetFullPath($"{Program.DataDir}/comfy-auto-model.yaml");
        string args = $"{Settings.ExtraArgs.Trim()} --port {{PORT}} --extra-model-paths-config \"{modelPaths}\"";
        if (Settings.EnablePreviews)
        {
            args += " --live-previews";
        }
        if (Settings.NoQuant)
        {
            args += " --no-quant";
        }
        if (Settings.Lossy)
        {
            args += " --lossy";
        }
        AddLoadStatus("Starting self-start comfy-rust process...");
        await NetworkBackendUtils.DoSelfStart(Settings.StartScript, this, $"ComfyRust-{BackendData.ID}", $"backend-{BackendData.ID}", Settings.GPU_ID, args, InitInternal, (p, r) => { Port = p; RunningProcess = r; }, Settings.AutoRestart);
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
