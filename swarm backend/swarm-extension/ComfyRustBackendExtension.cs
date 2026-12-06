using System.Diagnostics;
using System.IO;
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
