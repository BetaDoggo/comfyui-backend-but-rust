using System.IO;
using System.Text.RegularExpressions;
using Newtonsoft.Json.Linq;
using SwarmUI.Builtin_ComfyUIBackend;
using SwarmUI.Core;
using SwarmUI.Text2Image;
using SwarmUI.Utils;

namespace MossTard.SwarmUI;

public class MossTardExtension : Extension
{
    const string Loader = "MossTardLoader";
    const string CheckpointLoader = "SwarmMossTardCheckpointLoader";
    const string CheckpointFeature = "moss_tard_checkpoints";
    const string Feature = "moss_tard";
    const string PythonFeature = "moss_tard_python";
    const string Embedded = "(embedded from loader)";
    static readonly Regex SwarmPromptTags = new(
        @"<(?:break|alternate|alt|fromto|region|object|segment|seg|weight|embed|clear|extend|base|refiner|video|videoswap|edit)\b",
        RegexOptions.IgnoreCase | RegexOptions.CultureInvariant);

    T2IRegisteredParam<double> Strength;
    T2IRegisteredParam<string> Mix;
    T2IRegisteredParam<string> Table;

    public override void OnPreInit()
    {
        ExtensionName = "MOSS-TARD";
        Description = "Artist engrams for MOSS Image in the Generate tab.";
        License = "GPL-3.0";
    }

    public override void OnInit()
    {
        ComfyUIBackendExtension.NodeToFeatureMap[Loader] = Feature;
        ComfyUIBackendExtension.NodeToFeatureMap[CheckpointLoader] = CheckpointFeature;
        ComfyUISelfStartBackend.CustomNodePaths.Add(Path.Combine(FilePath, "ComfyNodes"));
        ComfyUIBackendExtension.NodeToFeatureMap["MossTardPromptEncode"] = PythonFeature;
        T2IParamGroup group = new("MOSS-TARD", Toggles: false, Open: false, OrderPriority: -2.2,
            Description: "Artist engrams embedded in the selected MOSS-TARD checkpoint or loaded from an embeddings file.");
        Strength = T2IParamTypes.Register<double>(new("MOSS-TARD Strength", "Artist engram strength. Set to zero to disable engrams.",
            "1", IgnoreIf: "1", Min: 0, Max: 2.5, Step: 0.05, ViewType: ParamViewType.SLIDER, FeatureFlag: Feature, Group: group));
        Mix = T2IParamTypes.Register<string>(new("MOSS-TARD Mix", "Concatenate each artist's tokens or blend them into a single set.",
            "concat", IgnoreIf: "concat", FeatureFlag: Feature, Group: group, GetValues: _ => ["concat", "blend"]));
        Table = T2IParamTypes.Register<string>(new("MOSS-TARD Engram File", "Optional standalone safetensors file in the backend's embeddings folder. Include the extension and any subfolder.",
            "", IgnoreIf: "", FeatureFlag: Feature, Group: group));

        // The stock loader has built the MOSS CLIP and VAE. Swap the diffusion loader before Swarm attaches LoRAs.
        WorkflowGenerator.AddModelGenStep(LoadMossTard, -20);
        WorkflowGenerator.AddStep(UseClipProxy, 1000);
    }

    void LoadMossTard(WorkflowGenerator g)
    {
        List<JObject> wrappers = [];
        JArray link = g.LoadingModel;
        while (GetNode(g.Workflow, link) is JObject wrapper && wrapper["inputs"]?["model"] is JArray next)
        {
            wrappers.Add(wrapper);
            link = next;
        }
        JObject loader = GetNode(g.Workflow, link);
        if (loader?["inputs"] is not JObject source)
        {
            return;
        }
        string checkpoint = (string)(source["unet_name"] ?? source["ckpt_name"]);
        if (checkpoint is null || !global::SwarmUI.Core.Program.MainSDModels.Models.TryGetValue(checkpoint.Replace('\\', '/'), out T2IModel model)
            || model.ModelClass?.CompatClass?.ID != "moss-image")
        {
            return;
        }
        string table = g.UserInput.Get(Table, "").Trim().Replace('\\', '/');
        bool embedded = model.RawFilePath.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase)
            && T2IModel.GetMetadataHeaderFrom(model.RawFilePath).ContainsKey("moss_engrams.weight");
        if (!embedded && table.Length == 0)
        {
            return;
        }
        bool checkpointFolder = (string)loader["class_type"] == "CheckpointLoaderSimple";
        if ((!checkpointFolder && (string)loader["class_type"] != "UNETLoader") || g.LoadingClip is null)
        {
            throw new SwarmUserErrorException("MOSS-TARD needs a MOSS Image model and its separate text encoder.");
        }
        if (!g.Features.Contains(Feature))
        {
            throw new SwarmUserErrorException("Enable the bundled SwarmMossTard nodes in the selected ComfyUI backend and restart it to enable artist engrams.");
        }
        if (checkpointFolder && !g.Features.Contains(CheckpointFeature))
        {
            throw new SwarmUserErrorException("The selected backend needs the SwarmMossTard ComfyUI node to load MOSS-TARD from Stable-Diffusion.");
        }
        if (table.Length > 0 && (!table.EndsWith(".safetensors", StringComparison.OrdinalIgnoreCase)
            || table.StartsWith('/') || table.Contains(':') || table.Split('/').Contains("..")))
        {
            throw new SwarmUserErrorException("MOSS-TARD Engram File needs a safetensors filename relative to the backend's embeddings folder.");
        }
        double strength = g.UserInput.Get(Strength, 1);
        JObject inputs = new()
        {
            [checkpointFolder ? "ckpt_name" : "unet_name"] = checkpoint,
            ["weight_dtype"] = source["weight_dtype"] ?? "default",
            ["clip"] = g.LoadingClip,
            ["engram_strength"] = strength,
            ["mix_mode"] = g.UserInput.Get(Mix, "concat"),
            ["match_by_prefix"] = strength > 0,
            ["match_at_prefix"] = strength > 0,
            ["match_normal_bare"] = strength > 0,
            ["strip_triggers"] = strength > 0,
            ["fuzzy_threshold"] = 0.74,
            ["engrams_override"] = table.Length == 0 ? Embedded : table.Replace("/", g.ModelFolderFormat ?? "/")
        };
        string id = g.CreateNode(checkpointFolder ? CheckpointLoader : Loader, inputs);
        link = [id, 0];
        // A second stage can share Swarm's stock nodes. Rebuild the model path for just this stage.
        for (int i = wrappers.Count - 1; i >= 0; i--)
        {
            JObject wrapper = wrappers[i];
            JObject wrapperInputs = (JObject)wrapper["inputs"].DeepClone();
            wrapperInputs["model"] = link;
            link = [g.CreateNode((string)wrapper["class_type"], wrapperInputs), 0];
        }
        g.LoadingModel = link;
        g.LoadingClip = [id, 1];
    }

    static JObject GetNode(JObject workflow, JArray link) =>
        link is { Count: 2 } ? workflow[(string)link[0]] as JObject : null;

    static JObject FindSource(JObject workflow, JArray link, string inputName)
    {
        while (GetNode(workflow, link) is JObject node)
        {
            if (node["inputs"]?[inputName] is not JArray next)
            {
                return node;
            }
            // In the CLIP chain the loader's own input is the unwrapped encoder.
            if (IsTardLoader(node))
            {
                return node;
            }
            link = next;
        }
        return null;
    }

    static void UseClipProxy(WorkflowGenerator g)
    {
        if (!g.Features.Contains(PythonFeature))
        {
            return;
        }
        foreach (JProperty entry in g.Workflow.Properties())
        {
            if (entry.Value is not JObject node || (string)node["class_type"] != "SwarmTextEncodeAdvanced"
                || node["inputs"] is not JObject input
                || !IsTardLoader(FindSource(g.Workflow, input["clip"] as JArray, "clip")))
            {
                continue;
            }
            // Swarm's per-leaf tokenizer goes directly to Qwen and bypasses the upstream CLIP proxy.
            string prompt = (string)input["prompt"];
            if (SwarmPromptTags.IsMatch(prompt ?? "") || HasInput(input, "lora_hooks") || HasInput(input, "images")
                || HasInput(input, "clip_vision_output") || HasInput(input, "minimax_refs"))
            {
                throw new SwarmUserErrorException("The ComfyUI MOSS-TARD encoder takes plain prompts, artist weights and mixes. Swarm prompt schedules, image-conditioned text and scheduled LoRAs are unavailable.");
            }
            node["class_type"] = "CLIPTextEncode";
            node["inputs"] = new JObject { ["clip"] = input["clip"], ["text"] = prompt ?? "" };
        }
    }

    static bool IsTardLoader(JObject node) => (string)node?["class_type"] is Loader or CheckpointLoader;

    static bool HasInput(JObject inputs, string name) => inputs[name] is JToken value && value.Type != JTokenType.Null;
}

