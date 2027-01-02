using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Text.RegularExpressions;
using FreneticUtilities.FreneticExtensions;
using Newtonsoft.Json.Linq;
using SwarmUI.Builtin_ComfyUIBackend;
using SwarmUI.Core;
using SwarmUI.Text2Image;
using SwarmUI.Utils;

namespace KreaRust.Magi2;

/// <summary>Generates with MAGI-2 cut down to one set of experts on the comfy-rust backend: text to video with sound, all in
/// comfy-rust's <c>Magi2Generate</c> node. When the selected model is the file tools/magi2_prune.py writes, this replaces
/// the whole normal workflow with that node and its save, and refuses the settings it can't honour.</summary>
public class Magi2Extension : Extension
{
    public const string FeatureID = "magi2_video";

    public const string ClassID = "magi2-one-set";

    /// <summary>The release's text encoder and decoders, by file name in any folder of their kind.</summary>
    public const string TextEncoder = "qwen3.5_27b_w4a8_int.safetensors", VideoVae = "magi2_video_vae.safetensors", AudioVae = "magi2_audio_vae.safetensors";

    public static T2IModelCompatClass CompatMagi2;

    public static T2IRegisteredParam<int> Frames;

    public static T2IRegisteredParam<string> FPS;

    public static T2IRegisteredParam<double> VideoShift, AudioShift;

    public static T2IParamGroup Group;

    /// <summary>A pruned file, whose routers have a row for each of 16 heads' 8 or 32 experts where the whole model has 256.</summary>
    static bool IsMagi2(JObject h) => h.ContainsKey("block.layers.0.mhc_attn.proj.weight")
        && h["block.layers.2.mlp.moe_mlp.router.weight"]?["shape"] is JArray { Count: 2 } shape && shape[0].Value<int>() is 128 or 512;

    /// <summary>Prompt syntax SwarmUI leaves for the backend to act on, none of which this model can.</summary>
    static readonly Regex SwarmTags = new(@"<(break|alternate|alt|fromto|region|object|segment|seg|clear|extend|base|refiner|video|videoswap|edit)\b|\bembedding:", RegexOptions.IgnoreCase);

    public override void OnPreInit()
    {
        ExtensionName = "MAGI-2";
        Description = "Text to video with sound by MAGI-2 cut down to one set of experts, on the comfy-rust backend.";
        License = "GPL-3.0";
    }

    public override void OnInit()
    {
        // not marked as text to video: SwarmUI's own frame count and rate don't fit this model, so it has its own below
        CompatMagi2 = T2IModelClassSorter.RegisterCompat(new() { ID = ClassID, ShortCode = "MAGI2", LorasTargetTextEnc = false, ResolutionPrecision = 16 });
        T2IModelClassSorter.Register(new() { ID = ClassID, CompatClass = CompatMagi2, Name = "MAGI-2 One Set", StandardWidth = 640, StandardHeight = 352, IsThisModelOfClass = (m, h) => IsMagi2(h) });
        ComfyUIBackendExtension.NodeToFeatureMap["Magi2Generate"] = FeatureID;
        Group = new("MAGI-2", Toggles: false, Open: false, OrderPriority: -2.2, Description: "Settings for MAGI-2 models. Steps applies to them too: 8 with the turbo LoRA, and 16 without.");
        Frames = T2IParamTypes.Register<int>(new("MAGI-2 Frames", "How many frames MAGI-2 makes. Rounded up to a multiple of 4 plus 1 at 12.5 fps (5, 9, ..., 65), or plus 2 at 25 fps.\n65 at 12.5 fps is about 5 seconds.",
            "65", Min: 1, Max: 1000, ViewMax: 189, Step: 4, ViewType: ParamViewType.SLIDER, FeatureFlag: FeatureID, Group: Group, OrderPriority: -10
            ));
        FPS = T2IParamTypes.Register<string>(new("MAGI-2 FPS", "Frames a second, one of the two rates MAGI-2 was trained on. 25 takes twice the frames for the same length.",
            "12.5", GetValues: _ => ["12.5", "25"], FeatureFlag: FeatureID, Group: Group, OrderPriority: -9
            ));
        VideoShift = T2IParamTypes.Register<double>(new("MAGI-2 Video Shift", "The shift of the picture's schedule. The model uses 7.",
            "7", Min: 0.01, Max: 100, ViewMax: 15, Step: 0.1, ViewType: ParamViewType.SLIDER, IsAdvanced: true, FeatureFlag: FeatureID, Group: Group, OrderPriority: -8
            ));
        AudioShift = T2IParamTypes.Register<double>(new("MAGI-2 Audio Shift", "The shift of the sound's schedule. The model uses 3.",
            "3", Min: 0.01, Max: 100, ViewMax: 15, Step: 0.1, ViewType: ParamViewType.SLIDER, IsAdvanced: true, FeatureFlag: FeatureID, Group: Group, OrderPriority: -7
            ));

        // Before the model loader (-15): the rest of the normal workflow doesn't apply, so this ends it.
        WorkflowGenerator.AddStep(g =>
        {
            T2IModel model = g.UserInput.Get(T2IParamTypes.Model);
            if (model?.ModelClass?.ID != ClassID)
            {
                return;
            }
            if (!g.Features.Contains(FeatureID))
            {
                throw new SwarmUserErrorException("This MAGI-2 file runs only on the comfy-rust backend, which has the Magi2Generate node.");
            }
            JObject inputs = new()
            {
                ["unet_name"] = model.ToString(g.ModelFolderFormat),
                ["clip_name"] = Find(g, "Clip", TextEncoder, "text encoder"),
                ["vae_name"] = Find(g, "VAE", VideoVae, "video decoder"),
                ["audio_vae_name"] = Find(g, "VAE", AudioVae, "sound decoder")
            };
            g.SkipFurtherSteps = true;
            if (g.UserInput.Get(T2IParamTypes.JustLoadModel, false))
            {
                g.CreateNode("Magi2Load", inputs);
                return;
            }
            Refuse(g);
            int width = g.UserInput.GetImageWidth(640), height = g.UserInput.GetImageHeight(352);
            if (width % 16 != 0 || height % 16 != 0)
            {
                throw new SwarmUserErrorException($"MAGI-2 needs a width and height that are multiples of 16, not {width}x{height}.");
            }
            string fps = g.UserInput.Get(FPS, "12.5");
            inputs["prompt"] = g.UserInput.Get(T2IParamTypes.Prompt, "");
            inputs["width"] = width;
            inputs["height"] = height;
            inputs["frames"] = g.UserInput.Get(Frames, 65);
            inputs["fps"] = fps;
            inputs["seed"] = g.UserInput.Get(T2IParamTypes.Seed);
            inputs["steps"] = g.UserInput.Get(T2IParamTypes.Steps);
            inputs["video_shift"] = g.UserInput.Get(VideoShift, 7);
            inputs["audio_shift"] = g.UserInput.Get(AudioShift, 3);
            inputs["lora_strength"] = 1.0;
            if (g.UserInput.TryGet(T2IParamTypes.Loras, out List<string> loras) && loras.Count > 0)
            {
                T2IModelHandler handler = Program.T2IModelSets["LoRA"];
                if (!handler.Models.TryGetValue(loras[0] + ".safetensors", out T2IModel lora) && !handler.Models.TryGetValue(loras[0], out lora))
                {
                    throw new SwarmUserErrorException($"LoRA Model '{loras[0]}' not found in the model set.");
                }
                List<string> weights = g.UserInput.Get(T2IParamTypes.LoraWeights);
                g.FinalLoadedModelList.Add(lora);
                inputs["lora_name"] = lora.ToString(g.ModelFolderFormat);
                inputs["lora_strength"] = weights is null || weights.Count == 0 ? 1.0 : double.Parse(weights[0], CultureInfo.InvariantCulture);
            }
            string generated = g.CreateNode("Magi2Generate", inputs);
            g.CurrentMedia = new WGNodeData([generated, 0], g, WGNodeData.DT_VIDEO, g.CurrentCompat())
            {
                Width = width,
                Height = height,
                FPS = double.Parse(fps, CultureInfo.InvariantCulture),
                AttachedAudio = new WGNodeData([generated, 1], g, WGNodeData.DT_AUDIO, g.CurrentCompat())
            };
            g.CurrentMedia.SaveOutput(null, null, "9");
        }, -16);
    }

    /// <summary>One of the model's other files, wherever it is under its kind's folders, as the backend names it.</summary>
    static string Find(WorkflowGenerator g, string kind, string file, string what)
    {
        T2IModel found = Program.T2IModelSets[kind].Models.Values.FirstOrDefault(m => string.Equals(m.Name.Replace('\\', '/').AfterLast('/'), file, StringComparison.OrdinalIgnoreCase));
        return found?.ToString(g.ModelFolderFormat)
            ?? throw new SwarmUserErrorException($"MAGI-2 needs its {what}, '{file}', in SwarmUI's {kind} model folder. The extension's README says where to get it. Refresh the model list after adding it.");
    }

    /// <summary>Throws for every setting the model has no use for, rather than generating without it.</summary>
    static void Refuse(WorkflowGenerator g)
    {
        T2IParamInput input = g.UserInput;
        List<string> refused = [];
        void check(bool used, string what)
        {
            if (used)
            {
                refused.Add(what);
            }
        }
        check(input.TryGet(T2IParamTypes.Loras, out List<string> loras) && loras.Count > 1, "more than one LoRA");
        check(SwarmTags.IsMatch(input.Get(T2IParamTypes.Prompt, "")), "prompt syntax such as <break>, <segment>, <region> or embeddings");
        check(string.IsNullOrWhiteSpace(input.Get(T2IParamTypes.Prompt, "")), "an empty prompt");
        check(!string.IsNullOrWhiteSpace(input.Get(T2IParamTypes.NegativePrompt, "")), "a negative prompt (the model runs without guidance)");
        check(input.Get(T2IParamTypes.Steps) < 1, "fewer than 1 step");
        check(input.Get(T2IParamTypes.BatchSize, 1) > 1, "a batch size above 1 (use Images)");
        check(input.TryGet(T2IParamTypes.InitImage, out _), "an init image");
        check(input.TryGet(T2IParamTypes.PromptImages, out List<Image> images) && images.Count > 0, "prompt images");
        check(input.TryGet(T2IParamTypes.MaskImage, out _), "a mask");
        check(input.TryGet(ComfyUIBackendExtension.SamplerParam, out _) || input.TryGet(ComfyUIBackendExtension.SchedulerParam, out _),
            "a sampler or scheduler (the model samples with its own)");
        check(input.TryGet(T2IParamTypes.SigmaShift, out _) || input.TryGet(T2IParamTypes.SamplerSigmaMin, out _) || input.TryGet(T2IParamTypes.SamplerSigmaMax, out _)
            || input.TryGet(T2IParamTypes.SamplerRho, out _), "sigma shift, sigma min, sigma max or rho (use MAGI-2 Video Shift and Audio Shift)");
        check(input.TryGet(T2IParamTypes.RefinerMethod, out _) || input.TryGet(T2IParamTypes.RefinerModel, out _)
            || (input.TryGet(T2IParamTypes.RefinerUpscale, out double upscale) && upscale != 1), "the refiner or upscale");
        foreach (T2IParamTypes.ControlNetParamHolder cn in T2IParamTypes.Controlnets)
        {
            check(cn is not null && (input.TryGet(cn.Model, out _) || input.TryGet(cn.Image, out _)), "ControlNet");
        }
        check(input.TryGet(T2IParamTypes.VariationSeedStrength, out double variation) && variation > 0, "a variation seed");
        check(input.TryGet(T2IParamTypes.VideoModel, out _), "image to video");
        check(input.Get(T2IParamTypes.RemoveBackground, false), "Remove Background");
        // later stages this workflow ends before: SeedVR, and the RelayVSR extension's
        check(input.TryGet(ComfyUIBackendExtension.SeedVRModel, out _), "SeedVR");
        check(T2IParamTypes.TryGetType("relayvsrmodel", out T2IParamType relayvsr, input) && input.TryGetRaw(relayvsr, out _), "RelayVSR");
        if (refused.Count > 0)
        {
            throw new SwarmUserErrorException($"MAGI-2 doesn't support {string.Join(", ", new HashSet<string>(refused))}. Turn them off for this model.");
        }
    }
}
