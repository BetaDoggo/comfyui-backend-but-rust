using System.Collections.Generic;
using System.Text.RegularExpressions;
using Newtonsoft.Json.Linq;
using SwarmUI.Builtin_ComfyUIBackend;
using SwarmUI.Core;
using SwarmUI.Text2Image;
using SwarmUI.Utils;

namespace KreaRust.WeGen2;

/// <summary>Generates with WeChatCV's WeGen2 on the comfy-rust backend: text to image, or with prompt images an edit or
/// a composition of them. One file holds the model, its tokenizer and its pixel patchify, and it draws in pixels with its
/// own sampler, all in comfy-rust's <c>WeGen2ImageGenerate</c> node. When the selected model is that file, this replaces
/// the whole normal workflow (loader, prompt encoding, sampler, VAE decode) with that node and its save, and refuses the
/// settings it can't honour.</summary>
public class WeGen2Extension : Extension
{
    public const string FeatureID = "wegen2_image";

    public const string ClassID = "wegen2";

    /// <summary>The pictures the node takes.</summary>
    public const int MaxPictures = 8;

    public static T2IModelCompatClass CompatWeGen2;

    public static T2IRegisteredParam<double> ImageCFG;

    public static T2IParamGroup Group;

    /// <summary>The file tools/wegen2_convert.py writes: the generation experts' nvfp4 scales and the pixel heads.</summary>
    static bool IsWeGen2(JObject h) => h.ContainsKey("language_model.model.layers.0.mlp_gen.experts.gate_up_proj_scale")
        && h.ContainsKey("llm2pixel.fc1.weight") && h.ContainsKey("detail_patchify.merge_conv.weight");

    /// <summary>Prompt syntax SwarmUI leaves for the backend to act on, none of which this model can.</summary>
    static readonly Regex SwarmTags = new(@"<(break|alternate|alt|fromto|region|object|segment|seg|clear|extend|base|refiner|video|videoswap|edit)\b|\bembedding:", RegexOptions.IgnoreCase);

    public override void OnPreInit()
    {
        ExtensionName = "WeGen2";
        Description = "Text to image, image editing and composition with WeGen2, on the comfy-rust backend.";
        License = "GPL-3.0";
    }

    public override void OnInit()
    {
        CompatWeGen2 = T2IModelClassSorter.RegisterCompat(new() { ID = ClassID, ShortCode = "WeGen2", LorasTargetTextEnc = false });
        T2IModelClassSorter.Register(new() { ID = ClassID, CompatClass = CompatWeGen2, Name = "WeGen2", StandardWidth = 1024, StandardHeight = 1024, IsThisModelOfClass = (m, h) => IsWeGen2(h) });
        ComfyUIBackendExtension.NodeToFeatureMap["WeGen2ImageGenerate"] = FeatureID;
        Group = new("WeGen2", Toggles: false, Open: false, OrderPriority: -2.2, Description: "Settings for WeGen2 models. Steps and CFG Scale apply to them too; the sampler, scheduler and schedule are the model's own.");
        ImageCFG = T2IParamTypes.Register<double>(new("WeGen2 Image CFG", "For WeGen2 edits (prompt images): guidance by the pictures, on top of the text's CFG Scale.\nThe model's default is 1, off. Above 1 it adds a third pass to every step.",
            "1", IgnoreIf: "1", Min: 1, Max: 10, Step: 0.05, ViewType: ParamViewType.SLIDER, FeatureFlag: FeatureID, Group: Group, OrderPriority: -10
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
                throw new SwarmUserErrorException("WeGen2 runs only on the comfy-rust backend, which has the WeGen2ImageGenerate node.");
            }
            string file = model.ToString(g.ModelFolderFormat);
            g.SkipFurtherSteps = true;
            if (g.UserInput.Get(T2IParamTypes.JustLoadModel, false))
            {
                g.CreateNode("WeGen2ImageLoad", new JObject() { ["unet_name"] = file });
                return;
            }
            Refuse(g);
            int width = g.UserInput.GetImageWidth(1024), height = g.UserInput.GetImageHeight(1024);
            if (width % 32 != 0 || height % 32 != 0)
            {
                throw new SwarmUserErrorException($"WeGen2 needs a width and height that are multiples of 32, not {width}x{height}.");
            }
            List<Image> pictures = g.UserInput.TryGet(T2IParamTypes.PromptImages, out List<Image> images) ? images : [];
            if (pictures.Count > MaxPictures)
            {
                throw new SwarmUserErrorException($"WeGen2 takes at most {MaxPictures} prompt images, not {pictures.Count}.");
            }
            double imageCfg = g.UserInput.Get(ImageCFG, 1);
            if (imageCfg > 1 && (pictures.Count == 0 || g.UserInput.Get(T2IParamTypes.CFGScale) <= 1))
            {
                throw new SwarmUserErrorException("WeGen2 Image CFG above 1 needs prompt images and a CFG Scale above 1.");
            }
            JObject inputs = new()
            {
                ["unet_name"] = file,
                ["prompt"] = g.UserInput.Get(T2IParamTypes.Prompt, ""),
                ["width"] = width,
                ["height"] = height,
                ["seed"] = g.UserInput.Get(T2IParamTypes.Seed),
                ["batch_size"] = g.UserInput.Get(T2IParamTypes.BatchSize, 1),
                // SwarmUI's steps are updates; the model counts the schedule's points, one more
                ["steps"] = g.UserInput.Get(T2IParamTypes.Steps) + 1,
                ["cfg"] = g.UserInput.Get(T2IParamTypes.CFGScale),
                ["image_cfg"] = imageCfg
            };
            for (int i = 0; i < pictures.Count; i++)
            {
                // the full picture: the model resizes it itself
                inputs[$"images.image_{i + 1}"] = g.LoadImage(pictures[i], "${promptimages." + i + "}", false).Path;
            }
            string generated = g.CreateNode("WeGen2ImageGenerate", inputs);
            g.CurrentMedia = new WGNodeData([generated, 0], g, WGNodeData.DT_IMAGE, g.CurrentCompat()) { Width = width, Height = height };
            g.CurrentMedia.SaveOutput(null, null, "9");
        }, -16);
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
        check(input.TryGet(T2IParamTypes.Loras, out List<string> loras) && loras.Count > 0, "LoRAs");
        check(SwarmTags.IsMatch(input.Get(T2IParamTypes.Prompt, "")), "prompt syntax such as <break>, <segment>, <region> or embeddings");
        check(!string.IsNullOrWhiteSpace(input.Get(T2IParamTypes.NegativePrompt, "")),
            "a negative prompt (the model's unconditional branch is its prompt images without the text)");
        check(input.Get(T2IParamTypes.CFGScale) < 1, "a CFG Scale below 1");
        check(input.Get(T2IParamTypes.Steps) < 1, "fewer than 1 step");
        check(input.TryGet(T2IParamTypes.InitImage, out _), "an init image (use prompt images to edit)");
        check(input.TryGet(T2IParamTypes.MaskImage, out _), "a mask");
        check(input.TryGet(ComfyUIBackendExtension.SamplerParam, out _) || input.TryGet(ComfyUIBackendExtension.SchedulerParam, out _),
            "a sampler or scheduler (the model samples with its own)");
        check(input.TryGet(T2IParamTypes.SigmaShift, out _) || input.TryGet(T2IParamTypes.SamplerSigmaMin, out _) || input.TryGet(T2IParamTypes.SamplerSigmaMax, out _)
            || input.TryGet(T2IParamTypes.SamplerRho, out _), "sigma shift, sigma min, sigma max or rho (the model's schedule is its own)");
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
            throw new SwarmUserErrorException($"WeGen2 doesn't support {string.Join(", ", new HashSet<string>(refused))}. Turn them off for this model.");
        }
    }
}
