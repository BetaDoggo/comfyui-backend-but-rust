using System.Collections.Generic;
using System.Text.RegularExpressions;
using Newtonsoft.Json.Linq;
using SwarmUI.Builtin_ComfyUIBackend;
using SwarmUI.Core;
using SwarmUI.Text2Image;
using SwarmUI.Utils;

namespace KreaRust.Beers;

/// <summary>Generates with ernie-research's Beers-CPT on the comfy-rust backend: text to image, or with prompt images an
/// edit of them. One checkpoint holds the language model, its vision tower and the diffusion heads, and draws in pixels
/// with its own sampler, all in comfy-rust's <c>BeersImageGenerate</c> node. When the selected model is one of its
/// shards, this replaces the whole normal workflow (loader, prompt encoding, sampler, VAE decode) with that node and its
/// save, and refuses the settings it can't honour.</summary>
public class BeersExtension : Extension
{
    public const string FeatureID = "beers_image";

    public const string ClassID = "beers-cpt";

    /// <summary>The pictures the node takes.</summary>
    public const int MaxPictures = 8;

    public static T2IModelCompatClass CompatBeers;

    public static T2IRegisteredParam<double> ImageCFG, Kappa;

    public static T2IParamGroup Group;

    /// <summary>Either shard of the release: the first holds the diffusion heads and the HiGate, the second the vision
    /// tower and the time token.</summary>
    static bool IsBeers(JObject h) => (h.ContainsKey("cheers_hi_gate.gate_fc1.weight") && h.ContainsKey("diffusion_head_high_post.layers.0.attn.qkv_proj.weight"))
        || (h.ContainsKey("time_token.fc1.weight") && h.ContainsKey("model.visual.patch_embed.proj.weight"));

    /// <summary>Prompt syntax SwarmUI leaves for the backend to act on, none of which this model can.</summary>
    static readonly Regex SwarmTags = new(@"<(break|alternate|alt|fromto|region|object|segment|seg|clear|extend|base|refiner|video|videoswap|edit)\b|\bembedding:", RegexOptions.IgnoreCase);

    public override void OnPreInit()
    {
        ExtensionName = "Beers-CPT";
        Description = "Text to image and image editing with Beers-CPT, on the comfy-rust backend.";
        License = "GPL-3.0";
    }

    public override void OnInit()
    {
        CompatBeers = T2IModelClassSorter.RegisterCompat(new() { ID = ClassID, ShortCode = "Beers", LorasTargetTextEnc = false });
        T2IModelClassSorter.Register(new() { ID = ClassID, CompatClass = CompatBeers, Name = "Beers-CPT", StandardWidth = 1024, StandardHeight = 1024, IsThisModelOfClass = (m, h) => IsBeers(h) });
        ComfyUIBackendExtension.NodeToFeatureMap["BeersImageGenerate"] = FeatureID;
        Group = new("Beers-CPT", Toggles: false, Open: false, OrderPriority: -2.2, Description: "Settings for Beers-CPT models. Steps, CFG Scale, Negative Prompt and Sigma Shift apply to them too; the sampler and scheduler are the model's own.");
        ImageCFG = T2IParamTypes.Register<double>(new("Beers Image CFG", "For Beers-CPT edits (prompt images): guidance by the pictures, on top of the text's CFG Scale.\nThe model uses 1.25. 1 drops the branch without the pictures, which saves a third of the time.",
            "1.25", IgnoreIf: "1.25", Min: 1, Max: 10, Step: 0.05, ViewType: ParamViewType.SLIDER, FeatureFlag: FeatureID, Group: Group, OrderPriority: -10
            ));
        Kappa = T2IParamTypes.Register<double>(new("Beers Kappa", "How much Beers-CPT's two-end-dense schedule gathers its steps at both ends. The model uses 0.35.",
            "0.35", IgnoreIf: "0.35", Min: 0, Max: 1, Step: 0.01, ViewType: ParamViewType.SLIDER, FeatureFlag: FeatureID, Group: Group, OrderPriority: -9, IsAdvanced: true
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
                throw new SwarmUserErrorException("Beers-CPT runs only on the comfy-rust backend, which has the BeersImageGenerate node.");
            }
            string ckpt = model.ToString(g.ModelFolderFormat);
            g.SkipFurtherSteps = true;
            if (g.UserInput.Get(T2IParamTypes.JustLoadModel, false))
            {
                g.CreateNode("BeersImageLoad", new JObject() { ["ckpt_name"] = ckpt });
                return;
            }
            Refuse(g);
            int width = g.UserInput.GetImageWidth(1024), height = g.UserInput.GetImageHeight(1024);
            if (width % 32 != 0 || height % 32 != 0)
            {
                throw new SwarmUserErrorException($"Beers-CPT needs a width and height that are multiples of 32, not {width}x{height}.");
            }
            List<Image> pictures = g.UserInput.TryGet(T2IParamTypes.PromptImages, out List<Image> images) ? images : [];
            if (pictures.Count > MaxPictures)
            {
                throw new SwarmUserErrorException($"Beers-CPT edits at most {MaxPictures} prompt images, not {pictures.Count}.");
            }
            bool edit = pictures.Count > 0;
            JObject inputs = new()
            {
                ["ckpt_name"] = ckpt,
                ["prompt"] = g.UserInput.Get(T2IParamTypes.Prompt, ""),
                ["negative"] = g.UserInput.Get(T2IParamTypes.NegativePrompt, ""),
                ["width"] = width,
                ["height"] = height,
                ["seed"] = g.UserInput.Get(T2IParamTypes.Seed),
                ["batch_size"] = g.UserInput.Get(T2IParamTypes.BatchSize, 1),
                ["steps"] = g.UserInput.Get(T2IParamTypes.Steps),
                ["cfg"] = g.UserInput.Get(T2IParamTypes.CFGScale),
                ["image_cfg"] = g.UserInput.Get(ImageCFG, 1.25),
                // the model's own shift unless Sigma Shift is set: 3 for text to image, 6 for edits
                ["shift"] = g.UserInput.TryGet(T2IParamTypes.SigmaShift, out double shift) ? shift : edit ? 6.0 : 3.0,
                ["kappa"] = g.UserInput.Get(Kappa, 0.35)
            };
            for (int i = 0; i < pictures.Count; i++)
            {
                // the full picture: the model resizes it itself
                inputs[$"images.image_{i + 1}"] = g.LoadImage(pictures[i], "${promptimages." + i + "}", false).Path;
            }
            string generated = g.CreateNode("BeersImageGenerate", inputs);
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
        check(SwarmTags.IsMatch(input.Get(T2IParamTypes.Prompt, "")) || SwarmTags.IsMatch(input.Get(T2IParamTypes.NegativePrompt, "")),
            "prompt syntax such as <break>, <segment>, <region> or embeddings");
        check(input.Get(T2IParamTypes.CFGScale) < 1, "a CFG Scale below 1");
        check(input.TryGet(T2IParamTypes.InitImage, out _), "an init image (use prompt images to edit)");
        check(input.TryGet(T2IParamTypes.MaskImage, out _), "a mask");
        check(input.TryGet(ComfyUIBackendExtension.SamplerParam, out _) || input.TryGet(ComfyUIBackendExtension.SchedulerParam, out _),
            "a sampler or scheduler (the model samples with its own)");
        check(input.TryGet(T2IParamTypes.SamplerSigmaMin, out _) || input.TryGet(T2IParamTypes.SamplerSigmaMax, out _) || input.TryGet(T2IParamTypes.SamplerRho, out _),
            "sigma min, sigma max or rho (the model's schedule is its own)");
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
            throw new SwarmUserErrorException($"Beers-CPT doesn't support {string.Join(", ", new HashSet<string>(refused))}. Turn them off for this model.");
        }
    }
}
