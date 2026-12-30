using System;
using System.Collections.Generic;
using System.Linq;
using System.Text.RegularExpressions;
using FreneticUtilities.FreneticExtensions;
using Newtonsoft.Json.Linq;
using SwarmUI.Builtin_ComfyUIBackend;
using SwarmUI.Core;
using SwarmUI.Text2Image;
using SwarmUI.Utils;

namespace KreaRust.DreamLite2;

/// <summary>Generates with ByteDance's DreamLite2 on the comfy-rust backend: text to image, or with prompt images an edit
/// or a composition of them. The model samples with its own schedule and guides an edit by its text and its pictures
/// apart, all in comfy-rust's <c>DreamLite2Generate</c> node. When the selected model is one of its two, this replaces the
/// whole normal workflow (loader, prompt encoding, sampler, VAE decode) with that node and its save, and refuses the
/// settings it can't honour.</summary>
public class DreamLite2Extension : Extension
{
    public const string FeatureID = "dreamlite2";

    public const string BaseID = "dreamlite2-base", MobileID = "dreamlite2-mobile";

    /// <summary>The pictures the node takes.</summary>
    public const int MaxPictures = 8;

    /// <summary>The release's text encoder and autoencoder, by file name in any folder of their kind.</summary>
    public const string TextEncoder = "qwen3.5_0.8b.safetensors", Vae = "taef2.safetensors";

    public static T2IModelCompatClass CompatDreamLite2;

    public static T2IRegisteredParam<double> ImageCFG;

    public static T2IRegisteredParam<bool> MatchPicture;

    public static T2IParamGroup Group;

    static bool IsDreamLite2(JObject h) => h.ContainsKey("dl2_patch_embed.weight") && h.ContainsKey("dl2_time_mlp.1.weight")
        && h.ContainsKey("full_attention_blocks_before.0.attn1.to_q.weight");

    /// <summary>The two have the same layers, so the file's name says which it is, and for a renamed file its type: Mobile
    /// is published in bf16 and Base in f32.</summary>
    static bool IsMobile(T2IModel m, JObject h)
    {
        string name = m.Name.Replace('\\', '/').AfterLast('/').ToLowerInvariant();
        return name.Contains("mobile") || (!name.Contains("base") && h["dl2_patch_embed.weight"]?["dtype"]?.ToString() == "BF16");
    }

    /// <summary>Prompt syntax SwarmUI leaves for the backend to act on, none of which this model can.</summary>
    static readonly Regex SwarmTags = new(@"<(break|alternate|alt|fromto|region|object|segment|seg|clear|extend|base|refiner|video|videoswap|edit)\b|\bembedding:", RegexOptions.IgnoreCase);

    public override void OnPreInit()
    {
        ExtensionName = "DreamLite2";
        Description = "Text to image, image editing and composition with DreamLite2, on the comfy-rust backend.";
        License = "GPL-3.0";
    }

    public override void OnInit()
    {
        CompatDreamLite2 = T2IModelClassSorter.RegisterCompat(new() { ID = "dreamlite2", ShortCode = "DL2", LorasTargetTextEnc = false, ResolutionPrecision = 32 });
        T2IModelClassSorter.Register(new() { ID = BaseID, CompatClass = CompatDreamLite2, Name = "DreamLite2 Base", StandardWidth = 1024, StandardHeight = 1024, IsThisModelOfClass = (m, h) => IsDreamLite2(h) && !IsMobile(m, h) });
        T2IModelClassSorter.Register(new() { ID = MobileID, CompatClass = CompatDreamLite2, Name = "DreamLite2 Mobile", StandardWidth = 1024, StandardHeight = 1024, IsThisModelOfClass = (m, h) => IsDreamLite2(h) && IsMobile(m, h) });
        ComfyUIBackendExtension.NodeToFeatureMap["DreamLite2Generate"] = FeatureID;
        Group = new("DreamLite2", Toggles: false, Open: false, OrderPriority: -2.2, Description: "Settings for DreamLite2 models. Steps applies to both: Mobile is made for 4, Base for 20.\nCFG Scale applies to Base: 7.5 for text to image, 4 for edits. Mobile has no guidance, so CFG Scale does nothing there.");
        ImageCFG = T2IParamTypes.Register<double>(new("DreamLite2 Image CFG", "For edits (prompt images) with DreamLite2 Base: guidance by the pictures, on top of the text's CFG Scale.\nThe model uses 1.5. 1 drops the pass without the pictures, which saves time. Mobile doesn't use it.",
            "1.5", IgnoreIf: "1.5", Min: 1, Max: 10, Step: 0.05, ViewType: ParamViewType.SLIDER, FeatureFlag: FeatureID, Group: Group, OrderPriority: -10
            ));
        MatchPicture = T2IParamTypes.Register<bool>(new("DreamLite2 Match Picture Shape", "For DreamLite2 edits (prompt images): the result takes the first picture's shape, at the nearest of the sizes the model was trained on (about 1 megapixel), and Width and Height aren't used.\nTurn it off to use Width and Height: the first picture is then stretched to them.",
            "true", IgnoreIf: "true", FeatureFlag: FeatureID, Group: Group, OrderPriority: -9
            ));

        // Before the model loader (-15): the rest of the normal workflow doesn't apply, so this ends it.
        WorkflowGenerator.AddStep(g =>
        {
            T2IModel model = g.UserInput.Get(T2IParamTypes.Model);
            if (model?.ModelClass?.ID is not (BaseID or MobileID))
            {
                return;
            }
            if (!g.Features.Contains(FeatureID))
            {
                throw new SwarmUserErrorException("DreamLite2 runs only on the comfy-rust backend, which has the DreamLite2Generate node.");
            }
            bool mobile = model.ModelClass.ID == MobileID;
            JObject inputs = new()
            {
                ["unet_name"] = model.ToString(g.ModelFolderFormat),
                ["clip_name"] = Find(g, "Clip", TextEncoder, "text encoder"),
                ["vae_name"] = Find(g, "VAE", Vae, "autoencoder")
            };
            g.SkipFurtherSteps = true;
            if (g.UserInput.Get(T2IParamTypes.JustLoadModel, false))
            {
                g.CreateNode("DreamLite2Load", inputs);
                return;
            }
            Refuse(g, mobile);
            List<Image> pictures = g.UserInput.TryGet(T2IParamTypes.PromptImages, out List<Image> images) ? images : [];
            if (pictures.Count > MaxPictures)
            {
                throw new SwarmUserErrorException($"DreamLite2 takes at most {MaxPictures} prompt images, not {pictures.Count}.");
            }
            bool match = pictures.Count > 0 && g.UserInput.Get(MatchPicture, true);
            int width = g.UserInput.GetImageWidth(1024), height = g.UserInput.GetImageHeight(1024);
            if (match)
            {
                // the engine picks the size, by the picture
                (width, height) = (1024, 1024);
            }
            else if (width % 32 != 0 || height % 32 != 0)
            {
                throw new SwarmUserErrorException($"DreamLite2 needs a width and height that are multiples of 32, not {width}x{height}.");
            }
            inputs["prompt"] = g.UserInput.Get(T2IParamTypes.Prompt, "");
            inputs["negative"] = g.UserInput.Get(T2IParamTypes.NegativePrompt, "");
            inputs["width"] = width;
            inputs["height"] = height;
            inputs["seed"] = g.UserInput.Get(T2IParamTypes.Seed);
            inputs["batch_size"] = g.UserInput.Get(T2IParamTypes.BatchSize, 1);
            inputs["steps"] = g.UserInput.Get(T2IParamTypes.Steps);
            // Mobile is distilled: it runs without guidance whatever the sliders say
            inputs["cfg"] = mobile ? 1 : g.UserInput.Get(T2IParamTypes.CFGScale);
            inputs["image_cfg"] = mobile ? 1 : g.UserInput.Get(ImageCFG, 1.5);
            inputs["match_picture"] = match;
            for (int i = 0; i < pictures.Count; i++)
            {
                // the full picture: the engine resizes it as the model's code does
                inputs[$"images.image_{i + 1}"] = g.LoadImage(pictures[i], "${promptimages." + i + "}", false).Path;
            }
            string generated = g.CreateNode("DreamLite2Generate", inputs);
            g.CurrentMedia = new WGNodeData([generated, 0], g, WGNodeData.DT_IMAGE, g.CurrentCompat()) { Width = width, Height = height };
            g.CurrentMedia.SaveOutput(null, null, "9");
        }, -16);
    }

    /// <summary>One of the model's other files, wherever it is under its kind's folders, as the backend names it.</summary>
    static string Find(WorkflowGenerator g, string kind, string file, string what)
    {
        T2IModel found = Program.T2IModelSets[kind].Models.Values.FirstOrDefault(m => string.Equals(m.Name.Replace('\\', '/').AfterLast('/'), file, StringComparison.OrdinalIgnoreCase));
        return found?.ToString(g.ModelFolderFormat)
            ?? throw new SwarmUserErrorException($"DreamLite2 needs its {what}, '{file}', in SwarmUI's {kind} model folder. It is part of huggingface.co/ByteDance/DreamLite2 under another name: the extension's README says which file. Refresh the model list after adding it.");
    }

    /// <summary>Throws for every setting the model has no use for, rather than generating without it.</summary>
    static void Refuse(WorkflowGenerator g, bool mobile)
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
        check(mobile && !string.IsNullOrWhiteSpace(input.Get(T2IParamTypes.NegativePrompt, "")), "a negative prompt with Mobile, which has no guidance (Base takes one)");
        check(!mobile && input.Get(T2IParamTypes.CFGScale) < 1, "a CFG Scale below 1");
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
            throw new SwarmUserErrorException($"DreamLite2 doesn't support {string.Join(", ", new HashSet<string>(refused))}. Turn them off for this model.");
        }
    }
}
