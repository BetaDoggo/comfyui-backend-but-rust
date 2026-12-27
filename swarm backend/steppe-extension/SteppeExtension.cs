using System.IO;
using FreneticUtilities.FreneticExtensions;
using Newtonsoft.Json.Linq;
using SwarmUI.Builtin_ComfyUIBackend;
using SwarmUI.Core;
using SwarmUI.Text2Image;
using SwarmUI.Utils;

namespace KreaRust.Steppe;

/// <summary>Adds a Steppe stage: the finished picture is upscaled 2x, 4x or 8x in latent space by TensorForger's Steppe
/// models. AyVAE upscalers take any model's picture, through a translator from its latent where one is installed or else
/// through AyVAE's encoder. The others work on their own VAE's latents, which decode with the generation's VAE. It emits
/// ComfyUI-Steppe's own nodes, so it runs on a ComfyUI with that node pack and on comfy-rust, which has the same nodes built
/// in.</summary>
public class SteppeExtension : Extension
{
    public const string FeatureID = "steppe";

    public const string TranslatorFolder = "latent_translate_models";

    public const string AyVAEFile = "ayvae_2d.safetensors";

    /// <summary>Known model files, from the models folder and from the lists of the backends' nodes (which on ComfyUI hold
    /// every released file, downloaded when first used).</summary>
    public static List<string> Upscalers = [], Translators = [];

    public static T2IRegisteredParam<string> Upscaler, Scale, Translator, Decoder;

    public static T2IRegisteredParam<double> Detail, Guidance;

    public static T2IRegisteredParam<int> Steps;

    public static T2IParamGroup Group;

    public override void OnPreInit()
    {
        ExtensionName = "Steppe";
        Description = "Latent upscaling with Steppe and AyVAE, as a stage after the generation.";
        License = "GPL-3.0";
        ScriptFiles.Add("Assets/steppe.js");
        // SwarmUI only tells its ComfyUI about the folders it knows
        if (!ComfyUISelfStartBackend.FoldersToForwardInComfyPath.Contains(TranslatorFolder))
        {
            ComfyUISelfStartBackend.FoldersToForwardInComfyPath.Add(TranslatorFolder);
        }
        InstallableFeatures.RegisterInstallableFeature(new("Steppe", FeatureID, "https://github.com/tensorforger/ComfyUI-Steppe", "TensorForger",
            "This will install the ComfyUI-Steppe nodes developed by TensorForger (MIT License).\nDo you wish to install?"));
    }

    public override void OnInit()
    {
        ComfyUIBackendExtension.NodeToFeatureMap["SteppeLoadUpscaler"] = FeatureID;
        AddFiles(ref Upscalers, LocalUpscalers());
        AddFiles(ref Translators, LocalTranslators());
        ComfyUIBackendExtension.RawObjectInfoParsers.Add(raw =>
        {
            if (ComfyUIBackendExtension.TryGetRequiredInputs(raw, "SteppeLoadUpscaler", "model_name", out JToken upscalers))
            {
                AddFiles(ref Upscalers, upscalers.Select(m => $"{m}"));
            }
            if (ComfyUIBackendExtension.TryGetRequiredInputs(raw, "SteppeLoadTranslator", "model_name", out JToken translators))
            {
                AddFiles(ref Translators, translators.Select(m => $"{m}"));
            }
        });

        Group = new("Steppe", Toggles: true, Open: false, OrderPriority: -2.3, Description: "Steppe upscales the result of the normal generation in latent space, by 2, 4 or 8.");
        Upscaler = T2IParamTypes.Register<string>(new("Steppe Upscaler", "Which Steppe model to upscale with.\n'steppe_ayvae' models take a picture of any model, and need AyVAE.\n'steppe_flux_2', 'steppe_wan_2_1' and 'steppe_h3_video' models only take the results of models with that VAE. The comfy-rust backend doesn't run the last two yet.\nOn ComfyUI, a released model that is missing downloads when it is first used.",
            "steppe_ayvae_recursive_500M_1step.safetensors", FeatureFlag: FeatureID, Group: Group, DoNotPreview: true, OrderPriority: -10, GetValues: (_) => Upscalers
            ));
        Scale = T2IParamTypes.Register<string>(new("Steppe Scale", "How much to upscale by. Each doubling is a pass of the model over the last one's result, so 8x takes a lot of memory.",
            "2", FeatureFlag: FeatureID, Group: Group, DoNotPreview: true, OrderPriority: -9, GetValues: (_) => ["2///2x", "4///4x", "8///8x"]
            ));
        Detail = T2IParamTypes.Register<double>(new("Steppe Detail", "How much fine detail the result should have, from 0 (soft) to 1 (sharp).\n-1 lets the model decide.",
            "-1", Min: -1, Max: 1, Step: 0.01, ViewType: ParamViewType.SLIDER, FeatureFlag: FeatureID, Group: Group, DoNotPreview: true, OrderPriority: -8
            ));
        Translator = T2IParamTypes.Register<string>(new("Steppe Translator", "For AyVAE upscalers: how the generation's result becomes an AyVAE latent.\n'Automatic' translates the latent itself if a translator for its VAE is in your latent_translate_models folder, and otherwise encodes the decoded picture.\n'None' always encodes the picture.",
            "Automatic", FeatureFlag: FeatureID, Group: Group, DoNotPreview: true, IsAdvanced: true, OrderPriority: -7, GetValues: (_) => ["Automatic", "None", .. Translators]
            ));
        Decoder = T2IParamTypes.Register<string>(new("Steppe Decoder", "For AyVAE upscalers: which of AyVAE's decoders makes the picture.\nMedium is faster and slightly softer than High. Low is only a preview.",
            "high", FeatureFlag: FeatureID, Group: Group, DoNotPreview: true, IsAdvanced: true, OrderPriority: -6, GetValues: (_) => ["high///High", "medium///Medium", "low///Low"]
            ));
        Guidance = T2IParamTypes.Register<double>(new("Steppe Guidance", "1 is off. 2 also works well on one-step models. Base models guide by Steppe Detail, at twice the time.",
            "1", Min: 1, Max: 30, ViewMax: 5, Step: 0.1, ViewType: ParamViewType.SLIDER, FeatureFlag: FeatureID, Group: Group, DoNotPreview: true, IsAdvanced: true, OrderPriority: -5
            ));
        Steps = T2IParamTypes.Register<int>(new("Steppe Steps", "For base models only: how many steps to take. 0 is the model's own number.",
            "0", Min: 0, Max: 200, ViewMax: 50, ViewType: ParamViewType.SLIDER, FeatureFlag: FeatureID, Group: Group, DoNotPreview: true, IsAdvanced: true, OrderPriority: -4
            ));

        // After SeedVR (40) and RelayVSR's extension (41), before the final cleanups (50).
        WorkflowGenerator.AddStep(Upscale, 42);
    }

    /// <summary>Adds files to a list, with '/' in their paths whatever the backend writes.</summary>
    static void AddFiles(ref List<string> list, IEnumerable<string> files) => T2IParamTypes.ConcatDropdownValsClean(ref list, files.Select(f => f.Replace('\\', '/')));

    static bool IsSteppe(string file) => FileName(file).StartsWith("steppe_");

    static bool IsTranslator(string file) => FileName(file).Contains("_to_");

    static string FileName(string file) => file.Replace('\\', '/').AfterLast('/').ToLowerFast();

    static IEnumerable<string> LocalUpscalers() => ComfyUIBackendExtension.InternalListModelsFor("latent_upscale_models", true).Where(f => IsSteppe(f) && !IsTranslator(f));

    static IEnumerable<string> LocalTranslators() => ComfyUIBackendExtension.InternalListModelsFor(TranslatorFolder, true).Where(f => IsSteppe(f) && IsTranslator(f));

    /// <summary>A model file's name as the backend wants it.</summary>
    static string ForBackend(WorkflowGenerator g, string file) => file.Replace("/", g.ModelFolderFormat ?? $"{Path.DirectorySeparatorChar}");

    /// <summary>The Steppe name of a model class's latent space, as its files are named; null if it has none.</summary>
    static string SpaceOf(T2IModelCompatClass compat) => compat?.VaeFamily?.ID switch
    {
        "sdxl" => "sdxl",
        "sd3" => "sd_3_5",
        "flux1" => "flux_1",
        "flux2" => "flux_2",
        // Qwen-Image's VAE is a fine-tune of Wan 2.1's with the same latents
        "qwenimage" => "wan_2_1",
        "qwenimage21" => "qwen_image_2_1",
        "mingimage" => "ming_0_2",
        _ => compat?.ID switch
        {
            "stable-diffusion-v1" => "sd_1_5",
            "wan-21" => "wan_2_1",
            "minimax-h3" => "h3_video",
            "minimax-h3-image" => "h3",
            _ => null
        }
    };

    /// <summary>The latent space an upscaler works in, by its name.</summary>
    static string UpscalerSpace(string file)
    {
        string name = FileName(file);
        return new[] { "ayvae", "flux_2", "wan_2_1", "h3_video" }.FirstOrDefault(s => name.StartsWith($"steppe_{s}_"))
            ?? throw new SwarmUserErrorException($"Can't tell from its name which VAE the Steppe upscaler '{file}' is for. Keep the released file name.");
    }

    /// <summary>The latent a picture was just decoded from, or null if anything changed it since.</summary>
    static JArray DirectLatent(WGNodeData media, WGNodeData vae)
    {
        (string type, JObject inputs) = media.SourceNodeData;
        return (type == "VAEDecode" || type == "VAEDecodeTiled") && vae is not null && $"{inputs["vae"][0]}" == $"{vae.Path[0]}" ? (JArray)inputs["samples"] : null;
    }

    /// <summary>The translator to use on a latent of <paramref name="space"/>, or null to encode the picture.</summary>
    static string PickTranslator(WorkflowGenerator g, string space)
    {
        string chosen = g.UserInput.Get(Translator, "Automatic");
        if (chosen == "None")
        {
            return null;
        }
        if (chosen != "Automatic")
        {
            if (space is null || !FileName(chosen).StartsWith($"steppe_{space}_to_ayvae_"))
            {
                throw new SwarmUserErrorException($"The Steppe translator '{chosen}' isn't for the latents of this generation's model. Choose Automatic or None.");
            }
            return chosen;
        }
        // Only what is installed: a translator is a shortcut, not worth a download nobody asked for.
        return space is null ? null : LocalTranslators().Select(f => f.Replace('\\', '/')).Where(f => FileName(f).StartsWith($"steppe_{space}_to_ayvae_"))
            .OrderBy(f => FileName(f).Contains("1step") ? 0 : 1).ThenBy(f => f).FirstOrDefault();
    }

    /// <summary>AyVAE's file, which may be in a subfolder of the VAE folder.</summary>
    static string PickAyVAE() => Program.T2IModelSets["VAE"].Models.Keys.OrderBy(k => k.Length).FirstOrDefault(k => FileName(k) == AyVAEFile) ?? AyVAEFile;

    static void Upscale(WorkflowGenerator g)
    {
        if (!g.UserInput.TryGet(Upscaler, out string upscaler) || string.IsNullOrWhiteSpace(upscaler) || g.CurrentMedia is null)
        {
            return;
        }
        if (!g.Features.Contains(FeatureID))
        {
            throw new SwarmUserErrorException("Steppe is enabled, but the backend has no Steppe nodes. Use the comfy-rust backend, or install ComfyUI-Steppe on your ComfyUI.");
        }
        int scale = int.Parse(g.UserInput.Get(Scale, "2"));
        int repeats = scale switch { 2 => 1, 4 => 2, 8 => 3, _ => throw new SwarmUserErrorException($"Steppe Scale {scale} isn't 2, 4 or 8.") };
        long seed = g.UserInput.Get(T2IParamTypes.Seed) + 11;
        double detail = g.UserInput.Get(Detail, -1);
        string space = UpscalerSpace(upscaler);
        g.SaveOptionalIntermediate();
        WGNodeData media = g.CurrentMedia.AsRawImage(g.CurrentVae);
        bool isVideo = media.DataType == WGNodeData.DT_VIDEO;
        string mediaSpace = SpaceOf(media.Compat);
        string loadUpscaler = g.CreateNode("SteppeLoadUpscaler", new JObject()
        {
            ["model_name"] = ForBackend(g, upscaler),
            ["dtype"] = "auto",
            ["compile"] = false
        });
        JArray upscale(JArray latent) => [g.CreateNode("SteppeUpscaleLatent", new JObject()
        {
            ["upscaler"] = new JArray(loadUpscaler, 0),
            ["latent"] = latent,
            ["spatial"] = true,
            ["temporal"] = false,
            ["hff"] = detail,
            ["guidance"] = g.UserInput.Get(Guidance, 1),
            ["steps"] = g.UserInput.Get(Steps, 0),
            ["seed"] = seed,
            ["repeats"] = repeats
        }), 0];
        WGNodeData result;
        if (space == "ayvae")
        {
            if (isVideo)
            {
                throw new SwarmUserErrorException("Steppe's AyVAE upscalers are for pictures, not videos. Choose a Wan 2.1 or MiniMax H3 video upscaler that matches the video's model.");
            }
            string ayvae = g.CreateNode("SteppeLoadAyVAE", new JObject()
            {
                ["vae_name"] = ForBackend(g, PickAyVAE()),
                ["dtype"] = "auto"
            });
            JArray direct = DirectLatent(media, g.CurrentVae);
            string translator = direct is null ? null : PickTranslator(g, mediaSpace);
            JArray latent;
            if (translator is not null)
            {
                string loadTranslator = g.CreateNode("SteppeLoadTranslator", new JObject()
                {
                    ["model_name"] = ForBackend(g, translator),
                    ["dtype"] = "auto",
                    ["compile"] = false
                });
                latent = [g.CreateNode("SteppeTranslateLatent", new JObject()
                {
                    ["translator"] = new JArray(loadTranslator, 0),
                    ["latent"] = direct,
                    ["hff"] = -1.0,
                    ["guidance"] = 1.0,
                    ["steps"] = 0,
                    ["seed"] = seed
                }), 0];
            }
            else
            {
                latent = [g.CreateNode("SteppeAyVAEEncode", new JObject()
                {
                    ["ayvae"] = new JArray(ayvae, 0),
                    ["image"] = media.Path,
                    ["encode_alpha"] = media.MayHaveAlpha,
                    ["tiled"] = true,
                    ["tile_size"] = 0
                }), 0];
            }
            string decoded = g.CreateNode("SteppeAyVAEDecode", new JObject()
            {
                ["ayvae"] = new JArray(ayvae, 0),
                ["samples"] = upscale(latent),
                ["effort"] = g.UserInput.Get(Decoder, "high"),
                ["decode_alpha"] = media.MayHaveAlpha,
                ["tiled"] = true,
                ["tile_size"] = 0
            });
            result = media.WithPath([decoded, 0]);
        }
        else
        {
            if (space != mediaSpace)
            {
                throw new SwarmUserErrorException($"The Steppe upscaler '{upscaler}' doesn't fit the latents of this generation's model. Choose a 'steppe_ayvae' upscaler, which takes any picture.");
            }
            WGNodeData latent = media.AsLatentImage(g.CurrentVae);
            result = latent.WithPath(upscale(latent.Path)).DecodeLatents(g.CurrentVae, false);
        }
        result.Width = media.Width * scale;
        result.Height = media.Height * scale;
        g.CurrentMedia = result;
    }
}
