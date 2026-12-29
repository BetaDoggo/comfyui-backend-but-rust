using System.Collections.Generic;
using System.IO;
using System.Linq;
using Newtonsoft.Json.Linq;
using SwarmUI.Builtin_ComfyUIBackend;
using SwarmUI.Core;
using SwarmUI.Text2Image;
using SwarmUI.Utils;

namespace KreaRust.Refrain;

/// <summary>Generates with Refrain (https://huggingface.co/0ppxnhximxr/Refrain), an Anima model that runs some of its blocks
/// more than once, with SnapRef's reference pictures built in. SwarmUI doesn't know the file, so this registers it as a
/// class of Anima's, whose normal workflow (text encoder, VAE, LoRAs, sampler) it keeps. It replaces the model loader
/// with one that takes the passes, and adds the nodes for the prompt images and the two characters' sides. comfy-rust
/// has all three. In ComfyUI the loader is in <c>comfy_node</c> and the others are the author's own node pack, so the
/// workflow is the same: SwarmUI shares one list of features among its backends, and couldn't tell them apart.</summary>
public class RefrainExtension : Extension
{
    /// <summary>Set when a backend has the loader, <see cref="Loader"/>.</summary>
    public const string FeatureID = "refrain";

    public const string Loader = "RefrainSwarmLoader";

    public const string ClassID = "anima-refrain";

    /// <summary>The pictures the node takes.</summary>
    public const int MaxPictures = 8;

    public static T2IRegisteredParam<int> Passes;

    public static T2IRegisteredParam<string> Mode, MixRoles, Layout, Scope;

    public static T2IRegisteredParam<double> Strength, StyleStrength, Fidelity, Divider;

    public static T2IRegisteredParam<bool> TwoCharacters;

    public static T2IParamGroup Group;

    static bool IsRefrain(JObject h) => h.ContainsKey("shared.net.blocks.0.mlp.layer1.weight") && h.ContainsKey("main.depth.visit") && h.ContainsKey("duo.depth.visit");

    public override void OnPreInit()
    {
        ExtensionName = "Refrain";
        Description = "Refrain, a looped Anima model with reference pictures built in, on comfy-rust or on ComfyUI with the author's nodes.";
        License = "GPL-3.0";
        // Self-started ComfyUI instances load the bundled loader from here
        ComfyUISelfStartBackend.CustomNodePaths.Add(Path.GetFullPath(Path.Join(FilePath, "comfy_node")));
    }

    public override void OnInit()
    {
        T2IModelClassSorter.Register(new() { ID = ClassID, CompatClass = T2IModelClassSorter.CompatAnima, Name = "Anima Refrain", StandardWidth = 1024, StandardHeight = 1024, IsThisModelOfClass = (m, h) => IsRefrain(h) });
        ComfyUIBackendExtension.NodeToFeatureMap[Loader] = FeatureID;
        Group = new("Refrain", Toggles: false, Open: false, OrderPriority: -2.2, Description: "Settings for Refrain models. Images in the prompt box are its reference pictures, up to eight.\nThe model's author suggests the Euler sampler, the Simple scheduler, 28 steps and CFG Scale 4.5.");
        Passes = T2IParamTypes.Register<int>(new("Refrain Passes", "[Refrain]\nHow often the model runs its repeating blocks: 1, 2 or 3 passes are 28, 40 or 52 block runs per step.\n2 is the balanced default. Fewer is faster.",
            "2", IgnoreIf: "2", Min: 1, Max: 3, ViewType: ParamViewType.SLIDER, FeatureFlag: FeatureID, Group: Group, OrderPriority: 1
            ));
        Mode = T2IParamTypes.Register<string>(new("Refrain Mode", "[Refrain]\nWhat the prompt images give.\n'Character & Style' takes both from every picture.\n'Character' takes only the character: the style comes from your prompt.\n'Style' takes only the art style: write the character in the prompt.\n'Mix' gives each picture its own role, see Refrain Mix Roles.",
            "cs", IgnoreIf: "cs", GetValues: _ => ["cs///Character & Style", "char///Character", "style///Style", "mix///Mix"], FeatureFlag: FeatureID, Group: Group, OrderPriority: 2
            ));
        MixRoles = T2IParamTypes.Register<string>(new("Refrain Mix Roles", "[Refrain]\nMix mode only: each prompt image's role in order, separated by commas: 'char' (character), 'cs' (character and style) or 'style'.\nPictures past the end of the list are read as style.",
            "char,style", IgnoreIf: "char,style", FeatureFlag: FeatureID, Group: Group, OrderPriority: 3, Examples: ["char,style", "cs,style", "char,char,style"]
            ));
        TwoCharacters = T2IParamTypes.Register<bool>(new("Refrain Two Characters", "[Refrain]\nThe character pictures are two different people, one picture each (off: every picture shows the same one).\nNeeds exactly two character pictures. In Mix mode, style pictures can follow them. Not available in Style mode.",
            "false", IgnoreIf: "false", FeatureFlag: FeatureID, Group: Group, OrderPriority: 4
            ));
        Layout = T2IParamTypes.Register<string>(new("Refrain Layout", "[Refrain]\nWith Two Characters: which side of the image the first picture's character is on. Each side then reads its own picture, which keeps the two apart.\n'Free' leaves it to the prompt: use it when they overlap or stand one above the other.",
            "free", IgnoreIf: "free", GetValues: _ => ["free///Free", "left///First on left", "right///First on right"], FeatureFlag: FeatureID, Group: Group, OrderPriority: 5
            ));
        Divider = T2IParamTypes.Register<double>(new("Refrain Divider", "[Refrain]\nWith a Refrain Layout: where the two sides meet, measured from the left edge.",
            "0.5", IgnoreIf: "0.5", Min: 0.25, Max: 0.75, Step: 0.05, ViewType: ParamViewType.SLIDER, FeatureFlag: FeatureID, Group: Group, OrderPriority: 6, IsAdvanced: true
            ));
        Scope = T2IParamTypes.Register<string>(new("Refrain Layout Scope", "[Refrain]\nWith a Refrain Layout: keep the sides apart in the model's middle blocks, or in all of them, which is stricter.",
            "middle", IgnoreIf: "middle", GetValues: _ => ["middle///Middle blocks", "all///All blocks"], FeatureFlag: FeatureID, Group: Group, OrderPriority: 7, IsAdvanced: true
            ));
        Strength = T2IParamTypes.Register<double>(new("Refrain Strength", "[Refrain]\nHow much the pictures count: 1 is as trained, 0 leaves them out. In Mix mode, the character pictures.",
            "1", IgnoreIf: "1", Min: 0, Max: 2, Step: 0.05, ViewType: ParamViewType.SLIDER, FeatureFlag: FeatureID, Group: Group, OrderPriority: 8
            ));
        StyleStrength = T2IParamTypes.Register<double>(new("Refrain Style Strength", "[Refrain]\nMix mode only: how much the style pictures count: 1 is as trained, 0 leaves them out.",
            "1", IgnoreIf: "1", Min: 0, Max: 2, Step: 0.05, ViewType: ParamViewType.SLIDER, FeatureFlag: FeatureID, Group: Group, OrderPriority: 9
            ));
        Fidelity = T2IParamTypes.Register<double>(new("Refrain Fidelity", "[Refrain]\n1 keeps every detail of the pictures. Lower values follow the prompt more freely, and are slower: the negative prompt then reads the pictures too.",
            "1", IgnoreIf: "1", Min: 0, Max: 1, Step: 0.05, ViewType: ParamViewType.SLIDER, FeatureFlag: FeatureID, Group: Group, OrderPriority: 10
            ));

        // -100 or below runs in place of the model loader. SwarmUI also builds this workflow to load the model alone.
        WorkflowGenerator.AddModelGenStep(g =>
        {
            // a separate negative model isn't FinalLoadedModel, and loads as usual
            if (g.LoadingModelType == "negative" || g.FinalLoadedModel?.ModelClass?.ID != ClassID)
            {
                return;
            }
            if (!g.Features.Contains(FeatureID))
            {
                throw new SwarmUserErrorException("Refrain needs a backend with the RefrainSwarmLoader node: a comfy-rust built from this extension's version or later, or a ComfyUI that SwarmUI starts itself. Restart the backend if the extension was just installed.");
            }
            // the parameters are the base model's: as the refiner it runs with 2 passes
            bool isBase = g.LoadingModelType == "Base";
            g.LoadingModel = [g.CreateNode(Loader, new JObject()
            {
                ["ckpt_name"] = g.FinalLoadedModel.ToString(g.ModelFolderFormat),
                ["passes"] = isBase ? g.UserInput.Get(Passes, 2) : 2
            }, isBase && !g.HasNode("4") ? "4" : null), 0];
        }, -100);

        // After the model loader and its LoRAs, and before the steps that would act on the prompt images (-7)
        WorkflowGenerator.AddStep(g =>
        {
            if (g.UserInput.Get(T2IParamTypes.Model)?.ModelClass?.ID != ClassID)
            {
                if (UsedParam(g) is string used)
                {
                    throw new SwarmUserErrorException($"{used} is set, but the model isn't a Refrain model. Reset the Refrain parameters, or pick one.");
                }
                return;
            }
            AddRefrain(g);
        }, -9.6);
    }

    /// <summary>The name of a Refrain parameter that is set, or null.</summary>
    static string UsedParam(WorkflowGenerator g)
    {
        T2IParamType[] all = [Passes.Type, Mode.Type, MixRoles.Type, TwoCharacters.Type, Layout.Type, Divider.Type, Scope.Type, Strength.Type, StyleStrength.Type, Fidelity.Type];
        return all.FirstOrDefault(p => g.UserInput.TryGetRaw(p, out _))?.Name;
    }

    static void AddRefrain(WorkflowGenerator g)
    {
        T2IParamInput input = g.UserInput;
        List<Image> pictures = input.TryGet(T2IParamTypes.PromptImages, out List<Image> images) ? images : [];
        if (pictures.Count == 0)
        {
            // Text only: the picture parameters have nothing to act on, and neither has SnapRef's group
            return;
        }
        if (T2IParamTypes.TryGetType("snaprefmodel", out T2IParamType snapref, input) && input.TryGetRaw(snapref, out _))
        {
            throw new SwarmUserErrorException("Refrain has its own reference pictures, so SnapRef doesn't work with it. Turn the SnapRef group off, and use the Refrain group.");
        }
        string mode = input.Get(Mode, "cs"), layout = input.Get(Layout, "free");
        bool twoCharacters = input.Get(TwoCharacters, false);
        if (layout != "free" && !twoCharacters)
        {
            throw new SwarmUserErrorException("Refrain Layout places two characters. Turn Refrain Two Characters on, or set the layout to Free.");
        }
        if (pictures.Count > MaxPictures)
        {
            throw new SwarmUserErrorException($"Refrain takes at most {MaxPictures} prompt images, not {pictures.Count}.");
        }
        string[] roles = Roles(mode, input.Get(MixRoles, "char,style"), pictures.Count);
        double strength = input.Get(Strength, 1), styleStrength = mode == "mix" ? input.Get(StyleStrength, 1) : strength;
        double[] strengths = [.. roles.Select(r => r == "style" ? styleStrength : strength)];
        if (twoCharacters)
        {
            if (mode == "style")
            {
                throw new SwarmUserErrorException("Refrain Two Characters reads characters, and Style mode takes none from the pictures. Turn it off, or pick another mode.");
            }
            int people = roles.Count(r => r != "style");
            if (people != 2 || strength <= 0)
            {
                throw new SwarmUserErrorException(strength <= 0 ? "Refrain Two Characters needs a Refrain Strength above 0."
                    : $"Refrain Two Characters needs exactly two character pictures, one per person, not {people}. In Mix mode, set the other pictures' roles to style.");
            }
        }
        JObject inputs = new()
        {
            ["clip"] = g.CurrentTextEnc.Path,
            ["vae"] = g.CurrentVae.Path,
            ["mode"] = mode switch { "char" => "Character", "style" => "Style", "mix" => "Mix", _ => "Character & Style" },
            ["strength"] = strengths[0],
            ["strength_2"] = strengths.Length > 1 ? strengths[1] : 1.0,
            ["fidelity"] = input.Get(Fidelity, 1),
            ["mix_roles"] = string.Join(",", roles),
            ["two_characters"] = twoCharacters
        };
        for (int i = 0; i < pictures.Count; i++)
        {
            // Not resized to the generation size: the node shrinks each to 1 megapixel, aspect kept
            inputs[i == 0 ? "image" : $"image_{i + 1}"] = g.LoadImage(pictures[i], "${promptimages." + i + "}", false).Path;
            if (i > 1)
            {
                inputs[$"strength_{i + 1}"] = strengths[i];
            }
        }
        Add(g, "RefrainImages", inputs);
        if (layout != "free")
        {
            Add(g, "RefrainPlacement", new JObject()
            {
                ["layout"] = layout == "right" ? "First on right" : "First on left",
                ["divider"] = input.Get(Divider, 0.5),
                ["scope"] = input.Get(Scope, "middle") == "all" ? "All blocks" : "Middle blocks"
            });
        }
        HidePromptImages(g);
    }

    /// <summary>Each picture's role: the mode's own, or in Mix the list's, and style past its end.</summary>
    static string[] Roles(string mode, string list, int count)
    {
        if (mode != "mix")
        {
            return [.. Enumerable.Repeat(mode, count)];
        }
        string[] given = [.. list.Split(',').Select(r => r.Trim().ToLowerInvariant()).Where(r => r != "")];
        if (given.FirstOrDefault(r => r is not ("cs" or "char" or "style")) is string bad)
        {
            throw new SwarmUserErrorException($"Refrain Mix Roles has '{bad}'. Each role is char, cs or style, separated by commas.");
        }
        if (given.Length > count && list != "char,style")
        {
            throw new SwarmUserErrorException($"Refrain Mix Roles has {given.Length} roles for {count} prompt images.");
        }
        return [.. Enumerable.Range(0, count).Select(i => i < given.Length ? given[i] : i == 0 ? "char" : "style")];
    }

    /// <summary>Puts a node that takes and gives the model after the current one.</summary>
    static void Add(WorkflowGenerator g, string node, JObject inputs)
    {
        inputs["model"] = g.CurrentModel.Path;
        g.CurrentModel = g.CurrentModel.WithPath([g.CreateNode(node, inputs), 0]);
    }

    /// <summary>The generator's view of the input without the prompt images, which are used up here. The original input
    /// still fills the '${promptimages.0}' tags and the metadata.</summary>
    static void HidePromptImages(WorkflowGenerator g)
    {
        T2IParamInput without = g.UserInput.Clone();
        without.ExtraMeta = g.UserInput.ExtraMeta;
        without.ParamsQueried = g.UserInput.ParamsQueried;
        without.Remove(T2IParamTypes.PromptImages);
        g.UserInput = without;
    }
}
