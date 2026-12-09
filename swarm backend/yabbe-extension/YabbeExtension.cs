using System.Collections.Generic;
using System.Text;
using System.Text.RegularExpressions;
using Microsoft.AspNetCore.Http;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using SwarmUI.Accounts;
using SwarmUI.Builtin_ComfyUIBackend;
using SwarmUI.Core;
using SwarmUI.Text2Image;
using SwarmUI.Utils;
using SwarmUI.WebAPI;

namespace KreaRust.Yabbe;

/// <summary>Draws bounding boxes over the Generate tab's image. The page writes them into the prompt as SwarmUI's own
/// <c>&lt;bbox[x1,y1,x2,y2]:description&gt;</c> tags, which SwarmUI turns into each model's JSON elements. For MOSS Image this
/// replaces SwarmUI's bare elements with the model's own layout prompt, the one MOSS-Image's <c>compile_prompt.py</c> and
/// ComfyUI's <c>MOSSImageLayoutPrompt</c> write: the rest of the prompt as the summary caption, and items labelled object,
/// character or text, with optional palettes. For Ideogram 4 it writes the model's JSON caption instead: the rest of the
/// prompt as its high level description and background, and the boxes as its elements, objects or text with optional
/// palettes. The <see cref="BoxFormat"/> parameter writes the boxes in another format than the model's own, for models
/// SwarmUI doesn't know read boxes.</summary>
public class YabbeExtension : Extension
{
    /// <summary><see cref="BoxFormat"/>'s value for the model's own format.</summary>
    public const string ModelDefault = "default";

    /// <summary>First key of each MOSS item SwarmUI writes into the prompt, until <see cref="WrapLayouts"/> gathers them.</summary>
    const string ItemMarker = "{\"__layout_item__\":";

    /// <summary>First key of each Ideogram element SwarmUI writes into the prompt, until <see cref="WrapLayouts"/> gathers them.</summary>
    const string IdeogramMarker = "{\"__ideogram_item__\":";

    /// <summary>A box marked as a character, which only MOSS Image's layout has.</summary>
    static readonly Regex CharacterMark = new(@"<bbox\[[^\]]*\]:[^>]*\[character\]", RegexOptions.IgnoreCase);

    /// <summary>A box whose description starts with a mark, which only MOSS Image's layout has a place for. Marks come first, so
    /// the first one is enough.</summary>
    static readonly Regex MossMarks = new(@"<bbox\[[^\]]*\]:\s*\[(character\]|object\]|text\s|palette\s)", RegexOptions.IgnoreCase);

    public static T2IParamGroup Group;

    public static T2IRegisteredParam<string> BoxFormat;

    /// <summary>MOSS Image items with centered pixel y1,x1,y2,x2 boxes, marked for <see cref="WrapLayouts"/>.</summary>
    public static T2IBoundingBoxFormat MossLayout = T2IBoundingBoxFormat.Register(new() { ID = "moss-image-layout", Format = (box, prompt, width, height, index) =>
    {
        Marks marks = Marks.Parse(prompt);
        JObject item = new()
        {
            ["__layout_item__"] = 1,
            ["label"] = marks.Label,
            ["caption"] = marks.Caption
        };
        if (marks.Label == "text")
        {
            item["text"] = marks.Text;
        }
        if (marks.Palette.Count > 0)
        {
            item["palette"] = new JArray(marks.Palette);
        }
        item["bbox"] = new JArray(T2IBoundingBoxFormat.ToCenteredPixel(box[1], height, false), T2IBoundingBoxFormat.ToCenteredPixel(box[0], width, false),
            T2IBoundingBoxFormat.ToCenteredPixel(box[3], height, true), T2IBoundingBoxFormat.ToCenteredPixel(box[2], width, true));
        return item;
    }});

    /// <summary>Ideogram 4 elements in its JSON caption's key order, y1,x1,y2,x2 on a 0 to 1000 grid, marked for
    /// <see cref="WrapLayouts"/>. Palettes are its uppercase hex colors, up to 5 an element.</summary>
    public static T2IBoundingBoxFormat IdeogramCaption = T2IBoundingBoxFormat.Register(new() { ID = "ideogram-4-caption", Format = (box, prompt, width, height, index) =>
    {
        Marks marks = Marks.Parse(prompt);
        bool text = marks.Label == "text";
        JObject item = new()
        {
            ["__ideogram_item__"] = 1,
            ["type"] = text ? "text" : "obj",
            ["bbox"] = T2IBoundingBoxFormat.ToYxyx1000(box)
        };
        if (text)
        {
            item["text"] = marks.Text;
        }
        item["desc"] = marks.Caption;
        if (marks.Palette.Count > 5)
        {
            throw new SwarmUserErrorException($"Ideogram takes at most 5 colors a box, not {marks.Palette.Count}, in: {prompt}");
        }
        if (marks.Palette.Count > 0)
        {
            item["color_palette"] = new JArray(marks.Palette.Select(c => c.ToUpperInvariant()));
        }
        return item;
    }});

    /// <summary>What each format is called in the parameter's list.</summary>
    public static Dictionary<string, string> Labels = new()
    {
        ["generic"] = "Generic: x1,y1,x2,y2 as fractions",
        ["ideogram-4"] = "Ideogram 4, SwarmUI's bare elements",
        ["ideogram-4-caption"] = "Ideogram 4 JSON caption",
        ["flux-3"] = "FLUX 3",
        ["fibo-2"] = "Fibo 2",
        ["ming-image"] = "Ming Image",
        ["moss-image"] = "MOSS Image, SwarmUI's bare items",
        ["moss-image-layout"] = "MOSS Image layout prompt"
    };

    /// <summary>Each model compat class's own format, by ID, before <see cref="OnPreLaunch"/> wrapped it. Null for none.</summary>
    static readonly Dictionary<string, T2IBoundingBoxFormat> OwnFormats = [];

    /// <summary>The format <see cref="BoxFormat"/> chose for the workflow being generated on this thread, or null for each
    /// model's own. Set by <see cref="Choose"/> at the start of every workflow; the generator runs on one thread.</summary>
    [ThreadStatic]
    static T2IBoundingBoxFormat Chosen;

    public override void OnPreInit()
    {
        ExtensionName = "Yet Another Bounding Box Extension";
        Description = "YABBE: draw bounding boxes for MOSS Image, Ideogram and other models that read them straight over the Generate tab's image.";
        License = "GPL-3.0";
        ScriptFiles.Add("Assets/yabbe.js");
        StyleSheetFiles.Add("Assets/yabbe.css");
    }

    public override void OnInit()
    {
        T2IModelClassSorter.CompatMossImage.BoundingBoxFormat = MossLayout;
        T2IModelClassSorter.CompatIdeogram4.BoundingBoxFormat = IdeogramCaption;
        Group = new("YABBE", Toggles: false, Open: false, OrderPriority: -2.1, Description: "Yet Another Bounding Box Extension: how the prompt's bounding boxes, its <bbox[...]> tags, are written for the model.");
        BoxFormat = T2IParamTypes.Register<string>(new("YABBE Box Format", "How the prompt's <bbox[...]> boxes are written for the model.\n'Model Default' uses the format SwarmUI has for the model's class, or 'Generic' for a class with none.\nChoose another for a model that reads boxes in a format SwarmUI doesn't know it uses. It needs a model SwarmUI has classed.",
            ModelDefault, IgnoreIf: ModelDefault, Group: Group, OrderPriority: -10,
            GetValues: _ => [$"{ModelDefault}///Model Default", .. T2IBoundingBoxFormat.Formats.Keys.Select(id => $"{id}///{Labels.GetValueOrDefault(id, id)}")]
            ));

        API.RegisterAPICall(YabbeFormats, false, Permissions.FundamentalGenerateTabAccess);
        // Before anything else, so every prompt of this workflow is written in the chosen format.
        WorkflowGenerator.AddStep(Choose, -100);
        // After every stage has encoded its prompts.
        WorkflowGenerator.AddStep(WrapLayouts, 1000);
    }

    /// <summary>Wraps each compat class's format, so that <see cref="Chosen"/> can stand in for it. A class with no format of
    /// its own keeps SwarmUI's generic one. After every extension's <see cref="OnInit"/>, so their classes are wrapped too.</summary>
    public override void OnPreLaunch()
    {
        foreach (T2IModelCompatClass compat in T2IModelClassSorter.CompatClasses.Values)
        {
            T2IBoundingBoxFormat own = compat.BoundingBoxFormat;
            OwnFormats[compat.ID] = own;
            T2IBoundingBoxFormat format = own ?? T2IBoundingBoxFormat.Generic;
            compat.BoundingBoxFormat = new() { ID = format.ID, Format = (box, prompt, width, height, index) => (Chosen ?? format).Format(box, prompt, width, height, index) };
        }
    }

    [API.APIDescription("The bounding box format of each model class that has one, by compat class ID, and what each format is called.",
        "\"formats\": {\"moss-image\": \"moss-image-layout\"},\n\"labels\": {\"moss-image-layout\": \"MOSS Image layout prompt\"}")]
    public static async Task<JObject> YabbeFormats(Session session)
    {
        JObject formats = [];
        foreach ((string compat, T2IBoundingBoxFormat format) in OwnFormats)
        {
            if (format is not null)
            {
                formats[compat] = format.ID;
            }
        }
        JObject labels = [];
        foreach (string id in T2IBoundingBoxFormat.Formats.Keys)
        {
            labels[id] = Labels.GetValueOrDefault(id, id);
        }
        return new() { ["formats"] = formats, ["labels"] = labels };
    }

    /// <summary>The format the boxes of a prompt for this model are written in.</summary>
    static T2IBoundingBoxFormat FormatFor(T2IModel model)
    {
        string compat = model.ModelClass?.CompatClass?.ID;
        return Chosen ?? (compat is null ? null : OwnFormats.GetValueOrDefault(compat)) ?? T2IBoundingBoxFormat.Generic;
    }

    /// <summary>Sets <see cref="Chosen"/> for this workflow, and refuses what a model can't take: a chosen format on a model
    /// SwarmUI hasn't classed, whose boxes always get the generic format, the marks of a format other than MOSS Image's
    /// layout prompt and Ideogram's caption, which would read them as words, and characters on Ideogram, which has none.
    /// Boxes on an Ideogram edit pass: its documented instruction caption has none, but neither Ideogram's pipeline nor
    /// ComfyUI refuses a box caption with references.</summary>
    static void Choose(WorkflowGenerator g)
    {
        Chosen = null;
        string id = g.UserInput.Get(BoxFormat, ModelDefault);
        if (id != ModelDefault && !T2IBoundingBoxFormat.Formats.TryGetValue(id, out Chosen))
        {
            throw new SwarmUserErrorException($"YABBE Box Format '{id}' isn't a box format this SwarmUI knows. Choose another, or 'Model Default'.");
        }
        string prompts = $"{g.UserInput.Get(T2IParamTypes.Prompt, "")}\n{g.UserInput.Get(T2IParamTypes.NegativePrompt, "")}";
        if (!prompts.Contains("<bbox", StringComparison.OrdinalIgnoreCase))
        {
            return;
        }
        bool marks = MossMarks.IsMatch(prompts), character = CharacterMark.IsMatch(prompts);
        foreach (T2IModel model in new[] { g.UserInput.Get(T2IParamTypes.Model), g.UserInput.Get(T2IParamTypes.RefinerModel, null) })
        {
            if (model is null)
            {
                continue;
            }
            if (Chosen is not null && model.ModelClass?.CompatClass is null)
            {
                throw new SwarmUserErrorException($"SwarmUI doesn't know what kind of model {model.Name} is, so a YABBE Box Format can't be applied to it. Set its architecture in the model's metadata, or set the format to 'Model Default'.");
            }
            T2IBoundingBoxFormat format = FormatFor(model);
            string notThis = Chosen is null ? model.ModelClass?.Name ?? model.Name : $"the '{Labels.GetValueOrDefault(Chosen.ID, Chosen.ID)}' YABBE Box Format";
            if (marks && format != MossLayout && format != IdeogramCaption)
            {
                throw new SwarmUserErrorException($"Character boxes, text boxes, box palettes and [object] marks only work with MOSS Image's layout prompt and Ideogram's JSON caption, not {notThis}. Make them plain boxes, or use a MOSS Image or Ideogram model with the format at 'Model Default'.");
            }
            if (character && format == IdeogramCaption)
            {
                throw new SwarmUserErrorException("Ideogram's caption has no character boxes, only objects and text. Make the character an object box.");
            }
        }
    }

    /// <summary>Gathers the MOSS items or Ideogram elements SwarmUI wrote into each encoded prompt into one layout prompt or
    /// caption.</summary>
    static void WrapLayouts(WorkflowGenerator g)
    {
        foreach (JProperty node in g.Workflow.Properties())
        {
            if (node.Value["inputs"] is not JObject inputs)
            {
                continue;
            }
            foreach (JProperty input in inputs.Properties())
            {
                if (input.Value.Type == JTokenType.String && input.Value.Value<string>() is string text)
                {
                    if (text.Contains(ItemMarker))
                    {
                        input.Value = Wrap(text);
                    }
                    else if (text.Contains(IdeogramMarker))
                    {
                        input.Value = WrapIdeogram(text);
                    }
                }
            }
        }
    }

    /// <summary>The items marked with <paramref name="marker"/> in <paramref name="text"/>, without the mark, and the text
    /// around them.</summary>
    static (JArray Items, string Remainder) Items(string text, string marker, string key)
    {
        JArray items = [];
        StringBuilder rest = new();
        int at = 0;
        while (true)
        {
            int start = text.IndexOf(marker, at, StringComparison.Ordinal);
            if (start == -1)
            {
                rest.Append(text[at..]);
                break;
            }
            rest.Append(text[at..start]);
            int end = ObjectEnd(text, start);
            JObject item = JObject.Parse(text[start..end]);
            item.Remove(key);
            items.Add(item);
            at = end;
        }
        return (items, rest.ToString());
    }

    /// <summary>The non-empty lines of <paramref name="text"/>, each with its runs of whitespace made one space.</summary>
    static List<string> Lines(string text) => [.. text.Split('\n').Select(line => Regex.Replace(line, @"\s+", " ").Trim()).Where(line => line.Length > 0)];

    /// <summary>Ideogram's JSON caption for text with marked elements in it: a line of it that starts <c>background:</c> is
    /// the background, its other words the high level description. A prompt that is a JSON caption already, its elements
    /// written as boxes, keeps its own shape: only the marks come out.</summary>
    public static string WrapIdeogram(string text)
    {
        (JArray elements, string rest) = Items(text, IdeogramMarker, "__ideogram_item__");
        if (rest.TrimStart().StartsWith('{'))
        {
            StringBuilder own = new();
            int at = 0, i = 0;
            while (text.IndexOf(IdeogramMarker, at, StringComparison.Ordinal) is int start && start != -1)
            {
                own.Append(text[at..start]).Append(elements[i++].ToString(Formatting.None));
                at = ObjectEnd(text, start);
            }
            return own.Append(text[at..]).ToString();
        }
        List<string> lines = Lines(rest);
        static bool isBackground(string line) => line.StartsWith("background:", StringComparison.OrdinalIgnoreCase);
        string background = string.Join(" ", lines.Where(isBackground).Select(line => line["background:".Length..].Trim()));
        string description = string.Join(" ", lines.Where(line => !isBackground(line)));
        JObject caption = [];
        if (description.Length > 0)
        {
            caption["high_level_description"] = description;
        }
        caption["compositional_deconstruction"] = new JObject()
        {
            ["background"] = background,
            ["elements"] = elements
        };
        return caption.ToString(Formatting.None);
    }

    /// <summary>The layout prompt for text with marked items in it: its other words are the summary caption.</summary>
    public static string Wrap(string text)
    {
        (JArray items, string rest) = Items(text, ItemMarker, "__layout_item__");
        string summary = string.Join("\n", Lines(rest));
        JObject layout = new()
        {
            ["summary"] = new JObject() { ["caption"] = summary },
            ["items"] = items,
            ["bbox_coord_space"] = "abs_centralized",
            ["bbox_format"] = "yxyx"
        };
        return layout.ToString(Formatting.None);
    }

    /// <summary>The index just past the JSON object that starts at <paramref name="start"/>.</summary>
    static int ObjectEnd(string text, int start)
    {
        int depth = 0;
        bool inString = false, escaped = false;
        for (int i = start; i < text.Length; i++)
        {
            char c = text[i];
            if (inString)
            {
                if (escaped)
                {
                    escaped = false;
                }
                else if (c == '\\')
                {
                    escaped = true;
                }
                else if (c == '"')
                {
                    inString = false;
                }
            }
            else if (c == '"')
            {
                inString = true;
            }
            else if (c == '{')
            {
                depth++;
            }
            else if (c == '}' && --depth == 0)
            {
                return i + 1;
            }
        }
        throw new SwarmReadableErrorException("YABBE: a box's item was cut off in the prompt.");
    }

    /// <summary>The index just past the JSON string whose opening quote is at <paramref name="start"/>, or -1.</summary>
    static int StringEnd(string text, int start)
    {
        for (int i = start + 1; i < text.Length; i++)
        {
            if (text[i] == '\\')
            {
                i++;
            }
            else if (text[i] == '"')
            {
                return i + 1;
            }
        }
        return -1;
    }

    /// <summary>The marks a box's description starts with: <c>[character]</c> or <c>[object]</c>, <c>[text "words"]</c>
    /// (a JSON string), and <c>[palette #rrggbb ...]</c>.</summary>
    public class Marks
    {
        public string Label = "object";

        public string Text = "";

        public List<string> Palette = [];

        public string Caption = "";

        public static Marks Parse(string description)
        {
            Marks marks = new();
            string rest = description.TrimStart();
            while (rest.StartsWith('['))
            {
                if (rest.StartsWith("[character]", StringComparison.OrdinalIgnoreCase) || rest.StartsWith("[object]", StringComparison.OrdinalIgnoreCase))
                {
                    int close = rest.IndexOf(']');
                    marks.Label = rest[1..close].ToLowerInvariant();
                    rest = rest[(close + 1)..];
                }
                else if (rest.StartsWith("[text ", StringComparison.OrdinalIgnoreCase))
                {
                    rest = rest[6..].TrimStart();
                    int quoteEnd = rest.StartsWith('"') ? StringEnd(rest, 0) : -1;
                    if (quoteEnd == -1)
                    {
                        throw new SwarmUserErrorException($"A text box's words must be in double quotes, as [text \"OPEN\"], in: {description}");
                    }
                    string words = JToken.Parse(rest[..quoteEnd]).Value<string>();
                    rest = rest[quoteEnd..].TrimStart();
                    if (!rest.StartsWith(']'))
                    {
                        throw new SwarmUserErrorException($"A text box's [text \"...\"] mark isn't closed, in: {description}");
                    }
                    if (string.IsNullOrEmpty(words))
                    {
                        throw new SwarmUserErrorException($"A text box needs the words to write, in: {description}");
                    }
                    marks.Label = "text";
                    marks.Text = words;
                    rest = rest[1..];
                }
                else if (rest.StartsWith("[palette ", StringComparison.OrdinalIgnoreCase))
                {
                    int close = rest.IndexOf(']');
                    if (close == -1)
                    {
                        throw new SwarmUserErrorException($"A box's [palette ...] mark isn't closed, in: {description}");
                    }
                    foreach (string color in rest[9..close].Split(' ', StringSplitOptions.RemoveEmptyEntries))
                    {
                        if (!Regex.IsMatch(color, "^#[0-9a-fA-F]{6}$"))
                        {
                            throw new SwarmUserErrorException($"A box's palette colors must be like #c0392b, not '{color}', in: {description}");
                        }
                        marks.Palette.Add(color.ToLowerInvariant());
                    }
                    rest = rest[(close + 1)..];
                }
                else
                {
                    break;
                }
                rest = rest.TrimStart();
            }
            marks.Caption = rest.Trim();
            return marks;
        }
    }
}
