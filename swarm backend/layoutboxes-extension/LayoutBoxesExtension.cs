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

namespace KreaRust.LayoutBoxes;

/// <summary>Draws bounding boxes over the Generate tab's image. The page writes them into the prompt as SwarmUI's own
/// <c>&lt;bbox[x1,y1,x2,y2]:description&gt;</c> tags, which SwarmUI turns into each model's JSON elements. For MOSS Image this
/// replaces SwarmUI's bare elements with the model's own layout prompt, the one MOSS-Image's <c>compile_prompt.py</c> and
/// ComfyUI's <c>MOSSImageLayoutPrompt</c> write: the rest of the prompt as the summary caption, and items labelled object,
/// character or text, with optional palettes.</summary>
public class LayoutBoxesExtension : Extension
{
    /// <summary>First key of each MOSS item SwarmUI writes into the prompt, until <see cref="WrapLayouts"/> gathers them.</summary>
    const string ItemMarker = "{\"__layout_item__\":";

    /// <summary>Leading marks a box's description may have, which only MOSS Image's layout has a place for.</summary>
    static readonly Regex MossMarks = new(@"<bbox\[[^\]]*\]:\s*\[(character|text\s|palette\s)", RegexOptions.IgnoreCase);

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

    public override void OnPreInit()
    {
        ExtensionName = "Layout Boxes";
        Description = "Draw bounding boxes for MOSS Image and other layout-prompt models straight over the Generate tab's image.";
        License = "GPL-3.0";
        ScriptFiles.Add("Assets/layoutboxes.js");
        StyleSheetFiles.Add("Assets/layoutboxes.css");
    }

    public override void OnInit()
    {
        T2IModelClassSorter.CompatMossImage.BoundingBoxFormat = MossLayout;
        API.RegisterAPICall(LayoutBoxesFormats, false, Permissions.FundamentalGenerateTabAccess);
        // before anything is encoded
        WorkflowGenerator.AddStep(RefuseMarks, -14.5);
        // after every stage has encoded its prompts
        WorkflowGenerator.AddStep(WrapLayouts, 1000);
    }

    [API.APIDescription("The bounding box format of each model class that has one, by compat class ID.", "\"formats\": {\"moss-image\": \"moss-image-layout\"}")]
    public static async Task<JObject> LayoutBoxesFormats(Session session)
    {
        JObject formats = [];
        foreach (T2IModelCompatClass compat in T2IModelClassSorter.CompatClasses.Values)
        {
            if (compat.BoundingBoxFormat is not null)
            {
                formats[compat.ID] = compat.BoundingBoxFormat.ID;
            }
        }
        return new() { ["formats"] = formats };
    }

    /// <summary>Labels, text and palettes are MOSS Image's alone. Another model would read the marks as words, so they're refused.</summary>
    static void RefuseMarks(WorkflowGenerator g)
    {
        string prompts = $"{g.UserInput.Get(T2IParamTypes.Prompt, "")}\n{g.UserInput.Get(T2IParamTypes.NegativePrompt, "")}";
        if (!MossMarks.IsMatch(prompts))
        {
            return;
        }
        foreach (T2IModel model in new[] { g.UserInput.Get(T2IParamTypes.Model), g.UserInput.Get(T2IParamTypes.RefinerModel, null) })
        {
            if (model is not null && model.ModelClass?.CompatClass?.BoundingBoxFormat != MossLayout)
            {
                throw new SwarmUserErrorException($"Character boxes, text boxes and box palettes only work with MOSS Image, not {model.ModelClass?.Name ?? model.Name}. Make them plain object boxes, or switch to a MOSS Image model.");
            }
        }
    }

    /// <summary>Gathers the MOSS items SwarmUI wrote into each encoded prompt into one layout prompt.</summary>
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
                if (input.Value.Type == JTokenType.String && input.Value.Value<string>() is string text && text.Contains(ItemMarker))
                {
                    input.Value = Wrap(text);
                }
            }
        }
    }

    /// <summary>The layout prompt for text with marked items in it: its other words are the summary caption.</summary>
    public static string Wrap(string text)
    {
        JArray items = [];
        StringBuilder caption = new();
        int at = 0;
        while (true)
        {
            int start = text.IndexOf(ItemMarker, at, StringComparison.Ordinal);
            if (start == -1)
            {
                caption.Append(text[at..]);
                break;
            }
            caption.Append(text[at..start]);
            int end = ObjectEnd(text, start);
            JObject item = JObject.Parse(text[start..end]);
            item.Remove("__layout_item__");
            items.Add(item);
            at = end;
        }
        string summary = string.Join("\n", caption.ToString().Split('\n').Select(line => Regex.Replace(line, @"\s+", " ").Trim()).Where(line => line.Length > 0));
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
        throw new SwarmReadableErrorException("Layout Boxes: a MOSS Image item was cut off in the prompt.");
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
