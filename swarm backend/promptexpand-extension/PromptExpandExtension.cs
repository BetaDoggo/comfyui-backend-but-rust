using System.Net.Http;
using System.Text;
using System.Text.RegularExpressions;
using Microsoft.AspNetCore.Http;
using Newtonsoft.Json.Linq;
using SwarmUI.Accounts;
using SwarmUI.Backends;
using SwarmUI.Builtin_ComfyUIBackend;
using SwarmUI.Core;
using SwarmUI.Text2Image;
using SwarmUI.Utils;
using SwarmUI.WebAPI;

namespace KreaRust.PromptExpand;

/// <summary>A button by the prompt box that rewrites the prompt in more detail, and a tab to chat in, with a text encoder of the
/// comfy-rust backend as the language model, or with TIPO, which expands booru tags. The page does the rest; this passes its
/// calls on to the backend's <c>/v1</c> and <c>/tipo</c> endpoints. With <see cref="AutoExpand"/> on, this expands each
/// image's prompt itself, before the image is made, with the settings the page sends in <see cref="ExpandSettings"/>.</summary>
public class PromptExpandExtension : Extension
{
    public static PermInfo PermExpand = Permissions.Register(new("prompt_expand", "Expand Prompts", "Allows rewriting prompts and chatting with the comfy-rust backend's text models.", PermissionDefault.USER, Permissions.GroupUser, PermSafetyLevel.SAFE));

    /// <summary>A reply waits for the running generation, which may be a long video.</summary>
    static readonly HttpClient Client = NetworkBackendUtils.MakeHttpClient(60);

    public static T2IParamGroup Group;

    /// <summary>Expands every image's prompt, each with the image's seed.</summary>
    public static T2IRegisteredParam<bool> AutoExpand;

    /// <summary>The cog's settings, as JSON, which the page fills in for <see cref="AutoExpand"/>: "model" (empty for the first
    /// one), "instruction", "thinking", "tipo_caption", "tipo_new_only", "tipo_ignore_at" and "tipo_length".</summary>
    public static T2IRegisteredParam<string> ExpandSettings;

    public override void OnPreInit()
    {
        ExtensionName = "Expand Prompt";
        Description = "Rewrites the prompt in more detail, and chats, with a Qwen text encoder on the comfy-rust backend, or expands its tags with TIPO.";
        License = "GPL-3.0";
        ScriptFiles.Add("Assets/promptexpand.js");
        ScriptFiles.Add("Assets/textchat.js");
        StyleSheetFiles.Add("Assets/promptexpand.css");
    }

    public override void OnInit()
    {
        API.RegisterAPICall(PromptExpandModels, false, PermExpand);
        API.RegisterAPICall(PromptExpandWrite, true, PermExpand);
        API.RegisterAPICall(PromptExpandTipo, true, PermExpand);
        Group = new("Expand Prompt", Toggles: false, Open: false, OrderPriority: 8, Description: "Expands the prompt of every image with the model of the Expand Prompt button, on the comfy-rust backend.");
        AutoExpand = T2IParamTypes.Register<bool>(new("Auto Expand Prompt", "Expands the prompt of every image before it is made, with the model and settings chosen in the cog by the Expand Prompt button."
            + "\nThe seed picks the expansion: each image of a batch gets its own, and the same seed gives the same one again."
            + "\nThe image's metadata has the expanded prompt, and the prompt as written as its original, which reusing the image's parameters brings back."
            + "\nOnly the text before the first <segment>, <region> or other section tag is expanded.",
            "false", IgnoreIf: "false", Group: Group, Permission: PermExpand, DoNotPreview: true, OrderPriority: 0));
        ExpandSettings = T2IParamTypes.Register<string>(new("Expand Prompt Settings", "The Expand Prompt cog's settings, for Auto Expand Prompt, as JSON. The Generate tab fills it in.",
            "", IgnoreIf: "", VisibleNormally: false, HideFromMetadata: true, Permission: PermExpand, DoNotPreview: true));
        T2IEngine.PreGenerateEvent += ExpandBeforeGenerating;
    }

    /// <summary>The instruction the page sends when the cog has none, for calls that send no settings. The same as the page's.</summary>
    const string DefaultInstruction = "You write prompts for a text-to-image model. Rewrite the user's idea as one detailed prompt. Keep every subject, action, "
        + "style, color, count and piece of text the user gave, in the meaning they gave it, and invent no new main subjects. Where the idea is vague, add concrete "
        + "visual detail: composition and viewpoint, setting, lighting, colors, materials, textures, mood and, if none is given, a fitting visual style. Write plain "
        + "descriptive sentences in one paragraph of 60 to 150 words. Answer with the prompt alone: no title, no quotes around it, no explanation.";

    /// <summary>The first tag left in a prompt once SwarmUI has read it: a section, such as &lt;segment:...&gt;, or &lt;bbox&gt;.</summary>
    static readonly Regex FirstTag = new(@"<[a-zA-Z]+[\[:>]", RegexOptions.Compiled);

    /// <summary>The embeddings SwarmUI has read from a prompt's &lt;embed:...&gt; tags.</summary>
    static readonly Regex Embed = new("\0swarmembed:.*?\0end", RegexOptions.Compiled | RegexOptions.Singleline);

    /// <summary>The start of a tag that starts with @, such as <c>@artist</c> or <c>(@artist:1.2)</c>.</summary>
    static readonly Regex AtTag = new(@"^\(*@", RegexOptions.Compiled);

    /// <summary>For TIPO's "Ignore @ tags": takes the tags that start with @ out of the text. Each starts after a space or comma,
    /// or at the start of a line, and runs to the next comma or line end, so <c>girl reading @artist name, scenery</c> keeps
    /// <c>@artist name</c>. Returns them, in order, and the text left, its comma lists tidied. Wildcards are filled in by then,
    /// so those that picked @ tags are among them. As the page's.</summary>
    static (List<string>, string) TakeAtTags(string text)
    {
        List<string> kept = [];
        StringBuilder left = new();
        int at = 0;
        while (at < text.Length)
        {
            if (!((at == 0 || char.IsWhiteSpace(text[at - 1]) || text[at - 1] == ',') && AtTag.IsMatch(text[at..])))
            {
                left.Append(text[at++]);
                continue;
            }
            int end = at;
            while (end < text.Length && text[end] != ',' && text[end] != '\n')
            {
                end++;
            }
            kept.Add(text[at..end].Trim());
            at = end;
        }
        IEnumerable<string> lines = left.ToString().Split('\n').Select(line => string.Join(", ", line.Split(',').Select(p => p.Trim()).Where(p => p.Length > 0)));
        return (kept, string.Join("\n", lines.Where(line => line.Length > 0)));
    }

    /// <summary>With <see cref="AutoExpand"/> on, replaces the image's prompt with the model's expansion of it, made with the image's
    /// seed. Runs on each image's own copy of the input, after SwarmUI has read the prompt's tags, wildcards included, so only
    /// words are left before the first section. Refuses the image if anything fails.</summary>
    static void ExpandBeforeGenerating(T2IEngine.PreGenerationEventParams e)
    {
        T2IParamInput input = e.UserInput;
        // a redirected image comes back here with its prompt already expanded
        if (!input.Get(AutoExpand, false) || input.ExtraMeta.ContainsKey("prompt_expand_model"))
        {
            return;
        }
        string prompt = input.Get(T2IParamTypes.Prompt) ?? "";
        Match first = FirstTag.Match(prompt);
        string text = first.Success ? prompt[..first.Index] : prompt, rest = first.Success ? prompt[first.Index..] : "";
        List<string> embeds = [];
        text = Embed.Replace(text, m => { embeds.Add(m.Value); return " "; }).Trim();
        if (text.Length == 0)
        {
            throw new SwarmReadableErrorException("Auto Expand Prompt is on, but the prompt has no words to expand before its first tag.");
        }
        JObject settings;
        try
        {
            string raw = input.Get(ExpandSettings, "");
            settings = raw.Length == 0 ? [] : JObject.Parse(raw);
        }
        catch (Newtonsoft.Json.JsonException ex)
        {
            throw new SwarmReadableErrorException($"Expand Prompt Settings isn't valid JSON: {ex.Message}");
        }
        (string model, string expanded) = Expand(text, settings, input).GetAwaiter().GetResult();
        if (!input.ExtraMeta.ContainsKey("original_prompt"))
        {
            input.ExtraMeta["original_prompt"] = prompt;
        }
        input.ExtraMeta["prompt_expand_model"] = model;
        input.InternalSet.ValuesInput["prompt"] = string.Join(" ", ((List<string>)[expanded, .. embeds, rest]).Where(p => p.Length > 0));
        Logs.Debug($"Expand Prompt: expanded an image's prompt with {model}");
    }

    /// <summary>The model the settings name, or the first there is, and its expansion of the text, with the image's seed.</summary>
    static async Task<(string, string)> Expand(string text, JObject settings, T2IParamInput input)
    {
        CancellationToken stop = input.InterruptToken;
        JObject models = await Call("/v1/models", null, stop);
        if (models.ContainsKey("error"))
        {
            throw new SwarmReadableErrorException($"Auto Expand Prompt: {models["error"]}");
        }
        JArray chat = models["data"] as JArray ?? [];
        JObject tipoList = await Call("/tipo", null, stop);
        List<string> tipo = [.. (tipoList["models"] as JArray ?? []).Select(m => $"{m}")];
        List<string> all = [.. chat.Select(m => $"{m["id"]}"), .. tipo];
        if (all.Count == 0)
        {
            throw new SwarmReadableErrorException("Auto Expand Prompt: comfy-rust found no text encoder that can write text, and no TIPO model, in the text encoder folder.");
        }
        string saved = settings.Value<string>("model") ?? "";
        string model = all.Contains(saved) ? saved : all[0];
        long seed = input.Get(T2IParamTypes.Seed, -1);
        JObject request = new() { ["model"] = model };
        if (seed >= 0)
        {
            request["seed"] = seed;
        }
        if (tipo.Contains(model))
        {
            List<string> kept = [];
            if (settings.Value<bool?>("tipo_ignore_at") == true)
            {
                (kept, text) = TakeAtTags(text);
            }
            request["prompt"] = text;
            request["caption"] = settings.Value<bool?>("tipo_caption") ?? false;
            request["length"] = settings.Value<string>("tipo_length") ?? "long";
            int width = input.GetImageWidth(), height = input.GetImageHeight();
            if (width > 0 && height > 0)
            {
                request["aspect_ratio"] = (double)width / height;
            }
            JObject reply = await Call("/tipo", request, stop);
            if (reply.ContainsKey("error"))
            {
                throw new SwarmReadableErrorException($"Auto Expand Prompt: {reply["error"]}");
            }
            if ($"{reply["finish_reason"]}" == "length")
            {
                throw new SwarmReadableErrorException("Auto Expand Prompt: TIPO's reply was cut off at its longest length. Try again, or choose a shorter length in the cog.");
            }
            List<string> tags = [.. (reply["tags"] as JArray ?? []).Select(t => $"{t}")];
            string caption = $"{reply["caption"]}".Trim();
            if (settings.Value<bool?>("tipo_new_only") != true)
            {
                // the kept tags go in front of the first line, of tags
                string full = $"{reply["text"]}".Trim();
                int cut = full.IndexOf("\n\n");
                string line = cut < 0 ? full : full[..cut], after = cut < 0 ? "" : full[cut..];
                return (model, string.Join(", ", ((List<string>)[.. kept, line]).Where(p => p.Length > 0)) + after);
            }
            if (tags.Count == 0 && caption.Length == 0)
            {
                throw new SwarmReadableErrorException("Auto Expand Prompt: TIPO added nothing to the prompt. Try again, or keep the prompt's own tags in the cog.");
            }
            // the new tags and the caption alone, joined as the server joins them in "text"
            List<string> added = [string.Join(", ", [.. kept, .. tags]), caption];
            return (model, string.Join("\n\n", added.Where(p => p.Length > 0)));
        }
        string instruction = settings.Value<string>("instruction");
        request["messages"] = new JArray(new JObject() { ["role"] = "system", ["content"] = string.IsNullOrWhiteSpace(instruction) ? DefaultInstruction : instruction },
            new JObject() { ["role"] = "user", ["content"] = text });
        bool thinks = chat.Any(m => $"{m["id"]}" == model && m.Value<bool?>("thinking") == true);
        if (thinks && settings.Value<bool?>("thinking") == true)
        {
            request["chat_template_kwargs"] = new JObject() { ["enable_thinking"] = true };
        }
        JObject result = await Call("/v1/chat/completions", request, stop);
        if (result.ContainsKey("error"))
        {
            throw new SwarmReadableErrorException($"Auto Expand Prompt: {result["error"]}");
        }
        JToken choice = result["choices"]?.FirstOrDefault();
        string expanded = $"{choice?["message"]?["content"]}".Trim();
        if ($"{choice?["finish_reason"]}" == "length")
        {
            throw new SwarmReadableErrorException("Auto Expand Prompt: the model's reply was cut off at its longest length. Try again, ask for less in the cog's instruction, or turn off thinking.");
        }
        if (expanded.Length == 0)
        {
            throw new SwarmReadableErrorException("Auto Expand Prompt: the model wrote nothing.");
        }
        return (model, expanded);
    }

    /// <summary>The address of a running comfy-rust backend: the self-starting type, or any ComfyUI API address whose server
    /// says it is comfy-server. Null if there is none.</summary>
    static async Task<string> FindServer()
    {
        List<ComfyUIAPIAbstractBackend> backends = [.. Program.Backends.RunningBackendsOfType<ComfyUIAPIAbstractBackend>()];
        foreach (ComfyUIAPIAbstractBackend backend in backends)
        {
            if (backend.HandlerTypeData.ID == "comfy_rust_selfstart")
            {
                return backend.APIAddress;
            }
        }
        foreach (ComfyUIAPIAbstractBackend backend in backends)
        {
            try
            {
                using CancellationTokenSource timeout = Utilities.TimedCancel(TimeSpan.FromSeconds(5));
                string raw = await Client.GetStringAsync($"{backend.APIAddress}/system_stats", timeout.Token);
                if ($"{JObject.Parse(raw)["system"]?["comfyui_version"]}".StartsWith("comfy-server"))
                {
                    return backend.APIAddress;
                }
            }
            catch (Exception ex)
            {
                Logs.Debug($"Expand Prompt: no system_stats from {backend.APIAddress}: {ex.Message}");
            }
        }
        return null;
    }

    /// <summary>Calls the server: a GET without a body. The result has an "error" if it failed.</summary>
    static async Task<JObject> Call(string path, JObject body, CancellationToken stop)
    {
        string address = await FindServer();
        if (address is null)
        {
            return new() { ["error"] = "No comfy-rust backend is running. Expand Prompt only works on one: add it under Server > Backends, or wait for it to start." };
        }
        try
        {
            using HttpRequestMessage request = new(body is null ? HttpMethod.Get : HttpMethod.Post, $"{address}{path}");
            if (body is not null)
            {
                request.Content = Utilities.JSONContent(body);
            }
            // a page that stops waiting, or an interrupted image, stops the model
            using HttpResponseMessage response = await Client.SendAsync(request, stop);
            string raw = await response.Content.ReadAsStringAsync(stop);
            JObject result = null;
            try
            {
                result = JObject.Parse(raw);
            }
            catch (Newtonsoft.Json.JsonException)
            {
                // reported below
            }
            if (response.IsSuccessStatusCode && result is not null)
            {
                return result;
            }
            if (result?["error"] is JObject error)
            {
                return new() { ["error"] = $"{error["message"]}" };
            }
            return new() { ["error"] = $"comfy-rust answered {(int)response.StatusCode} without saying why. It may be an older build, without text generation." };
        }
        catch (OperationCanceledException)
        {
            return new() { ["error"] = stop.IsCancellationRequested ? "Stopped." : "comfy-rust took too long to answer." };
        }
        catch (HttpRequestException ex)
        {
            return new() { ["error"] = $"Couldn't reach comfy-rust: {ex.Message}" };
        }
    }

    [API.APIDescription("The text models of the comfy-rust backend, those of them that can think before they reply, and its TIPO models, which only expand tags.", "\"models\": [\"qwen3vl_4b.safetensors\"], \"thinking\": [], \"tipo\": [\"TIPO-v2.1-1B-A200M/model.safetensors\"]")]
    public static async Task<JObject> PromptExpandModels(HttpContext context)
    {
        JObject result = await Call("/v1/models", null, context.RequestAborted);
        if (result.ContainsKey("error"))
        {
            return result;
        }
        JArray models = result["data"] as JArray ?? [];
        // TIPO's files are listed apart, as they aren't chat models; a comfy-rust from before TIPO has no list of them
        JObject tipo = await Call("/tipo", null, context.RequestAborted);
        return new()
        {
            ["models"] = new JArray(models.Select(m => $"{m["id"]}")),
            ["thinking"] = new JArray(models.Where(m => m.Value<bool?>("thinking") == true).Select(m => $"{m["id"]}")),
            ["tipo"] = tipo["models"] as JArray ?? []
        };
    }

    [API.APIDescription("Has a TIPO model of the comfy-rust backend expand a prompt's tags, and write a caption if asked. Takes what the backend's /tipo does, which refuses what it doesn't know.", "\"text\": \"...\", \"tags\": [], \"caption\": \"\", \"cut_off\": false, \"prompt_tokens\": 20, \"tokens\": 120")]
    public static async Task<JObject> PromptExpandTipo(HttpContext context, JObject request)
    {
        JObject result = await Call("/tipo", request, context.RequestAborted);
        if (result.ContainsKey("error"))
        {
            return result;
        }
        return new()
        {
            ["text"] = result["text"],
            ["tags"] = result["tags"],
            ["caption"] = result["caption"],
            ["cut_off"] = $"{result["finish_reason"]}" == "length",
            ["prompt_tokens"] = result["usage"]?["prompt_tokens"],
            ["tokens"] = result["usage"]?["completion_tokens"]
        };
    }

    [API.APIDescription("Has a text model of the comfy-rust backend reply. Takes what the backend's /v1/chat/completions does, which refuses what it doesn't know.", "\"text\": \"...\", \"cut_off\": false, \"prompt_tokens\": 20, \"tokens\": 120")]
    public static async Task<JObject> PromptExpandWrite(HttpContext context, JObject request)
    {
        JObject result = await Call("/v1/chat/completions", request, context.RequestAborted);
        if (result.ContainsKey("error"))
        {
            return result;
        }
        JToken choice = result["choices"]?.FirstOrDefault();
        string text = $"{choice?["message"]?["content"]}".Trim();
        bool cutOff = $"{choice?["finish_reason"]}" == "length";
        if (text.Length == 0 && cutOff)
        {
            return new() { ["error"] = "The model was still thinking at the longest reply's length, so there is no reply. Try again, or turn off thinking." };
        }
        if (text.Length == 0)
        {
            return new() { ["error"] = "The model wrote nothing. Try again." };
        }
        return new()
        {
            ["text"] = text,
            ["cut_off"] = cutOff,
            ["prompt_tokens"] = result["usage"]?["prompt_tokens"],
            ["tokens"] = result["usage"]?["completion_tokens"]
        };
    }
}
