using System.Net.Http;
using Microsoft.AspNetCore.Http;
using Newtonsoft.Json.Linq;
using SwarmUI.Accounts;
using SwarmUI.Backends;
using SwarmUI.Builtin_ComfyUIBackend;
using SwarmUI.Core;
using SwarmUI.Utils;
using SwarmUI.WebAPI;

namespace KreaRust.PromptExpand;

/// <summary>A button by the prompt box that rewrites the prompt in more detail, and a tab to chat in, with a text encoder of the
/// comfy-rust backend as the language model. The page does the rest; this passes its calls on to the backend's <c>/v1</c>
/// endpoints.</summary>
public class PromptExpandExtension : Extension
{
    public static PermInfo PermExpand = Permissions.Register(new("prompt_expand", "Expand Prompts", "Allows rewriting prompts and chatting with the comfy-rust backend's text models.", PermissionDefault.USER, Permissions.GroupUser, PermSafetyLevel.SAFE));

    /// <summary>A reply waits for the running generation, which may be a long video.</summary>
    static readonly HttpClient Client = NetworkBackendUtils.MakeHttpClient(60);

    public override void OnPreInit()
    {
        ExtensionName = "Expand Prompt";
        Description = "Rewrites the prompt in more detail, and chats, with a Qwen text encoder on the comfy-rust backend.";
        License = "GPL-3.0";
        ScriptFiles.Add("Assets/promptexpand.js");
        ScriptFiles.Add("Assets/textchat.js");
        StyleSheetFiles.Add("Assets/promptexpand.css");
    }

    public override void OnInit()
    {
        API.RegisterAPICall(PromptExpandModels, false, PermExpand);
        API.RegisterAPICall(PromptExpandWrite, true, PermExpand);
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
    static async Task<JObject> Call(string path, JObject body, HttpContext context)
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
            // a page that stops waiting stops the model
            using HttpResponseMessage response = await Client.SendAsync(request, context.RequestAborted);
            string raw = await response.Content.ReadAsStringAsync(context.RequestAborted);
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
            return new() { ["error"] = context.RequestAborted.IsCancellationRequested ? "Stopped." : "comfy-rust took too long to answer." };
        }
        catch (HttpRequestException ex)
        {
            return new() { ["error"] = $"Couldn't reach comfy-rust: {ex.Message}" };
        }
    }

    [API.APIDescription("The text models of the comfy-rust backend, and those of them that can think before they reply.", "\"models\": [\"qwen3vl_4b.safetensors\"], \"thinking\": []")]
    public static async Task<JObject> PromptExpandModels(HttpContext context)
    {
        JObject result = await Call("/v1/models", null, context);
        if (result.ContainsKey("error"))
        {
            return result;
        }
        JArray models = result["data"] as JArray ?? [];
        return new()
        {
            ["models"] = new JArray(models.Select(m => $"{m["id"]}")),
            ["thinking"] = new JArray(models.Where(m => m.Value<bool?>("thinking") == true).Select(m => $"{m["id"]}"))
        };
    }

    [API.APIDescription("Has a text model of the comfy-rust backend reply. Takes what the backend's /v1/chat/completions does, which refuses what it doesn't know.", "\"text\": \"...\", \"cut_off\": false, \"prompt_tokens\": 20, \"tokens\": 120")]
    public static async Task<JObject> PromptExpandWrite(HttpContext context, JObject request)
    {
        JObject result = await Call("/v1/chat/completions", request, context);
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
