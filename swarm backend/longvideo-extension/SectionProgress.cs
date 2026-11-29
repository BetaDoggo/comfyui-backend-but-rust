using System.Text;
using FreneticUtilities.FreneticExtensions;
using Newtonsoft.Json.Linq;
using SwarmUI.Utils;

namespace KreaRust.LongVideo;

/// <summary>Tells the page what a section's run is doing, from SwarmUI's status and the backend's websocket messages. Stages belong
/// to groups, which follow each other: prepare, load, encode, sample, decode, save.</summary>
public class SectionProgress(bool isVideo, Action<JObject> output)
{
    /// <summary>The backend's running prompt. Only messages of its own count.</summary>
    string PromptId;

    /// <summary>The class of the node being run, or null where the server doesn't say (before comfy_rust_stage).</summary>
    string NodeClass;

    /// <summary>Whether a step has been sampled.</summary>
    bool Sampled;

    string Last;

    /// <summary>Sends a stage, with how much of it is done where that is counted.</summary>
    public void Report(string group, string text, long value = 0, long max = 0)
    {
        JObject stage = new() { ["group"] = group, ["text"] = text, ["value"] = value, ["max"] = max };
        string key = stage.ToString(Newtonsoft.Json.Formatting.None);
        if (key == Last)
        {
            return;
        }
        Last = key;
        output(new JObject() { ["stage"] = stage });
    }

    /// <summary>SwarmUI's status, which counts only until the backend starts.</summary>
    public void Status(JObject status)
    {
        if (PromptId is not null)
        {
            return;
        }
        if (status.Value<int>("loading_models") > 0)
        {
            Report("prepare", "SwarmUI is loading the model");
        }
        else if (status.Value<int>("waiting_backends") > 0)
        {
            Report("prepare", "Waiting for a backend");
        }
    }

    /// <summary>A websocket frame from the backend. Never throws: it runs inside the generation.</summary>
    public void Frame(byte[] data)
    {
        try
        {
            if (data.AsSpan().StartsWith("{\"type\":"u8))
            {
                JObject message = JObject.Parse(Encoding.UTF8.GetString(data));
                if (message["data"] is JObject content)
                {
                    Message($"{message["type"]}", content);
                }
            }
        }
        catch (Exception ex)
        {
            Logs.Verbose($"Long Video: couldn't read the backend's progress: {ex.Message}");
        }
    }

    /// <summary>The engine's stages (<c>comfy_rust_stage</c>). Others aren't shown.</summary>
    static readonly Dictionary<string, (string Group, string Text)> Stages = new()
    {
        ["load_model"] = ("load", "Loading the video model"),
        ["load_text_encoder"] = ("load", "Loading the text encoder"),
        ["apply_loras"] = ("load", "Applying LoRAs"),
        ["encode_prompt"] = ("encode", "Encoding the prompt"),
        ["encode_pictures"] = ("encode", "Encoding the reference pictures"),
        ["encode_video"] = ("encode", "Encoding the overlap video"),
        ["encode_audio"] = ("encode", "Encoding the overlap's sound"),
        ["place_model"] = ("encode", "Moving the video model to the GPU"),
        ["sample"] = ("sample", "Sampling"),
        ["decode_video"] = ("decode", "Decoding the video")
    };

    void Message(string type, JObject data)
    {
        string prompt = $"{data["prompt_id"]}";
        if (type == "execution_start")
        {
            PromptId = prompt;
            NodeClass = null;
            Report("prepare", "Starting");
        }
        if (PromptId is null || prompt != PromptId)
        {
            return;
        }
        switch (type)
        {
            case "executing":
                NodeClass = data.Value<string>("class_type");
                if ($"{data["node"]}" != "")
                {
                    Node();
                }
                break;
            case "comfy_rust_stage":
                if (Stages.TryGetValue($"{data["stage"]}", out (string Group, string Text) stage))
                {
                    string text = isVideo ? stage.Text : stage.Text.Replace("video", "image");
                    Report(stage.Group, text, data.Value<long>("value"), data.Value<long>("max"));
                }
                break;
            case "progress":
                Steps(data.Value<long>("value"), data.Value<long>("max"));
                break;
        }
    }

    string Decoding => isVideo ? "Decoding the video" : "Decoding the picture";

    static bool IsSampler(string node) => node is not null && node.Contains("KSampler") || node == "SamplerCustomAdvanced";

    /// <summary>A node starts. Those that take no time say nothing.</summary>
    void Node()
    {
        switch (NodeClass)
        {
            case "SwarmMiniMaxH3CollectReferences":
                Report("prepare", "Reading the references");
                break;
            case "SwarmMiniMaxH3AddKeyframes":
                Report("prepare", "Encoding the first frame");
                break;
            case "VAEDecode" or "VAEDecodeTiled" or "DWD Decode":
                Report("decode", Decoding);
                break;
            case "VAEDecodeAudio" or "VAEDecodeAudioTiled":
                Report("decode", "Decoding the sound");
                break;
            case "SwarmSaveAnimationWS":
                Report("save", "Making the video file");
                break;
            case "SwarmSaveImageWS":
                Report("save", "Making the picture file");
                break;
            case null: // an older server: only the steps tell where it is
                Report(Sampled ? "decode" : "load", Sampled ? Decoding : "Loading and encoding");
                break;
            case string sampler when IsSampler(sampler) && sampler != "KSamplerSelect":
                // the engine says more on MiniMax H3
                Report("load", "Loading the model and encoding the prompt");
                break;
        }
    }

    /// <summary>The running node's count. Maxima of 12345 to 12347 announce an output.</summary>
    void Steps(long value, long max)
    {
        if (max is >= 12345 and <= 12347)
        {
            Report("save", "Receiving the file");
        }
        else if (NodeClass is not null && NodeClass.StartsWith("VAEDecode"))
        {
            Report("decode", Decoding, value, max);
        }
        else if (NodeClass is null || IsSampler(NodeClass))
        {
            Sampled = true;
            Report("sample", "Sampling", value, max);
        }
    }
}
