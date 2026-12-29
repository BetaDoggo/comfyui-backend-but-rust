using System.Collections.Concurrent;
using System.IO;
using System.Net.WebSockets;
using System.Text;
using System.Text.RegularExpressions;
using FreneticUtilities.FreneticExtensions;
using Microsoft.AspNetCore.Builder;
using Microsoft.AspNetCore.Http;
using Newtonsoft.Json.Linq;
using SwarmUI.Accounts;
using SwarmUI.Backends;
using SwarmUI.Builtin_ComfyUIBackend;
using SwarmUI.Core;
using SwarmUI.Media;
using SwarmUI.Text2Image;
using SwarmUI.Utils;
using SwarmUI.WebAPI;

namespace KreaRust.LongVideo;

/// <summary>A tab that makes a long video as a row of sections. Each section is a MiniMax H3 clip with the end of the section
/// before it as a reference video, run through SwarmUI's own generation on a comfy-rust backend. Projects live in the page;
/// the server runs sections, cuts the references and joins the clips.</summary>
public class LongVideoExtension : Extension
{
    public static PermInfo PermGenerate = Permissions.Register(new("long_video_generate", "Long Video Generate", "Allows generating and joining sections in the Long Video tab.", PermissionDefault.USER, Permissions.GroupUser, PermSafetyLevel.SAFE));

    /// <summary>The picture a section's first frame is pinned to ("Start from the last frame").</summary>
    public static T2IRegisteredParam<Image> StartFrame;

    /// <summary>The sound of the overlap, which goes with it ("Pass the sound from the previous section").</summary>
    public static T2IRegisteredParam<AudioFile> OverlapSound;

    /// <summary>Marks a generation as a section, so that only comfy-rust backends take it.</summary>
    public const string MetaKey = "long_video_section";

    /// <summary>The IDs of the backends that last answered as comfy-rust.</summary>
    static readonly ConcurrentDictionary<int, bool> NativeBackends = [];

    public override void OnPreInit()
    {
        ExtensionName = "Long Video";
        Description = "Long videos made of sections, each continuing the one before it, in their own tab. Uses MiniMax H3 on the comfy-rust backend.";
        License = "GPL-3.0";
        ScriptFiles.Add("Assets/longvideo.js");
        StyleSheetFiles.Add("Assets/longvideo.css");
    }

    public override void OnInit()
    {
        StartFrame = T2IParamTypes.Register<Image>(new("Long Video Start Frame", "The first frame of a Long Video section.\nIf this parameter is visible, you've done something wrong - this parameter is tracked internally.",
            null, VisibleNormally: false, ExtraHidden: true, HideFromMetadata: true, DoNotSave: true, DoNotPreview: true, ImageShouldResize: false));
        OverlapSound = T2IParamTypes.Register<AudioFile>(new("Long Video Overlap Sound", "The sound of a Long Video section's overlap.\nIf this parameter is visible, you've done something wrong - this parameter is tracked internally.",
            null, VisibleNormally: false, ExtraHidden: true, HideFromMetadata: true, DoNotSave: true, DoNotPreview: true));
        // SwarmUI sends reference videos without their sound, so it is added to the node that takes them
        WorkflowGenerator.AddStep(g =>
        {
            if (!g.UserInput.TryGet(OverlapSound, out AudioFile sound) || !g.IsMiniMaxH3())
            {
                return;
            }
            bool added = false;
            foreach (JProperty node in g.NodesOfClass("SwarmMiniMaxH3CollectReferences"))
            {
                if (node.Value["inputs"] is JObject inputs && inputs.ContainsKey("ref_videos.ref_video_0"))
                {
                    inputs["ref_video_audios.ref_video_audio_0"] = WorkflowGenerator.NodePath(g.CreateAudioLoadNode(sound, "${longvideooverlapsound}"), 0);
                    added = true;
                }
            }
            if (!added)
            {
                throw new SwarmUserErrorException("This SwarmUI version doesn't make the reference node the overlap's sound goes to. Turn off 'Pass the sound from the previous section' in the cog.");
            }
        }, -5.02);
        // just before the sampler, on the positive prompt alone, as SwarmUI's image-to-video step adds its keyframes
        WorkflowGenerator.AddStep(g =>
        {
            if (!g.UserInput.TryGet(StartFrame, out Image frame) || !g.IsMiniMaxH3())
            {
                return;
            }
            g.CurrentMedia = g.CurrentMedia.AsSamplingLatent(g.CurrentVae, g.CurrentAudioVae);
            string keyframes = g.CreateNode("SwarmMiniMaxH3AddKeyframes", new JObject()
            {
                ["vae"] = g.CurrentVae.Path,
                ["latent"] = g.CurrentMedia.Path,
                ["conditioning"] = g.FinalPrompt,
                ["first_frame"] = g.LoadImage(frame, "${longvideostartframe}", false).Path
            });
            g.FinalPrompt = [keyframes, 0];
        }, -5.01);
        T2IEngine.AltBackendValidators.Add((input, backend) =>
        {
            if (!input.ExtraMeta.ContainsKey(MetaKey) || NativeBackends.ContainsKey(backend.ID))
            {
                return true;
            }
            input.RefusalReasons.Add("The Long Video tab only runs on a comfy-rust backend");
            return false;
        });
        API.RegisterAPICall(LongVideoInfo, false, PermGenerate);
        API.RegisterAPICall(LongVideoCache, false, PermGenerate);
        API.RegisterAPICall(LongVideoClearCache, true, PermGenerate);
        API.RegisterAPICall(LongVideoUploadWS, true, PermGenerate);
        API.RegisterAPICall(LongVideoJoinWS, true, PermGenerate);
        API.RegisterAPICall(LongVideoRunSectionWS, true, PermGenerate);
    }

    public override void OnPreLaunch()
    {
        WebServer.WebApp.MapGet("/" + StorePrefix + "{*Path}", ViewStored);
    }

    #region Backends and models
    /// <summary>Finds the running comfy-rust backends: the self-starting type, or any ComfyUI API address whose server says it
    /// is comfy-server.</summary>
    static async Task<bool> FindNativeBackends()
    {
        HashSet<int> found = [];
        foreach (ComfyUIAPIAbstractBackend backend in Program.Backends.RunningBackendsOfType<ComfyUIAPIAbstractBackend>().ToList())
        {
            if (backend.HandlerTypeData.ID == "comfy_rust_selfstart" || await IsComfyServer(backend.APIAddress))
            {
                found.Add(backend.BackendData.ID);
            }
        }
        foreach (int id in NativeBackends.Keys.Where(id => !found.Contains(id)).ToList())
        {
            NativeBackends.TryRemove(id, out _);
        }
        foreach (int id in found)
        {
            NativeBackends[id] = true;
        }
        return found.Count > 0;
    }

    static async Task<bool> IsComfyServer(string address)
    {
        try
        {
            using CancellationTokenSource timeout = Utilities.TimedCancel(TimeSpan.FromSeconds(5));
            string raw = await ComfyUIAPIAbstractBackend.HttpClient.GetStringAsync($"{address}/system_stats", timeout.Token);
            return $"{JObject.Parse(raw)["system"]?["comfyui_version"]}".StartsWith("comfy-server");
        }
        catch (Exception ex)
        {
            Logs.Debug($"Long Video: no system_stats from {address}: {ex.Message}");
            return false;
        }
    }

    const string NoBackend = "No comfy-rust backend is running. The Long Video tab only works on one: add it under Server > Backends, or wait for it to start.";

    static bool IsVideoClass(T2IModelCompatClass compat) => compat?.ID == T2IModelClassSorter.CompatMiniMaxH3.ID;

    static readonly HashSet<string> PartClasses = ["lora", "vae", "audio-vae", "embedding", "controlnet"];

    /// <summary>A model file that makes pictures or video by itself: not a LoRA, VAE, embedding or such of its family.</summary>
    static bool IsMainModel(T2IModel m) => m.ModelClass?.CompatClass is not null && !m.ModelClass.IsLora && !PartClasses.Contains(m.ModelClass.ID.AfterLast('/'));

    [API.APIDescription("What the Long Video tab can offer: models, LoRAs, samplers and schedulers, and whether a comfy-rust backend is running.", """
        "video_models": ["..."], "image_models": [{ "name": "...", "width": 1024, "height": 1024, "class": "krea-2" }],
        "loras": [{ "name": "...", "class": "minimax-h3" }],
        "samplers": ["euler///Euler", ...], "schedulers": ["simple///Simple", ...], "has_backend": true
        """)]
    public static async Task<JObject> LongVideoInfo(Session session)
    {
        List<T2IModel> models = [.. Program.MainSDModels.ListModelsFor(session).Where(m => m is not null && IsMainModel(m)).OrderBy(m => m.Name)];
        List<T2IModel> loras = [.. Program.T2IModelSets["LoRA"].ListModelsFor(session).Where(m => m is not null).OrderBy(m => m.Name)];
        string[] values(T2IRegisteredParam<string> param) => [.. param?.Type.GetValues?.Invoke(session) ?? []];
        return new JObject()
        {
            ["video_models"] = JArray.FromObject(models.Where(m => IsVideoClass(m.ModelClass.CompatClass)).Select(m => m.Name).ToArray()),
            ["image_models"] = JArray.FromObject(models.Where(m => !m.ModelClass.CompatClass.IsText2Video && !m.ModelClass.CompatClass.IsImage2Video && !m.ModelClass.CompatClass.IsAudioModel)
                .Select(m => new JObject() { ["name"] = m.Name, ["width"] = m.StandardWidth, ["height"] = m.StandardHeight, ["class"] = m.ModelClass.CompatClass.ID }).ToArray()),
            ["loras"] = JArray.FromObject(loras.Select(m => new JObject() { ["name"] = m.Name, ["class"] = m.ModelClass?.CompatClass?.ID ?? "" }).ToArray()),
            ["samplers"] = JArray.FromObject(values(ComfyUIBackendExtension.SamplerParam)),
            ["schedulers"] = JArray.FromObject(values(ComfyUIBackendExtension.SchedulerParam)),
            ["has_backend"] = await FindNativeBackends()
        };
    }
    #endregion

    #region Files and ffmpeg
    /// <summary>A folder of working files, deleted with everything in it.</summary>
    class WorkFolder : IDisposable
    {
        public readonly string Dir = Path.Combine(Path.GetFullPath(Program.TempDir ?? Path.GetTempPath()), $"longvideo-{Guid.NewGuid():N}");

        public readonly CancellationToken Cancel;

        public WorkFolder(CancellationToken cancel)
        {
            Cancel = cancel;
            cancel.ThrowIfCancellationRequested();
            Directory.CreateDirectory(Dir);
        }

        public async Task Write(string name, byte[] data) => await File.WriteAllBytesAsync(Path.Combine(Dir, name), data, Cancel);

        public async Task<byte[]> Read(string name) => await File.ReadAllBytesAsync(Path.Combine(Dir, name), Cancel);

        public void Dispose()
        {
            try
            {
                Directory.Delete(Dir, true);
            }
            catch (Exception ex)
            {
                Logs.Debug($"Long Video: couldn't delete {Dir}: {ex.Message}");
            }
        }
    }

    /// <summary>Runs ffmpeg in a work folder, with file names relative to it, and returns what it printed.</summary>
    static async Task<string> RunFfmpeg(WorkFolder work, string failure, params string[] args)
    {
        string exe = Utilities.FfmegLocation.Value;
        if (string.IsNullOrWhiteSpace(exe))
        {
            throw new SwarmUserErrorException("The Long Video tab needs ffmpeg: install it and put it on the PATH.");
        }
        if (exe.Contains('/') || exe.Contains('\\'))
        {
            exe = Path.GetFullPath(exe);
        }
        int code = -1;
        string report;
        await UserImageHistoryHelper.FfmpegLock.WaitAsync(work.Cancel);
        try
        {
            work.Cancel.ThrowIfCancellationRequested();
            System.Diagnostics.ProcessStartInfo start = new(exe)
            {
                WorkingDirectory = work.Dir, UseShellExecute = false, CreateNoWindow = true,
                RedirectStandardError = true, RedirectStandardOutput = true
            };
            foreach (string arg in new[] { "-hide_banner", "-nostdin", "-y" }.Concat(args))
            {
                start.ArgumentList.Add(arg);
            }
            using System.Diagnostics.Process process = System.Diagnostics.Process.Start(start)
                ?? throw new SwarmUserErrorException("Couldn't start ffmpeg.");
            Task<string> stderr = process.StandardError.ReadToEndAsync();
            Task<string> stdout = process.StandardOutput.ReadToEndAsync();
            try
            {
                await process.WaitForExitAsync(work.Cancel);
            }
            catch (OperationCanceledException)
            {
                try { process.Kill(entireProcessTree: true); }
                catch (InvalidOperationException) { } // exited while Stop was arriving
                await process.WaitForExitAsync();
                await Task.WhenAll(stderr, stdout);
                throw;
            }
            report = (await stdout) + (await stderr);
            code = process.ExitCode;
            work.Cancel.ThrowIfCancellationRequested();
        }
        finally
        {
            UserImageHistoryHelper.FfmpegLock.Release();
        }
        if (code != 0)
        {
            Logs.Error($"Long Video: ffmpeg {args.JoinString(" ")}\n{report}");
            throw new SwarmUserErrorException($"{failure}: {report.Split('\n').LastOrDefault(l => !string.IsNullOrWhiteSpace(l))?.Trim()}");
        }
        return report;
    }

    static async Task<ClipInfo> Probe(WorkFolder work, string file)
    {
        string report = await RunFfmpeg(work, "Couldn't read the video", "-i", file, "-map", "0:v:0", "-c", "copy", "-f", "null", "-");
        return ClipInfo.Parse(report) ?? throw new SwarmUserErrorException("Couldn't read the video's size and frame rate.");
    }

    /// <summary>Where the URLs of files in the extension's own store begin.</summary>
    const string StorePrefix = "LongVideoFile/";

    /// <summary>The user's files where SwarmUI's 'Save Files' is off. They are in the data folder, not the extension's: replacing
    /// or removing the extension must not take the videos with it.</summary>
    static ClipStore StoreFor(User user)
    {
        string folder = Utilities.StrictFilenameClean(user.UserID.Replace('/', '_').Replace('\\', '_'));
        return new(Path.Combine(Path.GetFullPath(Program.DataDir), "LongVideo", folder.Length == 0 ? "_" : folder));
    }

    /// <summary>Web route for the files in a user's own store.</summary>
    static async Task ViewStored(HttpContext context)
    {
        User user = WebServer.GetUserFor(context);
        string path = user is null ? null : StoreFor(user).Find($"{context.Request.RouteValues["Path"]}");
        MediaType type = path is null ? null : MediaType.GetByExtension(Path.GetExtension(path).TrimStart('.').ToLowerFast());
        if (type is null)
        {
            await Results.StatusCode(user is null ? 401 : 404).ExecuteAsync(context);
            return;
        }
        context.Response.Headers.CacheControl = "private, max-age=60";
        await Results.File(path, type.MimeType, enableRangeProcessing: true).ExecuteAsync(context);
    }

    /// <summary>A file of the project, in the user's output folder or the extension's own store, from the URL the page shows it
    /// by.</summary>
    static async Task<(byte[] Data, MediaType Type)> ReadFile(Session session, string url)
    {
        string rel = $"{url}".Replace('\\', '/').TrimStart('/');
        if (rel.StartsWith(StorePrefix))
        {
            string stored = StoreFor(session.User).Find(rel[StorePrefix.Length..]) ?? throw new SwarmUserErrorException($"'{rel}' no longer exists.");
            MediaType storedType = MediaType.GetByExtension(Path.GetExtension(stored).TrimStart('.').ToLowerFast())
                ?? throw new SwarmUserErrorException($"'{url}' isn't a picture or a video.");
            return (await File.ReadAllBytesAsync(stored), storedType);
        }
        rel = rel.StartsWith("View/") ? rel.After('/').After('/') : rel.StartsWith("Output/") ? rel.After('/') : throw new SwarmUserErrorException($"'{url}' isn't a file in the output folder.");
        string root = Utilities.CombinePathWithAbsolute(Environment.CurrentDirectory, session.User.OutputDirectory);
        (string path, string consoleError, string userError) = WebServer.CheckFilePath(root, rel);
        if (consoleError is not null)
        {
            Logs.Error(consoleError);
            throw new SwarmUserErrorException(userError);
        }
        path = UserImageHistoryHelper.GetRealPathFor(session.User, path, root: root);
        MediaType type = MediaType.GetByExtension(Path.GetExtension(path).TrimStart('.').ToLowerFast())
            ?? throw new SwarmUserErrorException($"'{url}' isn't a picture or a video.");
        if (Session.StillSavingFiles.TryGetValue(Path.GetFullPath(path), out Task<byte[]> pending))
        {
            return (await pending, type);
        }
        if (!File.Exists(path))
        {
            throw new SwarmUserErrorException($"'{rel}' no longer exists.");
        }
        return (await File.ReadAllBytesAsync(path), type);
    }

    /// <summary>A file as a still picture that ffmpeg and the backend both read: anything but PNG and JPG becomes a PNG. SwarmUI
    /// counts every webp and gif as an animation, whose first frame this is.</summary>
    static Image StillPicture(byte[] data, MediaType type, string url)
    {
        if (type.MetaType != MediaMetaType.Image && type.MetaType != MediaMetaType.Animation)
        {
            throw new SwarmUserErrorException($"'{url}' isn't a picture.");
        }
        if (type == MediaType.ImagePng || type == MediaType.ImageJpg)
        {
            return new Image(data, type);
        }
        try
        {
            return new Image(new Image(data, type).ToMagick);
        }
        catch (Exception ex)
        {
            Logs.Debug($"Long Video: {ex.ReadableString()}");
            throw new SwarmUserErrorException($"'{url}' isn't a picture SwarmUI can read.");
        }
    }

    /// <summary>Where a project's files go in the user's output folder, without extension.</summary>
    static string OutPath(string project, string label)
    {
        static string clean(string s, string other)
        {
            s = Utilities.StrictFilenameClean(new string([.. $"{s}".Select(c => "/\\[]".Contains(c) ? ' ' : c)])).Trim();
            s = s.Length > 60 ? s[..60].Trim() : s;
            return s.Length == 0 ? other : s;
        }
        return $"longvideo/{clean(project, "untitled")}/{clean(label, "section")}-[number]";
    }

    /// <summary>Saves a file made here and returns its URL.</summary>
    static string Save(Session session, MediaFile file, T2IParamInput input)
    {
        (Task<MediaFile> task, string metadata) = session.ApplyMetadata(file, input, 1);
        return Save(session, new T2IEngine.ImageOutput() { File = file, ActualFileTask = task }, input, metadata);
    }

    /// <summary>Saves a file in the project's output folder, or where 'Save Files' is off in the extension's own store, and
    /// returns its URL.</summary>
    static string Save(Session session, T2IEngine.ImageOutput image, T2IParamInput input, string metadata)
    {
        if (!session.User.Settings.SaveFiles)
        {
            MediaFile file = image.ActualFileTask?.Result ?? image.File;
            string name = input.Get(T2IParamTypes.OverrideOutpathFormat).After('/').Before("-[number]");
            try
            {
                return StorePrefix + StoreFor(session.User).Save(name, file.Type.Extension, file.RawData);
            }
            catch (Exception ex) when (ex is IOException || ex is UnauthorizedAccessException)
            {
                Logs.Error($"Long Video: couldn't save {name}: {ex.ReadableString()}");
                throw new SwarmUserErrorException($"Couldn't save the file: {ex.Message}");
            }
        }
        (string url, string path) = session.SaveImage(image, 0, input, metadata);
        if (url == "ERROR" || path is null)
        {
            throw new SwarmUserErrorException("Couldn't save the file. The server's log has the details.");
        }
        return url;
    }
    #endregion

    #region API
    [API.APIDescription("How much is in the user's own store, where files go with 'Save Files' off.", "\"files\": 12, \"bytes\": 345678")]
    public static async Task<JObject> LongVideoCache(Session session)
    {
        List<FileInfo> files = StoreFor(session.User).Media();
        return new JObject() { ["files"] = files.Count, ["bytes"] = files.Sum(f => f.Length) };
    }

    [API.APIDescription("Deletes the pictures and videos in the user's own store, of every project. Files in the output folder aren't touched.", "\"deleted\": 12, \"failed\": 0")]
    public static async Task<JObject> LongVideoClearCache(Session session)
    {
        if (Active.GetValueOrDefault(session.User.UserID) > 0)
        {
            return new JObject() { ["error"] = "A section is running or being joined. Wait for it to finish, or stop it." };
        }
        (int deleted, int failed) = StoreFor(session.User).Clear();
        Logs.Info($"Long Video: user {session.User.UserID} cleared {deleted} cached files{(failed > 0 ? $", {failed} couldn't be deleted" : "")}.");
        return new JObject() { ["deleted"] = deleted, ["failed"] = failed };
    }

    /// <summary>How many websocket calls each user has running.</summary>
    static readonly ConcurrentDictionary<string, int> Active = [];

    /// <summary>Runs an API call's body, sending what it outputs over the websocket and its failures as errors.</summary>
    static async Task<JObject> RunWS(WebSocket socket, Session session, Func<Action<JObject>, CancellationToken, Task> body)
    {
        using CancellationTokenSource cancel = CancellationTokenSource.CreateLinkedTokenSource(Program.GlobalProgramCancel, session.SessInterrupt.Token);
        // the tab closing, or sending {"interrupt": true}, cancels. The receive itself isn't cancelled with the rest: that
        // would drop the connection before the error is sent
        _ = Utilities.RunCheckedTask(async () =>
        {
            try
            {
                while (socket.State == WebSocketState.Open)
                {
                    byte[] msg = await socket.ReceiveData(1024 * 1024, Program.GlobalProgramCancel);
                    if (msg is null || socket.State != WebSocketState.Open)
                    {
                        break;
                    }
                    try
                    {
                        JToken interrupt = JObject.Parse(Encoding.UTF8.GetString(msg))["interrupt"];
                        if (interrupt?.Type == JTokenType.Boolean && interrupt.Value<bool>())
                        {
                            break;
                        }
                    }
                    catch (Newtonsoft.Json.JsonException) { } // ignore malformed control frames
                }
            }
            catch (Exception ex)
            {
                Logs.Verbose($"Long Video: connection ended: {ex.Message}");
            }
            try
            {
                cancel.Cancel();
            }
            catch (ObjectDisposedException) { } // it finished first
        });
        await API.RunWebsocketHandlerCallWS(async (Session _, int _, Action<JObject> output, bool _) =>
        {
            Active.AddOrUpdate(session.User.UserID, 1, (_, n) => n + 1);
            try
            {
                await body(output, cancel.Token);
            }
            catch (OperationCanceledException)
            {
                output(new JObject() { ["error"] = "Interrupted." });
            }
            catch (Exception ex) when (ex is SwarmReadableErrorException || ex.InnerException is SwarmReadableErrorException)
            {
                output(new JObject() { ["error"] = (ex as SwarmReadableErrorException ?? ex.InnerException).Message });
            }
            catch (Exception ex)
            {
                Logs.Error($"Long Video: {ex.ReadableString()}");
                output(new JObject() { ["error"] = "Something went wrong. The server's log has the details." });
            }
            finally
            {
                Active.AddOrUpdate(session.User.UserID, 0, (_, n) => n - 1);
            }
        }, session, 0, socket);
        return null;
    }

    [API.APIDescription("Saves a picture or a video of the user's: section 1's reference, or (label 'reference') a picture to show a section. Videos are brought to 24 fps.", """
        "take": { "path": "View/local/longvideo/name/upload-1.png", "kind": "image", "width": 512, "height": 512, "frames": 0, "uploaded": true }
        """)]
    public static async Task<JObject> LongVideoUploadWS(WebSocket socket, Session session, JObject raw)
    {
        return await RunWS(socket, session, async (output, cancel) =>
        {
            string data = $"{raw["data"]}";
            string mime = data.StartsWith("data:") && data.Contains(";base64,") ? data.Before(";base64,").After("data:").Before(';') : "";
            T2IParamInput input = new(session);
            input.Set(T2IParamTypes.OverrideOutpathFormat, OutPath($"{raw["project"]}", $"{raw["label"]}" == "reference" ? "reference" : "upload"));
            if (!mime.StartsWith("image/") && !mime.StartsWith("video/"))
            {
                throw new SwarmUserErrorException("A reference must be a picture or a video.");
            }
            byte[] bytes = Convert.FromBase64String(data.After(";base64,"));
            JObject take;
            if (mime.StartsWith("image/"))
            {
                Image image;
                try
                {
                    image = new(new Image(bytes, MediaType.TypesByMimeType.GetValueOrDefault(mime) ?? MediaType.ImagePng).ToMagick);
                }
                catch (Exception ex)
                {
                    Logs.Debug($"Long Video: {ex.ReadableString()}");
                    throw new SwarmUserErrorException("That file isn't a picture SwarmUI can read.");
                }
                (int width, int height) = image.GetResolution();
                cancel.ThrowIfCancellationRequested();
                take = new() { ["path"] = Save(session, image, input), ["kind"] = "image", ["width"] = width, ["height"] = height, ["frames"] = 0 };
            }
            else
            {
                using WorkFolder work = new(cancel);
                await work.Write("in.bin", bytes);
                await RunFfmpeg(work, "Couldn't convert the video", "-v", "error", "-i", "in.bin", "-map", "0:v:0", "-map", "0:a:0?", "-vf", "fps=24,scale=trunc(iw/2)*2:trunc(ih/2)*2,setsar=1",
                    "-c:v", "libx264", "-crf", "14", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "out.mp4");
                ClipInfo info = await Probe(work, "out.mp4");
                VideoFile video = new(await work.Read("out.mp4"), MediaType.VideoMp4);
                cancel.ThrowIfCancellationRequested();
                string url = Save(session, video, input);
                take = new() { ["path"] = url, ["kind"] = "video", ["width"] = info.Width, ["height"] = info.Height, ["frames"] = info.Frames, ["has_sound"] = info.HasAudio };
            }
            take["uploaded"] = true;
            cancel.ThrowIfCancellationRequested();
            output(new JObject() { ["take"] = take });
        });
    }

    [API.APIDescription("Joins clips, in order, into one video saved with the project's files, with their sound if asked to.", """
        "output": { "path": "View/local/longvideo/name/final-1.mp4", "width": 512, "height": 512, "frames": 248 }
        """)]
    public static async Task<JObject> LongVideoJoinWS(WebSocket socket, Session session, JObject raw)
    {
        return await RunWS(socket, session, async (output, cancel) =>
        {
            string[] clips = [.. (raw["clips"] as JArray ?? []).Select(c => $"{c}")];
            if (clips.Length == 0)
            {
                throw new SwarmUserErrorException("There are no clips to join.");
            }
            using WorkFolder work = new(cancel);
            List<ClipInfo> infos = [];
            for (int i = 0; i < clips.Length; i++)
            {
                cancel.ThrowIfCancellationRequested();
                (byte[] data, MediaType type) = await ReadFile(session, clips[i]);
                if (type.MetaType != MediaMetaType.Video)
                {
                    throw new SwarmUserErrorException($"'{clips[i]}' isn't a video.");
                }
                await work.Write($"{i}.mp4", data);
                infos.Add(await Probe(work, $"{i}.mp4"));
            }
            await work.Write("list.txt", Encoding.UTF8.GetBytes(ClipJoin.ConcatList(infos.Count)));
            await RunFfmpeg(work, "Couldn't join the sections", ClipJoin.Arguments(infos, raw.Value<bool?>("sound") ?? false, raw.Value<bool?>("blend_sound") ?? false, "out.mp4"));
            ClipInfo joined = await Probe(work, "out.mp4");
            T2IParamInput input = new(session);
            input.Set(T2IParamTypes.OverrideOutpathFormat, OutPath($"{raw["project"]}", "final"));
            input.ExtraMeta["long_video_clips"] = clips.JoinString(", ");
            VideoFile video = new(await work.Read("out.mp4"), MediaType.VideoMp4);
            cancel.ThrowIfCancellationRequested();
            string url = Save(session, video, input);
            cancel.ThrowIfCancellationRequested();
            output(new JObject() { ["output"] = new JObject() { ["path"] = url, ["width"] = joined.Width, ["height"] = joined.Height, ["frames"] = joined.Frames } });
        });
    }

    [API.APIDescription("Runs one section on a comfy-rust backend: a picture, or a MiniMax H3 clip with the end of the previous clip (reference, overlap frames), pictures, and optionally the previous clip's last frame as its first. Sends what the run is doing and SwarmUI's generation progress, then the take. Send {\"interrupt\": true} to stop it.", """
        "stage": { "group": "sample", "text": "Sampling", "value": 3, "max": 8 }  // repeated; group is prepare, load, encode, sample, decode or save
        "gen_progress": { "overall_percent": 0.1, "current_percent": 0.5, "preview": "data:..." }  // repeated
        "take": { "path": "View/local/longvideo/name/section 2-1.mp4", "kind": "video", "seed": 5, "width": 512, "height": 512, "frames": 124, "overlap": 22, "brightness": 8, "gen_ms": 28170, "total_ms": 31240 }  // last; gen_ms is the backend's time, total_ms the whole run's; brightness is the levels of 255 it was raised by, if it was matched
        """)]
    public static async Task<JObject> LongVideoRunSectionWS(WebSocket socket, Session session, JObject raw)
    {
        return await RunWS(socket, session, (output, cancel) => RunSection(session, raw, output, cancel));
    }

    static async Task RunSection(Session session, JObject raw, Action<JObject> output, CancellationToken cancel)
    {
        long started = Environment.TickCount64;
        if (!await FindNativeBackends())
        {
            throw new SwarmUserErrorException(NoBackend);
        }
        bool isVideo = $"{raw["kind"]}" == "video";
        SectionProgress progress = new(isVideo, output);
        T2IModel model = Program.MainSDModels.ListModelsFor(session).FirstOrDefault(m => m?.Name == $"{raw["model"]}")
            ?? throw new SwarmUserErrorException($"Choose {(isVideo ? "a video" : "an image")} model in the settings: '{raw["model"]}' isn't available.");
        if (isVideo && !IsVideoClass(model.ModelClass?.CompatClass))
        {
            throw new SwarmUserErrorException($"{model.Name} isn't a MiniMax H3 model.");
        }
        JObject request = new()
        {
            [T2IParamTypes.Prompt.Type.ID] = $"{raw["prompt"]}",
            [T2IParamTypes.Model.Type.ID] = model.Name,
            [T2IParamTypes.Images.Type.ID] = 1,
            [T2IParamTypes.Seed.Type.ID] = raw.Value<long?>("seed") ?? -1
        };
        void use(string key, T2IParamType type)
        {
            if (raw.TryGetValue(key, out JToken value) && !string.IsNullOrWhiteSpace($"{value}"))
            {
                request[type.ID] = value;
            }
        }
        use("steps", T2IParamTypes.Steps.Type);
        use("cfg", T2IParamTypes.CFGScale.Type);
        use("width", T2IParamTypes.Width.Type);
        use("height", T2IParamTypes.Height.Type);
        use("sampler", ComfyUIBackendExtension.SamplerParam.Type);
        use("scheduler", ComfyUIBackendExtension.SchedulerParam.Type);
        if (isVideo)
        {
            use("frames", T2IParamTypes.Text2VideoFrames.Type);
            request[T2IParamTypes.VideoFormat.Type.ID] = "h264-mp4";
        }
        if (raw["loras"] is JArray loras && loras.Count > 0)
        {
            request[T2IParamTypes.Loras.Type.ID] = new JArray(loras.Select(l => $"{l["name"]}").ToArray());
            request[T2IParamTypes.LoraWeights.Type.ID] = new JArray(loras.Select(l => $"{l["weight"]}").ToArray());
        }
        T2IParamInput input = T2IAPI.RequestToParams(session, request);
        input.ApplySpecialLogic();
        input.Set(T2IParamTypes.OverrideOutpathFormat, OutPath($"{raw["project"]}", $"{raw["label"]}"));
        input.ExtraMeta[MetaKey] = $"{raw["project"]}: {raw["label"]}";
        progress.Report("prepare", "Preparing");
        await AddPictures(session, raw, input, isVideo);
        (int usedOverlap, byte[] continues) = isVideo ? await AddReferences(session, raw, input, cancel) : (0, null);
        cancel.ThrowIfCancellationRequested();

        using Session.GenClaim claim = session.Claim(gens: 1);
        claim.InterruptToken = cancel;
        input.InterruptToken = cancel;
        input.ReceiveRawBackendData = (type, data) =>
        {
            if (type == "comfy_websocket")
            {
                progress.Frame(data);
            }
        };
        void send(JObject message)
        {
            if (message["status"] is JObject status)
            {
                progress.Status(status);
            }
            else
            {
                output(message);
            }
        }
        string error = null;
        T2IEngine.ImageOutput made = null;
        string madeMetadata = null;
        await T2IEngine.CreateImageTask(input, "0", claim, send, e => error ??= e, true, (image, metadata) =>
        {
            if (!image.IsReal || (image.File.Type.MetaType == MediaMetaType.Video) != isVideo)
            {
                return;
            }
            made = image;
            madeMetadata = metadata;
        });
        cancel.ThrowIfCancellationRequested();
        if (made is null)
        {
            throw new SwarmUserErrorException(error ?? $"The backend finished without {(isVideo ? "a video" : "an image")}.");
        }
        JObject result = new()
        {
            ["kind"] = isVideo ? "video" : "image",
            ["seed"] = input.Get(T2IParamTypes.Seed),
            ["width"] = input.GetImageWidth(),
            ["height"] = input.GetImageHeight(),
            ["frames"] = 0,
            ["overlap"] = usedOverlap,
            ["gen_ms"] = made.GenTimeMS
        };
        byte[] matched = null;
        if (isVideo)
        {
            progress.Report("save", "Checking the clip");
            using WorkFolder work = new(cancel);
            await work.Write("clip.mp4", made.File.RawData);
            ClipInfo info = await Probe(work, "clip.mp4");
            result["width"] = info.Width;
            result["height"] = info.Height;
            result["frames"] = info.Frames;
            result["has_sound"] = info.HasAudio;
            if (continues is not null && (raw.Value<bool?>("match_brightness") ?? false))
            {
                progress.Report("save", "Matching the brightness");
                matched = await MatchBrightness(work, info, continues, raw, result);
            }
        }
        progress.Report("save", "Saving");
        cancel.ThrowIfCancellationRequested();
        if (matched is not null)
        {
            input.ExtraMeta["long_video_brightness"] = $"{result["brightness"]}";
            result["path"] = Save(session, new VideoFile(matched, MediaType.VideoMp4), input);
        }
        else
        {
            result["path"] = Save(session, made, input, madeMetadata);
        }
        result["total_ms"] = Environment.TickCount64 - started;
        cancel.ThrowIfCancellationRequested();
        output(new JObject() { ["take"] = result });
    }

    /// <summary>The clip in <c>clip.mp4</c> brought to the brightness of the frame it continues, or null where that can't be told or
    /// changes nothing. Notes the change in the take.</summary>
    static async Task<byte[]> MatchBrightness(WorkFolder work, ClipInfo info, byte[] continues, JObject raw, JObject take)
    {
        await RunFfmpeg(work, "Couldn't read the clip's first frame", BrightnessMatch.FrameArguments("clip.mp4", 0, info.Width, info.Height, "first.rgb"));
        byte[] first = await work.Read("first.rgb");
        BrightnessMatch.Curve[] curves;
        if (BrightnessMatch.Same(first, continues))
        {
            curves = BrightnessMatch.Fit(first, continues);
        }
        else if ((raw["loras"] as JArray ?? []).Any(l => PiH3Name.IsMatch($"{l["name"]}")))
        {
            curves = BrightnessMatch.PiH3;
            take["brightness_typical"] = true;
        }
        else
        {
            return null;
        }
        double change = Math.Round(BrightnessMatch.Change(curves, first), 1);
        take["brightness"] = change;
        if (curves.All(c => c == new BrightnessMatch.Curve(0, 1)))
        {
            return null;
        }
        await RunFfmpeg(work, "Couldn't match the brightness", BrightnessMatch.Arguments("clip.mp4", curves, "matched.mp4"));
        Logs.Debug($"Long Video: brightness matched by {change} levels: {curves.JoinString(", ")}");
        return await work.Read("matched.mp4");
    }

    static readonly Regex PiH3Name = new("pi[-_]?h3", RegexOptions.IgnoreCase);

    /// <summary>How many reference pictures MiniMax H3 takes. SwarmUI would drop the rest silently.</summary>
    const int MaxPictures = 9;

    /// <summary>Attaches a section's reference pictures, in order.</summary>
    static async Task AddPictures(Session session, JObject raw, T2IParamInput input, bool isVideo)
    {
        List<Image> pictures = [];
        foreach (JToken path in raw["pictures"] as JArray ?? [])
        {
            (byte[] data, MediaType type) = await ReadFile(session, $"{path}");
            pictures.Add(StillPicture(data, type, $"{path}"));
        }
        if (isVideo && pictures.Count > MaxPictures)
        {
            throw new SwarmUserErrorException($"MiniMax H3 takes {MaxPictures} reference pictures, and this section has {pictures.Count}.");
        }
        if (pictures.Count > 0)
        {
            input.Set(T2IParamTypes.PromptImages, pictures);
        }
    }

    /// <summary>Attaches a video section's other references: the end of the previous clip, with its sound if asked, and its last frame as the new clip's
    /// first. Returns the overlap's length in frames, and the frame the clip continues as <see cref="BrightnessMatch"/>
    /// compares it, where there is one.</summary>
    static async Task<(int Overlap, byte[] Continues)> AddReferences(Session session, JObject raw, T2IParamInput input, CancellationToken cancel)
    {
        string previous = $"{raw["reference"]}";
        int overlap = raw.Value<int?>("overlap") ?? 0;
        bool startFrame = raw.Value<bool?>("start_frame") ?? false;
        if (string.IsNullOrWhiteSpace(previous) || (overlap <= 0 && !startFrame))
        {
            return (0, null);
        }
        (byte[] source, MediaType sourceType) = await ReadFile(session, previous);
        bool isClip = sourceType.MetaType == MediaMetaType.Video;
        if (!isClip)
        {
            Image still = StillPicture(source, sourceType, previous);
            (source, sourceType) = (still.RawData, still.Type);
        }
        using WorkFolder work = new(cancel);
        string file = $"source.{sourceType.Extension}";
        await work.Write(file, source);
        ClipInfo info = isClip ? await Probe(work, file) : null;
        cancel.ThrowIfCancellationRequested();
        int used = 0;
        if (isClip && overlap > 0)
        {
            used = H3Frames.Overlap(overlap, info.Frames, H3Frames.AlignUp(raw.Value<int?>("frames") ?? 124));
            if (used == 0)
            {
                throw new SwarmUserErrorException($"The previous clip has {info.Frames} frames: a reference video needs at least {H3Frames.Min}.");
            }
            await RunFfmpeg(work, "Couldn't cut the overlap", ClipJoin.TailArguments(file, info.Frames - used, "tail.mp4"));
            ClipInfo tail = await Probe(work, "tail.mp4");
            if (tail.Frames != used)
            {
                throw new SwarmUserErrorException($"The overlap came out as {tail.Frames} frames in place of {used}.");
            }
            input.Set(T2IParamTypes.PromptVideos, [new VideoFile(await work.Read("tail.mp4"), MediaType.VideoMp4)]);
            if (info.HasAudio && (raw.Value<bool?>("pass_sound") ?? false))
            {
                await RunFfmpeg(work, "Couldn't cut the overlap's sound", ClipJoin.TailSoundArguments(file, info, info.Frames - used, used, "tail.wav"));
                input.Set(OverlapSound, new AudioFile(await work.Read("tail.wav"), MediaType.AudioWav));
            }
        }
        if (startFrame)
        {
            int w = input.GetImageWidth(), h = input.GetImageHeight();
            string pick = isClip ? $"trim=start_frame={info.Frames - 1}," : "";
            await RunFfmpeg(work, "Couldn't take the last frame", "-v", "error", "-i", file, "-vf", $"{pick}scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h}", "-frames:v", "1", "start.png");
            input.Set(StartFrame, new Image(await work.Read("start.png"), MediaType.ImagePng));
        }
        byte[] continues = null;
        if (startFrame || used > 0)
        {
            await RunFfmpeg(work, "Couldn't take the last frame", BrightnessMatch.FrameArguments(file, isClip ? info.Frames - 1 : 0, input.GetImageWidth(), input.GetImageHeight(), "last.rgb"));
            continues = await work.Read("last.rgb");
        }
        return (used, continues);
    }
    #endregion
}
