using System.Diagnostics;
using System.Text.RegularExpressions;
using FreneticUtilities.FreneticDataSyntax;
using System.IO;
using System.Linq;
using System.Collections.Generic;
using Newtonsoft.Json.Linq;
using SwarmUI.Accounts;
using SwarmUI.Backends;
using SwarmUI.Core;
using SwarmUI.Utils;
using SwarmUI.WebAPI;

namespace KreaRust.ComfyRustBackend;

// Only the installer link selects the update directory. A custom launcher
// can wrap selfstart with environment variables and resource limits.
public static class BackendUpdate
{
    static readonly object Gate = new();
    static bool running;
    static string message = "";
    static int owner = -1;

    static string operation = "";
    static string Binary(string root, string name) => Path.Combine(root, "target", "release", OperatingSystem.IsWindows() ? name + ".exe" : name);
    static string Backup(string root) => Binary(root, "comfy-server") + ".previous";

    static JObject State() => new()
    {
        ["running"] = running, ["message"] = message, ["backend"] = owner, ["operation"] = operation,
        ["rollback"] = ComfyRustBackendExtension.LinkedCheckout is string root && File.Exists(Backup(root))
    };

    [API.APIDescription("Read the current comfy-rust maintenance status.", "\"running\": false")]
    public static Task<JObject> ComfyRustUpdateStatus(Session session)
    {
        lock (Gate) return Task.FromResult(State());
    }

    [API.APIDescription("Update the linked comfy-rust checkout and rebuild its server.", "\"running\": true")]
    public static Task<JObject> ComfyRustRebuildBackend(Session session, [API.APIParameter("Backend ID")] int backend)
        => Start(session, backend, "update");

    [API.APIDescription("Benchmark the selected GPU and apply its profile.", "\"running\": true")]
    public static Task<JObject> ComfyRustCalibrateGPU(Session session, [API.APIParameter("Backend ID")] int backend)
        => Start(session, backend, "calibrate");

    [API.APIDescription("Restore the previous server executable.", "\"running\": true")]
    public static Task<JObject> ComfyRustRollbackBackend(Session session, [API.APIParameter("Backend ID")] int backend)
        => Start(session, backend, "rollback");

    static Task<JObject> Start(Session session, int backend, string action)
    {
        lock (Gate)
        {
            if (running) return Task.FromResult(new JObject { ["error"] = "Another backend operation is running. Wait for it to finish." });
            if (Program.LockSettings || !session.User.HasPermission(Permissions.RestartBackends))
                return Task.FromResult(new JObject { ["error"] = "Unlock settings and allow backend restarts." });
            if (!Program.Backends.AllBackends.TryGetValue(backend, out var data)
                || data.AbstractBackend is not ComfyRustSelfStartBackend rust || !rust.IsEnabled)
                return Task.FromResult(new JObject { ["error"] = "Select an enabled comfy-rust backend." });
            string root = ComfyRustBackendExtension.LinkedCheckout;
            if (string.IsNullOrEmpty(root))
                return Task.FromResult(new JObject { ["error"] = "Link the extension with install-swarm first." });
            string launcher = rust.Launcher;
            if (!File.Exists(launcher))
                return Task.FromResult(new JObject { ["error"] = "Start Script was not found. Check its path." });
            if (action is not ("update" or "rollback" or "calibrate"))
                return Task.FromResult(new JObject { ["error"] = "Unknown maintenance operation." });
            if (action == "calibrate" && !session.User.HasPermission(Permissions.EditBackends))
                return Task.FromResult(new JObject { ["error"] = "Calibration needs permission to edit backend settings." });
            operation = action;
            owner = backend;
            message = action switch
            {
                "calibrate" => "Preparing GPU calibration…",
                "rollback" => "Checking the previous server…",
                _ => "Checking the checkout…"
            };
            running = true;
            Logs.Info($"User {session.User.UserID} requested comfy-rust {action} from backend #{backend}.");
            _ = Task.Run(() => Update(rust, root, launcher, action));
            return Task.FromResult(State());
        }
    }

    // A different custom wrapper may run an unrelated checkout. Leave it alone.
    internal static bool SharesLauncher(string candidate, string selected, string standard)
    {
        var comparison = OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal;
        return string.Equals(candidate, selected, comparison) || string.Equals(candidate, standard, comparison);
    }

    static void Report(string text)
    {
        lock (Gate) message = text;
        Logs.Info($"comfy-rust {operation}: {text}");
    }

    static async Task Update(ComfyRustSelfStartBackend selected, string root, string launcher, string action)
    {
        List<ComfyRustSelfStartBackend> reserved = [], stopped = [];
        try
        {
            async Task Stop()
            {
                var targets = Program.Backends.AllBackends.Values.Select(d => d.AbstractBackend)
                    .OfType<ComfyRustSelfStartBackend>()
                    .Where(b => b.IsEnabled && (action == "calibrate" ? b.Settings.GPU_ID == selected.Settings.GPU_ID
                        : SharesLauncher(b.Launcher, launcher, ComfyRustBackendExtension.DefaultScript))).ToArray();
                if (!targets.Contains(selected) || selected.Launcher != launcher || !File.Exists(launcher) || Program.LockSettings)
                    throw new InvalidOperationException("Backend settings changed. Refresh and try again.");
                foreach (var b in targets)
                {
                    if (b.ShutDownReserve || b.Status is not (BackendStatus.RUNNING or BackendStatus.ERRORED))
                        throw new InvalidOperationException($"Wait for backend #{b.BackendData.ID} to finish starting or stopping.");
                    b.ShutDownReserve = true;
                    reserved.Add(b);
                }
                foreach (var b in targets)
                {
                    if (b.BackendData.Usages > 0 || b.BackendData.ReserveModelLoad || b.Reservations > 0)
                        throw new InvalidOperationException($"Backend #{b.BackendData.ID} is busy. Wait for jobs to finish and retry.");
                }
                Report("Stopping idle comfy-rust backends…");
                foreach (var b in targets)
                {
                    await b.DoShutdownNow();
                    stopped.Add(b);
                    if (b.RunningProcess is { HasExited: false })
                        throw new InvalidOperationException($"Backend #{b.BackendData.ID} is still running. Stop it manually.");
                }
            }
            if (action == "calibrate")
                await Calibrate(selected, root, Stop);
            else if (action == "rollback")
                await Rollback(root, Stop);
            else if (action == "update")
                await UpdateCheckout(root, Report, Stop);
        }
        catch (Exception ex)
        {
            string recovery = stopped.Count > 0 ? " Attempting to restart with the available server." : "";
            Report($"{action} stopped. {ex.Message}{recovery}");
        }
        finally
        {
            foreach (var b in reserved) b.ShutDownReserve = false;
            foreach (var b in stopped)
            {
                try
                {
                    if (b.IsEnabled && !Program.GlobalProgramCancel.IsCancellationRequested
                        && Program.Backends.AllBackends.TryGetValue(b.BackendData.ID, out var data)
                        && data.AbstractBackend == b && b.Status == BackendStatus.DISABLED
                        && b.RunningProcess is not { HasExited: false })
                        Program.Backends.DoInitBackend(data);
                }
                catch (Exception ex) { Report($"Restart backend #{b.BackendData.ID} manually. {ex.Message}"); }
            }
            lock (Gate) running = false;
        }
    }

    // The build may replace the executable even when a later build step
    // fails. Copy to a sibling and rename so a partial write never goes live.
    static void CopyAtomic(string source, string destination)
    {
        string staging = destination + "." + Guid.NewGuid().ToString("N");
        try
        {
            File.Copy(source, staging);
            File.Move(staging, destination, true);
        }
        finally { File.Delete(staging); }
    }

    static Task<string> CheckServer(string root)
    {
        string dir = Path.Combine(root, "swarm backend");
        return OperatingSystem.IsWindows() ? Run(dir, "cmd.exe", "/d /c selfstart.bat --help")
            : Run(dir, "/bin/sh", "./selfstart.sh --help");
    }

    internal static async Task Rollback(string root, Func<Task> stop)
    {
        string server = Binary(root, "comfy-server"), backup = Backup(root);
        if (!File.Exists(backup)) throw new InvalidOperationException("No previous server is available.");
        await stop();
        string current = server + ".pending-" + Guid.NewGuid().ToString("N");
        bool saved = File.Exists(server);
        if (saved) File.Copy(server, current);
        try
        {
            CopyAtomic(backup, server);
            await CheckServer(root);
        }
        catch
        {
            if (saved) File.Move(current, server, true);
            throw;
        }
        if (saved) File.Delete(current);
        File.Delete(backup);
        Report("Previous server restored. Source files and extensions are unchanged. Restarting backends.");
    }

    internal static string WithoutProfile(string args)
    {
        // Keep unrelated switches and quoted paths intact. Move an explicit
        // --gpu-profile into the structured setting only on confirmed calibration.
        const string pattern = """(?<!\S)--gpu-profile(?:=|\s+)(?:"[^"]+"|[^"\s]+)(?=\s|$)""";
        string rest = Regex.Replace(args, pattern, "").Trim();
        if (Regex.IsMatch(rest, @"(?<!\S)--gpu-profile(?:=|\s|$)"))
            throw new ArgumentException("Check --gpu-profile in ExtraArgs before calibrating.");
        return rest;
    }

    static async Task Calibrate(ComfyRustSelfStartBackend backend, string root, Func<Task> stop)
    {
        string cli = Binary(root, "diffusion");
        if (!File.Exists(cli)) throw new FileNotFoundException("Build the diffusion CLI before calibrating.");
        var settings = backend.Settings;
        int version = backend.BackendData.ModCount;
        string gpu = settings.GPU_ID.Trim();
        if (!int.TryParse(gpu, out int id) || id < 0) throw new ArgumentException("Select one numeric GPU ID.");
        string previous = settings.GPUProfile, args = settings.ExtraArgs, cleaned = WithoutProfile(args);
        string directory = Path.GetFullPath(Path.Combine(Program.DataDir, "comfy-rust"));
        Directory.CreateDirectory(directory);
        string profile = Path.Combine(directory, $"gpu-{id}-{Guid.NewGuid():N}.json");
        await stop();
        Report($"Calibrating GPU {id}. Keep other GPU applications idle…");
        await Run(root, cli, "--benchmark-gpu", gpu, profile);
        if (!File.Exists(profile) || new FileInfo(profile).Length is 0 or > 65536)
            throw new IOException("Calibration produced no usable GPU profile.");
        var result = JObject.Parse(await File.ReadAllTextAsync(profile));
        if (result["device"] is not JObject device || string.IsNullOrWhiteSpace(device.Value<string>("uuid"))
            || result["projections"] is not JArray { Count: > 0 })
            throw new IOException("Incomplete calibration profile. Keeping the previous settings.");
        var handler = Program.Backends;
        if (Program.LockSettings || backend.BackendData.ModCount != version || backend.Settings != settings
            || !handler.AllBackends.TryGetValue(backend.BackendData.ID, out var data) || data.AbstractBackend != backend)
            throw new InvalidOperationException("Backend settings changed. Run calibration again.");
        if (File.Exists(handler.SaveFilePath))
        {
            var saved = FDSUtility.ReadFile(handler.SaveFilePath);
            if (saved == null || saved.GetRootKeys().Any(key => !int.TryParse(key, out int num)
                || !handler.AllBackends.TryGetValue(num, out var entry) || entry.BackType.ID != saved.GetSection(key).GetString("type")))
                throw new InvalidOperationException("Some saved backends did not load. Leaving settings unchanged.");
        }
        try
        {
            settings.GPUProfile = profile;
            settings.ExtraArgs = cleaned;
            ComfyRustSelfStartBackend.LaunchOptions(settings);
            handler.Save();
            data.ModCount++;
        }
        catch
        {
            settings.GPUProfile = previous;
            settings.ExtraArgs = args;
            throw;
        }
        Report($"GPU {id} calibrated. Profile saved and selected. Restarting backends.");
    }

    internal static async Task UpdateCheckout(string root, Action<string> report, Func<Task> stop)
    {
        if (!Directory.Exists(Path.Combine(root, ".git")) || !File.Exists(Path.Combine(root, "Cargo.toml")))
            throw new InvalidOperationException("Use the installer with a Git checkout.");
        async Task CheckClean()
        {
            if (await Run(root, "git", "branch --show-current") != "master")
                throw new InvalidOperationException("Only master can be updated here.");
            if (await Run(root, "git", "status --porcelain --untracked-files=normal") != "")
                throw new InvalidOperationException("Local changes found. Save them and clean the checkout before updating.");
        }
        await CheckClean();
        report("Fetching origin/master…");
        await Run(root, "git", "fetch --no-tags origin master");
        string revision = await Run(root, "git", "rev-parse --verify FETCH_HEAD");
        if (revision.Length is not (40 or 64) || !revision.All(Uri.IsHexDigit))
            throw new InvalidOperationException("Could not identify the fetched revision.");
        await CheckClean();
        if (await Run(root, "git", $"rev-list --count {revision}..HEAD") != "0")
            throw new InvalidOperationException("Local commits found. Reconcile master with origin/master manually.");
        await stop();
        await CheckClean();
        report("Applying fast-forward update…");
        await Run(root, "git", $"merge --ff-only {revision}");
        string server = Binary(root, "comfy-server");
        bool saved = File.Exists(server);
        string pending = server + ".pending-" + Guid.NewGuid().ToString("N");
        if (saved) File.Copy(server, pending);
        try
        {
            report("Building the native server. This can take several minutes…");
            if (OperatingSystem.IsWindows()) await Run(root, "cmd.exe", "/d /c build.bat");
            else await Run(root, "/bin/sh", "./build.sh");
            await CheckServer(root);
            if (saved) File.Move(pending, Backup(root), true);
        }
        catch (Exception ex) when (saved)
        {
            File.Move(pending, server, true);
            throw new InvalidOperationException($"{ex.Message} Restored the previous server executable.", ex);
        }
        report($"Built {revision[..8]}. Restarting backends. Restart SwarmUI to load extension changes.");
    }

    static async Task<string> Run(string root, string program, string args, string gpu = null, string profile = null)
    {
        var info = new ProcessStartInfo(program, args)
        {
            WorkingDirectory = root, UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true
        };
        if (profile != null)
        {
            info.Arguments = "";
            info.ArgumentList.Add(args);
            info.ArgumentList.Add(profile);
            info.Environment["CUDA_VISIBLE_DEVICES"] = gpu;
            string key = OperatingSystem.IsWindows() ? "PATH" : "LD_LIBRARY_PATH";
            var paths = new[] { Environment.GetEnvironmentVariable("CUDA_PATH"), Environment.GetEnvironmentVariable("CUDA_HOME"),
                Path.Combine(root, "ref", "cuda"), "/usr/local/cuda", "/opt/cuda" };
            var dirs = paths.Where(p => !string.IsNullOrWhiteSpace(p)).SelectMany(p => OperatingSystem.IsWindows()
                ? new[] { Path.Combine(p, "bin"), Path.Combine(p, "bin", "x64") } : new[] { Path.Combine(p, "lib64") });
            string library = OperatingSystem.IsWindows() ? "cublasLt64_13.dll" : "libcublasLt.so.13";
            string dir = dirs.FirstOrDefault(d => File.Exists(Path.Combine(d, library)));
            if (dir != null) info.Environment[key] = dir + Path.PathSeparator + Environment.GetEnvironmentVariable(key);
        }
        info.Environment["COMFY_RUST_HEADLESS"] = "1";
        info.Environment["GIT_TERMINAL_PROMPT"] = "0";
        info.Environment["COMFY_RUST_INSTALLING"] = "1";
        info.Environment.Remove("CARGO_TARGET_DIR");
        using var proc = Process.Start(info);
        proc.StandardInput.Close();
        var output = proc.StandardOutput.ReadToEndAsync();
        var errors = proc.StandardError.ReadToEndAsync();
        using var timeout = new System.Threading.CancellationTokenSource(TimeSpan.FromMinutes(program == "git" ? 5 : 90));
        try { await proc.WaitForExitAsync(timeout.Token); }
        catch (OperationCanceledException)
        {
            if (!proc.HasExited) proc.Kill(true);
            await proc.WaitForExitAsync();
            throw new TimeoutException($"{program} timed out. Check Server → Logs.");
        }
        string stdout = await output, stderr = await errors;
        if (proc.ExitCode != 0)
        {
            Logs.Error($"comfy-rust {operation}: {program} {args} failed.\n{stdout}\n{stderr}");
            throw new InvalidOperationException($"{program} {args} failed. See Server → Logs for details.");
        }
        return stdout.Trim();
    }
}
