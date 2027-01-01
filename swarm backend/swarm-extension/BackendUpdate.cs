using System.Diagnostics;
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

    static JObject State() => new() { ["running"] = running, ["message"] = message, ["backend"] = owner };

    [API.APIDescription("Read the current comfy-rust update.", "\"running\": false")]
    public static Task<JObject> ComfyRustUpdateStatus(Session session)
    {
        lock (Gate) return Task.FromResult(State());
    }

    [API.APIDescription("Update the linked comfy-rust checkout and rebuild its server.", "\"running\": true")]
    public static Task<JObject> ComfyRustUpdateBackend(Session session, [API.APIParameter("Backend ID")] int backend)
    {
        lock (Gate)
        {
            if (running) return Task.FromResult(State());
            if (Program.LockSettings || !session.User.HasPermission(Permissions.RestartBackends))
                return Task.FromResult(new JObject { ["error"] = "Unlock settings and allow backend restarts to update." });
            if (!Program.Backends.AllBackends.TryGetValue(backend, out var data)
                || data.AbstractBackend is not ComfyRustSelfStartBackend rust || !rust.IsEnabled)
                return Task.FromResult(new JObject { ["error"] = "Select an enabled comfy-rust backend." });
            string root = ComfyRustBackendExtension.LinkedCheckout;
            if (string.IsNullOrEmpty(root))
                return Task.FromResult(new JObject { ["error"] = "Link the extension with install-swarm before updating." });
            string launcher = rust.Launcher;
            if (!File.Exists(launcher))
                return Task.FromResult(new JObject { ["error"] = "Start Script was not found. Check its path before updating." });
            owner = backend;
            message = "Checking the checkout…";
            running = true;
            Logs.Info($"User {session.User.UserID} requested comfy-rust update from backend #{backend}.");
            _ = Task.Run(() => Update(rust, root, launcher));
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
        Logs.Info($"comfy-rust update: {text}");
    }

    static async Task Update(ComfyRustSelfStartBackend selected, string root, string launcher)
    {
        List<ComfyRustSelfStartBackend> reserved = [], stopped = [];
        try
        {
            await UpdateCheckout(root, Report, async () =>
            {
                var targets = Program.Backends.AllBackends.Values.Select(d => d.AbstractBackend)
                    .OfType<ComfyRustSelfStartBackend>()
                    .Where(b => b.IsEnabled && SharesLauncher(b.Launcher, launcher, ComfyRustBackendExtension.DefaultScript)).ToArray();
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
            });
        }
        catch (Exception ex)
        {
            string recovery = stopped.Count > 0 ? " Attempting to restart with the available server." : "";
            Report($"Update stopped. {ex.Message}{recovery}");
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
        // Always rebuild so a failed build can be retried at the same revision.
        report("Building the native server. This can take several minutes…");
        if (OperatingSystem.IsWindows()) await Run(root, "cmd.exe", "/d /c build.bat");
        else await Run(root, "/bin/sh", "./build.sh");
        report($"Built {revision[..8]}. Restarting backends. Restart SwarmUI to load extension changes.");
    }

    static async Task<string> Run(string root, string program, string args)
    {
        var info = new ProcessStartInfo(program, args)
        {
            WorkingDirectory = root, UseShellExecute = false, CreateNoWindow = true,
            RedirectStandardInput = true, RedirectStandardOutput = true, RedirectStandardError = true
        };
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
            throw new TimeoutException($"{program} timed out. Update manually.");
        }
        string stdout = await output, stderr = await errors;
        if (proc.ExitCode != 0)
        {
            Logs.Error($"comfy-rust update: {program} {args} failed.\n{stdout}\n{stderr}");
            throw new InvalidOperationException($"{program} {args} failed. See Server → Logs for details.");
        }
        return stdout.Trim();
    }
}
