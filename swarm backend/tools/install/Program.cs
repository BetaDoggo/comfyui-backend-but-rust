// Uses SwarmUI's .NET SDK. Only the extension, running inside SwarmUI, adds a backend.
using System.Diagnostics;

try
{
    if (args is [var repo, "--new-swarm"])
        NewSwarm.Setup(Path.GetFullPath(repo), Install);
    else
        Install(args);
    return 0;
}
catch (Exception ex)
{
    Console.Error.WriteLine($"Setup stopped. {ex.Message}");
    return 1;
}

static void Install(string[] args)
{
    string repo = Path.GetFullPath(args[0]);
    string backend = Path.Combine(repo, "swarm backend");
    var optional = Directory.GetDirectories(backend, "*-extension")
        .Where(d => Directory.EnumerateFiles(d, "*.csproj").Any())
        .ToDictionary(d => Path.GetFileName(d)[..^"-extension".Length]);
    optional.Remove("swarm");
    var selected = new Dictionary<string, string> { ["ComfyRustBackend"] = Path.Combine(backend, "swarm-extension") };
    bool skipBuild = false, manual = false, remove = false, preview = false, backupCopy = false;
    bool headless = false, cuda = false, ffmpeg = false;
    string? swarm = Environment.GetEnvironmentVariable("SWARM_DIR");
    for (int i = 1; i < args.Length; i++)
    {
        switch (args[i])
        {
            case "--swarm-dir" when i + 1 < args.Length: swarm = args[++i]; break;
            case "--extension" when i + 1 < args.Length:
                string name = args[++i];
                if (!optional.TryGetValue(name, out string? source))
                    throw new ArgumentException($"Unknown extension '{name}'. See --help for available extensions.");
                selected[Path.GetFileName(source)] = source;
                break;
            case "--headless": headless = true; break;
            case "--download-cuda": cuda = true; break;
            case "--install-ffmpeg": ffmpeg = true; break;
            case "--backup-copy": backupCopy = true; break;
            case "--skip-build": skipBuild = true; break;
            case "--manual-backend": manual = true; break;
            case "--uninstall": remove = true; break;
            case "--dry-run": preview = true; break;
            case "--help":
                Console.WriteLine("""
                    Stop SwarmUI first. Setup builds the server and links the comfy-rust extension.
                    --swarm-dir PATH   SwarmUI folder (otherwise SWARM_DIR or a nearby checkout)
                    --extension NAME   Also link an optional extension. Repeat as needed.
                    --backup-copy      Move a copied ComfyRustBackend to SwarmUI/ComfyRustBackend.backup before linking
                    --skip-build       Use the existing target/release server
                    --headless         Never prompt. Supply --swarm-dir or SWARM_DIR
                    --download-cuda    Accept the toolkit download when CUDA 13 is missing
                    --install-ffmpeg   If missing, install an imageio-ffmpeg wheel locally with pip
                    --manual-backend   Leave backend creation to Server > Backends
                    --dry-run          Show changes without building or installing
                    --uninstall        Remove all extension links to this checkout
                    """);
                Console.WriteLine($"Optional extensions: {string.Join(", ", optional.Keys.Order())}");
                return;
            default: throw new ArgumentException($"Invalid or incomplete argument '{args[i]}'. See --help.");
        }
    }
    if (remove && (selected.Count > 1 || skipBuild || manual || backupCopy))
        throw new ArgumentException("--uninstall removes all links to this checkout. Combine only with --dry-run or --swarm-dir.");
    if (remove && (cuda || ffmpeg) || skipBuild && cuda)
        throw new ArgumentException("Dependency installation cannot accompany --uninstall, or --download-cuda with --skip-build.");
    if (headless && string.IsNullOrWhiteSpace(swarm))
        throw new ArgumentException("--headless requires --swarm-dir or SWARM_DIR.");
    swarm = FindSwarm(repo, swarm);
    Console.WriteLine($"SwarmUI: {swarm}");
    string extensions = Path.Combine(swarm, "src", "Extensions");
    string request = Path.Combine(swarm, "Data", ".comfy-rust-add-backend");
    // Optional Linux projects use the backend's MSBuild path fix. Don't leave
    // those links behind if the core link goes away.
    if (remove)
    {
        foreach (string source in optional.Values)
            selected[Path.GetFileName(source)] = source;
    }
    var changes = new List<(string path, string source)>();
    string? backup = null;
    string core = Path.Combine(extensions, "ComfyRustBackend");
    // Validate every destination before building or creating the first link.
    foreach (var (name, source) in selected)
    {
        string path = Path.Combine(extensions, name);
        var link = new DirectoryInfo(path);
        bool ours = link.LinkTarget != null && SamePath(link.ResolveLinkTarget(true)!.FullName, source);
        if (remove && !ours) continue;
        if (!ours && (link.LinkTarget != null || link.Exists || File.Exists(path)))
        {
            if (path != core || !IsCoreCopy(link))
                throw new IOException($"Another installation occupies {path}. Move it outside src/Extensions before linking.");
            if (!backupCopy)
                throw new IOException($"Found a copied extension at {path}. Stop SwarmUI and use --backup-copy to keep the old folder as ComfyRustBackend.backup.");
            backup = Path.Combine(swarm, "ComfyRustBackend.backup");
            if (Path.Exists(backup) || new DirectoryInfo(backup).LinkTarget != null)
                throw new IOException($"Backup already exists at {backup}. Keep it elsewhere before retrying.");
            Console.WriteLine($"Back up {core} to {backup}");
        }
        if (!remove && Directory.Exists(extensions))
        {
            string project = Path.GetFileName(Directory.EnumerateFiles(source, "*.csproj").Single());
            foreach (string other in Directory.EnumerateDirectories(extensions))
                if (!SamePath(other, path) && File.Exists(Path.Combine(other, project)))
                    throw new IOException($"{project} is already installed in {other}. Move it outside src/Extensions before linking.");
        }
        if (remove || !ours)
        {
            changes.Add((path, source));
            Console.WriteLine($"{(remove ? "Unlink" : "Link")} {path} -> {source}");
        }
        else Console.WriteLine($"{name} already linked.");
    }

    if (remove && changes.Count == 0)
    {
        Console.WriteLine("No links to this checkout found.");
        return;
    }
    if (!remove)
    {
        Console.WriteLine(skipBuild ? "Check existing server." : "Build and check the server.");
        Console.WriteLine(manual ? "Manual backend setup." : "Request a self-starting backend on the next normal SwarmUI launch.");
    }
    if (headless) Console.WriteLine("Headless setup. Interactive prompts disabled.");
    if (cuda) Console.WriteLine("Download CUDA 13 locally if required.");
    if (ffmpeg) Console.WriteLine("Check for FFmpeg and install a local wheel if missing.");
    if (preview) return;
    if (remove)
    {
        // Never recurse into a link or remove an unrelated extension.
        foreach (var (path, _) in changes) Directory.Delete(path);
        if (changes.Any(c => c.path == core) && File.Exists(request)) File.Delete(request);
        Console.WriteLine("Links removed. SwarmUI settings were left in place.");
        return;
    }

    if (headless)
    {
        Environment.SetEnvironmentVariable("GIT_TERMINAL_PROMPT", "0");
        Environment.SetEnvironmentVariable("PIP_NO_INPUT", "1");
        Environment.SetEnvironmentVariable("COMFY_RUST_HEADLESS", "1");
    }
    if (!skipBuild) RunScript(repo, "build", false, cuda);
    RunScript(backend, "selfstart", true);
    if (ffmpeg) EnsureFFmpeg(repo, swarm);
    Directory.CreateDirectory(extensions);
    var created = new List<string>();
    if (backup != null) Directory.Move(core, backup);
    try
    {
        foreach (var (path, source) in changes)
        {
            Link(path, source);
            created.Add(path);
        }
        if (manual)
        {
            if (File.Exists(request)) File.Delete(request);
            Console.WriteLine("Restart SwarmUI and add comfy-rust Self-Starting under Server > Backends.");
        }
        else
        {
            Directory.CreateDirectory(Path.GetDirectoryName(request)!);
            if (!File.Exists(request)) File.Open(request, FileMode.CreateNew, FileAccess.Write).Dispose();
            Console.WriteLine("Start SwarmUI and check comfy-rust Self-Starting under Server > Backends.");
        }
    }
    catch
    {
        foreach (string path in created) Directory.Delete(path);
        if (backup != null) Directory.Move(backup, core);
        throw;
    }
}

static bool IsCoreCopy(DirectoryInfo folder)
{
    if (folder.LinkTarget != null || !folder.Exists) return false;
    var files = folder.GetFileSystemInfos();
    static bool KnownEntry(FileSystemInfo entry)
    {
        if (entry.LinkTarget != null) return false;
        if (entry is DirectoryInfo assets && entry.Name == "Assets")
            return assets.GetFileSystemInfos().All(f => f is FileInfo && f.LinkTarget == null &&
                f.Name is "compatibility.js" or "compatibility.css" or "update.js" or "update.css" or "progress.js" or "progress.css");
        return entry is FileInfo && entry.Name is "BackendUpdate.cs" or "ComfyRustBackendExtension.cs" or "ComfyRustBackendExtension.csproj" or "LinkedProject.targets";
    }
    return files.All(KnownEntry)
        && files.Any(f => f.Name == "ComfyRustBackendExtension.cs")
        && files.Any(f => f.Name == "ComfyRustBackendExtension.csproj");
}

static void Link(string path, string source)
{
    if (!OperatingSystem.IsWindows())
    {
        Directory.CreateSymbolicLink(path, source);
        return;
    }
    // Junctions need no Developer Mode. Keep the command text constant
    // even when the paths contain spaces or shell metacharacters.
    var cmd = new ProcessStartInfo("cmd.exe", "/d /v:off /c mklink /J \"%LINK_PATH%\" \"%LINK_SOURCE%\"");
    cmd.Environment["LINK_PATH"] = path;
    cmd.Environment["LINK_SOURCE"] = source;
    Run(cmd);
}

static bool SamePath(string a, string b) => string.Equals(Path.GetFullPath(a), Path.GetFullPath(b),
    OperatingSystem.IsWindows() ? StringComparison.OrdinalIgnoreCase : StringComparison.Ordinal);

static string FindSwarm(string repo, string? path)
{
    static bool Valid(string dir) => File.Exists(Path.Combine(dir, "src", "SwarmUI.csproj"))
        && File.Exists(Path.Combine(dir, "src", "SwarmUI.extension.props"));
    if (string.IsNullOrWhiteSpace(path))
    {
        var candidates = new[] { Environment.CurrentDirectory, Path.Combine(repo, ".."), Path.Combine(repo, "..", "SwarmUI"), Path.Combine(repo, "SwarmUI") }
            .Select(Path.GetFullPath).Where(Valid).Distinct().ToArray();
        if (candidates.Length == 1) return candidates[0];
        if (Console.IsInputRedirected) throw new ArgumentException("Specify the SwarmUI folder with --swarm-dir.");
        Console.Write("Enter your SwarmUI folder: ");
        path = Console.ReadLine()?.Trim().Trim('"');
    }
    if (string.IsNullOrWhiteSpace(path) || !Valid(path))
        throw new ArgumentException($"Could not find SwarmUI in '{path}'. Use --swarm-dir with the folder containing src/SwarmUI.csproj.");
    return Path.GetFullPath(path);
}

static void EnsureFFmpeg(string repo, string swarm)
{
    static bool Works(string exe)
    {
        try
        {
            var cmd = new ProcessStartInfo(exe, "-version") { UseShellExecute = false, RedirectStandardOutput = true };
            using var process = Process.Start(cmd)!;
            string output = process.StandardOutput.ReadToEnd();
            process.WaitForExit();
            return process.ExitCode == 0 && output.Contains("ffmpeg version");
        }
        catch (System.ComponentModel.Win32Exception) { return false; }
    }
    string tools = Path.Combine(repo, "ref", "ffmpeg");
    static bool Bundled(string dir)
    {
        string bins = Path.Combine(dir, "imageio_ffmpeg", "binaries");
        return Directory.Exists(bins) && Directory.EnumerateFiles(bins, OperatingSystem.IsWindows() ? "ffmpeg-win*.exe" : "ffmpeg-linux*").Any(Works);
    }
    string python = Path.Combine(swarm, "dlbackend", "comfy", "python_embeded");
    string lib = Path.Combine(swarm, "dlbackend", "ComfyUI", "venv", "lib");
    if (Works("ffmpeg") || Bundled(tools) || Bundled(Path.Combine(python, "Lib", "site-packages"))
        || Directory.Exists(lib) && Directory.EnumerateDirectories(lib, "python*").Any(d => Bundled(Path.Combine(d, "site-packages"))))
    {
        Console.WriteLine("FFmpeg is available.");
        return;
    }
    if (Directory.Exists(tools) && Directory.EnumerateFileSystemEntries(tools).Any())
        throw new IOException($"No usable FFmpeg in {tools}. Move that directory aside and retry.");
    string embedded = Path.Combine(python, "python.exe");
    string interpreter = OperatingSystem.IsWindows() ? File.Exists(embedded) ? embedded : "python" : "python3";
    var pip = new ProcessStartInfo(interpreter) { UseShellExecute = false };
    string staging = tools + "-" + Guid.NewGuid().ToString("N");
    foreach (string arg in new[] { "-m", "pip", "install", "--no-input", "--no-deps", "--only-binary=:all:", "--target", staging, "imageio-ffmpeg" })
        pip.ArgumentList.Add(arg);
    try
    {
        Run(pip);
        if (!Bundled(staging)) throw new IOException("Installed wheel did not supply a usable FFmpeg. Install FFmpeg on PATH.");
        if (Directory.Exists(tools)) Directory.Delete(tools); // Only replace an empty directory.
        Directory.Move(staging, tools);
    }
    finally
    {
        if (Directory.Exists(staging)) Directory.Delete(staging, true);
    }
}

static void RunScript(string directory, string script, bool check, bool cuda = false)
{
    string arg = check ? " --help" : cuda ? " --download-cuda" : "";
    var cmd = OperatingSystem.IsWindows() ? new ProcessStartInfo("cmd.exe", $"/d /c {script}.bat{arg}")
        : new ProcessStartInfo(Path.Combine(directory, script + ".sh"), arg);
    cmd.WorkingDirectory = directory;
    cmd.Environment["COMFY_RUST_INSTALLING"] = "1";
    cmd.Environment.Remove("CARGO_TARGET_DIR"); // The self-start scripts use the workspace's target/release.
    cmd.RedirectStandardOutput = check;
    Run(cmd);
}

static void Run(ProcessStartInfo cmd)
{
    cmd.RedirectStandardInput = Environment.GetEnvironmentVariable("COMFY_RUST_HEADLESS") == "1";
    using var child = Process.Start(cmd) ?? throw new IOException($"Couldn't start {cmd.FileName}.");
    if (cmd.RedirectStandardInput) child.StandardInput.Close();
    string output = cmd.RedirectStandardOutput ? child.StandardOutput.ReadToEnd() : "";
    child.WaitForExit();
    if (child.ExitCode != 0)
    {
        Console.Error.Write(output);
        throw new IOException($"{cmd.FileName} {cmd.Arguments} failed. See the message above.");
    }
}
