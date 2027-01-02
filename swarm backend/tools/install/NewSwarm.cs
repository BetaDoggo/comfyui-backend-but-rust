using System.Diagnostics;
using System.Xml.Linq;

static class NewSwarm
{
    static string Ask(string prompt)
    {
        Console.Write(prompt);
        return Console.ReadLine()?.Trim().Trim('"') ?? throw new IOException("Setup cancelled.");
    }

    static bool Yes(string prompt) => Ask(prompt + " [y/N] ").ToLowerInvariant() is "y" or "yes";

    static string Models(string root)
    {
        Console.WriteLine("""
            Use an existing ComfyUI or SwarmUI models folder, or press Enter for a new empty Models folder.
            Choose the root, e.g. ComfyUI/models (contains checkpoints, diffusion_models, loras, vae)
            or SwarmUI/Models (contains Stable-Diffusion, Lora, VAE). Files stay in place.
            SwarmUI may create missing subfolders. No models will be downloaded.
            """);
        while (true)
        {
            string path = Ask("Models root [new Models folder]: ");
            if (path == "") return Directory.CreateDirectory(Path.Combine(root, "Models")).FullName;
            if (path.StartsWith("~/")) path = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.UserProfile), path[2..]);
            if (!Path.IsPathFullyQualified(path)) path = Path.Combine(root, path);
            path = Path.GetFullPath(path);
            if (path.Contains(';') || !Directory.Exists(path))
            {
                Console.WriteLine("Enter one existing directory without semicolons.");
                continue;
            }
            string[] folders = ["checkpoints", "Stable-Diffusion", "Stable-diffusion", "diffusion_models", "unet",
                "loras", "Lora", "vae", "VAE", "text_encoders", "clip", "embeddings", "Embeddings", "controlnet"];
            if (folders.Any(f => Directory.Exists(Path.Combine(path, f)))) return path;
            Console.WriteLine("No model subfolders found. Select the models root, not a checkpoint or LoRA folder.");
        }
    }

    static void WriteSettings(string swarm, string models)
    {
        // Keep both layouts visible in mixed roots, without adding case aliases twice on Windows.
        string Folders(params string[] names)
        {
            var found = names.Where(n => Directory.Exists(Path.Combine(models, n)))
                .Distinct(OperatingSystem.IsWindows() ? StringComparer.OrdinalIgnoreCase : StringComparer.Ordinal).ToArray();
            return found.Length == 0 ? names[0] : string.Join(';', found);
        }
        bool comfy = Directory.Exists(Path.Combine(models, "checkpoints")) || Directory.Exists(Path.Combine(models, "loras"));
        string checkpoints = comfy ? Folders("checkpoints", "Stable-Diffusion", "Stable-diffusion")
                                   : Folders("Stable-Diffusion", "Stable-diffusion");
        string version = XDocument.Load(Path.Combine(swarm, "src", "SwarmUI.csproj")).Descendants("Version").First().Value;
        Directory.CreateDirectory(Path.Combine(swarm, "Data"));
        using var file = new StreamWriter(File.Open(Path.Combine(swarm, "Data", "Settings.fds"), FileMode.CreateNew, FileAccess.Write));
        file.WriteLine("Paths:");
        file.WriteLine("\tModelRoot: " + models.Replace("\\", "\\s"));
        file.WriteLine("\tSDModelFolder: " + checkpoints);
        file.WriteLine("\tSDLoraFolder: " + (comfy ? Folders("loras", "Lora") : Folders("Lora")));
        file.WriteLine("\tSDVAEFolder: " + (comfy ? Folders("vae", "VAE") : Folders("VAE", "vae")));
        file.WriteLine("\tSDEmbeddingFolder: " + (comfy ? Folders("embeddings", "Embeddings") : Folders("Embeddings", "embeddings")));
        file.WriteLine("Metadata:\n\tModelMetadataPerFolder: false");
        file.WriteLine("Network:\n\tHost: 127.0.0.1\n\tPortCanChange: true");
        file.WriteLine($"IsInstalled: true\nInstallDate: {DateTime.Today:yyyy-MM-dd}\nInstallVersion: {version}\nLaunchMode: web");
    }

    public static void Setup(string repo, Action<string[]> install)
    {
        string root = Directory.GetParent(repo)!.FullName;
        if (root.Contains(';')) throw new IOException("Choose an installation folder without semicolons.");
        // Build from the physical checkout so Cargo and MSBuild see consistent paths.
        repo = new DirectoryInfo(repo).ResolveLinkTarget(true)?.FullName ?? repo;
        string marker = Path.Combine(root, ".installing-swarm-rust");
        string swarm = Path.Combine(root, "SwarmUI");
        if (!File.Exists(marker) || File.Exists(Path.Combine(swarm, "Data", "Settings.fds")) ||
            File.Exists(Path.Combine(swarm, "Data", "Backends.fds")))
            throw new IOException("Choose a new installation folder. Existing SwarmUI settings were left alone.");

        string models = Models(root);
        var args = new List<string> { repo, "--swarm-dir", swarm };
        var names = Directory.GetDirectories(Path.Combine(repo, "swarm backend"), "*-extension")
            .Where(d => Directory.EnumerateFiles(d, "*.csproj").Any())
            .Select(d => Path.GetFileName(d)[..^"-extension".Length]).Where(n => n != "swarm").Order().ToArray();
        Console.WriteLine("Optional extensions: " + string.Join(", ", names));
        foreach (var name in Ask("Comma-separated names [none]: ").Split(',', StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries))
        {
            if (!names.Contains(name)) throw new ArgumentException($"Unknown extension '{name}'.");
            args.AddRange(["--extension", name]);
        }
        if (!Directory.Exists(Path.Combine(swarm, ".git")))
        {
            using var git = Process.Start(new ProcessStartInfo("git")
                { ArgumentList = { "clone", "https://github.com/mcmonkeyprojects/SwarmUI", swarm } })!;
            git.WaitForExit();
            if (git.ExitCode != 0) throw new IOException("Could not download SwarmUI.");
        }
        install(args.ToArray());
        string start = Launchers(root);
        WriteSettings(swarm, models);
        File.Delete(marker);
        Console.WriteLine($"Ready. Launch with {start}");
        string desktop = Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory);
        if (Directory.Exists(desktop) && Yes("Create a Swarm-Rust desktop shortcut?"))
        {
            try
            {
                string shortcut = Path.Combine(desktop, "Swarm-Rust" + (OperatingSystem.IsWindows() ? ".url" : ".sh"));
                if (OperatingSystem.IsWindows())
                {
                    using var file = new StreamWriter(File.Open(shortcut, FileMode.CreateNew, FileAccess.Write));
                    file.WriteLine("[InternetShortcut]\r\nURL=" + new Uri(start).AbsoluteUri);
                }
                else File.CreateSymbolicLink(shortcut, start);
            }
            catch (Exception e) when (e is IOException or UnauthorizedAccessException)
            {
                Console.WriteLine($"Shortcut skipped. {e.Message}");
            }
        }
        if (Yes("Start SwarmUI now?"))
        {
            using var process = Process.Start(new ProcessStartInfo(start) { UseShellExecute = OperatingSystem.IsWindows(), WorkingDirectory = root })!;
            process.WaitForExit();
            if (process.ExitCode != 0) throw new IOException($"SwarmUI exited with code {process.ExitCode}. Check the output above.");
        }
    }

    static string Launchers(string root)
    {
        bool windows = OperatingSystem.IsWindows();
        string Write(string name, string linux, string win)
        {
            string path = Path.Combine(root, name + (windows ? ".bat" : ".sh"));
            string text = windows ? "@echo off\nsetlocal\ncd /d \"%~dp0\" || exit /b 1\n" +
                "set \"PATH=%CD%\\.dotnet;%USERPROFILE%\\.cargo\\bin;%PATH%\"\nif exist .dotnet\\dotnet.exe set \"DOTNET_ROOT=%CD%\\.dotnet\"\n" + win
                : "#!/bin/sh\nset -e\ncd \"$(dirname \"$(readlink -f \"$0\")\")\"\nexport PATH=\"$PWD/.dotnet:$HOME/.dotnet:$HOME/.cargo/bin:$PATH\"\n" + linux;
            File.WriteAllText(path, text.ReplaceLineEndings() + Environment.NewLine);
            if (!windows) File.SetUnixFileMode(path, UnixFileMode.UserRead | UnixFileMode.UserWrite | UnixFileMode.UserExecute);
            return path;
        }
        Write("Update", """
            git -C SwarmUI pull --ff-only
            git -C comfy-rust pull --ff-only
            exec ./comfy-rust/build.sh
            """, """
            git -C SwarmUI pull --ff-only || exit /b 1
            git -C comfy-rust pull --ff-only || exit /b 1
            call comfy-rust\build.bat
            """);
        return Write("Start", "exec ./SwarmUI/launch-linux.sh \"$@\"", "call SwarmUI\\launch-windows.bat %*");
    }
}
