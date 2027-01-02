"""Run python "swarm backend/tools/test_install.py" with SwarmUI's .NET SDK on PATH.

Exercise setup with temporary folders and a stand-in launcher. No SwarmUI, CUDA or checkpoints needed.
"""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


class Setup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        project = Path(__file__).resolve().parent / "install"
        subprocess.run(["dotnet", "build", str(project)], check=True)
        cls.installer = project / "bin/Debug/net8.0/InstallSwarm.dll"

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="swarm setup ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.repo = self.root / "rust backend"
        self.backend = self.repo / "swarm backend"
        self.swarm = self.root / "SwarmUI"
        self.extensions = self.swarm / "src/Extensions"
        self.extensions.mkdir(parents=True)
        self.core = self.extensions / "ComfyRustBackend"
        self.request = self.swarm / "Data/.comfy-rust-add-backend"
        for name in ["SwarmUI.csproj", "SwarmUI.extension.props"]:
            (self.swarm / "src" / name).touch()
        for name in ["swarm", "steppe"]:
            source = self.backend / (name + "-extension")
            source.mkdir(parents=True)
            (source / (name + ".csproj")).touch()
        self.launcher = self.backend / ("selfstart.bat" if os.name == "nt" else "selfstart.sh")
        self.launcher.write_text('exit /b 0\n' if os.name == "nt" else '#!/bin/sh\n[ "$*" = "--help" ]\n')
        self.launcher.chmod(0o755)

    def setup_command(self, *args, success=True):
        result = subprocess.run(["dotnet", str(self.installer), str(self.repo), *args],
                                cwd=self.root, env={**os.environ, "SWARM_DIR": ""}, capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)

    @unittest.skipUnless(os.name == "posix", "Linux launcher")
    def test_launcher_skips_stale_toolkit_and_keeps_arguments(self):
        launcher = Path(__file__).resolve().parents[1] / "selfstart.sh"
        self.launcher.write_bytes(launcher.read_bytes())
        server = self.repo / "target/release/comfy-server"
        server.parent.mkdir(parents=True)
        server.write_text('#!/bin/sh\nprintf "%s\\n" "$LD_LIBRARY_PATH" "$@"\n')
        server.chmod(0o755)
        lib = self.root / "another toolkit/lib64"
        lib.mkdir(parents=True)
        (lib / "libcublasLt.so.13").touch()
        env = {**os.environ, "CUDA_PATH": str(self.root / "old"), "CUDA_HOME": str(lib.parent),
               "LD_LIBRARY_PATH": "/existing"}
        result = subprocess.check_output([self.launcher, "--models-root", "my models"], text=True, env=env)
        self.assertEqual(result.splitlines(), [f"{lib}:/existing", "--engine", "native", "--models-root", "my models"])

    def new_swarm(self, answers, success=True):
        result = subprocess.run(["dotnet", str(self.installer), str(self.repo), "--new-swarm"],
                                cwd=self.root, env={**os.environ, "SWARM_DIR": str(self.root / "other")},
                                input=answers, capture_output=True, text=True)
        self.assertEqual(result.returncode == 0, success, result.stdout + result.stderr)
        return result.stdout

    def prepare_new_swarm(self):
        (self.root / ".installing-swarm-rust").touch()
        (self.swarm / ".git").mkdir()
        (self.swarm / "src/SwarmUI.csproj").write_text("<Project><Version>1.2.3</Version></Project>")
        build = self.repo / ("build.bat" if os.name == "nt" else "build.sh")
        build.write_text("exit /b 0\n" if os.name == "nt" else "#!/bin/sh\nexit 0\n")
        build.chmod(0o755)

    def test_new_comfy_root_and_existing_settings(self):
        self.prepare_new_swarm()
        models = self.root / "ComfyUI" / "my models"
        for name in ("checkpoints", "loras", "vae", "embeddings", "diffusion_models"):
            (models / name).mkdir(parents=True)
        output = self.new_swarm(f'{models / "checkpoints"}\n"{models}"\nsteppe\nn\nn\n')
        self.assertIn("No model subfolders", output)
        settings = self.swarm / "Data/Settings.fds"
        original = settings.read_text()
        self.assertTrue(original.startswith("Paths:"))
        self.assertIn("ModelRoot: " + str(models).replace("\\", r"\s"), original)
        for value in ("SDModelFolder: checkpoints", "SDLoraFolder: loras", "SDVAEFolder: vae",
                      "SDEmbeddingFolder: embeddings", "ModelMetadataPerFolder: false", "IsInstalled: true"):
            self.assertIn(value, original)
        self.assertTrue(self.request.exists())
        self.assertTrue((self.extensions / "steppe-extension").is_dir())
        self.assertFalse((self.root / ".installing-swarm-rust").exists())
        (self.root / ".installing-swarm-rust").touch()
        self.new_swarm("", success=False)
        self.assertEqual(settings.read_text(), original)

    def test_new_empty_root_and_launchers(self):
        self.prepare_new_swarm()
        self.new_swarm("\n\nn\nn\n")
        self.assertTrue((self.root / "Models").is_dir())
        self.assertIn("SDModelFolder: Stable-Diffusion", (self.swarm / "Data/Settings.fds").read_text())
        for name in ("Start", "Update"):
            script = self.root / (name + (".bat" if os.name == "nt" else ".sh"))
            self.assertTrue(script.is_file())
            if os.name != "nt":
                subprocess.run(["sh", "-n", script], check=True)

    @unittest.skipUnless(os.name == "posix", "Linux symlink")
    def test_linked_backend_keeps_new_installation_separate(self):
        self.prepare_new_swarm()
        physical = self.root / "source" / "checkout"
        physical.parent.mkdir()
        self.repo.rename(physical)
        self.repo.symlink_to(physical, target_is_directory=True)
        self.new_swarm("\n\nn\nn\n")
        self.assertTrue(self.core.samefile(physical / "swarm backend/swarm-extension"))
        self.assertTrue(self.request.exists())
        self.assertFalse((physical.parent / "SwarmUI").exists())

    def test_new_swarm_layout(self):
        self.prepare_new_swarm()
        for name in ("Stable-Diffusion", "Lora", "VAE"):
            (self.root / "existing" / name).mkdir(parents=True)
        self.new_swarm("existing\n\nn\nn\n")
        settings = (self.swarm / "Data/Settings.fds").read_text()
        for value in ("SDModelFolder: Stable-Diffusion", "SDLoraFolder: Lora", "SDVAEFolder: VAE"):
            self.assertIn(value, settings)

    def test_headless_requires_explicit_target(self):
        self.setup_command("--headless", "--skip-build", success=False)
        self.assertFalse(self.core.exists())
        self.setup_command("--headless", "--skip-build", "--swarm-dir", "SwarmUI")
        self.assertTrue(self.request.exists())

    @unittest.skipUnless(os.name == "posix", "Linux launcher")
    def test_headless_dependencies_and_retry(self):
        build = self.repo / "build.sh"
        build.write_text('#!/bin/sh\n[ "$*" = "--download-cuda" ] && [ "$GIT_TERMINAL_PROMPT" = 0 ] && ! read line\n')
        build.chmod(0o755)
        # Isolate PATH so neither system FFmpeg nor a real pip can run.
        env = {**os.environ, "PATH": str(self.root), "SWARM_DIR": str(self.swarm)}
        cmd = [shutil.which("dotnet"), str(self.installer), str(self.repo), "--headless",
               "--download-cuda", "--install-ffmpeg"]
        pip = self.root / "python3"
        pip.write_text('#!/bin/sh\nset -eu\nwhile [ "$1" != "--target" ]; do shift; done\n'
                       'dir="$2/imageio_ffmpeg/binaries"\n/bin/mkdir -p "$dir"\n')
        pip.chmod(0o755)
        self.assertNotEqual(subprocess.run(cmd, env=env, capture_output=True, timeout=15).returncode, 0)
        self.assertFalse(self.core.exists())
        self.assertFalse(list((self.repo / "ref").glob("ffmpeg*")))
        pip.write_text(pip.read_text() + 'printf "#!/bin/sh\\necho ffmpeg version mock\\n" > "$dir/ffmpeg-linux-test"\n'
                       '/bin/chmod +x "$dir/ffmpeg-linux-test"\n')
        subprocess.run(cmd, env=env, check=True, timeout=15, capture_output=True)
        self.assertTrue((self.repo / "ref/ffmpeg/imageio_ffmpeg/binaries/ffmpeg-linux-test").exists())
        pip.unlink()
        subprocess.run(cmd, env=env, check=True, timeout=15, capture_output=True)

    def test_manual_setup_without_data_folder(self):
        self.setup_command("--manual-backend", "--skip-build", "--swarm-dir", "SwarmUI")
        self.assertTrue(self.core.samefile(self.backend / "swarm-extension"))
        self.assertFalse((self.swarm / "Data").exists())
        self.setup_command("--uninstall")

    def test_link_repeat_manual_and_uninstall(self):
        args = ["--skip-build", "--extension", "steppe"]
        self.setup_command(*args, "--dry-run")
        self.assertFalse(self.core.exists())
        self.assertFalse(self.request.exists())
        self.setup_command(*args)
        self.assertTrue(self.request.exists())
        self.assertTrue(self.core.samefile(self.backend / "swarm-extension"))
        steppe = self.extensions / "steppe-extension"
        self.assertTrue(steppe.samefile(self.backend / "steppe-extension"))
        self.setup_command(*args, "--manual-backend")
        self.assertFalse(self.request.exists())
        self.setup_command(*args)
        unrelated = self.extensions / "custom"
        unrelated.mkdir()
        self.setup_command("--uninstall")
        self.setup_command("--uninstall")
        self.assertEqual(list(self.extensions.iterdir()), [unrelated])
        self.assertTrue((self.backend / "swarm-extension/swarm.csproj").exists())
        self.assertFalse(self.request.exists())

    def test_copy_migration_requires_opt_in_and_preserves_files(self):
        self.core.mkdir()
        source = self.core / "ComfyRustBackendExtension.cs"
        source.write_text("local changes")
        (self.core / "ComfyRustBackendExtension.csproj").touch()
        args = ["--backup-copy", "--skip-build"]
        self.setup_command("--skip-build", success=False)
        self.setup_command(*args, "--dry-run")
        self.assertEqual(source.read_text(), "local changes")
        backup = self.swarm / "ComfyRustBackend.backup"
        # A failure after linking must put the original directory back.
        data = self.swarm / "Data"
        data.touch()
        self.setup_command(*args, success=False)
        self.assertEqual(source.read_text(), "local changes")
        self.assertFalse(backup.exists())
        data.unlink()
        self.setup_command(*args)
        self.assertTrue(self.core.samefile(self.backend / "swarm-extension"))
        self.assertEqual((backup / source.name).read_text(), "local changes")

    def test_conflict_and_failed_launch_leave_no_links(self):
        self.setup_command("--swarm-dir", "missing", "--skip-build", success=False)
        copy = self.extensions / "old"
        copy.mkdir()
        (copy / "steppe.csproj").touch()
        self.setup_command("--skip-build", "--extension", "steppe", success=False)
        self.assertFalse(self.core.exists())
        self.launcher.write_text("exit /b 1\n" if os.name == "nt" else "#!/bin/sh\nexit 1\n")
        self.setup_command("--skip-build", success=False)
        self.assertFalse(self.core.exists())
        self.core.mkdir()
        self.setup_command("--skip-build", success=False)
        self.setup_command("--uninstall")
        self.assertTrue(self.core.is_dir())
        self.assertTrue((copy / "steppe.csproj").exists())
        self.assertFalse(self.request.exists())


if __name__ == "__main__":
    unittest.main()
