#!/bin/sh
# Can be downloaded by itself. Never search for an existing SwarmUI.
set -eu
source_dir=$(cd "$(dirname "$0")" && pwd -P)
fail() { echo "$1" >&2; exit 1; }
ask() {
    printf '%s [y/N] ' "$1"
    read -r answer
    case "$answer" in y|Y|yes|Yes) return 0;; *) return 1;; esac
}
echo "Install a NEW SwarmUI and comfy-rust backend. Allow several minutes and several GB plus CUDA."
for tool in git curl g++ ar; do
    command -v "$tool" >/dev/null || fail "Missing $tool. Install Git, curl, g++ and binutils first."
done
printf 'New installation folder [%s/Swarm-Rust]: ' "$HOME"
read -r root
root=${root:-"$HOME/Swarm-Rust"}
case "$root" in '~/'*) root="$HOME/${root#??}";; esac
if [ ! -f "$root/.installing-swarm-rust" ]; then
    mkdir -- "$root" || fail "Choose a new folder that does not already exist."
    touch "$root/.installing-swarm-rust"
fi
cd -- "$root"
export PATH="$PWD/.dotnet:$HOME/.dotnet:$HOME/.cargo/bin:$PATH"
if ! cargo --version >/dev/null 2>&1; then
    ask "Install Rust for your user account with rustup?" || fail "Rust is required."
    curl -fsSL https://sh.rustup.rs -o rustup-init.sh
    sh rustup-init.sh -y --profile minimal
fi
if ! dotnet --list-sdks 2>/dev/null | grep -q '^10\.'; then
    echo "Installing the .NET 10 SDK in $PWD/.dotnet"
    curl -fsSL https://dot.net/v1/dotnet-install.sh -o dotnet-install.sh
    bash dotnet-install.sh --channel 10.0 --install-dir "$PWD/.dotnet"
fi
if [ ! -d comfy-rust/.git ]; then
    if [ -f "$source_dir/swarm backend/tools/install/NewSwarm.cs" ] && [ -d "$source_dir/.git" ] &&
        ask "Build and link the backend from $source_dir? Keep it in place. Choose No to download a fresh checkout."; then
        case "$PWD/" in "$source_dir/"*) fail "Choose a folder outside the backend checkout.";; esac
        ln -sT "$source_dir" comfy-rust
    else
        git clone https://github.com/BetaDoggo/comfyui-backend-but-rust comfy-rust
    fi
fi
backend=$(readlink -f comfy-rust)
exec dotnet run --project "$backend/swarm backend/tools/install" -- "$PWD/comfy-rust" --new-swarm
