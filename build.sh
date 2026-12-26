#!/bin/sh
# Builds everything on Linux: the command line program and the SwarmUI server. Run it again after pulling changes.
# It checks for the tools it needs but installs none, and downloads CUTLASS and FlashAttention-2 into ref/ once.
# CUDA_PATH picks the toolkit, and CUDA_ARCH the GPUs to build for (README, Quick start).
cd "$(dirname "$0")" || exit 1

fail() {
    echo >&2
    echo "Build stopped: $1" >&2
    exit 1
}

# rustup adds cargo to PATH only for new terminals
command -v cargo >/dev/null || PATH="$HOME/.cargo/bin:$PATH"
command -v cargo >/dev/null || fail "Rust is missing. Install it from https://rustup.rs, then run this again."
command -v git >/dev/null || fail "git is missing. Install it with your package manager, then run this again."
for tool in g++ ar; do
    command -v "$tool" >/dev/null || fail "$tool is missing. Install gcc, g++ and binutils (build-essential on Debian and Ubuntu, base-devel on Arch)."
done

is_cuda13() {
    [ -x "$1/bin/nvcc" ] && "$1/bin/nvcc" --version | grep -q "release 13\."
}
on_path=$(command -v nvcc) && on_path=$(dirname "$(dirname "$(readlink -f "$on_path")")")
cuda=
for dir in "$CUDA_PATH" "$CUDA_HOME" "$on_path" /usr/local/cuda /opt/cuda; do
    if [ -n "$dir" ] && is_cuda13 "$dir"; then
        cuda=$dir
        break
    fi
done
[ -n "$cuda" ] || fail "the CUDA 13 toolkit wasn't found. Install it from https://developer.nvidia.com/cuda-downloads, or set CUDA_PATH to its folder."
export CUDA_PATH="$cuda"
echo "CUDA toolkit: $CUDA_PATH"

# CUTLASS and FlashAttention-2 come with comfy-kitchen, at the commit build.rs names
if [ -z "$CUTLASS_DIR" ] || [ -z "$FLASH_ATTN_DIR" ]; then
    commit=$(sed -n 's/^const COMFY_KITCHEN_COMMIT: .*"\(.*\)".*/\1/p' build.rs)
    [ -n "$commit" ] || fail "couldn't read COMFY_KITCHEN_COMMIT from build.rs."
    kitchen=ref/comfy-kitchen
    # without its own .git, git would act on this repository instead
    if [ ! -e "$kitchen/.git" ]; then
        git init -q "$kitchen" && git -C "$kitchen" remote add origin https://github.com/Comfy-Org/comfy-kitchen ||
            fail "couldn't create $kitchen."
    fi
    has_headers() {
        [ -e "$kitchen/third_party/cutlass/include/cutlass/cutlass.h" ] &&
            [ -e "$kitchen/third_party/flash-attention/csrc/flash_attn/src/flash.h" ]
    }
    head=$(git -C "$kitchen" rev-parse -q --verify HEAD)
    if [ "$head" != "$commit" ] || ! has_headers; then
        echo "Downloading CUTLASS and FlashAttention-2 into $kitchen..."
        # a new checkout needs no history; an existing one keeps what it has
        depth=
        [ -n "$head" ] || depth="--depth 1"
        # shellcheck disable=SC2086 # two words, or none
        git -C "$kitchen" fetch $depth origin "$commit" &&
            git -C "$kitchen" checkout -q --detach "$commit" &&
            git -C "$kitchen" submodule update --init $depth && has_headers ||
            fail "the download into $kitchen failed (see above). Run this again to retry; if it keeps failing, delete that folder first."
    fi
fi

echo "Building. The first build takes several minutes, with little output while the GPU kernels compile..."
cargo build --release -p diffusion -p comfy-server --features comfy-server/native --bin diffusion --bin comfy-server ||
    fail "cargo reported an error (see above)."

echo
echo "Done. The programs are in ${CARGO_TARGET_DIR:-$PWD/target}/release:"
echo "  diffusion      makes images from the command line"
echo "  comfy-server   the SwarmUI backend"
echo "README.md has the next steps: \"Models\", then \"Generate from the command line\" or \"Generate from SwarmUI\"."
# diffusion remembers where the toolkit is, but comfy-server doesn't: selfstart.sh finds it, by default in /usr/local/cuda
if [ "$CUDA_PATH" != /usr/local/cuda ]; then
    echo
    echo "SwarmUI's start script needs to know where CUDA is. Set this in the environment SwarmUI starts from:"
    echo "  CUDA_HOME=\"$CUDA_PATH\""
fi
