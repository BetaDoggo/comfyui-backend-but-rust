#!/bin/sh
# Builds everything on Linux: the command line program and the SwarmUI server. Run it again after pulling changes.
# It checks for the tools it needs, and downloads CUTLASS and FlashAttention-2 into ref/ once. Without a CUDA 13 toolkit it
# offers to download the parts the build needs into ref/cuda; --download-cuda does that without asking.
# On its own, outside the repository, it clones the repository beside itself and builds that.
# CUDA_PATH picks the toolkit, and CUDA_ARCH the GPUs to build for (README, Quick start).
cd "$(dirname "$0")" || exit 1

fail() {
    echo >&2
    echo "Build stopped: $1" >&2
    exit 1
}

download_cuda=
for arg in "$@"; do
    case "$arg" in
        --download-cuda) download_cuda=1 ;;
        *) fail "unknown option $arg. The only one is --download-cuda." ;;
    esac
done

# On its own: get the repository, and let the script in it do the rest
if [ ! -e build.rs ] && [ ! -e Cargo.toml ]; then
    repo=comfyui-backend-but-rust
    if [ ! -e "$repo" ]; then
        command -v git >/dev/null || fail "git is missing. Install it with your package manager, then run this again."
        echo "The source code isn't here, so this downloads it into $PWD/$repo..."
        git clone "https://github.com/BetaDoggo/$repo" "$repo" || fail "couldn't download the source code (see above)."
    fi
    [ -f "$repo/build.rs" ] && [ -f "$repo/build.sh" ] || fail "$PWD/$repo isn't a copy of the repository. Move it away, then run this again."
    echo "Building in $PWD/$repo"
    exec sh "$repo/build.sh" "$@"
fi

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

# The parts of NVIDIA's toolkit that the build and the programs use, as its manifest (redistrib_13.5.1.json) lists them.
# build.bat has the same version.
cuda_url=https://developer.download.nvidia.com/compute/cuda/redist
cuda_packages="
76d11137cd996c32fbc81e6100625767101d6134a7f0a8d53ed6cbe8cb92b98d cuda_nvcc 13.5.79
4112b29757a19e88b2a3e580575f067b16e2699d331b4323967ee1951bc7be5c cuda_crt 13.5.79
f1d6e5fa74d91c7c18ebeeb13d0067530ad288b6b173b643167a97b8870a3826 cuda_cudart 13.5.76
5139f641e72df6b0c64ee9e68cabaeafa9a5e36a4b1f7d370a1dc0dac62dd72f cccl 13.3.5.0.6
00f710d7596767458b8fb40ed184d7649ec6861e88666cd96288b5daa46ec130 libnvvm 13.5.79
ac479efa183ae2e7913b4fe13299ad5c093613b525f88e55433d9c7ffda04ed1 libcublas 13.11.0.59
"
# Archives and unpacked files stay in ref/cuda.part until all of it is there, so ref/cuda is never half a toolkit and a
# retry continues where the last one stopped.
get_cuda() {
    for tool in curl tar xz sha256sum; do
        command -v "$tool" >/dev/null || fail "$tool is missing, and downloading CUDA needs it. Install it with your package manager, then run this again."
    done
    part=ref/cuda.part
    rm -rf "$part/toolkit"
    mkdir -p "$part/toolkit/lib" || fail "couldn't create $part."
    # nvcc and build.rs look in lib64
    ln -s lib "$part/toolkit/lib64" || fail "couldn't write to $part."
    echo "$cuda_packages" | while read -r sum name version; do
        [ -n "$name" ] || continue
        file=$name-linux-x86_64-$version-archive.tar.xz
        if ! echo "$sum  $part/$file" | sha256sum -c --status 2>/dev/null; then
            echo "Downloading $file..."
            curl -fL --retry 3 -C - --progress-bar -o "$part/$file" "$cuda_url/$name/linux-x86_64/$file" || exit 1
            if ! echo "$sum  $part/$file" | sha256sum -c --status; then
                rm -f "$part/$file"
                echo "$file doesn't match NVIDIA's checksum, so it was deleted." >&2
                exit 1
            fi
        fi
        # cuBLAS's static libraries take 1 GB and nothing links them
        tar -xJf "$part/$file" -C "$part/toolkit" --strip-components=1 --exclude='libcublas*_static.a' || exit 1
    done || fail "the CUDA download failed (see above). Run this again to continue it; if it keeps failing, delete $part first."
    rm -rf ref/cuda
    mv "$part/toolkit" ref/cuda && rm -rf "$part" || fail "couldn't move the toolkit to ref/cuda."
}

on_path=$(command -v nvcc) && on_path=$(dirname "$(dirname "$(readlink -f "$on_path")")")
cuda=
for dir in "$CUDA_PATH" "$CUDA_HOME" "$on_path" /usr/local/cuda /opt/cuda "$PWD/ref/cuda"; do
    if [ -n "$dir" ] && is_cuda13 "$dir"; then
        cuda=$dir
        break
    fi
done
if [ -z "$cuda" ]; then
    echo "The CUDA 13 toolkit wasn't found."
    if [ -z "$download_cuda" ] && [ -t 0 ]; then
        echo "This can download the parts it needs from NVIDIA into ref/cuda: 890 MB, and about 2 GB of disk space while it unpacks."
        echo "They are under NVIDIA's license: https://docs.nvidia.com/cuda/eula/index.html"
        printf "Accept the license and download them? [y/N] "
        read -r answer
        case "$answer" in [Yy] | [Yy][Ee][Ss]) download_cuda=1 ;; esac
    fi
    [ -n "$download_cuda" ] || fail "CUDA 13 is needed. Install it from https://developer.nvidia.com/cuda-downloads, set CUDA_PATH to its folder, or run this with --download-cuda."
    get_cuda
    cuda=$PWD/ref/cuda
    is_cuda13 "$cuda" || fail "the downloaded nvcc in ref/cuda doesn't run."
fi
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
# diffusion remembers where the toolkit is, but comfy-server doesn't: selfstart.sh finds it in /usr/local/cuda or ref/cuda
if [ "$CUDA_PATH" != /usr/local/cuda ] && [ "$CUDA_PATH" != "$PWD/ref/cuda" ]; then
    echo
    echo "SwarmUI's start script needs to know where CUDA is. Set this in the environment SwarmUI starts from:"
    echo "  CUDA_HOME=\"$CUDA_PATH\""
fi
