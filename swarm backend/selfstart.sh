#!/bin/sh
# SwarmUI runs this for the comfy-rust backend on Linux, and adds the port and model paths as arguments (as
# selfstart.bat on Windows). It doesn't build: build first with
#   cargo build --release -p comfy-server --features native
# The server needs CUDA 13's libraries: CUDA_PATH or CUDA_HOME must point at the toolkit.
cd "$(dirname "$0")" || exit 1
SERVER=../target/release/comfy-server
if [ ! -x "$SERVER" ]; then
    echo "$SERVER is missing. Build it with: cargo build --release -p comfy-server --features native" >&2
    exit 1
fi
CUDA_HOME="${CUDA_HOME:-${CUDA_PATH:-/usr/local/cuda}}"
LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" exec "$SERVER" --engine native "$@"
