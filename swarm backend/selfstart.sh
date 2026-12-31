#!/bin/sh
# SwarmUI runs this for the comfy-rust backend on Linux, and adds the port and model paths as arguments (as
# selfstart.bat on Windows). It doesn't build: build first with build.sh, in the repository's root.
# The server needs CUDA 13's libraries: from CUDA_HOME or CUDA_PATH, else /usr/local/cuda, else what build.sh downloaded.
cd "$(dirname "$0")" || exit 1
SERVER=../target/release/comfy-server
if [ ! -x "$SERVER" ]; then
    echo "$SERVER is missing. Build it with build.sh, in the repository's root." >&2
    exit 1
fi
# The node editor for the Comfy Workflow tab, where a comfy-canvas checkout is in ref/.
CANVAS=../ref/comfy-canvas/web
[ -f "$CANVAS/index.html" ] && set -- --canvas-dir "$CANVAS" "$@"
CUDA_HOME="${CUDA_HOME:-$CUDA_PATH}"
if [ -z "$CUDA_HOME" ]; then
    CUDA_HOME=/usr/local/cuda
    [ -e "$CUDA_HOME/lib64/libcublasLt.so.13" ] || [ ! -d ../ref/cuda ] || CUDA_HOME=$(cd ../ref/cuda && pwd)
fi
LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" exec "$SERVER" --engine native "$@"
