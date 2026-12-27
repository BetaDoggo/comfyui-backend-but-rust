#!/bin/sh
# SwarmUI runs this for the comfy-rust backend on Linux, and adds the port and model paths as arguments (as
# selfstart.bat on Windows). It doesn't build: build first with build.sh, in the repository's root.
# The server needs CUDA 13's libraries: CUDA_PATH or CUDA_HOME must point at the toolkit.
cd "$(dirname "$0")" || exit 1
SERVER=../target/release/comfy-server
if [ ! -x "$SERVER" ]; then
    echo "$SERVER is missing. Build it with build.sh, in the repository's root." >&2
    exit 1
fi
# The node editor for the Comfy Workflow tab, where a comfy-canvas checkout is in ref/.
CANVAS=../ref/comfy-canvas/web
[ -f "$CANVAS/index.html" ] && set -- --canvas-dir "$CANVAS" "$@"
CUDA_HOME="${CUDA_HOME:-${CUDA_PATH:-/usr/local/cuda}}"
LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" exec "$SERVER" --engine native "$@"
