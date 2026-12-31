#!/bin/sh
# SwarmUI runs this for the comfy-rust backend on Linux, and adds the port and model paths as arguments (as
# selfstart.bat on Windows). It doesn't build: build first with build.sh, in the repository's root.
cd "$(dirname "$0")" || exit 1
SERVER=../target/release/comfy-server
if [ ! -x "$SERVER" ]; then
    echo "$SERVER is missing. Build it with build.sh, in the repository's root." >&2
    exit 1
fi
# The node editor for the Comfy Workflow tab, where a comfy-canvas checkout is in ref/.
CANVAS=../ref/comfy-canvas/web
[ -f "$CANVAS/index.html" ] && set -- --canvas-dir "$CANVAS" "$@"
# Ignore stale toolkit variables. The server also has a runpath to the
# toolkit it was built with, so leave the loader's other paths intact.
for root in "$CUDA_PATH" "$CUDA_HOME" /usr/local/cuda /opt/cuda "$PWD/../ref/cuda"; do
    if [ -n "$root" ] && [ -f "$root/lib64/libcublasLt.so.13" ]; then
        export LD_LIBRARY_PATH="$root/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        break
    fi
done
exec "$SERVER" --engine native "$@"
