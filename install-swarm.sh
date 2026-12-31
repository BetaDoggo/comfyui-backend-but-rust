#!/bin/sh
# Run from anywhere. Keep paths relative to the caller and leave PATH
# unchanged for build.sh (it is part of the CUDA compiler cache key).
repo=$(cd "$(dirname "$0")" && pwd -P) || exit 1
sdk=$(command -v dotnet) || sdk="$HOME/.dotnet/dotnet"
[ -x "$sdk" ] || { echo "Install the .NET SDK used by SwarmUI first." >&2; exit 1; }
exec "$sdk" run --project "$repo/swarm backend/tools/install" -- "$repo" "$@"
