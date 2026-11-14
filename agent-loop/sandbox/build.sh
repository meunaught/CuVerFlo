#!/usr/bin/env bash
# Build the images the agents run in. The versions here are the ones protocol.toml names.
#   ./study images                 all of them
#   ./study images probe codex     only these (probe is the image the sandbox control D19 runs in)
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
CLAUDE_CODE_VERSION=2.1.322
CODEX_VERSION=0.167.1
ANTIGRAVITY_BUILT=2026-11-11    # its installer takes no version: the tag is the day of the build
build() { docker build -q -f "$HERE/Dockerfile" --target "$1" -t "$2" "${@:3}" "$HERE" >/dev/null && echo "built $2"; }
want() { [ "$#" -eq 1 ] && return 0; local name="$1"; shift; for x in "$@"; do [ "$x" = "$name" ] && return 0; done; return 1; }
docker pull -q python:3.12-slim >/dev/null    # the sandbox's door runs in it
want probe "$@" && build probe a4-probe:1
want claude-code "$@" && build claude-code "a4-claude-code:$CLAUDE_CODE_VERSION" --build-arg "CLAUDE_CODE_VERSION=$CLAUDE_CODE_VERSION"
want codex "$@" && build codex "a4-codex:$CODEX_VERSION" --build-arg "CODEX_VERSION=$CODEX_VERSION"
want antigravity "$@" && build antigravity "a4-antigravity:$ANTIGRAVITY_BUILT"
exit 0
