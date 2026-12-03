#!/usr/bin/env bash
set -euo pipefail
if [[ $# -lt 1 ]]; then echo "Usage: $0 EXPERIMENT [--stop]" >&2; exit 2; fi
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_DIR="$1"; shift
cd "$REPO_DIR"
exec "$REPO_DIR/.venv/bin/python" -m training_v2.pipeline --status "$RUN_DIR" "$@"
