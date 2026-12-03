#!/usr/bin/env bash
set -euo pipefail
REPO_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"
python3 -m venv .venv-quant
.venv-quant/bin/python - <<'PY'
from pathlib import Path
import site
(Path(site.getsitepackages()[0])/'training-environment.pth').write_text(str(Path('.venv/lib/python3.12/site-packages').resolve())+'\n')
PY
.venv-quant/bin/pip install --only-binary=:all: -r requirements-quant.txt
