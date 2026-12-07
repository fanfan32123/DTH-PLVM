#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum -c DATA_SHA256.txt
echo "[ok] fixed 60/20/20 multi-condition dataset files match the packaged hashes"
