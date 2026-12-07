#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
sha256sum -c TEACHER_UPLOAD_SHA256.txt
sha256sum -c TEACHER_DATA_SHA256.txt
python experiments/validate_teacher_datasets.py
echo "[ok] teacher raw uploads + prepared splits verified"
