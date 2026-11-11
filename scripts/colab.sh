#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 <github_token> <config_path>"
  exit 1
fi

GITHUB_TOKEN="$1"
CONFIG_PATH="$2"
REPO_DIR="/content/co5175_mla"
DRIVE_BASE="/content/drive/MyDrive/hcmut_master/HK261/machine_learning_and_applications/assignments"

if [[ ! -d /content/drive/MyDrive ]]; then
  echo 'Mount Google Drive first: drive.mount("/content/drive")'
  exit 1
fi

if [[ -d "$REPO_DIR" ]]; then
  echo "Reusing existing $REPO_DIR"
else
  git clone \
    -b tronglh \
    "https://tronglh241:${GITHUB_TOKEN}@github.com/tronglh241/co5175_mla.git" \
    "$REPO_DIR"
fi

cd "$REPO_DIR"
git remote set-url origin https://github.com/tronglh241/co5175_mla.git

mkdir -p datasets
touch datasets/__init__.py

pip install -q -r requirements.colab.txt

mkdir -p "$DRIVE_BASE/checkpoints" "$DRIVE_BASE/logs"

ln -sfn "$DRIVE_BASE/checkpoints" checkpoints
ln -sfn "$DRIVE_BASE/logs" logs

if [[ ! -f "$CONFIG_PATH" ]]; then
  echo "Config not found: $CONFIG_PATH"
  exit 1
fi

flame run "$CONFIG_PATH"