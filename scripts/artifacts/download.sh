#!/usr/bin/env bash

set -euo pipefail
cd "$(dirname "$0")/../.."

checkpoints_folder_url="https://drive.google.com/drive/folders/1EkZStxgs3enhCtxO2e8xxIkLXmppQvXE"
logs_folder_url="https://drive.google.com/drive/folders/1nApntnW7RRtGs8bTbwgpy7JLaKELYWMq"

gdown -c "$checkpoints_folder_url"
gdown -c "$logs_folder_url"
