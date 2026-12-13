#!/usr/bin/env bash

set -euo pipefail
cd "$(dirname "$0")/../.."

checkpoints_folder_url="https://drive.google.com/drive/folders/1mLEPWdmRxYqawSO4Rf4pJ7eTSJEl1xYX"
logs_folder_url="https://drive.google.com/drive/folders/1iMi2HAiytdGO-hqa900mGv9ZGE41S_Fm"

gdown -c "$checkpoints_folder_url"
gdown -c "$logs_folder_url"
