#!/usr/bin/env bash

set -euo pipefail
cd "$(dirname "$0")/../.."

texfiles=(
  reports/report.tex
  reports/slides.tex
)

if [ "$#" -gt 0 ]; then
  texfiles=("$@")
fi

if [ -n "$(docker compose ps --status running -q latex)" ]; then
  :
elif [ -n "$(docker compose ps --all -q latex)" ]; then
  docker compose start latex
else
  docker compose up -d --build latex
fi

for texfile in "${texfiles[@]}"; do
  if [ ! -f "$texfile" ]; then
    echo "skip missing $texfile" >&2
    continue
  fi

  docker compose exec -T latex bash -c '
    set -euo pipefail

    texfile="$1"
    latexindent -y="defaultIndent: \"    \"" -s -wd "$texfile"
    rm -f "${texfile%.*}".bak*
    latexmk -lualatex -shell-escape -silent -interaction=batchmode -cd "$texfile"
  ' _ "$texfile"
done
