set -euo pipefail
cd "$(dirname "$0")/../.."

paths=()

if [ "$#" -eq 0 ]; then
  for p in datasets engine handlers models scripts tests; do
    if [ -d "$p" ] && [ -n "$(find "$p" -type f \( -name '*.py' -o -name '*.pyi' \) -print -quit)" ]; then
      paths+=("$p")
    fi
  done
else
  for p in "$@"; do
    if [ -d "$p" ] && [ -n "$(find "$p" -type f \( -name '*.py' -o -name '*.pyi' \) -print -quit)" ]; then
      paths+=("$p")
    else
      echo "lint.sh: skip missing or empty '$p'" >&2
    fi
  done
fi

if [ "${#paths[@]}" -eq 0 ]; then
  echo "lint.sh: nothing to lint" >&2
  exit 0
fi

python3 -m ruff check "${paths[@]}"
python3 -m ruff format --check "${paths[@]}"
python3 -m mypy "${paths[@]}"
python3 scripts/lint/ast_rules.py "${paths[@]}"
