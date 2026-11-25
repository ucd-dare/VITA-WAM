#!/usr/bin/env bash
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
case "${1:-}" in
  libero)
    environment=vitawam
    export LIBERO_CONFIG_PATH="$root/.simulators/libero"
    ;;
  libero-plus)
    environment=vita-plus
    export LIBERO_CONFIG_PATH="$root/.simulators/plus"
    ;;
  *)
    echo "Usage: bash scripts/evaluate.sh {libero|libero-plus} [evaluator arguments]" >&2
    exit 2
    ;;
esac

exec conda run --no-capture-output -n "$environment" bash -c '
  if [[ "$2" == libero-plus ]]; then
    export MAGICK_HOME="${MAGICK_HOME:-$CONDA_PREFIX}"
    export LD_LIBRARY_PATH="$MAGICK_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
  exec python "$@"
' bash "$root/scripts/evaluate.py" "$@"
