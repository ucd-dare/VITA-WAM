# Shared steps for the two simulator installers.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

prepare_environment() {
  local environment=$1 requirements=$2
  shift 2
  if ! conda run -n "$environment" python --version >/dev/null 2>&1; then
    conda create -y -n "$environment" -c conda-forge python=3.11 pip "$@"
  elif (( $# )); then
    conda install -y -n "$environment" -c conda-forge "$@"
  fi
  conda run --no-capture-output -n "$environment" python -m pip install \
    torch==2.7.1+cu128 torchvision==0.22.1+cu128 --index-url https://download.pytorch.org/whl/cu128
  conda run --no-capture-output -n "$environment" python -m pip install -e . -r "$requirements"
}

prepare_checkout() {
  local url=$1 path=$2 revision=$3
  if [[ ! -e "$path" ]]; then
    mkdir -p third_party
    git clone "$url" "$path"
  fi
  if [[ "$(git -C "$path" remote get-url origin)" != "$url" ]]; then
    echo "Expected $url at $path" >&2
    return 1
  fi
  git -C "$path" -c advice.detachedHead=false checkout --detach "$revision"
}

register_simulator() {
  conda run --no-capture-output -n "$1" python scripts/setup_simulator.py "$2" --config "$3"
  conda run --no-capture-output -n "$1" python -m pip check
}
