#!/usr/bin/env bash
source "$(dirname "$0")/common.sh" || exit 1

repo=third_party/LIBERO-plus
prepare_checkout https://github.com/sylvestf/LIBERO-plus.git "$repo" 4976dc3
prepare_environment vita-plus requirements/plus.txt imagemagick

assets="$repo/libero/libero/assets"
if [[ ! -d "$assets/scenes" || ! -d "$assets/textures" ]]; then
  if [[ -e "$assets" || -L "$assets" ]]; then
    echo "Incomplete simulator assets at $assets. Move them aside before retrying." >&2
    exit 1
  fi
  download=data/libero-plus
  mkdir -p "$download"
  conda run --no-capture-output -n vita-plus huggingface-cli download Sylvest/LIBERO-plus assets.zip \
    --repo-type dataset --local-dir "$download"
  staging=$(mktemp -d "$repo/libero/libero/.assets-XXXXXXXX")
  trap 'rm -rf -- "$staging"' EXIT
  unzip -q "$download/assets.zip" -d "$staging"
  extracted="$staging/assets"
  if [[ ! -d "$extracted" ]]; then
    extracted="$staging/inspire/hdd/project/embodied-multimodality/public/syfei/libero_new/release/dataset/LIBERO-plus-0/assets"
  fi
  test -d "$extracted/scenes" && test -d "$extracted/textures" || { echo "Missing Plus assets in archive" >&2; exit 1; }
  mv -T "$extracted" "$assets"
fi
register_simulator vita-plus "$repo" .simulators/plus
