#!/usr/bin/env bash
source "$(dirname "$0")/common.sh" || exit 1

repo=third_party/LIBERO
prepare_checkout https://github.com/Lifelong-Robot-Learning/LIBERO.git "$repo" 8f1084e
prepare_environment vitawam requirements/eval.txt
register_simulator vitawam "$repo" .simulators/libero
