#!/usr/bin/env bash
# Builds TensorFlow Lite Micro for the host (pinned commit, reference kernels)
# and the parity program firmware/host/parity.
#
#   firmware/host/build.sh [tflm_checkout_dir]
set -euo pipefail

TFLM_SHA=1885d6239edb8058deec799b1bca698967ff5f02  # tflite-micro main, 2026-12-10
here=$(cd "$(dirname "$0")" && pwd)
tflm=${1:-$here/.tflm}

if [ ! -d "$tflm/.git" ]; then
  git init -q "$tflm"
  git -C "$tflm" remote add origin https://github.com/tensorflow/tflite-micro.git
fi
if [ "$(git -C "$tflm" rev-parse -q --verify HEAD || true)" != "$TFLM_SHA" ]; then
  git -C "$tflm" fetch -q --depth 1 origin "$TFLM_SHA"
  git -C "$tflm" checkout -q FETCH_HEAD
fi

make -C "$tflm" -f tensorflow/lite/micro/tools/make/Makefile -j"$(nproc)" microlite > /dev/null
lib=$(find "$tflm/gen" -name libtensorflow-microlite.a | head -n 1)
dl=$tflm/tensorflow/lite/micro/tools/make/downloads

g++ -std=c++17 -O2 -DTF_LITE_STATIC_MEMORY -DAAE_TFLM_NO_ERROR_REPORTER \
  -I"$tflm" -I"$dl/flatbuffers/include" -I"$dl/gemmlowp" -I"$dl/ruy" \
  "$here/parity.cpp" "$here/../src/scorer.cpp" "$lib" -o "$here/parity"
echo "built $here/parity against tflite-micro $TFLM_SHA"
