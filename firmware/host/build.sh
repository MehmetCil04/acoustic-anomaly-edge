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

dl=$tflm/tensorflow/lite/micro/tools/make/downloads

# Two builds of the library and the parity program (plus the device pipeline
# tool `score`, default rounding only):
#   parity         TFLM defaults (double rounding in requantization), as on
#                  the ESP32-S3
#   parity_single  -DTFLITE_SINGLE_ROUNDING=1, much closer to the TensorFlow
#                  Lite Python package: pump bit-exact, fan 0.09 % of outputs
#                  differ by at most 2 LSB (default build: 17-23 %, up to 8)
build() {  # <name> <gendir> <defines>
  make -C "$tflm" -f tensorflow/lite/micro/tools/make/Makefile -j"$(nproc)"     GENDIR="$2/" ADDITIONAL_DEFINES="$3" microlite > /dev/null
  # shellcheck disable=SC2086
  g++ -std=c++17 -O2 -DTF_LITE_STATIC_MEMORY -DAAE_TFLM_NO_ERROR_REPORTER $3     -I"$tflm" -I"$dl/flatbuffers/include" -I"$dl/gemmlowp" -I"$dl/ruy"     "$here/parity.cpp" "$here/../src/scorer.cpp" "$tflm/$2/lib/libtensorflow-microlite.a"     -o "$here/$1"
}
# AAE_SCORE_ONLY=1 (demo image): only the default library and `score`.
if [ "${AAE_SCORE_ONLY:-0}" = 1 ]; then
  make -C "$tflm" -f tensorflow/lite/micro/tools/make/Makefile -j"$(nproc)" GENDIR="gen/aae_default/" microlite > /dev/null
else
  build parity gen/aae_default ""
  build parity_single gen/aae_single "-DTFLITE_SINGLE_ROUNDING=1"
fi

# score: wav -> log-mel -> TFLM -> clip score, the whole device pipeline.
g++ -std=c++17 -O2 -DTF_LITE_STATIC_MEMORY -DAAE_TFLM_NO_ERROR_REPORTER   -I"$tflm" -I"$dl/flatbuffers/include" -I"$dl/gemmlowp" -I"$dl/ruy"   "$here/score.cpp" "$here/../src/scorer.cpp" "$here/../src/logmel.cpp"   "$tflm/gen/aae_default/lib/libtensorflow-microlite.a" -static-libstdc++ -static-libgcc -o "$here/score"
echo "built host tools against tflite-micro $TFLM_SHA"
