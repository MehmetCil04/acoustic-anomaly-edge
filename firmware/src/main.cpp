// acoustic-anomaly-edge firmware (phase 1).
//
// Loads the int8 autoencoder with TensorFlow Lite Micro and scores one clip's
// worth of feature vectors (309 vectors of 640 values = one 10 s clip) with
// scorer.cpp, which does what aae/scoring.py does and is checked against it
// by the host parity test.
//
// Phase 1 has no microphone or on-device log-mel yet, so the vectors are
// deterministic pseudo-random values inside the model's input range. The
// score is therefore not meaningful; the run checks that the model loads and
// measures the inference time per clip.

#include <Arduino.h>

#include "model_data.h"
#include "scorer.h"

#ifndef MACHINE_NAME
#define MACHINE_NAME "unknown"
#endif

namespace {

constexpr int kVectorsPerClip = 309;  // 10 s at 16 kHz, hop 512, 5 frames
constexpr int kMaxDim = 1024;
constexpr int kArenaSize = 32 * 1024;
alignas(16) uint8_t g_arena[kArenaSize];

// xorshift32: same sequence on every boot.
uint32_t g_rng = 0x12345678u;
uint32_t next_rand() {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 17;
  g_rng ^= g_rng << 5;
  return g_rng;
}

void halt(const char* why) {
  Serial.printf("%s, halting\n", why);
  while (true) delay(1000);
}

void run_clip() {
  static float x[kMaxDim];
  const aae::ModelInfo& m = aae::scorer_info();

  double score = 0.0;
  int64_t invoke_us = 0;
  for (int v = 0; v < kVectorsPerClip; ++v) {
    for (int i = 0; i < m.dim; ++i) {
      const int q = (int)(next_rand() & 0xff) - 128;
      x[i] = (q - m.in_zero) * m.in_scale;
    }
    const int64_t t0 = esp_timer_get_time();
    score += aae::scorer_vector_error(x);
    invoke_us += esp_timer_get_time() - t0;
  }
  score /= kVectorsPerClip;
  Serial.printf("clip: %d vectors, score %.4f, %.1f ms per clip, %.3f ms per vector\n",
                kVectorsPerClip, score, invoke_us / 1000.0,
                invoke_us / 1000.0 / kVectorsPerClip);
}

}  // namespace

void setup() {
  Serial.begin(115200);
  delay(500);
  Serial.printf("\nacoustic-anomaly-edge, machine %s, model %u bytes, %d MHz\n",
                MACHINE_NAME, g_model_len, (int)getCpuFrequencyMhz());
  if (const char* err = aae::scorer_init(g_model, g_arena, kArenaSize)) halt(err);

  const aae::ModelInfo& m = aae::scorer_info();
  Serial.printf("input %d values, in scale %.5f zero %d, out scale %.5f zero %d, arena used %u bytes\n",
                m.dim, m.in_scale, m.in_zero, m.out_scale, m.out_zero, (unsigned)m.arena_used);
  if (m.dim > kMaxDim) halt("input larger than the vector buffer");
}

void loop() {
  run_clip();
  delay(5000);
}
