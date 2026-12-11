// acoustic-anomaly-edge firmware (phase 2).
//
// The whole pipeline runs on the ESP32-S3: 16 kHz audio streams through the
// log-mel front end (logmel.cpp, the DCASE 2020 Task 2 baseline features),
// every finished 640-value vector goes straight into the int8 autoencoder
// (scorer.cpp, TensorFlow Lite Micro), and the clip score is the mean
// reconstruction error. No vector is stored.
//
// Both files are the same code the host tools run (host/score.cpp, the CI
// parity and front end tests), so the device computes what Python computes.
//
// There is no microphone in this project, so the audio is a synthetic test
// signal (a hum with harmonics plus noise) generated in 512-sample blocks, the
// size an I2S driver would deliver. The score of that signal means nothing;
// the run shows that the pipeline fits and prints the time per clip, split
// into front end and model. With a microphone, read I2S samples into `block`
// instead of synth_block().

#include <Arduino.h>
#include <math.h>

#include "logmel.h"
#include "model_data.h"
#include "scorer.h"

#ifndef MACHINE_NAME
#define MACHINE_NAME "unknown"
#endif

namespace {

constexpr int kClipSamples = 10 * aae::kSampleRate;  // DCASE clips are 10 s
constexpr int kBlock = 512;
constexpr int kArenaSize = 32 * 1024;
alignas(16) uint8_t g_arena[kArenaSize];
aae::LogMel g_frontend;

struct ClipStats {
  double score_sum = 0.0;
  int vectors = 0;
  int64_t model_us = 0;
};

// xorshift32: the same signal on every boot.
uint32_t g_rng = 0x12345678u;
uint32_t next_rand() {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 17;
  g_rng ^= g_rng << 5;
  return g_rng;
}

void synth_block(int16_t* out, int start) {
  for (int i = 0; i < kBlock; ++i) {
    const float t = (float)(start + i) / aae::kSampleRate;
    float y = 0.25f * sinf(2.0f * (float)M_PI * 120.0f * t) + 0.1f * sinf(2.0f * (float)M_PI * 360.0f * t);
    y += 0.05f * ((float)(next_rand() & 0xffff) / 32768.0f - 1.0f);
    out[i] = (int16_t)lroundf(y * 32767.0f);
  }
}

void score_vector(const float* vec, void* ctx) {
  auto* s = static_cast<ClipStats*>(ctx);
  const int64_t t0 = esp_timer_get_time();
  s->score_sum += aae::scorer_vector_error(vec);
  s->model_us += esp_timer_get_time() - t0;
  ++s->vectors;
}

void halt(const char* why) {
  Serial.printf("%s, halting\n", why);
  while (true) delay(1000);
}

void run_clip() {
  static int16_t block[kBlock];
  ClipStats s;
  const int64_t t0 = esp_timer_get_time();
  int64_t synth_us = 0;
  g_frontend.begin_clip();
  for (int start = 0; start < kClipSamples; start += kBlock) {
    const int64_t ts = esp_timer_get_time();
    synth_block(block, start);
    synth_us += esp_timer_get_time() - ts;
    g_frontend.push_pcm16(block, kBlock, score_vector, &s);
  }
  g_frontend.end_clip(score_vector, &s);
  const int64_t total_us = esp_timer_get_time() - t0 - synth_us;
  const int64_t frontend_us = total_us - s.model_us;
  Serial.printf("clip: %d frames, %d vectors, score %.4f | front end %.1f ms, model %.1f ms, "
                "total %.1f ms per 10 s clip\n",
                g_frontend.frames_in_clip(), s.vectors, s.score_sum / s.vectors, frontend_us / 1000.0,
                s.model_us / 1000.0, total_us / 1000.0);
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
  if (m.dim != aae::kVectorDim) halt("model input size differs from the front end");
  g_frontend.init();
}

void loop() {
  run_clip();
  delay(5000);
}
