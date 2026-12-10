// acoustic-anomaly-edge firmware (phase 1).
//
// Loads the int8 autoencoder with TensorFlow Lite Micro and scores one clip's
// worth of feature vectors (309 vectors of 640 values = one 10 s clip), the
// same way aae/scoring.py does: quantize each float vector, run the model,
// dequantize the output, mean squared error against the float input, then the
// mean over vectors.
//
// Phase 1 has no microphone or on-device log-mel yet, so the vectors are
// deterministic pseudo-random values inside the model's input range. The
// score is therefore not meaningful; the run checks that the model loads and
// measures the inference time per clip.

#include <Arduino.h>
#include <math.h>

#include "model_data.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

#ifndef MACHINE_NAME
#define MACHINE_NAME "unknown"
#endif

namespace {

constexpr int kVectorsPerClip = 309;  // 10 s at 16 kHz, hop 512, 5 frames
constexpr int kArenaSize = 32 * 1024;
alignas(16) uint8_t g_arena[kArenaSize];

tflite::MicroInterpreter* g_interp = nullptr;
TfLiteTensor* g_in = nullptr;
TfLiteTensor* g_out = nullptr;
int g_dim = 0;

// xorshift32: same sequence on every boot.
uint32_t g_rng = 0x12345678u;
uint32_t next_rand() {
  g_rng ^= g_rng << 13;
  g_rng ^= g_rng >> 17;
  g_rng ^= g_rng << 5;
  return g_rng;
}

bool setup_model() {
  const tflite::Model* model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    Serial.printf("model schema %lu, expected %d\n",
                  (unsigned long)model->version(), TFLITE_SCHEMA_VERSION);
    return false;
  }

  // Dense layers with folded BatchNorm become FULLY_CONNECTED (+ RELU when
  // not fused). The rest covers converter variations; unused ops cost only
  // a few bytes of flash.
  static tflite::MicroMutableOpResolver<7> resolver;
  resolver.AddFullyConnected();
  resolver.AddRelu();
  resolver.AddQuantize();
  resolver.AddDequantize();
  resolver.AddReshape();
  resolver.AddAdd();
  resolver.AddMul();

  static tflite::MicroInterpreter interp(model, resolver, g_arena, kArenaSize,
                                         /*error_reporter=*/nullptr);
  g_interp = &interp;
  if (g_interp->AllocateTensors() != kTfLiteOk) {
    Serial.println("AllocateTensors failed (missing op or arena too small)");
    return false;
  }
  g_in = g_interp->input(0);
  g_out = g_interp->output(0);
  if (g_in->type != kTfLiteInt8 || g_out->type != kTfLiteInt8) {
    Serial.println("expected int8 input and output");
    return false;
  }
  g_dim = g_in->dims->data[g_in->dims->size - 1];
  if (g_out->dims->data[g_out->dims->size - 1] != g_dim) {
    Serial.println("input and output sizes differ");
    return false;
  }
  return true;
}

// Reconstruction error of one float vector (length g_dim).
float vector_error(const float* x) {
  const float in_scale = g_in->params.scale;
  const int in_zero = g_in->params.zero_point;
  for (int i = 0; i < g_dim; ++i) {
    int q = (int)lroundf(x[i] / in_scale) + in_zero;
    q = q < -128 ? -128 : (q > 127 ? 127 : q);
    g_in->data.int8[i] = (int8_t)q;
  }
  if (g_interp->Invoke() != kTfLiteOk) return NAN;

  const float out_scale = g_out->params.scale;
  const int out_zero = g_out->params.zero_point;
  float sum = 0.0f;
  for (int i = 0; i < g_dim; ++i) {
    const float y = (g_out->data.int8[i] - out_zero) * out_scale;
    const float d = x[i] - y;
    sum += d * d;
  }
  return sum / g_dim;
}

void run_clip() {
  static float x[1024];
  const float in_scale = g_in->params.scale;
  const int in_zero = g_in->params.zero_point;

  double score = 0.0;
  int64_t invoke_us = 0;
  for (int v = 0; v < kVectorsPerClip; ++v) {
    for (int i = 0; i < g_dim; ++i) {
      const int q = (int)(next_rand() & 0xff) - 128;
      x[i] = (q - in_zero) * in_scale;
    }
    const int64_t t0 = esp_timer_get_time();
    score += vector_error(x);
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
  if (!setup_model()) {
    Serial.println("model setup failed, halting");
    while (true) delay(1000);
  }
  Serial.printf("input %d values, in scale %.5f zero %d, out scale %.5f zero %d, arena used %u bytes\n",
                g_dim, g_in->params.scale, (int)g_in->params.zero_point,
                g_out->params.scale, (int)g_out->params.zero_point,
                (unsigned)g_interp->arena_used_bytes());
  if (g_dim > 1024) {
    Serial.println("input larger than the 1024-value buffer, halting");
    while (true) delay(1000);
  }
}

void loop() {
  run_clip();
  delay(5000);
}
