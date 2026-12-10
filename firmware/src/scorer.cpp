#include "scorer.h"

#include <math.h>
#include <string.h>

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
// Current TFLM keeps the schema under micro/; the ESP32 library's older copy does not.
#if __has_include("tensorflow/lite/micro/schema/schema_generated.h")
#include "tensorflow/lite/micro/schema/schema_generated.h"
#else
#include "tensorflow/lite/schema/schema_generated.h"
#endif

namespace aae {
namespace {

tflite::MicroInterpreter* g_interp = nullptr;
TfLiteTensor* g_in = nullptr;
TfLiteTensor* g_out = nullptr;
ModelInfo g_info;

}  // namespace

const char* scorer_init(const unsigned char* model_data, uint8_t* arena, size_t arena_size) {
  if (g_interp != nullptr) return "scorer_init called twice";
  const tflite::Model* model = tflite::GetModel(model_data);
  if (model->version() != TFLITE_SCHEMA_VERSION) return "unsupported model schema version";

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

#ifdef AAE_TFLM_NO_ERROR_REPORTER
  // Current TensorFlow Lite Micro (host parity build).
  static tflite::MicroInterpreter interp(model, resolver, arena, arena_size);
#else
  // The TFLM version in Arduino_TensorFlowLite_ESP32 still takes one.
  static tflite::MicroInterpreter interp(model, resolver, arena, arena_size,
                                         /*error_reporter=*/nullptr);
#endif
  g_interp = &interp;
  if (g_interp->AllocateTensors() != kTfLiteOk) return "AllocateTensors failed (missing op or arena too small)";

  g_in = g_interp->input(0);
  g_out = g_interp->output(0);
  if (g_in->type != kTfLiteInt8 || g_out->type != kTfLiteInt8) return "expected int8 input and output";
  g_info.dim = g_in->dims->data[g_in->dims->size - 1];
  if (g_out->dims->data[g_out->dims->size - 1] != g_info.dim) return "input and output sizes differ";
  g_info.in_scale = g_in->params.scale;
  g_info.in_zero = g_in->params.zero_point;
  g_info.out_scale = g_out->params.scale;
  g_info.out_zero = g_out->params.zero_point;
  g_info.arena_used = g_interp->arena_used_bytes();
  return nullptr;
}

const ModelInfo& scorer_info() { return g_info; }

float scorer_vector_error(const float* x, int8_t* out_raw) {
  const int dim = g_info.dim;
  int8_t* in = g_in->data.int8;
  for (int i = 0; i < dim; ++i) {
    int q = (int)lroundf(x[i] / g_info.in_scale) + g_info.in_zero;
    q = q < -128 ? -128 : (q > 127 ? 127 : q);
    in[i] = (int8_t)q;
  }
  if (g_interp->Invoke() != kTfLiteOk) return NAN;

  const int8_t* out = g_out->data.int8;
  if (out_raw != nullptr) memcpy(out_raw, out, dim);
  float sum = 0.0f;
  for (int i = 0; i < dim; ++i) {
    const float y = (out[i] - g_info.out_zero) * g_info.out_scale;
    const float d = x[i] - y;
    sum += d * d;
  }
  return sum / dim;
}

}  // namespace aae
