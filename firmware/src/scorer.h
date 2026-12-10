#pragma once

// Anomaly scoring with TensorFlow Lite Micro, shared by the ESP32-S3 firmware
// (src/main.cpp) and the host parity test (host/parity.cpp), so the test runs
// exactly the code the device runs. No Arduino or ESP-IDF dependencies.

#include <cstddef>
#include <cstdint>

namespace aae {

struct ModelInfo {
  int dim = 0;            // values per feature vector (640)
  float in_scale = 0.0f;  // int8 input quantization
  int in_zero = 0;
  float out_scale = 0.0f;  // int8 output quantization
  int out_zero = 0;
  size_t arena_used = 0;  // bytes of the tensor arena actually used
};

// Loads the .tflite flatbuffer (16-byte aligned) into the interpreter. Call
// once. Returns nullptr on success, otherwise a short error message.
const char* scorer_init(const unsigned char* model, uint8_t* arena, size_t arena_size);

const ModelInfo& scorer_info();

// Reconstruction error of one float vector of length scorer_info().dim, the
// same as aae/scoring.py: quantize, run the model, dequantize, mean squared
// error against the float input. If out_raw is given, the model's raw int8
// output is copied there. Returns NAN if the model fails to run.
float scorer_vector_error(const float* x, int8_t* out_raw = nullptr);

}  // namespace aae
