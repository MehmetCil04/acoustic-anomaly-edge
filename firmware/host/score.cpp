// Host build of the whole device pipeline: wav -> log-mel (src/logmel.cpp)
// -> int8 autoencoder with TensorFlow Lite Micro (src/scorer.cpp) -> score.
//
//   score <model.tflite> a.wav b.wav ...   one line per file
//   score <model.tflite>                   reads wav paths from stdin, one
//                                          per line, and answers each at once
//
// Output, tab separated:  <score> <vectors> <path>
// or on failure:          error <path> <message>
//
// The score is the mean squared reconstruction error over the clip's
// vectors (aae.scoring.file_score), computed while the audio streams
// through the front end, as on the device: no vector is stored.
// aae/cpp_eval.py uses it for AUC on the test set, demo/ for the MQTT demo.

#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

#include "../src/logmel.h"
#include "../src/scorer.h"
#include "wav.h"

namespace {

constexpr size_t kArenaSize = 32 * 1024;
alignas(16) uint8_t g_arena[kArenaSize];
aae::LogMel g_frontend;
// The interpreter (a function-local static in scorer.cpp) reads the model
// until it is destroyed at exit, so the model must outlive it: a global
// created before main is destroyed after that static.
std::vector<uint64_t> g_model;

struct ClipScore {
  double sum = 0.0;
  int vectors = 0;
  bool failed = false;
};

void score_vector(const float* vec, void* ctx) {
  auto* s = static_cast<ClipScore*>(ctx);
  const float e = aae::scorer_vector_error(vec);
  if (std::isnan(e)) s->failed = true;
  s->sum += e;
  ++s->vectors;
}

void score_file(const std::string& path) {
  aae::Wav wav;
  std::string err;
  if (!aae::read_wav(path, wav, err)) {
    std::printf("error\t%s\t%s\n", path.c_str(), err.c_str());
  } else if (wav.sample_rate != aae::kSampleRate) {
    std::printf("error\t%s\t%d Hz, expected %d Hz\n", path.c_str(), wav.sample_rate, aae::kSampleRate);
  } else {
    ClipScore s;
    g_frontend.begin_clip();
    g_frontend.push(wav.samples.data(), (int)wav.samples.size(), score_vector, &s);
    g_frontend.end_clip(score_vector, &s);
    if (s.failed || s.vectors == 0)
      std::printf("error\t%s\t%s\n", path.c_str(), s.failed ? "model failed to run" : "clip too short");
    else
      std::printf("%.9g\t%d\t%s\n", s.sum / s.vectors, s.vectors, path.c_str());
  }
  std::fflush(stdout);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: score <model.tflite> [wav ...]\n");
    return 2;
  }
  FILE* f = std::fopen(argv[1], "rb");
  if (!f) {
    std::fprintf(stderr, "cannot open %s\n", argv[1]);
    return 2;
  }
  // TFLM reads the flatbuffer in place; keep it 16-byte aligned.
  std::vector<uint8_t> raw;
  uint8_t buf[1 << 16];
  size_t n;
  while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) raw.insert(raw.end(), buf, buf + n);
  std::fclose(f);
  g_model.resize((raw.size() + 7) / 8 + 2);
  uint8_t* aligned = reinterpret_cast<uint8_t*>(g_model.data());
  aligned += (16 - reinterpret_cast<uintptr_t>(aligned) % 16) % 16;
  std::copy(raw.begin(), raw.end(), aligned);

  if (const char* err = aae::scorer_init(aligned, g_arena, kArenaSize)) {
    std::fprintf(stderr, "%s\n", err);
    return 2;
  }
  if (aae::scorer_info().dim != aae::kVectorDim) {
    std::fprintf(stderr, "model takes %d values, the front end makes %d\n", aae::scorer_info().dim,
                 aae::kVectorDim);
    return 2;
  }
  g_frontend.init();

  if (argc > 2) {
    for (int i = 2; i < argc; ++i) score_file(argv[i]);
  } else {
    std::string line;
    while (std::getline(std::cin, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (!line.empty()) score_file(line);
    }
  }
  return 0;
}
