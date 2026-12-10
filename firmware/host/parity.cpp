// Python <-> TensorFlow Lite Micro parity test, built for the host (Linux).
//
//   parity <model.tflite> <prefix> [max_lsb]
//
// Runs the firmware's scorer (src/scorer.cpp) on the vectors written by
// `python -m aae.parity --out <prefix>` and compares every raw int8 output
// and every clip score with the Python TFLite reference. Exits non-zero if an
// output differs by more than max_lsb (default 0: bit-exact) or a clip score
// by more than 1e-4 relative. Also prints the model's operators.
//
// TFLM and the TFLite Python package do not round the int8 requantization
// the same way, so outputs can differ by a few LSB while the scores agree to
// about 1e-5; build.sh makes one build per rounding mode to show this.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

#include "../src/scorer.h"
// Current TFLM keeps the schema under micro/; the ESP32 library's older copy does not.
#if __has_include("tensorflow/lite/micro/schema/schema_generated.h")
#include "tensorflow/lite/micro/schema/schema_generated.h"
#else
#include "tensorflow/lite/schema/schema_generated.h"
#endif

namespace {

template <typename T>
std::vector<T> read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    std::fprintf(stderr, "cannot open %s\n", path.c_str());
    std::exit(2);
  }
  std::vector<char> bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  std::vector<T> out(bytes.size() / sizeof(T));
  std::copy(bytes.begin(), bytes.begin() + out.size() * sizeof(T), reinterpret_cast<char*>(out.data()));
  return out;
}

constexpr size_t kArenaSize = 32 * 1024;
alignas(16) uint8_t g_arena[kArenaSize];

// Operator codes above 127 live in builtin_code, older ones in the
// deprecated int8 field; the larger of the two is the real one.
tflite::BuiltinOperator builtin_code(const tflite::OperatorCode* oc) {
  const auto deprecated = static_cast<tflite::BuiltinOperator>(oc->deprecated_builtin_code());
  return oc->builtin_code() > deprecated ? oc->builtin_code() : deprecated;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <model.tflite> <prefix> [max_lsb]\n", argv[0]);
    return 2;
  }
  const std::string prefix = argv[2];
  const int max_lsb = argc > 3 ? std::atoi(argv[3]) : 0;

  // 8-byte aligned copy of the model (flatbuffers needs no more).
  std::vector<char> raw_model = read_file<char>(argv[1]);
  std::vector<uint64_t> model_buf((raw_model.size() + 7) / 8 + 2);
  unsigned char* model = reinterpret_cast<unsigned char*>(model_buf.data());
  std::copy(raw_model.begin(), raw_model.end(), model);

  const tflite::Model* m = tflite::GetModel(model);
  std::map<std::string, int> ops;
  const auto* sg = m->subgraphs()->Get(0);
  for (const auto* op : *sg->operators()) {
    ops[tflite::EnumNameBuiltinOperator(builtin_code(m->operator_codes()->Get(op->opcode_index())))]++;
  }
  std::printf("operators:");
  for (const auto& kv : ops) std::printf(" %s x%d", kv.first.c_str(), kv.second);
  std::printf("\n");

  if (const char* err = aae::scorer_init(model, g_arena, kArenaSize)) {
    std::fprintf(stderr, "scorer_init: %s\n", err);
    return 1;
  }
  const aae::ModelInfo& info = aae::scorer_info();
  std::printf("dim %d, arena used %zu bytes\n", info.dim, info.arena_used);

  int clips = 0, vectors = 0, dim = 0;
  std::ifstream meta(prefix + ".txt");
  meta >> clips >> vectors >> dim;
  std::vector<double> ref_scores(clips);
  for (double& s : ref_scores) meta >> s;
  if (!meta || dim != info.dim) {
    std::fprintf(stderr, "bad %s.txt or dim mismatch (%d vs %d)\n", prefix.c_str(), dim, info.dim);
    return 2;
  }
  const std::vector<float> x = read_file<float>(prefix + ".in.f32");
  const std::vector<int8_t> ref_out = read_file<int8_t>(prefix + ".out.i8");
  const size_t n = static_cast<size_t>(clips) * vectors;
  if (x.size() != n * dim || ref_out.size() != n * dim) {
    std::fprintf(stderr, "input or output file has the wrong size\n");
    return 2;
  }

  std::vector<int8_t> out(dim);
  long mismatches = 0;
  int worst = 0;
  bool ok = true;
  for (int c = 0; c < clips; ++c) {
    double score = 0.0;
    for (int v = 0; v < vectors; ++v) {
      const size_t row = static_cast<size_t>(c) * vectors + v;
      const float e = aae::scorer_vector_error(&x[row * dim], out.data());
      if (std::isnan(e)) {
        std::fprintf(stderr, "Invoke failed\n");
        return 1;
      }
      score += e;
      for (int i = 0; i < dim; ++i) {
        const int d = std::abs(out[i] - ref_out[row * dim + i]);
        if (d != 0) ++mismatches;
        if (d > worst) worst = d;
      }
    }
    score /= vectors;
    const double rel = std::fabs(score - ref_scores[c]) / std::fabs(ref_scores[c]);
    std::printf("clip %d: score TFLM %.6f, Python %.6f, relative difference %.2e\n", c, score, ref_scores[c], rel);
    if (rel > 1e-4) ok = false;
  }
  std::printf("int8 outputs: %zu compared, %ld differ (%.2f %%), largest difference %d LSB (allowed %d)\n",
              n * dim, mismatches, 100.0 * mismatches / (n * dim), worst, max_lsb);
  if (worst > max_lsb) ok = false;
  std::printf("%s\n", ok ? "PARITY OK" : "PARITY FAILED");
  return ok ? 0 : 1;
}
