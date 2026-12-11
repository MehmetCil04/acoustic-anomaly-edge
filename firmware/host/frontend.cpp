// Host build of the firmware's log-mel front end (src/logmel.cpp).
//
//   frontend <in.wav> <out.f32>      feature vectors of one file, float32,
//                                    shape (vectors, 640), row-major
//   frontend --filterbank <out.f32>  the mel filter bank as a dense
//                                    (128, 513) float32 matrix
//
// tests/test_frontend.py and aae/frontend_check.py compare the output with
// aae/features.py (librosa). Plain C++17, no TensorFlow Lite Micro:
//
//   g++ -std=c++17 -O2 -Ifirmware/src firmware/host/frontend.cpp
//       firmware/src/logmel.cpp -o firmware/host/frontend   (one line)

#include <cstdio>
#include <string>
#include <vector>

#include "../src/logmel.h"
#include "wav.h"

namespace {

aae::LogMel g_frontend;

void collect(const float* vec, void* ctx) {
  auto* out = static_cast<std::vector<float>*>(ctx);
  out->insert(out->end(), vec, vec + aae::kVectorDim);
}

bool write_f32(const std::string& path, const std::vector<float>& v) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) return false;
  const bool ok = std::fwrite(v.data(), sizeof(float), v.size(), f) == v.size();
  return std::fclose(f) == 0 && ok;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: frontend <in.wav> <out.f32> | frontend --filterbank <out.f32>\n");
    return 2;
  }
  g_frontend.init();
  const std::string arg = argv[1], out_path = argv[2];

  if (arg == "--filterbank") {
    std::vector<float> fb((size_t)aae::kMels * aae::kBins, 0.0f);
    for (int m = 0; m < aae::kMels; ++m)
      for (int i = 0; i < g_frontend.mel_count(m); ++i)
        fb[(size_t)m * aae::kBins + g_frontend.mel_first(m) + i] = g_frontend.mel_weights(m)[i];
    if (!write_f32(out_path, fb)) return 1;
    return 0;
  }

  aae::Wav wav;
  std::string err;
  if (!aae::read_wav(arg, wav, err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  if (wav.sample_rate != aae::kSampleRate) {
    std::fprintf(stderr, "%s: %d Hz, the front end is built for %d Hz\n", arg.c_str(), wav.sample_rate,
                 aae::kSampleRate);
    return 1;
  }
  std::vector<float> vectors;
  g_frontend.begin_clip();
  g_frontend.push(wav.samples.data(), (int)wav.samples.size(), collect, &vectors);
  g_frontend.end_clip(collect, &vectors);
  if (!write_f32(out_path, vectors)) {
    std::fprintf(stderr, "cannot write %s\n", out_path.c_str());
    return 1;
  }
  std::printf("%s: %zu samples, %d frames, %zu vectors\n", arg.c_str(), wav.samples.size(),
              g_frontend.frames_in_clip(), vectors.size() / aae::kVectorDim);
  return 0;
}
