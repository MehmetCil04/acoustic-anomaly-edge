#pragma once

// Minimal WAV reader for the host tools: 16-bit PCM, any channel count
// (averaged to mono, like librosa.load(mono=True)). Returns false and fills
// `err` for anything else.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace aae {

struct Wav {
  int sample_rate = 0;
  std::vector<float> samples;  // mono, full scale +-1 (int16 / 32768)
};

inline bool read_wav(const std::string& path, Wav& out, std::string& err) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    err = "cannot open " + path;
    return false;
  }
  std::vector<uint8_t> d;
  uint8_t chunk[1 << 16];
  size_t n;
  while ((n = std::fread(chunk, 1, sizeof(chunk), f)) > 0) d.insert(d.end(), chunk, chunk + n);
  std::fclose(f);

  auto u16 = [&](size_t o) { return (uint32_t)d[o] | ((uint32_t)d[o + 1] << 8); };
  auto u32 = [&](size_t o) { return u16(o) | (u16(o + 2) << 16); };
  if (d.size() < 12 || std::memcmp(d.data(), "RIFF", 4) != 0 || std::memcmp(d.data() + 8, "WAVE", 4) != 0) {
    err = path + ": not a RIFF/WAVE file";
    return false;
  }
  int channels = 0, bits = 0, format = 0;
  size_t pos = 12;
  while (pos + 8 <= d.size()) {
    const uint32_t size = u32(pos + 4);
    const size_t body = pos + 8;
    if (body + size > d.size()) {
      err = path + ": truncated chunk";
      return false;
    }
    if (std::memcmp(d.data() + pos, "fmt ", 4) == 0 && size >= 16) {
      format = (int)u16(body);
      channels = (int)u16(body + 2);
      out.sample_rate = (int)u32(body + 4);
      bits = (int)u16(body + 14);
      if (format == 0xFFFE && size >= 26) format = (int)u16(body + 24);  // WAVE_FORMAT_EXTENSIBLE
    } else if (std::memcmp(d.data() + pos, "data", 4) == 0) {
      if (format != 1 || bits != 16 || channels < 1) {
        err = path + ": only 16-bit PCM is supported";
        return false;
      }
      const size_t frames = size / (2 * (size_t)channels);
      out.samples.resize(frames);
      for (size_t i = 0; i < frames; ++i) {
        float sum = 0.0f;
        for (int c = 0; c < channels; ++c) {
          const int16_t s = (int16_t)u16(body + 2 * (i * channels + c));
          sum += s * (1.0f / 32768.0f);
        }
        out.samples[i] = sum / channels;
      }
      return true;
    }
    pos = body + size + (size & 1);  // chunks are word aligned
  }
  err = path + ": no data chunk";
  return false;
}

}  // namespace aae
