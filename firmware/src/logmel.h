#pragma once

// Log-mel front end, shared by the ESP32-S3 firmware (src/main.cpp) and the
// host tools (host/), so the host tests run exactly the code the device runs.
// No Arduino or ESP-IDF dependencies, no heap.
//
// It computes what aae/features.py computes with librosa (the DCASE 2020
// Task 2 baseline features):
//
//   librosa.feature.melspectrogram(y, sr=16000, n_fft=1024, hop_length=512,
//                                  n_mels=128, power=2.0)
//     -> 10 * log10(mel + eps)  -> 5 consecutive frames side by side
//
// with librosa's defaults: periodic Hann window, center=True with zero
// padding of n_fft / 2 on both sides of the clip, Slaney mel scale and
// Slaney area normalization, fmin 0, fmax sr / 2.
//
// Audio is streamed in: begin_clip(), push() any number of samples, end_clip().
// Each time a frame completes a 640-value vector, the sink is called with it.
// A 10 s clip at 16 kHz gives 313 frames and 309 vectors, like Python.

#include <cstdint>

namespace aae {

// Same values as config.yaml (feature:); tests/test_frontend.py checks them.
constexpr int kSampleRate = 16000;
constexpr int kNfft = 1024;
constexpr int kHop = 512;
constexpr int kMels = 128;
constexpr int kFrames = 5;
constexpr int kBins = kNfft / 2 + 1;  // 513 rfft bins
constexpr int kVectorDim = kMels * kFrames;  // 640

// Called once per finished feature vector (kVectorDim floats). The buffer is
// reused for the next vector.
typedef void (*VectorSink)(const float* vec, void* ctx);

class LogMel {
 public:
  // Builds the window, FFT twiddles and mel filter bank. Call once.
  void init();

  // Starts a new clip (left padding of kNfft / 2 zeros, frame history cleared).
  void begin_clip();

  // Feeds samples (float, full scale +-1, like librosa.load). Returns the
  // number of vectors handed to the sink.
  int push(const float* x, int n, VectorSink sink, void* ctx);

  // Same for 16-bit PCM samples (scaled by 1 / 32768, like soundfile).
  int push_pcm16(const int16_t* x, int n, VectorSink sink, void* ctx);

  // Ends the clip (right padding of kNfft / 2 zeros) and flushes its frames.
  int end_clip(VectorSink sink, void* ctx);

  // Log-mel frame (kMels values, dB) of the last computed frame.
  const float* last_frame() const { return frames_[(n_frames_ + kFrames - 1) % kFrames]; }
  int frames_in_clip() const { return n_frames_; }

  // Sparse mel filter bank, exposed for the tests: filter m covers rfft bins
  // first(m) .. first(m) + count(m) - 1 with weights weights(m)[0..count-1].
  int mel_first(int m) const { return mel_first_[m]; }
  int mel_count(int m) const { return mel_count_[m]; }
  const float* mel_weights(int m) const { return mel_w_ + mel_offset_[m]; }

 private:
  int add_sample(float s, VectorSink sink, void* ctx);
  void compute_frame();
  int emit_vector(VectorSink sink, void* ctx);

  float window_[kNfft];
  float cos_[kNfft / 2];
  float sin_[kNfft / 2];
  uint16_t bitrev_[kNfft];

  // librosa's 128 x 513 filter bank has 1009 non-zero weights; the rest is
  // headroom for other sample rates or sizes.
  static constexpr int kMaxWeights = 4 * kBins;
  float mel_w_[kMaxWeights];
  int16_t mel_first_[kMels];
  int16_t mel_count_[kMels];
  int16_t mel_offset_[kMels];

  float buf_[kNfft];  // sliding window of samples
  int fill_ = 0;
  float re_[kNfft];  // FFT work buffers
  float im_[kNfft];
  float power_[kBins];
  float frames_[kFrames][kMels];  // last kFrames log-mel frames, ring
  int n_frames_ = 0;
  float vec_[kVectorDim];
};

}  // namespace aae
