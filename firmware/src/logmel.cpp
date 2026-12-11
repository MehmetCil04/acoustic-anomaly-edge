#include "logmel.h"

#include <math.h>
#include <string.h>

namespace aae {
namespace {

// librosa adds numpy's float64 machine epsilon before the log; with float32
// spectra (numpy 2 promotion) it is added in float32.
constexpr float kLogEps = 2.220446049250313e-16f;

// Slaney mel scale (librosa.hz_to_mel / mel_to_hz with htk=False): linear
// below 1 kHz, logarithmic above. Double precision, like librosa.
constexpr double kFsp = 200.0 / 3.0;
constexpr double kMinLogHz = 1000.0;
constexpr double kMinLogMel = kMinLogHz / kFsp;  // 15

double logstep() { return log(6.4) / 27.0; }

double hz_to_mel(double f) {
  if (f >= kMinLogHz) return kMinLogMel + log(f / kMinLogHz) / logstep();
  return f / kFsp;
}

double mel_to_hz(double m) {
  if (m >= kMinLogMel) return kMinLogHz * exp(logstep() * (m - kMinLogMel));
  return kFsp * m;
}

}  // namespace

void LogMel::init() {
  const double pi = 3.14159265358979323846;

  // Periodic Hann window (scipy.signal.get_window("hann", N, fftbins=True)).
  for (int i = 0; i < kNfft; ++i) window_[i] = (float)(0.5 - 0.5 * cos(2.0 * pi * i / kNfft));

  // FFT twiddles e^{-2 pi i k / N} and the bit-reversal permutation.
  for (int k = 0; k < kNfft / 2; ++k) {
    cos_[k] = (float)cos(2.0 * pi * k / kNfft);
    sin_[k] = (float)sin(2.0 * pi * k / kNfft);
  }
  int bits = 0;
  while ((1 << bits) < kNfft) ++bits;
  for (int i = 0; i < kNfft; ++i) {
    int r = 0;
    for (int b = 0; b < bits; ++b) r |= ((i >> b) & 1) << (bits - 1 - b);
    bitrev_[i] = (uint16_t)r;
  }

  // Mel filter bank, the same arithmetic as librosa.filters.mel (float32
  // weights, then Slaney area normalization computed in double).
  double mel_f[kMels + 2];
  const double lo = hz_to_mel(0.0), hi = hz_to_mel(kSampleRate / 2.0);
  const double step = (hi - lo) / (kMels + 1);  // numpy.linspace
  for (int i = 0; i < kMels + 2; ++i) mel_f[i] = mel_to_hz(i * step + lo);
  mel_f[kMels + 1] = mel_to_hz(hi);
  const double bin_hz = 1.0 / (kNfft * (1.0 / kSampleRate));  // numpy.fft.rfftfreq

  int used = 0;
  for (int m = 0; m < kMels; ++m) {
    const double fdiff_lo = mel_f[m + 1] - mel_f[m];
    const double fdiff_hi = mel_f[m + 2] - mel_f[m + 1];
    const double enorm = 2.0 / (mel_f[m + 2] - mel_f[m]);
    mel_first_[m] = 0;
    mel_count_[m] = 0;
    mel_offset_[m] = (int16_t)used;
    for (int k = 0; k < kBins; ++k) {
      const double f = k * bin_hz;
      const double lower = -(mel_f[m] - f) / fdiff_lo;
      const double upper = (mel_f[m + 2] - f) / fdiff_hi;
      double w = lower < upper ? lower : upper;
      if (w < 0.0) w = 0.0;
      const float w32 = (float)((double)(float)w * enorm);
      if (w32 == 0.0f) continue;
      // A triangle's non-zero weights are contiguous.
      if (mel_count_[m] == 0) mel_first_[m] = (int16_t)k;
      if (used < kMaxWeights) mel_w_[used++] = w32;
      ++mel_count_[m];
    }
  }
  begin_clip();
}

void LogMel::begin_clip() {
  // center=True: the first frame is centred on sample 0, so the clip starts
  // with kNfft / 2 zeros.
  memset(buf_, 0, sizeof(buf_));
  fill_ = kNfft / 2;
  n_frames_ = 0;
}

int LogMel::push(const float* x, int n, VectorSink sink, void* ctx) {
  int out = 0;
  for (int i = 0; i < n; ++i) out += add_sample(x[i], sink, ctx);
  return out;
}

int LogMel::push_pcm16(const int16_t* x, int n, VectorSink sink, void* ctx) {
  int out = 0;
  for (int i = 0; i < n; ++i) out += add_sample(x[i] * (1.0f / 32768.0f), sink, ctx);
  return out;
}

int LogMel::end_clip(VectorSink sink, void* ctx) {
  int out = 0;
  for (int i = 0; i < kNfft / 2; ++i) out += add_sample(0.0f, sink, ctx);
  return out;
}

int LogMel::add_sample(float s, VectorSink sink, void* ctx) {
  buf_[fill_++] = s;
  if (fill_ < kNfft) return 0;
  compute_frame();
  memmove(buf_, buf_ + kHop, (kNfft - kHop) * sizeof(float));
  fill_ = kNfft - kHop;
  return emit_vector(sink, ctx);
}

void LogMel::compute_frame() {
  // Windowed frame in bit-reversed order, then an in-place radix-2 FFT.
  for (int i = 0; i < kNfft; ++i) {
    re_[bitrev_[i]] = buf_[i] * window_[i];
    im_[i] = 0.0f;
  }
  for (int len = 2; len <= kNfft; len <<= 1) {
    const int half = len >> 1;
    const int tstep = kNfft / len;
    for (int i = 0; i < kNfft; i += len) {
      for (int j = 0; j < half; ++j) {
        const float wr = cos_[j * tstep];
        const float wi = -sin_[j * tstep];
        const int a = i + j, b = a + half;
        const float xr = re_[b] * wr - im_[b] * wi;
        const float xi = re_[b] * wi + im_[b] * wr;
        re_[b] = re_[a] - xr;
        im_[b] = im_[a] - xi;
        re_[a] += xr;
        im_[a] += xi;
      }
    }
  }
  for (int k = 0; k < kBins; ++k) power_[k] = re_[k] * re_[k] + im_[k] * im_[k];

  float* frame = frames_[n_frames_ % kFrames];
  for (int m = 0; m < kMels; ++m) {
    const float* w = mel_weights(m);
    const float* p = power_ + mel_first_[m];
    float sum = 0.0f;
    for (int i = 0; i < mel_count_[m]; ++i) sum += w[i] * p[i];
    frame[m] = 10.0f * log10f(sum + kLogEps);  // 20 / power * log10, power 2
  }
  ++n_frames_;
}

int LogMel::emit_vector(VectorSink sink, void* ctx) {
  if (n_frames_ < kFrames) return 0;
  // Vector = frames t-4 .. t, frame by frame (aae.features.stack_frames).
  for (int f = 0; f < kFrames; ++f) {
    const float* src = frames_[(n_frames_ - kFrames + f) % kFrames];
    memcpy(vec_ + f * kMels, src, kMels * sizeof(float));
  }
  if (sink != nullptr) sink(vec_, ctx);
  return 1;
}

}  // namespace aae
