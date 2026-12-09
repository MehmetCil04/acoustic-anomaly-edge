"""Log-mel features, computed the same way as the DCASE 2020 Task 2 baseline.

Each audio file becomes a matrix of feature vectors. One vector is `frames`
consecutive log-mel frames laid side by side, so its length is
n_mels * frames (128 * 5 = 640 with the default config).
"""

import sys

import librosa
import numpy as np


def log_mel(y, sr, n_mels=128, n_fft=1024, hop_length=512, power=2.0):
    """Log-mel spectrogram in dB, shape (n_mels, n_frames)."""
    mel = librosa.feature.melspectrogram(
        y=y, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels, power=power
    )
    return 20.0 / power * np.log10(mel + sys.float_info.epsilon)


def stack_frames(spec, frames=5):
    """Turn (n_mels, T) into (T - frames + 1, n_mels * frames) float32 vectors.

    Vector i holds frames i .. i+frames-1, frame by frame.
    """
    n_mels, n_t = spec.shape
    n = n_t - frames + 1
    dims = n_mels * frames
    if n < 1:
        return np.empty((0, dims), dtype=np.float32)
    out = np.empty((n, dims), dtype=np.float32)
    for t in range(frames):
        out[:, n_mels * t : n_mels * (t + 1)] = spec[:, t : t + n].T
    return out


def file_to_vectors(path, n_mels=128, frames=5, n_fft=1024, hop_length=512, power=2.0):
    """Load a wav file at its own sample rate and return its feature vectors."""
    y, sr = librosa.load(path, sr=None, mono=True)
    spec = log_mel(y, sr, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length, power=power)
    return stack_frames(spec, frames=frames)


def files_to_vectors(paths, feature_cfg, progress=None):
    """Stack the vectors of many files into one float32 array (for training)."""
    if not paths:
        raise ValueError("no files given")
    first = file_to_vectors(paths[0], **feature_cfg)
    per_file = first.shape[0]
    out = np.empty((per_file * len(paths), first.shape[1]), dtype=np.float32)
    out[:per_file] = first
    rows = per_file
    for i, p in enumerate(paths[1:], start=1):
        v = file_to_vectors(p, **feature_cfg)
        if rows + len(v) > len(out):  # a longer file: grow instead of failing
            out = np.concatenate([out, np.empty((len(v) * (len(paths) - i), out.shape[1]), np.float32)])
        out[rows : rows + len(v)] = v
        rows += len(v)
        if progress and i % 500 == 0:
            progress(i, len(paths))
    return out[:rows]
