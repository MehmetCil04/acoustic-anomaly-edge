"""The C++ log-mel front end (firmware/src/logmel.cpp) against librosa.

The comparisons need the host build, firmware/host/frontend (CI builds it
with g++ before pytest; set AAE_FRONTEND to use another path). Without it
those tests are skipped; the constants check always runs.
"""

import os
import re
from pathlib import Path

import librosa
import numpy as np
import pytest
from scipy.io import wavfile

from aae import ROOT, load_config
from aae.frontend_check import check_files, cpp_filterbank, within_limits
from tests.conftest import SR, write_wav

HEADER = ROOT / "firmware" / "src" / "logmel.h"
BINARY = Path(os.environ.get("AAE_FRONTEND", ROOT / "firmware" / "host" / "frontend"))
needs_binary = pytest.mark.skipif(not BINARY.exists(), reason=f"{BINARY} not built")


def header_constants():
    text = HEADER.read_text(encoding="utf-8")
    return {k: int(v) for k, v in re.findall(r"constexpr int (k\w+) = (\d+);", text)}


def test_header_matches_config():
    c, feat = header_constants(), load_config()["feature"]
    assert c["kNfft"] == feat["n_fft"]
    assert c["kHop"] == feat["hop_length"]
    assert c["kMels"] == feat["n_mels"]
    assert c["kFrames"] == feat["frames"]
    assert feat["power"] == 2.0  # logmel.cpp hard-codes 10 * log10
    assert c["kSampleRate"] == 16000  # DCASE 2020 Task 2 audio


@needs_binary
def test_filterbank_matches_librosa():
    feat = load_config()["feature"]
    ref = librosa.filters.mel(sr=SR, n_fft=feat["n_fft"], n_mels=feat["n_mels"])
    got = cpp_filterbank(BINARY, feat["n_mels"], feat["n_fft"] // 2 + 1)
    assert ((ref != 0) == (got != 0)).all()
    np.testing.assert_array_equal(got, ref)  # same float32 weights, bit for bit


def write_signal(path, y):
    wavfile.write(path, SR, np.clip(np.round(y * 32767), -32768, 32767).astype(np.int16))
    return str(path)


def signals(tmp_path):
    rng = np.random.default_rng(1)
    t = np.arange(SR * 10) / SR
    return [
        write_wav(tmp_path / "tone.wav", seconds=10.0),
        write_wav(tmp_path / "noisy.wav", seconds=10.0, freq=1500.0, noise=0.2, seed=3),
        write_signal(tmp_path / "chirp.wav", 0.5 * np.sin(2 * np.pi * (50 + 390 * t) * t)),
        write_signal(tmp_path / "quiet.wav", 1e-3 * rng.standard_normal(len(t))),
        write_signal(tmp_path / "loud.wav", np.clip(2.0 * rng.standard_normal(len(t)), -1, 1)),
        write_signal(tmp_path / "silence.wav", np.zeros(len(t))),
        # Lengths that are not a multiple of the hop, and a clip shorter than 5 frames.
        write_signal(tmp_path / "odd.wav", 0.2 * rng.standard_normal(SR * 3 + 123)),
        write_signal(tmp_path / "short.wav", 0.2 * rng.standard_normal(1500)),
    ]


@needs_binary
def test_vectors_match_librosa(tmp_path):
    ok, stats = check_files(BINARY, signals(tmp_path), load_config()["feature"])
    for s in stats:
        print(Path(s["file"]).name, {k: v for k, v in s.items() if k != "file"})
    assert ok, [s for s in stats if not within_limits(s)]
    # Broadband sound (like machines) is far below the limits.
    by_name = {Path(s["file"]).name: s for s in stats}
    for name in ("noisy.wav", "quiet.wav", "loud.wav", "odd.wav"):
        assert by_name[name]["max_db"] < 1e-3, by_name[name]
    assert by_name["tone.wav"]["vectors"] == 309  # 10 s -> 313 frames -> 309 vectors
    assert by_name["odd.wav"]["vectors"] == 90
    assert by_name["short.wav"]["vectors"] == 0
