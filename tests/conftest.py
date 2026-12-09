import numpy as np
import pytest
from scipy.io import wavfile

SR = 16000


def write_wav(path, seconds=2.0, freq=440.0, noise=0.0, seed=0):
    t = np.arange(int(SR * seconds)) / SR
    y = 0.3 * np.sin(2 * np.pi * freq * t)
    if noise:
        y = y + noise * np.random.default_rng(seed).standard_normal(len(t))
    wavfile.write(path, SR, (y * 32767).astype(np.int16))
    return str(path)


@pytest.fixture
def fake_machine(tmp_path):
    """A tiny DCASE-shaped folder: fan/train and fan/test with two machine IDs."""
    m = tmp_path / "fan"
    (m / "train").mkdir(parents=True)
    (m / "test").mkdir()
    for i in range(3):
        write_wav(m / "train" / f"normal_id_00_{i:08d}.wav", seed=i)
    for mid in ("00", "02"):
        for i in range(2):
            write_wav(m / "test" / f"normal_id_{mid}_{i:08d}.wav", seed=10 + i)
            write_wav(m / "test" / f"anomaly_id_{mid}_{i:08d}.wav", freq=1500.0, noise=0.2, seed=20 + i)
    return m
