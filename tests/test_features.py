import numpy as np

from aae import load_config
from aae.features import file_to_vectors, files_to_vectors, stack_frames
from tests.conftest import write_wav


def test_stack_frames_layout():
    spec = np.arange(2 * 4, dtype=np.float32).reshape(2, 4)  # 2 mels, 4 frames
    v = stack_frames(spec, frames=3)
    assert v.shape == (2, 6)
    # vector 0 = frames 0,1,2 ; vector 1 = frames 1,2,3
    np.testing.assert_array_equal(v[0], [0, 4, 1, 5, 2, 6])
    np.testing.assert_array_equal(v[1], [1, 5, 2, 6, 3, 7])


def test_stack_frames_too_short():
    assert stack_frames(np.zeros((128, 3)), frames=5).shape == (0, 640)


def test_ten_second_file_matches_baseline_shape(tmp_path):
    # DCASE files are 10 s at 16 kHz: 1 + 160000 // 512 = 313 frames -> 309 vectors.
    feat = load_config()["feature"]
    v = file_to_vectors(write_wav(tmp_path / "a.wav", seconds=10.0), **feat)
    assert v.shape == (309, 640)
    assert v.dtype == np.float32
    assert np.isfinite(v).all()


def test_files_to_vectors_concatenates(fake_machine):
    feat = load_config()["feature"]
    files = sorted(str(p) for p in (fake_machine / "train").glob("*.wav"))
    one = file_to_vectors(files[0], **feat)
    allv = files_to_vectors(files, feat)
    assert allv.shape == (3 * len(one), 640)
    np.testing.assert_array_equal(allv[: len(one)], one)
