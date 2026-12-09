"""Model tests. They need TensorFlow, so they run in CI (skipped where it is missing)."""

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from aae import load_config  # noqa: E402
from aae.model import build_autoencoder, keras_reconstructor  # noqa: E402
from aae.scoring import file_score  # noqa: E402


def test_same_size_as_official_baseline():
    m = build_autoencoder(640, **load_config()["model"])
    # Dense 640-128-128-128-128-8-128-128-128-128-640 plus 9 BatchNorm layers.
    assert m.count_params() == 269_992
    assert m.output_shape == (None, 640)


def test_train_one_epoch_and_score(fake_machine, tmp_path):
    from aae.train import main as train_main

    train_main(
        ["--machine", "fan", "--data-dir", str(fake_machine.parent), "--model-dir", str(tmp_path), "--epochs", "1"]
    )
    model = tf.keras.models.load_model(tmp_path / "model_fan.keras")
    x = np.random.default_rng(0).standard_normal((10, 640)).astype(np.float32)
    assert np.isfinite(file_score(x, keras_reconstructor(model)))


def test_batches_cover_every_row_once_per_epoch():
    from aae.train import Batches

    x = np.arange(10, dtype=np.float32).reshape(10, 1)
    ds = Batches(x, 4, np.random.default_rng(0))
    assert len(ds) == 3
    for _ in range(2):
        rows = np.concatenate([ds[i][0][:, 0] for i in range(len(ds))])
        assert sorted(rows) == list(range(10))
        ds.on_epoch_end()
