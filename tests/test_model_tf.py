"""Model tests. They need TensorFlow, so they run in CI (skipped where it is missing)."""

import numpy as np
import pytest

tf = pytest.importorskip("tensorflow")

from aae import load_config  # noqa: E402
from aae.model import build_autoencoder, keras_reconstructor  # noqa: E402
from aae.scoring import file_score  # noqa: E402


def test_same_size_as_official_baseline():
    m = build_autoencoder(640, **load_config()["models"]["baseline"])
    # Dense 640-128-128-128-128-8-128-128-128-128-640 plus 9 BatchNorm layers.
    assert m.count_params() == 269_992
    assert m.output_shape == (None, 640)


def test_train_one_epoch_and_score(fake_machine, tmp_path):
    from aae.train import main as train_main

    train_main(
        ["--machine", "fan", "--data-dir", str(fake_machine.parent), "--model-dir", str(tmp_path), "--epochs", "1"]
    )
    model = tf.keras.models.load_model(tmp_path / "model_fan_baseline.keras")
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


def test_small_variant_size():
    m = build_autoencoder(640, **load_config()["models"]["small"])
    assert m.count_params() == 93_096


def test_int8_conversion_tracks_float_model(fake_machine, tmp_path):
    from aae.evaluate import evaluate
    from aae.features import files_to_vectors
    from aae.data import train_files
    from aae.quantize import main as quantize_main, tflite_reconstructor
    from aae.train import main as train_main

    common = ["--machine", "fan", "--variant", "small", "--data-dir", str(fake_machine.parent), "--model-dir", str(tmp_path)]
    train_main(common + ["--epochs", "30"])
    quantize_main(common)

    tfl = tmp_path / "model_fan_small_int8.tflite"
    assert tfl.read_bytes()[4:8] == b"TFL3"
    assert tfl.stat().st_size < 150_000

    model = tf.keras.models.load_model(tmp_path / "model_fan_small.keras")
    feat = load_config()["feature"]
    x = files_to_vectors(train_files(fake_machine), feat)
    f = keras_reconstructor(model)(x)
    q = tflite_reconstructor(tfl)(x)
    assert q.shape == f.shape
    # int8 output should stay close to the float output relative to its spread.
    assert np.sqrt(np.mean((q - f) ** 2)) < 0.1 * np.std(f)

    res = evaluate(fake_machine, tflite_reconstructor(tfl), feat)
    assert 0.0 <= res["average"]["auc"] <= 1.0


def test_parity_reference_files(tmp_path):
    from pathlib import Path

    from aae.parity import main as parity_main

    model = Path(__file__).resolve().parents[1] / "firmware" / "models" / "fan_baseline_int8.tflite"
    out = tmp_path / "fan"
    parity_main(["--model", str(model), "--out", str(out), "--clips", "2", "--vectors", "4"])
    assert (tmp_path / "fan.in.f32").stat().st_size == 2 * 4 * 640 * 4
    assert (tmp_path / "fan.out.i8").stat().st_size == 2 * 4 * 640
    lines = (tmp_path / "fan.txt").read_text().split("\n")
    assert lines[0] == "2 4 640"
    assert all(float(s) > 0 for s in lines[1:3])
