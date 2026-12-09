import numpy as np
import pytest

from aae import load_config
from aae.data import machine_ids, labelled_test_files, train_files
from aae.evaluate import evaluate, markdown_table
from aae.scoring import auc_pauc, file_score


def test_file_lists(fake_machine):
    assert len(train_files(fake_machine)) == 3
    assert machine_ids(fake_machine) == ["id_00", "id_02"]
    files, labels = labelled_test_files(fake_machine, "id_02")
    assert labels == [0, 0, 1, 1]
    assert all("id_02" in f for f in files)


def test_missing_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        train_files(tmp_path)


def test_file_score():
    x = np.ones((4, 3), dtype=np.float32)
    assert file_score(x, lambda v: v) == 0.0
    assert file_score(x, np.zeros_like) == pytest.approx(1.0)


def test_auc_pauc_perfect_and_inverted():
    labels = [0, 0, 0, 1, 1]
    assert auc_pauc(labels, [1, 2, 3, 4, 5]) == (1.0, 1.0)
    auc, _ = auc_pauc(labels, [5, 4, 3, 2, 1])
    assert auc == 0.0


def test_evaluate_end_to_end_without_tensorflow(fake_machine):
    # A "model" that reconstructs everything as the mean normal vector: the
    # anomalies (different tone + noise) sit further away, so AUC must be 1.
    from aae.features import files_to_vectors

    feat = load_config()["feature"]
    mean = files_to_vectors(train_files(fake_machine), feat).mean(axis=0)
    res = evaluate(fake_machine, lambda v: np.broadcast_to(mean, v.shape), feat)
    assert set(res) == {"id_00", "id_02", "average"}
    assert res["average"]["auc"] == 1.0
    assert "| id_00 |" in markdown_table("fan", res)
