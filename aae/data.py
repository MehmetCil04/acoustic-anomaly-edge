"""File lists for the DCASE 2020 Task 2 development set.

Layout after unzipping (one folder per machine type):

    data/dev_data/fan/train/normal_id_00_00000000.wav   (normal only)
    data/dev_data/fan/test/normal_id_00_00000000.wav
    data/dev_data/fan/test/anomaly_id_00_00000000.wav
"""

import re
from pathlib import Path

ID_RE = re.compile(r"id_(\d\d)")


def train_files(machine_dir):
    files = sorted(str(p) for p in Path(machine_dir, "train").glob("*.wav"))
    if not files:
        raise FileNotFoundError(f"no training wav files in {machine_dir}/train")
    return files


def machine_ids(machine_dir):
    """Sorted machine IDs ("id_00", ...) found in the test folder."""
    ids = {f"id_{m.group(1)}" for p in Path(machine_dir, "test").glob("*.wav") if (m := ID_RE.search(p.name))}
    return sorted(ids)


def labelled_test_files(machine_dir, machine_id):
    """Test files of one machine ID and their labels (0 normal, 1 anomaly)."""
    test_dir = Path(machine_dir, "test")
    normal = sorted(str(p) for p in test_dir.glob(f"normal_{machine_id}_*.wav"))
    anomaly = sorted(str(p) for p in test_dir.glob(f"anomaly_{machine_id}_*.wav"))
    if not normal or not anomaly:
        raise FileNotFoundError(f"{machine_id}: need both normal and anomaly files in {test_dir}")
    return normal + anomaly, [0] * len(normal) + [1] * len(anomaly)
