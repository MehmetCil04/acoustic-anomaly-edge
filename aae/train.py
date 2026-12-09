"""Train the baseline autoencoder for one machine type.

    python -m aae.train --machine fan [--variant small] [--epochs 100]

Saves models/model_<machine>_<variant>.keras and a training log next to it.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from aae import load_config
from aae.data import train_files
from aae.features import files_to_vectors
from aae.model import build_autoencoder


def Batches(x, batch_size, rng=None):
    """Keras PyDataset yielding (batch, batch) from x without copying x.

    With an rng, the order is reshuffled at the start of every epoch.
    """
    from tensorflow import keras

    class _Batches(keras.utils.PyDataset):
        def __init__(self):
            super().__init__()
            self.order = np.arange(len(x))
            self.on_epoch_end()

        def __len__(self):
            return -(-len(x) // batch_size)

        def __getitem__(self, i):
            idx = self.order[i * batch_size : (i + 1) * batch_size]
            if rng is not None:
                idx = np.sort(idx)  # sorted fancy indexing reads memory faster
            b = x[idx]
            return b, b

        def on_epoch_end(self):
            if rng is not None:
                rng.shuffle(self.order)

    return _Batches()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--machine", required=True)
    ap.add_argument("--variant", default="baseline", help="a key of `models` in config.yaml")
    ap.add_argument("--config")
    ap.add_argument("--data-dir")
    ap.add_argument("--model-dir")
    ap.add_argument("--epochs", type=int)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    data_dir = Path(args.data_dir or cfg["data_dir"])
    model_dir = Path(args.model_dir or cfg["model_dir"])
    fit = dict(cfg["fit"])
    if args.epochs is not None:
        fit["epochs"] = args.epochs
    model_dir.mkdir(parents=True, exist_ok=True)

    import tensorflow as tf

    tf.keras.utils.set_random_seed(fit["seed"])

    files = train_files(data_dir / args.machine)
    t0 = time.time()
    x = files_to_vectors(files, cfg["feature"], progress=lambda i, n: print(f"  features {i}/{n}", flush=True))
    print(f"{args.machine}: {len(files)} files -> {x.shape} vectors in {time.time() - t0:.0f} s", flush=True)

    model = build_autoencoder(x.shape[1], **cfg["models"][args.variant])
    model.compile(optimizer="adam", loss="mean_squared_error")
    model.summary()

    # Like Keras' validation_split: the last fraction (before shuffling) is held
    # out. Both parts are views of x and batches are cut on the fly, so the
    # ~2.5 GB feature array is never copied (a copy ran a 7 GB runner out of memory).
    n_val = int(len(x) * fit["validation_split"])
    rng = np.random.default_rng(fit["seed"])
    train = Batches(x[: len(x) - n_val], fit["batch_size"], rng if fit["shuffle"] else None)
    val = Batches(x[len(x) - n_val :], fit["batch_size"])

    t0 = time.time()
    hist = model.fit(train, validation_data=val, epochs=fit["epochs"], verbose=2)
    train_s = time.time() - t0

    path = model_dir / f"model_{args.machine}_{args.variant}.keras"
    model.save(path)
    info = {
        "machine": args.machine,
        "variant": args.variant,
        "train_files": len(files),
        "train_vectors": int(x.shape[0]),
        "epochs": fit["epochs"],
        "train_seconds": round(train_s, 1),
        "params": int(model.count_params()),
        "loss": [float(v) for v in hist.history["loss"]],
        "val_loss": [float(v) for v in hist.history["val_loss"]],
    }
    (model_dir / f"train_{args.machine}_{args.variant}.json").write_text(json.dumps(info, indent=1))
    print(f"saved {path} ({train_s:.0f} s, final val_loss {np.round(info['val_loss'][-1], 3)})")


if __name__ == "__main__":
    main()
