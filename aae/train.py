"""Train the baseline autoencoder for one machine type.

    python -m aae.train --machine fan [--epochs 100]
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--machine", required=True)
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

    model = build_autoencoder(x.shape[1], **cfg["model"])
    model.compile(optimizer="adam", loss="mean_squared_error")
    model.summary()

    t0 = time.time()
    hist = model.fit(
        x,
        x,
        epochs=fit["epochs"],
        batch_size=fit["batch_size"],
        shuffle=fit["shuffle"],
        validation_split=fit["validation_split"],
        verbose=2,
    )
    train_s = time.time() - t0

    path = model_dir / f"model_{args.machine}.keras"
    model.save(path)
    info = {
        "machine": args.machine,
        "train_files": len(files),
        "train_vectors": int(x.shape[0]),
        "epochs": fit["epochs"],
        "train_seconds": round(train_s, 1),
        "params": int(model.count_params()),
        "loss": [float(v) for v in hist.history["loss"]],
        "val_loss": [float(v) for v in hist.history["val_loss"]],
    }
    (model_dir / f"train_{args.machine}.json").write_text(json.dumps(info, indent=1))
    print(f"saved {path} ({train_s:.0f} s, final val_loss {np.round(info['val_loss'][-1], 3)})")


if __name__ == "__main__":
    main()
