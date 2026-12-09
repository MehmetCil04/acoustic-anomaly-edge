"""Score the test set of one machine type and report AUC / pAUC per machine ID.

    python -m aae.evaluate --machine fan [--variant small] [--int8]

Scores the Keras model, or with --int8 the int8 TFLite model, writes
results/<machine>_<variant>_<float|int8>.json/.md and prints a Markdown
table next to the official baseline numbers.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from aae import load_config
from aae.data import machine_ids, labelled_test_files
from aae.features import file_to_vectors
from aae.reference import BASELINE
from aae.scoring import auc_pauc, file_score


def evaluate(machine_dir, reconstruct, feature_cfg, max_fpr=0.1):
    """Return {machine_id: {"auc", "pauc", "n_normal", "n_anomaly"}} plus an "average" entry."""
    res = {}
    for mid in machine_ids(machine_dir):
        files, labels = labelled_test_files(machine_dir, mid)
        scores = [file_score(file_to_vectors(f, **feature_cfg), reconstruct) for f in files]
        auc, pauc = auc_pauc(labels, scores, max_fpr=max_fpr)
        res[mid] = {
            "auc": float(auc),
            "pauc": float(pauc),
            "n_normal": labels.count(0),
            "n_anomaly": labels.count(1),
        }
        print(f"  {mid}: AUC {auc:.4f}  pAUC {pauc:.4f}", flush=True)
    res["average"] = {
        "auc": float(np.mean([r["auc"] for r in res.values()])),
        "pauc": float(np.mean([r["pauc"] for r in res.values()])),
    }
    return res


def markdown_table(machine, res, title=None):
    ref = BASELINE.get(machine, {})
    lines = [
        f"### {title or machine}",
        "",
        "| Machine ID | AUC | pAUC | Official AUC | Official pAUC |",
        "|---|---|---|---|---|",
    ]
    for mid, r in res.items():
        o = ref.get(mid)
        official = f"{o[0]:.2f} % | {o[1]:.2f} %" if o else "– | –"
        lines.append(f"| {mid} | {100 * r['auc']:.2f} % | {100 * r['pauc']:.2f} % | {official} |")
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--machine", required=True)
    ap.add_argument("--variant", default="baseline")
    ap.add_argument("--int8", action="store_true", help="score the int8 TFLite model")
    ap.add_argument("--config")
    ap.add_argument("--data-dir")
    ap.add_argument("--model-dir")
    ap.add_argument("--result-dir")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    data_dir = Path(args.data_dir or cfg["data_dir"])
    model_dir = Path(args.model_dir or cfg["model_dir"])
    result_dir = Path(args.result_dir or cfg["result_dir"])
    result_dir.mkdir(parents=True, exist_ok=True)
    stem = f"model_{args.machine}_{args.variant}"
    kind = "int8" if args.int8 else "float"

    if args.int8:
        from aae.quantize import tflite_reconstructor

        model_path = model_dir / f"{stem}_int8.tflite"
        reconstruct = tflite_reconstructor(model_path)
    else:
        from tensorflow import keras

        from aae.model import keras_reconstructor

        model_path = model_dir / f"{stem}.keras"
        reconstruct = keras_reconstructor(keras.models.load_model(model_path))

    res = evaluate(data_dir / args.machine, reconstruct, cfg["feature"], cfg["max_fpr"])
    out = {"machine": args.machine, "variant": args.variant, "kind": kind, "model": str(model_path), "results": res}
    name = f"{args.machine}_{args.variant}_{kind}"
    (result_dir / f"{name}.json").write_text(json.dumps(out, indent=1))
    table = markdown_table(args.machine, res, title=f"{args.machine} · {args.variant} · {kind}")
    (result_dir / f"{name}.md").write_text(table + "\n", encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
