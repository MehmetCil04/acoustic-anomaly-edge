"""AUC / pAUC of the device pipeline (C++ log-mel + TFLite Micro int8) on the test set.

    python -m aae.cpp_eval --machine fan --model firmware/models/fan_baseline_int8.tflite

Streams every test file of the machine type through firmware/host/score
(built by firmware/host/build.sh), which runs the firmware's own front end
and scorer, and computes AUC and pAUC per machine ID like aae.evaluate.

It also scores the training files (normal sound only) and stores the 90th
percentile of their scores as the alarm threshold the demo uses
(--threshold-quantile; DCASE 2021 and later baselines use the same idea).

With --compare results/<machine>_baseline_int8.json (written by
`aae.evaluate --int8`, the Python front end with the same int8 model) the
table shows both and the difference.

Writes results/<machine>_cpp.json and .md.
"""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from aae import load_config
from aae.data import labelled_test_files, machine_ids, train_files
from aae.scoring import auc_pauc


class CppScorer:
    """One long-running `score` process; send a wav path, read its score."""

    def __init__(self, binary, model):
        self.proc = subprocess.Popen(
            [str(binary), str(model)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
        )

    def __call__(self, path):
        self.proc.stdin.write(f"{path}\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError(f"score exited (code {self.proc.poll()}) on {path}")
        parts = line.rstrip("\n").split("\t")
        if parts[0] == "error":
            raise RuntimeError(f"score failed: {line.strip()}")
        return float(parts[0])

    def close(self):
        self.proc.stdin.close()
        code = self.proc.wait(timeout=30)
        if code != 0:
            raise RuntimeError(f"score exited with code {code}")


def evaluate(machine_dir, score, max_fpr=0.1, log=print):
    res, file_scores = {}, {}
    for mid in machine_ids(machine_dir):
        files, labels = labelled_test_files(machine_dir, mid)
        scores = [score(f) for f in files]
        file_scores.update({Path(f).name: s for f, s in zip(files, scores)})
        auc, pauc = auc_pauc(labels, scores, max_fpr=max_fpr)
        res[mid] = {"auc": float(auc), "pauc": float(pauc), "n_normal": labels.count(0), "n_anomaly": labels.count(1)}
        log(f"  {mid}: AUC {auc:.4f}  pAUC {pauc:.4f}")
    res["average"] = {
        "auc": float(np.mean([r["auc"] for r in res.values()])),
        "pauc": float(np.mean([r["pauc"] for r in res.values()])),
    }
    return res, file_scores


def markdown_table(machine, res, ref=None):
    lines = [f"### {machine} · C++ front end + TFLite Micro int8", ""]
    if ref:
        lines += [
            "| Machine ID | AUC (C++) | pAUC (C++) | AUC (Python int8) | pAUC (Python int8) | ΔAUC | ΔpAUC |",
            "|---|---|---|---|---|---|---|",
        ]
        for mid, r in res.items():
            o = ref.get(mid)
            if o:
                lines.append(
                    f"| {mid} | {100 * r['auc']:.2f} % | {100 * r['pauc']:.2f} % | {100 * o['auc']:.2f} % | "
                    f"{100 * o['pauc']:.2f} % | {100 * (r['auc'] - o['auc']):+.2f} | {100 * (r['pauc'] - o['pauc']):+.2f} |"
                )
            else:
                lines.append(f"| {mid} | {100 * r['auc']:.2f} % | {100 * r['pauc']:.2f} % | – | – | – | – |")
    else:
        lines += ["| Machine ID | AUC | pAUC |", "|---|---|---|"]
        lines += [f"| {mid} | {100 * r['auc']:.2f} % | {100 * r['pauc']:.2f} % |" for mid, r in res.items()]
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--machine", required=True)
    ap.add_argument("--model", required=True, help="int8 .tflite (e.g. firmware/models/fan_baseline_int8.tflite)")
    ap.add_argument("--binary", default="firmware/host/score")
    ap.add_argument("--data-dir")
    ap.add_argument("--result-dir")
    ap.add_argument("--compare", help="aae.evaluate --int8 result json to compare with")
    ap.add_argument("--threshold-quantile", type=float, default=0.9)
    ap.add_argument("--train-limit", type=int, default=0, help="score at most this many training files (0: all)")
    args = ap.parse_args(argv)

    cfg = load_config()
    machine_dir = Path(args.data_dir or cfg["data_dir"]) / args.machine
    result_dir = Path(args.result_dir or cfg["result_dir"])
    result_dir.mkdir(parents=True, exist_ok=True)

    score = CppScorer(args.binary, args.model)
    try:
        print(f"{args.machine}: test set")
        res, test_scores = evaluate(machine_dir, score, cfg["max_fpr"])
        train = train_files(machine_dir)
        if args.train_limit and len(train) > args.train_limit:
            train = [train[i] for i in np.linspace(0, len(train) - 1, args.train_limit).astype(int)]
        print(f"{args.machine}: {len(train)} training files for the threshold")
        train_scores = np.array([score(f) for f in train])
    finally:
        score.close()

    threshold = float(np.quantile(train_scores, args.threshold_quantile))
    ref = None
    if args.compare:
        ref = json.loads(Path(args.compare).read_text())["results"]
    out = {
        "machine": args.machine,
        "model": str(args.model),
        "pipeline": "C++ log-mel (firmware/src/logmel.cpp) + TFLite Micro int8 (firmware/src/scorer.cpp)",
        "results": res,
        "threshold": {
            "quantile": args.threshold_quantile,
            "value": threshold,
            "train_files": len(train_scores),
            "train_score_mean": float(train_scores.mean()),
        },
        "test_scores": test_scores,
    }
    if ref:
        out["compare"] = {"file": args.compare, "delta_auc_average": res["average"]["auc"] - ref["average"]["auc"]}
    (result_dir / f"{args.machine}_cpp.json").write_text(json.dumps(out, indent=1))
    table = markdown_table(args.machine, res, ref)
    table += f"\n\nThreshold ({args.threshold_quantile:.0%} of {len(train_scores)} training clips): {threshold:.4f}\n"
    (result_dir / f"{args.machine}_cpp.md").write_text(table, encoding="utf-8")
    print(table)


if __name__ == "__main__":
    main()
