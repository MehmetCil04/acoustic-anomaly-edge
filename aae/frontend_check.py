"""Compare the C++ log-mel front end (firmware/src/logmel.cpp) with librosa.

    python -m aae.frontend_check --binary firmware/host/frontend a.wav b.wav ...
    python -m aae.frontend_check --binary firmware/host/frontend --dir data/dev_data/fan/test --limit 200

Runs the host build of the front end on each file, computes the same
features with aae.features.file_to_vectors (librosa) and reports the
difference in dB. Exits 1 if a value is over one of the two limits below.

Both sides work in float32 but librosa does the FFT in float64 and the C++
code in float32 (the ESP32-S3 has a single-precision FPU only), so the
values are close, not bit-identical. The float32 FFT has a rounding floor
about 90 dB below the strongest band of a frame; bands that weak (only pure
synthetic tones have them; they are also below the noise floor of 16-bit
audio) can differ by tenths of a dB. So there are two limits: one for values
within NEAR_DB of their vector's maximum, a looser one for all values.
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from aae import load_config
from aae.features import file_to_vectors

# Largest allowed differences per value (measured: see README).
NEAR_DB = 60.0  # "near": within 60 dB of the vector's largest value
MAX_DB_NEAR = 1e-3
MAX_DB = 0.5  # every value


def cpp_vectors(binary, wav_path, dim):
    """Feature vectors of one wav file from the C++ front end."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "v.f32"
        subprocess.run([str(binary), str(wav_path), str(out)], check=True, capture_output=True, text=True)
        return np.fromfile(out, dtype=np.float32).reshape(-1, dim)


def cpp_filterbank(binary, n_mels, n_bins):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "fb.f32"
        subprocess.run([str(binary), "--filterbank", str(out)], check=True, capture_output=True, text=True)
        return np.fromfile(out, dtype=np.float32).reshape(n_mels, n_bins)


def compare(ref, got):
    """Shape check and difference statistics (dB) of two vector arrays."""
    if ref.shape != got.shape:
        return {"shape_ref": ref.shape, "shape_cpp": got.shape, "max_db": float("inf")}
    d = np.abs(ref.astype(np.float64) - got.astype(np.float64))
    near = (ref.max(axis=1, keepdims=True) - ref) < NEAR_DB
    return {
        "vectors": int(ref.shape[0]),
        "max_db_near": float(d[near].max()) if near.any() else 0.0,
        "max_db": float(d.max()) if d.size else 0.0,
        "p999_db": float(np.quantile(d, 0.999)) if d.size else 0.0,
        "mean_db": float(d.mean()) if d.size else 0.0,
    }


def within_limits(s, max_db=MAX_DB, max_db_near=MAX_DB_NEAR):
    return s.get("max_db_near", float("inf")) <= max_db_near and s["max_db"] <= max_db


def check_files(binary, paths, feature_cfg, max_db=MAX_DB, max_db_near=MAX_DB_NEAR, log=print):
    """Compare every file; returns (all_ok, per-file stats)."""
    dim = feature_cfg["n_mels"] * feature_cfg["frames"]
    stats, ok = [], True
    for p in paths:
        s = compare(file_to_vectors(p, **feature_cfg), cpp_vectors(binary, p, dim))
        s["file"] = str(p)
        stats.append(s)
        if not within_limits(s, max_db, max_db_near):
            ok = False
            log(f"  over the limit: {s}")
    return ok, stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--binary", default="firmware/host/frontend")
    ap.add_argument("--dir", help="compare the wav files in this folder")
    ap.add_argument("--limit", type=int, default=0, help="at most this many files from --dir (evenly spread)")
    ap.add_argument("--max-db", type=float, default=MAX_DB)
    ap.add_argument("--max-db-near", type=float, default=MAX_DB_NEAR)
    ap.add_argument("wavs", nargs="*")
    args = ap.parse_args(argv)

    paths = list(args.wavs)
    if args.dir:
        found = sorted(str(p) for p in Path(args.dir).glob("*.wav"))
        if args.limit and len(found) > args.limit:
            found = [found[i] for i in np.linspace(0, len(found) - 1, args.limit).astype(int)]
        paths += found
    if not paths:
        ap.error("no wav files given")

    ok, stats = check_files(args.binary, paths, load_config()["feature"], args.max_db, args.max_db_near)
    worst = max(s["max_db"] for s in stats)
    near = max(s.get("max_db_near", 0.0) for s in stats)
    p999 = max(s.get("p999_db", 0.0) for s in stats)
    mean = float(np.mean([s.get("mean_db", 0.0) for s in stats]))
    print(f"{len(stats)} files: max {worst:.2e} dB (limit {args.max_db}), within {NEAR_DB:.0f} dB of the "
          f"vector max {near:.2e} dB (limit {args.max_db_near}), worst 99.9th pct {p999:.2e} dB, "
          f"mean {mean:.2e} dB -> {'OK' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
