"""Reference data for the Python <-> TensorFlow Lite Micro parity test.

    python -m aae.parity --model firmware/models/fan_baseline_int8.tflite --out parity/fan

Draws deterministic float feature vectors across the model's input range
(plus a few values outside it, to exercise clamping), runs them through the
TFLite interpreter with its reference kernels and writes:

    <out>.in.f32   float32 inputs, shape (clips * vectors, dim)
    <out>.out.i8   raw int8 model outputs, same shape
    <out>.txt      "clips vectors dim" on the first line, then one score per
                   clip, computed with aae.scoring.file_score

host/parity.cpp runs the firmware's scorer on the same inputs and compares.
"""

import argparse
from pathlib import Path

import numpy as np

from aae.scoring import file_score


def reference_interpreter(model_path):
    """TFLite interpreter with reference kernels (the ones TFLM also uses)."""
    import tensorflow as tf

    return tf.lite.Interpreter(
        model_path=str(model_path),
        experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_REF,
    )


def make_inputs(scale, zero, n, dim, seed=0):
    """Uniform floats over the int8 input range, widened by 5 % on each side."""
    lo, hi = (-128 - zero) * scale, (127 - zero) * scale
    pad = 0.05 * (hi - lo)
    rng = np.random.default_rng(seed)
    return rng.uniform(lo - pad, hi + pad, size=(n, dim)).astype(np.float32)


def run(model_path, clips=3, vectors=309, seed=0):
    interp = reference_interpreter(model_path)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    dim = int(inp["shape"][-1])
    in_scale, in_zero = inp["quantization"]
    out_scale, out_zero = out["quantization"]

    x = make_inputs(in_scale, in_zero, clips * vectors, dim, seed)
    raw = np.empty(x.shape, dtype=np.int8)
    for i, row in enumerate(x):
        q = np.clip(np.round(row / np.float32(in_scale)) + in_zero, -128, 127).astype(np.int8)
        interp.set_tensor(inp["index"], q.reshape(inp["shape"]))
        interp.invoke()
        raw[i] = interp.get_tensor(out["index"]).reshape(-1)

    recon = (raw.astype(np.float32) - out_zero) * np.float32(out_scale)
    scores = []
    for c in range(clips):
        rows = slice(c * vectors, (c + 1) * vectors)
        scores.append(file_score(x[rows], lambda _, r=recon[rows]: r))
    return x, raw, scores


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True, help="output path prefix")
    ap.add_argument("--clips", type=int, default=3)
    ap.add_argument("--vectors", type=int, default=309)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    x, raw, scores = run(args.model, args.clips, args.vectors, args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    x.tofile(f"{out}.in.f32")
    raw.tofile(f"{out}.out.i8")
    lines = [f"{args.clips} {args.vectors} {x.shape[1]}"] + [f"{s:.9g}" for s in scores]
    Path(f"{out}.txt").write_text("\n".join(lines) + "\n")
    print(f"{out}: {len(x)} vectors, scores " + ", ".join(f"{s:.6f}" for s in scores))


if __name__ == "__main__":
    main()
