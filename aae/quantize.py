"""Full-integer (int8) TFLite conversion of a trained autoencoder.

    python -m aae.quantize --machine fan --variant small

Reads models/model_<machine>_<variant>.keras and writes
models/model_<machine>_<variant>_int8.tflite plus a JSON with its size.
Weights, activations, input and output are all int8, which is what
TensorFlow Lite Micro runs fastest on the ESP32-S3. BatchNorm layers are
folded into the Dense layers by the converter.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from aae import load_config
from aae.data import train_files
from aae.features import files_to_vectors


def calibration_vectors(machine_dir, feature_cfg, n_files=200, n_vectors=4000, seed=0):
    """Random training vectors for the converter to measure activation ranges."""
    rng = np.random.default_rng(seed)
    files = train_files(machine_dir)
    pick = rng.choice(len(files), size=min(n_files, len(files)), replace=False)
    x = files_to_vectors([files[i] for i in sorted(pick)], feature_cfg)
    rows = rng.choice(len(x), size=min(n_vectors, len(x)), replace=False)
    return x[rows]


def to_int8_tflite(model, calib):
    """Convert a Keras model to int8 TFLite bytes using `calib` for calibration."""
    import tensorflow as tf

    def representative():
        for row in calib:
            yield [row[None, :].astype(np.float32)]

    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = representative
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def tflite_reconstructor(model_path_or_bytes):
    """Wrap a .tflite model as the `reconstruct` callable used by scoring.

    Float vectors are quantized with the model's input scale and zero point,
    and the int8 output is dequantized back, exactly as the firmware will do.
    """
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf

        Interpreter = tf.lite.Interpreter

    if isinstance(model_path_or_bytes, (bytes, bytearray)):
        interp = Interpreter(model_content=bytes(model_path_or_bytes))
    else:
        interp = Interpreter(model_path=str(model_path_or_bytes))
    shape = [None]

    def reconstruct(vectors):
        inp = interp.get_input_details()[0]
        if shape[0] != vectors.shape:
            interp.resize_tensor_input(inp["index"], vectors.shape)
            interp.allocate_tensors()
            shape[0] = vectors.shape
            inp = interp.get_input_details()[0]
        out = interp.get_output_details()[0]
        x = vectors
        if inp["dtype"] == np.int8:
            scale, zero = inp["quantization"]
            x = np.clip(np.round(vectors / scale + zero), -128, 127).astype(np.int8)
        interp.set_tensor(inp["index"], x)
        interp.invoke()
        y = interp.get_tensor(out["index"])
        if out["dtype"] == np.int8:
            scale, zero = out["quantization"]
            y = (y.astype(np.float32) - zero) * scale
        return y

    return reconstruct


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--machine", required=True)
    ap.add_argument("--variant", default="baseline")
    ap.add_argument("--config")
    ap.add_argument("--data-dir")
    ap.add_argument("--model-dir")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    data_dir = Path(args.data_dir or cfg["data_dir"])
    model_dir = Path(args.model_dir or cfg["model_dir"])
    stem = f"model_{args.machine}_{args.variant}"

    from tensorflow import keras

    model = keras.models.load_model(model_dir / f"{stem}.keras")
    q = cfg["quantize"]
    calib = calibration_vectors(
        data_dir / args.machine, cfg["feature"], q["calibration_files"], q["calibration_vectors"]
    )
    blob = to_int8_tflite(model, calib)
    out = model_dir / f"{stem}_int8.tflite"
    out.write_bytes(blob)

    # Multiply-accumulates per input vector: sum of Dense in*out.
    macs = sum(int(np.prod(w.shape)) for w in model.weights if len(w.shape) == 2)
    info = {
        "machine": args.machine,
        "variant": args.variant,
        "params": int(model.count_params()),
        "macs_per_vector": macs,
        "int8_bytes": len(blob),
        "calibration_vectors": int(len(calib)),
    }
    (model_dir / f"{stem}_int8.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info))


if __name__ == "__main__":
    main()
