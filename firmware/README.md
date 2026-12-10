# Firmware (ESP32-S3, TensorFlow Lite Micro)

Runs the int8 baseline autoencoder on an ESP32-S3 and prints the anomaly score and inference time per 10-second clip (309 feature vectors).

```bash
cd firmware
pio run -e fan                      # or -e pump
pio run -e fan -t upload -t monitor # on a board
```

- `models/` holds the int8 models from the `train-eval` workflow (run 48393914418). They were trained on the DCASE 2020 Task 2 data and are shared under the same license, **CC BY-NC-SA 4.0** (non-commercial).
- `scripts/embed_model.py` turns the environment's model into `src/model_data.cpp` before each build.
- Phase 1 has no microphone or on-device log-mel yet: the clip is made of deterministic pseudo-random vectors in the model's input range, so the score only shows that the model runs. The timing is real.
