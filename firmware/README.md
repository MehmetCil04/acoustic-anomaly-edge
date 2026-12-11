# Firmware (ESP32-S3, TensorFlow Lite Micro)

Runs the whole pipeline on an ESP32-S3: 16 kHz audio in 512-sample blocks → log-mel front end (`src/logmel.cpp`) → int8 baseline autoencoder (`src/scorer.cpp`, TensorFlow Lite Micro) → anomaly score per 10-second clip (313 frames, 309 vectors), with the time spent in the front end and in the model.

```bash
cd firmware
pio run -e fan                      # or -e pump
pio run -e fan -t upload -t monitor # on a board
```

- `models/` holds the int8 models from the `train-eval` workflow (run 48393914418). They were trained on the DCASE 2020 Task 2 data and are shared under the same license, **CC BY-NC-SA 4.0** (non-commercial).
- `scripts/embed_model.py` turns the environment's model into `src/model_data.cpp` before each build.
- `src/logmel.cpp` and `src/scorer.cpp` have no Arduino or ESP-IDF dependencies; `host/` builds the same files for Linux (`frontend`, `score`, `parity`), and CI checks them against librosa and the TFLite Python interpreter.
- There is no microphone in this project: the audio is a deterministic synthetic signal (120 Hz hum, 360 Hz harmonic, noise), so the score only shows that the pipeline runs. The timing would be real on a board. With an I2S microphone, read its samples into the block buffer and call `push_pcm16()` the same way.
