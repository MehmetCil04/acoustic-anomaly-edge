# acoustic-anomaly-edge

Detecting abnormal machine sounds (fans and pumps) with a small autoencoder that is meant to run on a microcontroller.

The model learns what a healthy machine sounds like from normal recordings only. A sound it cannot reconstruct well gets a high anomaly score. This is the audio version of [esp32-edge-ai-predictive-maintenance](https://github.com/MehmetCil04/esp32-edge-ai-predictive-maintenance), which does the same with vibration data.

> **Status: phase 1 done.** The float baseline is reproduced on the real data, and both the official-size and a smaller model are converted to full-integer int8 TFLite (tables below). The ESP32-S3 firmware with the int8 baseline model builds in CI; a parity test checks it against Python on every push.

## Phase 1 plan

| Step | State |
|---|---|
| Reproduce the DCASE 2020 Task 2 baseline for fan and pump | done |
| Smaller model + int8 TFLite conversion | done |
| ESP32-S3 firmware (PlatformIO, TFLite Micro) built in CI | done |
| Python ↔ TFLite Micro (host C++) score parity test | done |
| Float vs int8 table: AUC, pAUC, model size, inference time | done (time estimated, not yet measured on a board) |

## Data

[DCASE 2020 Challenge Task 2 development dataset](https://doi.org/10.5281/zenodo.3678171) (Zenodo record 3678171), machine types **fan** (1.35 GB) and **pump** (1.03 GB). The recordings come from the MIMII dataset: 10-second, 16 kHz clips; training folders hold normal sounds only, test folders hold normal and anomalous sounds for each machine ID.

The dataset is licensed **CC BY-NC-SA 4.0** (non-commercial, share-alike). It is not stored in this repository; `scripts/download_dev_data.sh` downloads it and checks the MD5 sums. Models trained on it are shared under the same terms.

## Method (same as the official baseline)

1. Log-mel spectrogram: 128 mel bands, FFT 1024, hop 512, power 2, in dB.
2. Five consecutive frames are joined into one 640-value vector.
3. Dense autoencoder 640 → 128×4 → 8 → 128×4 → 640 with BatchNorm and ReLU (269,992 parameters), trained with MSE, Adam, 100 epochs, batch 512, one model per machine type.
4. Anomaly score of a clip = mean squared reconstruction error over its vectors.
5. Metrics per machine ID: AUC and pAUC (false-positive rate 0–10 %).

## Results

Development set, AUC / pAUC in percent. "Official" is the mean of 10 runs from the [DCASE task page](https://dcase.community/challenge2020/task-unsupervised-detection-of-anomalous-sounds); "this repo" is one run of the `baseline` workflow (100 epochs, CPU, GitHub Actions run 48361826677). The official standard deviation across runs is 0.1–2.4 points per machine ID.

| Machine | Official AUC | Official pAUC | This repo, float AUC | This repo, float pAUC |
|---|---|---|---|---|
| fan | 65.83 | 52.45 | 66.52 | 52.42 |
| pump | 72.89 | 59.99 | 73.06 | 60.35 |

Per machine ID:

| Machine ID | AUC | pAUC | Official AUC | Official pAUC |
|---|---|---|---|---|
| fan id_00 | 55.01 | 49.45 | 54.41 | 49.37 |
| fan id_02 | 74.87 | 54.96 | 73.40 | 54.81 |
| fan id_04 | 63.17 | 53.25 | 61.61 | 53.26 |
| fan id_06 | 73.02 | 52.03 | 73.92 | 52.35 |
| pump id_00 | 67.66 | 58.04 | 67.15 | 56.74 |
| pump id_02 | 62.04 | 59.08 | 61.53 | 58.10 |
| pump id_04 | 87.34 | 64.32 | 88.33 | 67.10 |
| pump id_06 | 75.22 | 59.96 | 74.55 | 58.02 |

Training data: fan 3,675 clips (1,135,575 vectors), pump 3,349 clips (1,034,841 vectors). Training took 88 min (fan) and 81 min (pump) on a 2-core runner.

### Float vs int8

Two model sizes, each converted to a full-integer int8 TFLite model (int8 weights, activations, input and output), calibrated on 4,000 vectors from 200 training files. AUC / pAUC are averages over the four machine IDs. Runs 48393914418 (`baseline`) and 48393944055 (`small`), one training run each.

| Model | Params | MACs / vector | int8 file | fan AUC float → int8 | fan pAUC float → int8 | pump AUC float → int8 | pump pAUC float → int8 |
|---|---|---|---|---|---|---|---|
| baseline (128×4, bottleneck 8) | 269,992 | 264,192 | 311 KB | 66.52 → 66.44 | 52.42 → 52.54 | 73.06 → 73.02 | 60.35 → 60.33 |
| small (64×2, bottleneck 8) | 93,096 | 91,136 | 118 KB | 61.96 → 63.35 | 52.26 → 52.07 | 71.97 → 71.96 | 61.31 → 61.49 |

- int8 conversion costs almost nothing: the averages move by at most 0.12 points for the baseline and 1.4 points (an improvement) for the small model. Single runs differ by this much anyway, so the int8 models match their float versions within run-to-run noise.
- The small model is 2.6× smaller. It keeps pump almost unchanged (−1.1 AUC) but loses 3.1–4.6 AUC on fan, mostly on fan id_02 and id_04.
- Inference time is estimated below; one 10-second clip gives 309 vectors.
- The firmware uses the **baseline** int8 model: it loses nothing to int8, is 3–4.6 AUC better than the small model on fan, and fits the ESP32-S3 easily (next section).

### Firmware

`firmware/` is a PlatformIO project for the ESP32-S3 (Arduino, TensorFlow Lite Micro) with one environment per machine type. It scores one clip of 309 vectors exactly like `aae/scoring.py` and prints the score and the inference time. The `ci` workflow builds both environments on every push:

| Environment | Model | Flash used | Static RAM used |
|---|---|---|---|
| fan | baseline int8, 311 KB | 642 KB of 3.2 MB (19 %) | 55 KB of 320 KB (17 %) |
| pump | baseline int8, 311 KB | 642 KB of 3.2 MB (19 %) | 55 KB of 320 KB (17 %) |

There is no microphone or on-device log-mel yet, so the firmware feeds deterministic test vectors; see `firmware/README.md`.

### Estimated inference time (ESP32-S3, 240 MHz)

Not measured yet: there is no board in this project so far. The firmware prints the real time per clip, and this table will be replaced by measurements.

| Model | MACs / vector | Compute bound | Weights streamed from flash | Per 10 s clip |
|---|---|---|---|---|
| baseline int8 (311 KB) | 264,192 | 0.27 ms | 8–16 ms | ~0.08 s (compute) to 2.5–5 s (flash) |
| small int8 (118 KB) | 91,136 | 0.09 ms | 3–6 ms | ~0.03 s (compute) to 0.9–1.9 s (flash) |

- **Compute bound:** Espressif's [ESP-NN performance table](https://github.com/espressif/esp-nn/blob/8ffbc88d61f62e741ad18c2e84f2634d7ef16a59/docs/performance.md) gives 47,332 cycles on the ESP32-S3 for an int8 fully connected layer of 384 inputs × 512 outputs (196,608 MACs, one core, data in internal RAM), i.e. 0.24 cycles per MAC. Times MACs per vector, at 240 MHz.
- **Flash bound:** the weights stay in flash and are larger than the 64 KB data cache, so each vector reads them again. Quad SPI flash at 80 MHz moves at most 40 MB/s; the range assumes 20–40 MB/s in practice. This is the likely limit for the baseline model.
- Either way the baseline model scores a 10 s clip in less than 10 s, so it keeps up with the microphone. Running the 309 vectors as one batch per layer would read the weights once per clip instead of once per vector and bring the time close to the compute bound; that is a later optimization.

### Python ↔ TFLite Micro parity

The firmware's scoring code (`firmware/src/scorer.cpp`) is also built for Linux against TensorFlow Lite Micro (pinned commit, reference kernels) and run on 3 clips × 309 vectors drawn across the model's input range. `aae.parity` computes the same with the TFLite Python interpreter. The `parity` job in `ci` compares every int8 output and every clip score:

| Model | TFLM build | Outputs that differ | Largest difference | Largest score difference (relative) |
|---|---|---|---|---|
| fan | default rounding (as on the device) | 16.6 % | 4 LSB | 4.5e-5 |
| fan | single rounding | 0.09 % | 2 LSB | 2.2e-6 |
| pump | default rounding (as on the device) | 22.6 % | 8 LSB | 3.5e-5 |
| pump | single rounding | 0 (bit-exact) | 0 | 1.3e-7 |

TFLM rounds the int8 requantization differently from the TFLite Python package by default; built with `TFLITE_SINGLE_ROUNDING` it matches it (pump bit for bit). With the device's rounding the clip scores still agree to within 5e-5, far below anything that changes the AUC. The test fails if a score differs by more than 1e-4 or an output by more than 16 LSB (default) / 4 LSB (single rounding). The model uses only `FULLY_CONNECTED` (10 layers, ReLU fused) and 17 KB of tensor arena.

The ESP32-S3 build uses Espressif's optimized ESP-NN kernels, which this host test does not cover; checking them needs a board.

## Run it

```bash
pip install -r requirements-train.txt      # TensorFlow is only needed for training
scripts/download_dev_data.sh fan pump      # ~2.4 GB into data/
python -m aae.train --machine fan
python -m aae.evaluate --machine fan       # float results in results/
python -m aae.quantize --machine fan       # int8 TFLite model; add --variant small for the small one
python -m aae.evaluate --machine fan --int8
pytest                                      # unit tests use small synthetic wav files
```

In GitHub Actions, the `baseline` workflow (run by hand) downloads the data, trains and evaluates both machine types and attaches the models and results as artifacts. The `ci` workflow runs the tests on every push.

## Layout

```
aae/            features, data lists, model, scoring, train and evaluate CLIs
scripts/        dataset download
tests/          unit tests on synthetic audio
firmware/       ESP32-S3 PlatformIO project, the int8 models it embeds, host parity test
config.yaml     all parameters (identical to the official baseline.yaml)
```

## Credits and license

Code: MIT (see `LICENSE`). The feature extraction and model follow the [official DCASE 2020 Task 2 baseline](https://github.com/y-kawagu/dcase2020_task2_baseline) by Hitachi, Ltd. (MIT). Dataset: Koizumi et al., *Description and Discussion on DCASE2020 Challenge Task2*, and Purohit et al., *MIMII Dataset*, CC BY-NC-SA 4.0.
