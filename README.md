# acoustic-anomaly-edge

Detecting abnormal machine sounds (fans and pumps) with a small autoencoder that is meant to run on a microcontroller.

The model learns what a healthy machine sounds like from normal recordings only. A sound it cannot reconstruct well gets a high anomaly score. This is the audio version of [esp32-edge-ai-predictive-maintenance](https://github.com/MehmetCil04/esp32-edge-ai-predictive-maintenance), which does the same with motor current data.

> **Status: phase 2 done.** The whole pipeline, from audio samples to anomaly score, is C++ code that the ESP32-S3 firmware and the host tests share. On the real test set it gives the same AUC as the Python pipeline (fan 66.45 vs 66.44, pump 73.02 vs 73.02). A container runs the same code on recorded clips and publishes the scores over MQTT into the [modbus-mqtt-gateway](https://github.com/MehmetCil04/modbus-mqtt-gateway) stack, so they show up in its Grafana. There is no board in this project; everything is checked in CI on a PC.

```
 wav / I2S samples ──► log-mel front end ──► int8 autoencoder ──► clip score ──► MQTT edge/<device>/anomaly
 16 kHz, 512-sample    firmware/src/logmel.cpp   firmware/src/scorer.cpp           │
 blocks                (= librosa, checked)      (TensorFlow Lite Micro)           ▼
                                                                       Telegraf → InfluxDB → Grafana
                                                                       (modbus-mqtt-gateway)
```

## Plan

| Phase | Step | State |
|---|---|---|
| 1 | Reproduce the DCASE 2020 Task 2 baseline for fan and pump | done |
| 1 | Smaller model + int8 TFLite conversion | done |
| 1 | ESP32-S3 firmware (PlatformIO, TFLite Micro) built in CI | done |
| 1 | Python ↔ TFLite Micro (host C++) score parity test | done |
| 1 | Float vs int8 table: AUC, pAUC, model size, inference time | done (time estimated, no board) |
| 2 | Log-mel front end in C++, shared by firmware and host, checked against librosa | done |
| 2 | AUC of the device pipeline (C++ front end + TFLM int8) on the full test set | done |
| 2 | Demo: clip scores over MQTT into the modbus-mqtt-gateway stack, smoke-tested in CI | done |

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

`firmware/` is a PlatformIO project for the ESP32-S3 (Arduino, TensorFlow Lite Micro) with one environment per machine type. It streams 10 s of 16 kHz audio in 512-sample blocks through the log-mel front end, feeds every finished vector straight into the int8 model and prints the clip score and the time spent in the front end and in the model. The `ci` workflow builds both environments on every push (run 48859529207):

| Environment | Model | Flash used | Static RAM used |
|---|---|---|---|
| fan | baseline int8, 311 KB | 655 KB of 3.2 MB (19.6 %) | 91 KB of 320 KB (27.9 %) |
| pump | baseline int8, 311 KB | 655 KB of 3.2 MB (19.6 %) | 91 KB of 320 KB (27.9 %) |

The log-mel front end added 13 KB of flash and 36 KB of RAM (phase 1, model only: 642 KB and 55 KB).

There is no microphone in this project, so the firmware generates a synthetic test signal (a hum with harmonics plus noise); with a microphone, the I2S samples go into the same `push_pcm16()` call. See `firmware/README.md`.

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

## Phase 2: the whole pipeline on the device

### Log-mel front end in C++

`firmware/src/logmel.cpp` computes the baseline features the way `librosa.feature.melspectrogram` does with the parameters above and librosa's defaults: periodic Hann window, frames centred with n_fft / 2 zeros of padding at both ends of the clip, Slaney mel scale and area normalization, then `10 · log10(mel + ε)` and five frames per vector. It works on a stream of samples with fixed buffers (about 37 KB, no heap), so the device never stores a clip or a vector: each finished vector goes straight into the model. The FFT is a plain radix-2 FFT in float32 (the ESP32-S3 has a single-precision FPU), the same code on the device and on a PC.

`firmware/host/frontend` builds it for Linux. `tests/test_frontend.py` (in `ci`) and `aae.frontend_check` compare it with librosa:

| Input | Largest difference per value | Notes |
|---|---|---|
| Mel filter bank | 0 (bit-identical float32 weights) | |
| Synthetic noise, quiet / loud / clipped, odd lengths | ≤ 1.1e-5 dB | |
| Pure tone and chirp | ≤ 1e-4 dB within 60 dB of the frame's strongest band; up to 0.42 dB below 90 dB | float32 FFT rounding floor; such bands exist only in synthetic tones and lie under the noise floor of 16-bit audio |
| 200 real fan clips, 200 real pump clips | 5.3e-5 dB (fan), 3.8e-5 dB (pump) | `device-eval` workflow, run 48856795393 |

librosa does its FFT in float64, so the values are close, not identical. The tests allow 1e-3 dB for values within 60 dB of their vector's maximum and 0.5 dB for all values.

### Test-set AUC of the device pipeline

`firmware/host/score` runs wav → `logmel.cpp` → `scorer.cpp` (TensorFlow Lite Micro, default rounding as on the device) → clip score: the device's code end to end. The `device-eval` workflow scores every test clip with it (`aae.cpp_eval`) and, with the same committed int8 model, with the Python pipeline (librosa + TFLite interpreter). Run 48856795393:

| Machine ID | AUC, device pipeline | AUC, Python int8 | ΔAUC | pAUC, device pipeline | pAUC, Python int8 | ΔpAUC |
|---|---|---|---|---|---|---|
| fan id_00 | 54.93 | 54.94 | −0.01 | 49.42 | 49.42 | 0.00 |
| fan id_02 | 74.59 | 74.56 | +0.03 | 54.96 | 54.99 | −0.03 |
| fan id_04 | 63.08 | 63.07 | +0.01 | 53.48 | 53.49 | −0.01 |
| fan id_06 | 73.21 | 73.20 | +0.01 | 52.25 | 52.27 | −0.02 |
| **fan average** | **66.45** | **66.44** | **+0.01** | **52.53** | **52.54** | **−0.01** |
| pump id_00 | 67.57 | 67.58 | −0.01 | 58.01 | 58.01 | 0.00 |
| pump id_02 | 61.57 | 61.53 | +0.04 | 59.03 | 59.03 | 0.00 |
| pump id_04 | 87.35 | 87.36 | −0.01 | 64.37 | 64.37 | 0.00 |
| pump id_06 | 75.61 | 75.61 | 0.00 | 59.91 | 59.91 | 0.00 |
| **pump average** | **73.02** | **73.02** | **0.00** | **60.33** | **60.33** | **0.00** |

The device pipeline loses nothing: every difference is 0.04 points or less, and the Python int8 averages are the phase 1 numbers.

### Alarm threshold

AUC needs no threshold, but a device that raises an alarm does. `aae.cpp_eval` scores all training clips (normal sound only) with the device pipeline and takes the 90th percentile of their scores, the same idea as the later DCASE baselines. The values are in `demo/thresholds.json`:

| Machine | Threshold | Test anomalies above it | Test normal clips above it (false alarms) |
|---|---|---|---|
| fan | 10.08 | 28.3 % of 1,475 | 16.8 % of 400 |
| pump | 11.31 | 58.6 % of 456 | 19.8 % of 400 |

These are the honest numbers of the official baseline model: good enough to show the pipeline, not to guard a real machine. A better model (for example per-machine-ID models or the later DCASE architectures) drops into the same pipeline; that is outside this project.

### Demo: scores in the gateway's Grafana

`demo/` packs `firmware/host/score` and a small MQTT publisher into a container that plays DCASE test clips, normal and anomalous in random order, one every 10 s. Each clip is one message on `edge/<device>/anomaly`:

```json
{"score": 33.46361, "threshold": 10.081894, "anomaly": 1, "fault": "none", "clip": "normal_id_00_00000002.wav", "ts": 1797017536}
```

(A message from the smoke test: its synthetic "normal" clip is a pure hum, nothing like a fan, so the model rightly flags it.)

This is the contract of the edge-AI device in [esp32-edge-ai-predictive-maintenance](https://github.com/MehmetCil04/esp32-edge-ai-predictive-maintenance), which the gateway's Telegraf already reads, so the gateway needs no change. `fault` is the ground truth from the file name; Grafana shows it next to the model's decision. The score comes from the C++ code; Python only carries it to MQTT.

```bash
# 1) the gateway stack
git clone https://github.com/MehmetCil04/modbus-mqtt-gateway
(cd modbus-mqtt-gateway/cloud && docker compose up -d --build)
# 2) the data, then the acoustic device (from this repository)
scripts/download_dev_data.sh fan
docker compose -f demo/compose.yml up -d --build
```

Grafana at http://localhost:3000 (admin / admin) shows device `acoustic-fan` on the edge-AI panels. `MACHINE=pump` plays pump clips. `demo/smoke.sh` runs the whole path in CI without the data: synthetic clips → container → MQTT → the gateway's Mosquitto, Telegraf and InfluxDB (pinned commit) → a query that must find the scores.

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

In GitHub Actions, the `baseline` workflow (run by hand) downloads the data, trains and evaluates both machine types and attaches the models and results as artifacts. `device-eval` (by hand) measures the device pipeline on the real test set and writes the thresholds. The `ci` workflow runs the tests, the firmware build, the parity checks and the demo smoke test on every push.

Device pipeline on a PC (Linux, or the `gcc` Docker image):

```bash
firmware/host/build.sh                                   # TensorFlow Lite Micro + parity + score
firmware/host/score firmware/models/fan_baseline_int8.tflite clip.wav
python -m aae.cpp_eval --machine fan --model firmware/models/fan_baseline_int8.tflite
```

## Layout

```
aae/            features, data lists, model, scoring, train and evaluate CLIs
scripts/        dataset download
tests/          unit tests on synthetic audio
firmware/       ESP32-S3 PlatformIO project (src/: front end, scorer, main), the int8 models it embeds,
                host/: Linux builds of the same code (frontend, score, parity)
demo/           MQTT demo container, compose file for the gateway stack, smoke test
config.yaml     all parameters (identical to the official baseline.yaml)
```

## Credits and license

Code: MIT (see `LICENSE`). The feature extraction and model follow the [official DCASE 2020 Task 2 baseline](https://github.com/y-kawagu/dcase2020_task2_baseline) by Hitachi, Ltd. (MIT). Dataset: Koizumi et al., *Description and Discussion on DCASE2020 Challenge Task2*, and Purohit et al., *MIMII Dataset*, CC BY-NC-SA 4.0.
