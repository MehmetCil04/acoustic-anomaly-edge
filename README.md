# acoustic-anomaly-edge

Detecting abnormal machine sounds (fans and pumps) with a small autoencoder that is meant to run on a microcontroller.

The model learns what a healthy machine sounds like from normal recordings only. A sound it cannot reconstruct well gets a high anomaly score. This is the audio version of [esp32-edge-ai-predictive-maintenance](https://github.com/MehmetCil04/esp32-edge-ai-predictive-maintenance), which does the same with vibration data.

> **Status: work in progress (phase 1).** The float baseline is reproduced on the real data (table below). The int8 TFLite model and the ESP32-S3 firmware are coming next.

## Phase 1 plan

| Step | State |
|---|---|
| Reproduce the DCASE 2020 Task 2 baseline for fan and pump | done |
| Smaller model + int8 TFLite conversion | to do |
| ESP32-S3 firmware (PlatformIO, TFLite Micro) built in CI | to do |
| Python ↔ TFLite Micro (host C++) score parity test | to do |
| Float vs int8 table: AUC, pAUC, model size, inference time | to do |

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

Development set, AUC / pAUC in percent. "Official" is the mean of 10 runs from the [DCASE task page](https://dcase.community/challenge2020/task-unsupervised-detection-of-anomalous-sounds); "this repo" is one run of the `baseline` workflow (100 epochs, CPU, GitHub Actions run 48361826677). Run-to-run spread of the official baseline is about 0.5–2 points per machine ID.

| Machine | Official AUC | Official pAUC | This repo, float AUC | This repo, float pAUC | int8 |
|---|---|---|---|---|---|
| fan | 65.83 | 52.45 | 66.52 | 52.42 | pending |
| pump | 72.89 | 59.99 | 73.06 | 60.35 | pending |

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

## Run it

```bash
pip install -r requirements-train.txt      # TensorFlow is only needed for training
scripts/download_dev_data.sh fan pump      # ~2.4 GB into data/
python -m aae.train --machine fan
python -m aae.evaluate --machine fan       # writes results/fan.json and results/fan.md
pytest                                      # unit tests use small synthetic wav files
```

In GitHub Actions, the `baseline` workflow (run by hand) downloads the data, trains and evaluates both machine types and attaches the models and results as artifacts. The `ci` workflow runs the tests on every push.

## Layout

```
aae/            features, data lists, model, scoring, train and evaluate CLIs
scripts/        dataset download
tests/          unit tests on synthetic audio
config.yaml     all parameters (identical to the official baseline.yaml)
```

## Credits and license

Code: MIT (see `LICENSE`). The feature extraction and model follow the [official DCASE 2020 Task 2 baseline](https://github.com/y-kawagu/dcase2020_task2_baseline) by Hitachi, Ltd. (MIT). Dataset: Koizumi et al., *Description and Discussion on DCASE2020 Challenge Task2*, and Purohit et al., *MIMII Dataset*, CC BY-NC-SA 4.0.
