# acoustic-anomaly-edge

Detecting abnormal machine sounds (fans and pumps) with a small autoencoder that is meant to run on a microcontroller.

The model learns what a healthy machine sounds like from normal recordings only. A sound it cannot reconstruct well gets a high anomaly score. This is the audio version of [esp32-edge-ai-predictive-maintenance](https://github.com/MehmetCil04/esp32-edge-ai-predictive-maintenance), which does the same with vibration data.

> **Status: work in progress (phase 1).** The float baseline pipeline is in place. Measured results, the int8 TFLite model and the ESP32-S3 firmware are coming next. The results table below will only be filled with numbers from real runs.

## Phase 1 plan

| Step | State |
|---|---|
| Reproduce the DCASE 2020 Task 2 baseline for fan and pump | pipeline ready, first run pending |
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

Official baseline on the development set (mean of 10 runs, from the [DCASE task page](https://dcase.community/challenge2020/task-unsupervised-detection-of-anomalous-sounds)); this repo's own numbers will be added next to them after the first full run.

| Machine | Official AUC | Official pAUC | This repo, float | This repo, int8 |
|---|---|---|---|---|
| fan | 65.83 % | 52.45 % | pending | pending |
| pump | 72.89 % | 59.99 % | pending | pending |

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
