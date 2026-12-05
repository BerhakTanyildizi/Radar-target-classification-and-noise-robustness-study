# Radar Target Classification Under Noise (77 GHz FMCW)

**Drone, bird, person or corner reflector? Nine classifiers on real 77 GHz radar measurements, and what happens
to them when the signal gets noisy.**

Radars that guard against drones have to tell a small drone from a bird, often at long range where the echo is
weak and buried in noise. This project trains 1D-CNN, 2D-CNN, ResNet and LSTM classifiers on raw signals from the
SAAB SIRS 1600 FMCW radar and measures how added receiver noise changes their decisions.

**Key findings**

- On a split that holds out **whole recordings**, the best network reaches **0.986 macro-F1** on the test set
  (2D-CNN on range-Doppler maps). Hand-crafted features with gradient boosting reach 0.768.
- Networks trained on clean data **break down under noise**: with 10 dB of added noise they fall to
  0.29–0.60 macro-F1, and people and corner reflectors are classified as birds. They had learned the
  *depth of the noise floor* as a shortcut. In clean recordings only birds, the weakest echoes, have a high floor.
- **Training with random noise** removes most of the problem: the 1D-CNN on the Doppler spectrum keeps
  0.958 on clean data and scores **0.899 at 10 dB** (was 0.501) and **0.696 at 0 dB** (was 0.332).

![Test macro-F1 of four models under added noise: trained on clean data (blue) vs trained with noise (orange)](docs/figures/noise_training.png)

> **Notebook walkthroughs (in Turkish):** [`docs/guides/`](docs/guides/) explains every notebook cell by cell:
> what each cell does, why, and what its output shows.

---

## Contents

1. [Background](#background)
2. [Dataset](#dataset)
3. [Method](#method)
4. [Results](#results)
5. [Limitations](#limitations)
6. [Stage 1: MSTAR SAR images](#stage-1-mstar-sar-images)
7. [Repository layout](#repository-layout)
8. [How to reproduce](#how-to-reproduce)
9. [References](#references)

---

## Background

Course project for **YMÜ425 Applied Neural Networks** (Fırat University, Software Engineering, Fall 2026–2027),
Group 6. The assigned topic was to classify targets from radar signals or images, compare 1D-CNN, 2D-CNN, ResNet
and LSTM models, and analyse how different noise levels affect them.

The first stage used MSTAR SAR images ([below](#stage-1-mstar-sar-images)). These are focused 8-bit amplitude
images, with no phase and no time axis, so "noise" on them is pixel noise rather than receiver noise. The main
study therefore moved to a dataset of **raw complex radar signals**. Noise can be added to those signals in the
same place a real receiver adds it: before any processing.

## Dataset

**SAAB SIRS 1600, 77 GHz FMCW radar**, recorded and published by Karlsson, Jansson and Hämäläinen
([paper](#references), [data on Zenodo](https://zenodo.org/records/5511912), CC BY 4.0).

One sample (a *segment*) is what the radar records while its beam passes over a target: **256 consecutive
frequency sweeps (15 ms) × 5 range cells** around the target, as complex I/Q values. Phase changes from sweep to
sweep reveal motion through the Doppler effect: the body speed, plus faster micro-motions such as propeller
blades, wing beats or swinging arms and legs.

| Radar parameter | Value |
|---|---|
| Carrier frequency / wavelength | 77 GHz / 3.89 mm |
| Sweep bandwidth / range resolution | 160 MHz / 0.94 m |
| Sweep repetition frequency | 17 kHz |
| Dwell time per segment | 15.1 ms (256 sweeps) |
| Unambiguous radial speed / speed resolution | ±16.5 m/s / 0.13 m/s |

| Class | Sub-types | Recordings | Segments | Train / Val / Test |
|---|---|---:|---:|---:|
| Drone | 6 drone models (D1–D6) | 44 | 58,757 | 32,354 / 13,548 / 12,855 |
| Bird | black-headed gull, seagull, heron, pigeon, raven, mixed flock | 54 | 7,697 | 4,669 / 1,651 / 1,377 |
| Human | walking, running | 11 | 6,028 | 3,259 / 1,420 / 1,349 |
| CR | corner reflector (static or on a moving platform) | 19 | 3,262 | 2,279 / 514 / 469 |
| **Total** | 15 raw labels | **128** | **75,744** | **42,561 / 17,133 / 16,050** |

![One example segment per class: amplitude over time, range-Doppler map and spectrogram](docs/figures/examples.png)

*One segment per class. Left: amplitude of the target's range cell over the 15 ms. Middle: range-Doppler map
(range cell × radial speed). Right: spectrogram (radial speed over time). The corner reflector is a single sharp
line at 0 m/s; the bird a single line at its flight speed; the walking person a body line widened by the limbs;
the drone a body line with a spread of propeller returns around it.*

### Problems found in the data, and the fixes

| Problem | Evidence | Fix |
|---|---|---|
| The official train/val/test column is **leaky** | It is assigned randomly per segment, so scans taken 0.1 s apart land in different splits ([figure](docs/figures/split_leakage.png)) | New split by **whole recordings**, stratified by sub-type: no recording appears in two splits |
| **Duplicate segments** | 57 byte-identical segments; recording 98 is a full copy of recording 88 under a different gull species | Duplicates removed; recordings that share segments are kept in the same split |
| **Edge segments** | 67 segments cut at the edge of the field of view and padded with noise | Removed |
| **Received power** differs by more than 40 dB between classes and depends on range | Median centre-cell power: Bird 0.5, Drone 10, Human 177, CR 7,095 (linear units) | Each segment is scaled to unit RMS power; the range is never given to a model |
| **Class imbalance** | 78 % of the segments are drones | Class-weighted loss; **macro-F1** (average of the per-class F1 scores) as the main metric |

## Method

### Signal representations

All representations are computed from the same complex segment by [`fmcw/radar_utils.py`](fmcw/radar_utils.py).
Spectra are in dB, because the micro-Doppler sidebands of a drone are 25–40 dB below its body line. Every input
is standardised with the mean and standard deviation of the **training split only**.

| Input | Shape | What it is |
|---|---|---|
| `features` | 8 | Interpretable features: energy share of the target cell, body speed, spectral entropy, sideband energy, −20 dB bandwidth, far-sideband level, "flash" score (propeller blade flashes), crest factor |
| `doppler` | 2 × 256 | Doppler spectrum of the target cells: as measured, and shifted so the body line is in the centre |
| `iq` | 10 × 256 | Raw I and Q of the 5 range cells (the network has to learn the frequency analysis itself) |
| `spectrogram` | 64 × 49 | Short-time Doppler spectrum (64-sweep window, hop 4): speed over time |
| `range_doppler` | 5 × 256 | Doppler spectrum of each of the 5 range cells |
| `scan_sequence` | 8 × 256 | Doppler spectra of 8 consecutive scans of the same target (about 0.8 s) |

### Models

| Model | Input | Parameters |
|---|---|---:|
| `hgb_features` | gradient-boosted trees on `features` (baseline) | – |
| `mlp_features` | 2-layer MLP on `features` (baseline) | 5,252 |
| `cnn1d_doppler` | 1D-CNN, 4 conv blocks | 138,244 |
| `cnn1d_iq` | 1D-CNN, 4 conv blocks | 139,524 |
| `cnn2d_stft` | 2D-CNN, 3 conv blocks | 27,508 |
| `cnn2d_rd` | 2D-CNN, 3 conv blocks | 27,508 |
| `resnet20_stft` | ResNet-20 (3 stages × 3 residual blocks) | 271,796 |
| `bilstm_sweeps` | 2-layer BiLSTM over the 256 sweeps of `iq` | 138,756 |
| `bilstm_scans` | 2-layer BiLSTM over `scan_sequence` | 264,708 |

Architectures are in [`fmcw/radar_models.py`](fmcw/radar_models.py). All networks share one training recipe:
class-weighted cross-entropy, AdamW (lr 1e-3, weight decay 1e-4), learning rate halved when validation macro-F1
stalls, and early stopping on validation macro-F1. The test split is used once, after training.

### Noise protocol

Complex white Gaussian noise is added to the raw segment **before** normalisation and FFT, as in a real
receiver. Its power is set relative to the power of each segment: at 10 dB the noise is ten times weaker than the
segment, at 0 dB equally strong. The test levels are 30, 20, 10, 5, 0 and −5 dB. The same random noise (fixed
seed) is used for every model.

**Training with noise:** every epoch, each training segment gets new noise. In 25 % of cases it stays clean;
otherwise its SNR is drawn uniformly from −5 to 30 dB. The model is selected on a validation split with one fixed
noise draw.

## Results

### 1. Clean test set

| Model | Macro-F1 | Accuracy | F1 Drone | F1 Bird | F1 Human | F1 CR |
|---|---:|---:|---:|---:|---:|---:|
| `cnn2d_rd` | **0.986** | **0.994** | 1.00 | 0.97 | 0.98 | 1.00 |
| `bilstm_scans` ¹ | 0.965 | 0.987 | 0.99 | 0.89 | 0.99 | 0.98 |
| `resnet20_stft` | 0.964 | 0.986 | 0.99 | 0.94 | 0.97 | 0.96 |
| `cnn1d_doppler` | 0.951 | 0.975 | 0.99 | 0.88 | 0.97 | 0.97 |
| `cnn2d_stft` | 0.948 | 0.981 | 0.99 | 0.92 | 0.96 | 0.91 |
| `cnn1d_iq` | 0.866 | 0.944 | 0.97 | 0.82 | 0.95 | 0.73 |
| `hgb_features` | 0.768 | 0.906 | 0.95 | 0.71 | 0.87 | 0.54 |
| `mlp_features` | 0.758 | 0.872 | 0.92 | 0.62 | 0.84 | 0.65 |
| `bilstm_sweeps` | 0.552 | 0.682 | 0.77 | 0.41 | 0.74 | 0.30 |

¹ scored on 1,891 windows of 8 scans instead of 16,050 single segments.

- **Frequency representations beat raw I/Q.** The Doppler, spectrogram and range-Doppler models reach
  0.95–0.99. The same kinds of network on raw I/Q reach 0.87 (CNN) and 0.55 (LSTM), because they have to learn the
  Fourier analysis themselves.
- **Networks beat hand-crafted features** by about 0.2 macro-F1. The largest gap is on the corner reflector:
  gradient boosting labels a static reflector at 172 m as a drone 93 % of the time.
- **Bigger is not much better.** ResNet-20 beats the 27k-parameter 2D-CNN on the same spectrogram by only 0.016,
  and trains about 18 times longer.

### 2. Under added noise

![Test macro-F1 of all nine models trained on clean data, at increasing noise levels](docs/figures/noise_sweep.png)

| Model (trained on clean data) | clean | 30 dB | 20 dB | 10 dB | 5 dB | 0 dB | −5 dB |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cnn2d_rd` | 0.986 | 0.824 | 0.441 | 0.375 | 0.309 | 0.214 | 0.119 |
| `bilstm_scans` | 0.965 | 0.968 | 0.927 | 0.597 | 0.299 | 0.284 | 0.265 |
| `resnet20_stft` | 0.964 | 0.891 | 0.526 | 0.359 | 0.274 | 0.203 | 0.176 |
| `cnn1d_doppler` | 0.951 | 0.934 | 0.675 | 0.501 | 0.424 | 0.332 | 0.307 |
| `cnn2d_stft` | 0.948 | 0.844 | 0.541 | 0.383 | 0.303 | 0.261 | 0.250 |
| `cnn1d_iq` | 0.866 | 0.865 | 0.710 | 0.320 | 0.233 | 0.115 | 0.047 |
| `hgb_features` | 0.768 | 0.771 | 0.726 | 0.497 | 0.362 | 0.232 | 0.244 |
| `mlp_features` | 0.758 | 0.745 | 0.693 | 0.419 | 0.249 | 0.183 | 0.258 |
| `bilstm_sweeps` | 0.552 | 0.554 | 0.539 | 0.292 | 0.159 | 0.065 | 0.041 |

The best model on clean data is the most fragile: `cnn2d_rd` loses half its score at 20 dB. The most robust is
`bilstm_scans`, which follows the body speed over 0.8 s; noise does not move the speed of the strongest Doppler
line. Surprisingly, the classes with the **strongest** echoes, Human and CR, fail first: at 20 dB `cnn2d_rd`
recognises 8 % of the people and none of the corner reflectors.

**Why.** White noise spreads evenly over all speeds and lifts the floor of the spectrum:

![Median Doppler spectrum of each class, in dB below its peak, at every noise level](docs/figures/noise_floor.png)

In clean data, birds are the only class with a high floor (about 29 dB below the peak), because they are small
and weak. Drones sit at about −42 dB, people at −47 dB and corner reflectors at −49 dB. The networks used this
floor depth as a clue. Once noise lifts the floor of a person or a reflector to the bird level, it is classified
as a bird. The models had partly learned *how clean the recording is*, not only *how the target moves*.

### 3. Training with noise

| Model | Trained on | clean | 30 dB | 20 dB | 10 dB | 5 dB | 0 dB | −5 dB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `cnn1d_doppler` | clean data | 0.951 | 0.934 | 0.675 | 0.501 | 0.424 | 0.332 | 0.307 |
| | with noise | **0.958** | **0.956** | **0.953** | **0.899** | **0.804** | **0.696** | **0.562** |
| `cnn2d_rd` | clean data | **0.986** | 0.824 | 0.441 | 0.375 | 0.309 | 0.214 | 0.119 |
| | with noise | 0.955 | **0.954** | **0.946** | **0.859** | **0.756** | **0.650** | **0.492** |
| `cnn2d_stft` | clean data | **0.948** | 0.844 | 0.541 | 0.383 | 0.303 | 0.261 | 0.250 |
| | with noise | 0.907 | **0.906** | **0.898** | **0.825** | **0.749** | **0.659** | **0.394** |
| `bilstm_scans` | clean data | **0.965** | **0.968** | 0.927 | 0.597 | 0.299 | 0.284 | 0.265 |
| | with noise | 0.963 | 0.963 | **0.957** | **0.894** | **0.847** | **0.657** | **0.405** |

At 10 dB the noise-trained models score 0.83–0.90 instead of 0.38–0.60, and at 0 dB 0.65–0.70 instead of
0.21–0.33. The cost on clean data ranges from none (`cnn1d_doppler` +0.007, `bilstm_scans` −0.002) to −0.041
(`cnn2d_stft`). The simplest model, the 1D-CNN on the Doppler spectrum, gives the best balance.

![Confusion matrices of cnn2d_rd trained on clean data (top) and with noise (bottom), at clean, 10 dB and 0 dB](docs/figures/confusion_cnn2d_rd.png)

Trained on clean data, `cnn2d_rd` sends almost everything to Bird once noise is added (top row). Trained with
noise, it still separates all four classes at 10 dB, and mostly at 0 dB (bottom row).

### Checks

- **Reproducibility:** the noise notebooks rebuild every input from the raw signal and reload the saved weights.
  Their clean-level scores match the training notebook to four decimals, and both noise notebooks produce
  identical noisy test data. Both points are checked with asserts.
- **Target or background?** A 2D-CNN that sees only the target's range cell reaches 0.955 macro-F1. One that
  sees only the two outer cells reaches 0.707, mostly because the target echo leaks into them: in 78 % of drone
  segments the strongest line in the outer cells is at the target's speed, about 20 dB weaker. The models classify
  the target, not the surroundings.

## Limitations

- The test split has **only two recordings each of Human and CR** (9 Bird, 7 Drone). The per-class scores of those
  classes rest on two flights each, so differences of 1–3 points between the top models are not meaningful.
- Every model was trained once (seed 42); there are no error bars over several runs.
- The SNR is defined relative to the power of the whole 5-cell segment, and the recordings already contain receiver
  noise, so the real signal-to-noise ratio differs somewhat from the nominal level.
- `bilstm_scans` needs 8 consecutive scans of the same target (0.8 s of tracking); all other models decide from a
  single 15 ms segment.

## Stage 1: MSTAR SAR images

Before the radar signals, the same model families were trained on MSTAR SAR image chips: 7 military vehicle
classes, 64 × 64 centre crop, 17° depression angle for training and validation, 15° for testing. Test accuracy:
1D-CNN 0.979, 2D-CNN 0.952, ResNet-20 0.981, BiLSTM 0.953. The notebooks are in [`mstar/`](mstar/) (comments in
Turkish). The MSTAR images are not included; they have to be obtained separately.

## Repository layout

```text
.
├── README.md
├── requirements.txt
├── docs/
│   ├── figures/               figures used in this README and the guides (from the notebook outputs)
│   └── guides/                cell-by-cell walkthroughs of the four notebooks (Turkish)
├── fmcw/                      main study: SAAB 77 GHz FMCW radar
│   ├── radar_utils.py         signal processing: spectra, features, noise, recording split
│   ├── radar_models.py        model architectures and registry
│   ├── data_explore.ipynb     1. load, check, clean, split, export model inputs
│   ├── models.ipynb           2. train and test all models on clean data
│   ├── noise_robustness.ipynb 3. test the trained models under added noise
│   ├── noise_training.ipynb   4. retrain four models with noise and compare
│   ├── checkpoints/           trained weights (<model>.pt clean, <model>_noisy.pt noise-trained)
│   └── results/               metrics, learning curves and per-sample test predictions (CSV)
└── mstar/                     stage 1: MSTAR SAR images (notebooks and weights)
```

## How to reproduce

1. **Environment** (Python 3.11):
   ```bash
   pip install -r requirements.txt
   ```
2. **Data:** download `data_SAAB_SIRS_77GHz_FMCW.npy` (1.5 GB) from
   [Zenodo](https://zenodo.org/records/5511912) into `data/`.
3. **Run the notebooks in `fmcw/` in order.** Times are for an RTX 4060 Laptop GPU with 14 GB RAM:

   | Notebook | Does | Time |
   |---|---|---|
   | `data_explore.ipynb` | writes the model inputs to `data/processed/` (about 2.3 GB) | a few minutes |
   | `models.ipynb` | trains the 9 models, writes `checkpoints/` and `results/` | about 20 min (ResNet-20 alone 12 min) |
   | `noise_robustness.ipynb` | noise sweep of the saved models | about 1 min |
   | `noise_training.ipynb` | trains 4 models with noise and compares | about 7 min |

   The trained weights are included, so the two noise notebooks can run without retraining, after
   `data_explore.ipynb` has produced `data/processed/`.

## References

1. A. Karlsson, M. Jansson and M. Hämäläinen, "Model-Aided Drone Classification Using Convolutional Neural
   Networks," in *Proc. 2022 IEEE Radar Conference (RadarConf22)*, 2022.
   doi:[10.1109/RadarConf2248738.2022.9764194](https://doi.org/10.1109/RadarConf2248738.2022.9764194)
2. SAAB SIRS 1600 77 GHz FMCW radar dataset, Zenodo, record
   [5511912](https://zenodo.org/records/5511912), licence CC BY 4.0.
