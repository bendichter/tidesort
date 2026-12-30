<h1 align="center">
  <img src="https://raw.githubusercontent.com/bendichter/tidesort/main/docs/logo.svg" alt="tidesort" width="330">
</h1>

<p align="center">
  <a href="https://github.com/bendichter/tidesort/actions/workflows/tests.yml"><img src="https://github.com/bendichter/tidesort/actions/workflows/tests.yml/badge.svg?branch=main" alt="Tests"></a>
  <a href="https://codecov.io/gh/bendichter/tidesort"><img src="https://codecov.io/gh/bendichter/tidesort/graph/badge.svg" alt="Coverage"></a>
  <a href="https://pypi.org/project/tidesort/"><img src="https://img.shields.io/pypi/v/tidesort" alt="PyPI version"></a>
  <a href="https://pypi.org/project/tidesort/"><img src="https://img.shields.io/python/required-version-toml?tomlFilePath=https%3A%2F%2Fraw.githubusercontent.com%2Fbendichter%2Ftidesort%2Fmain%2Fpyproject.toml" alt="Python versions"></a>
  <a href="https://github.com/bendichter/tidesort/blob/main/LICENSE"><img src="https://img.shields.io/github/license/bendichter/tidesort" alt="License"></a>
</p>

A drift-aware spike sorter for high-density probes, benchmarked against Kilosort4, DARTsort and Lupin.

> **An AI model wrote this software.** Claude, made by Anthropic, designed the method, wrote the code and ran the benchmarks, starting from a one-sentence request. The code has not been through human review. [DEVELOPMENT.md](https://github.com/bendichter/tidesort/blob/main/DEVELOPMENT.md) describes how it was made, what it was tuned on and what has not been checked.

## Status

This is a research prototype. It has been tested on simulated and hybrid recordings and on 63 recordings in which one neuron was also recorded with a second electrode. All of its benchmarks ran on one Apple computer. Do not rely on it for scientific conclusions without checking its output.

## Installation

```
pip install tidesort
```

Python 3.11 or later is required. Automated tests run on Linux and macOS, on the CPU. NVIDIA GPUs are selected when present but have not been tested.

## Method

1. **Whitening.** The data are high-pass filtered and referenced to the common median. Temporal and local spatial whitening filters are then estimated from all the data, so every later threshold is in noise standard deviations.
2. **Detection and motion.** Universal templates of both polarities find spikes. A fitted spatial profile gives each spike a depth, and decentralized registration gives a first estimate of probe motion.
3. **Initial clusters.** Spikes are clustered on a graph in drift-registered features. Groups are merged when their union has a single peak.
4. **Refinement rounds.** Each of eight rounds matches templates to the data, splits and merges units, re-estimates motion from the templates, and searches the residual for missed units. On long recordings the first six rounds use a sample of the data, and the last two use everything.
5. **Output.** Units are left out when they are echoes of a larger unit or when their median spike score is below 5.4 noise standard deviations.

Each template is a smooth function of probe displacement (a Gaussian process), so the raw data are never interpolated. Matching is greedy with exact subtraction of overlapping spikes.

[ALGORITHM.md](https://github.com/bendichter/tidesort/blob/main/ALGORITHM.md) describes each step and compares the design with Kilosort4 and Lupin.

## Results

These results are for version 1 (tag `v1`), which used a different clustering library. The current version finds about as many units on the tuning recordings ([details](https://github.com/bendichter/tidesort/blob/main/DEVELOPMENT.md#license-change)), but it has not been run on the test recordings yet.

The scores behind these tables, including the score of every true unit, are in [`results/`](https://github.com/bendichter/tidesort/tree/main/results).

### Published Kilosort4 recordings

The columns give the number of true units found, with the number scoring at least 0.9 in parentheses. The best result in each row is in bold: the most units found and the fewest false good units.

| Recording | Units | tidesort found (≥0.9) | Kilosort4 found (≥0.9) | Only tidesort | Only Kilosort4 | False good, tidesort | False good, Kilosort4 |
|---|---|---|---|---|---|---|---|
| No drift | 600 | **592 (587)** | 552 (509) | 40 | 0 | **57** | 68 |
| Medium drift | 600 | **590 (583)** | 553 (503) | 40 | 3 | **73** | 84 |
| High drift | 600 | **590 (576)** | 514 (448) | 78 | 2 | **60** | 128 |
| Fast drift | 600 | **585 (573)** | 534 (491) | 53 | 2 | 195 | **102** |
| Step drift | 600 | **574 (562)** | 460 (417) | 122 | 8 | **88** | 200 |
| Step drift, NP2 | 600 | **586 (576)** | 523 (474) | 63 | 0 | **48** | 93 |
| Hybrid NYU-37 | 100 | **89 (80)** | 74 (65) | 16 | 1 | n/a | n/a |
| Hybrid ZFM-01936 | 100 | **93 (90)** | 87 (78) | 6 | 0 | n/a | n/a |
| **Total** | 3800 | **3699** | 3297 | 418 | 16 |  |  |

### MEArec recordings

Each recording has 64 channels and 64 units and lasts 10 minutes. Each cell gives the number of well-detected units, then the mean accuracy and the number of false-positive units in parentheses. Kilosort4 ran with one and with five drift blocks, and the better result is shown. Lupin ran with and without motion correction, and the better result is shown. The highest number of well-detected units in each row is in bold.

| Drift | Noise (µV) | tidesort | DARTsort | Lupin | Kilosort4 |
|---|---|---|---|---|---|
| None | 5 | 61 (0.97; 28) | **64** (0.99; 60) | 62 (0.96; 11) | 59 (0.95; 29) |
| Zigzag | 5 | **60** (0.97; 48) | 34 (0.84; 106) | 44 (0.86; 41) | 28 (0.71; 112) |
| Sudden steps | 5 | **63** (0.99; 43) | 15 (0.63; 57) | 46 (0.88; 25) | 14 (0.38; 83) |
| None | 10 | **62** (0.97; 6) | **62** (0.97; 62) | 60 (0.95; 8) | 55 (0.87; 12) |
| Zigzag | 10 | **59** (0.95; 27) | 47 (0.87; 41) | 49 (0.92; 14) | 41 (0.80; 52) |
| Sudden steps | 10 | **61** (0.95; 27) | 35 (0.70; 58) | 50 (0.85; 13) | 34 (0.69; 48) |
| None | 20 | 54 (0.84; 4) | 55 (0.88; 14) | **59** (0.92; 6) | 48 (0.75; 2) |
| Zigzag | 20 | **53** (0.83; 4) | 43 (0.81; 16) | 49 (0.81; 9) | 36 (0.62; 6) |
| Sudden steps | 20 | **56** (0.87; 23) | 29 (0.65; 34) | 46 (0.80; 6) | 28 (0.55; 15) |
| **Total of 576** |  | **529** | 384 | 465 | 343 |

When the probe does not move, DARTsort and Lupin each find 181 of 192 units and tidesort finds 177. When it moves, tidesort finds 352 of 384 units, and Lupin is the closest with 284. tidesort leaves more false-positive units on drifting recordings than on most static ones.

**Correction (2026-12-25).** The Lupin column was wrong until this date. Lupin had been run on a different set of nine recordings with the same design, which was made earlier and set aside before testing. It has now been run on the same recordings as the other sorters. Its total changed from 456 to 465, and it is now ahead of tidesort when the probe does not move. The other columns were correct.

### SpikeForest recordings

These results are for version 0.2.0a1 on 123 recordings from [SpikeForest](https://dandiarchive.org/dandiset/000618). Each cell gives the number of neurons with an accuracy of at least 0.8. For Kilosort4 and Lupin, the better of two settings is shown in each row. The highest number in each row is in bold.

| Recordings | Neurons | tidesort | Kilosort4 | Lupin |
|---|---|---|---|---|
| Hybrid with drift, 16 channels | 95 | **91** | 51 | 58 |
| Hybrid with drift, 32 channels | 199 | **191** | 152 | 161 |
| Hybrid with drift, 64 channels | 135 | **134** | 95 | 112 |
| Hybrid without drift, 16 to 64 channels | 473 | **473** | 470 | 454 |
| Hybrid with drift, 4 channels | 39 | 4 | 10 | **32** |
| Hybrid without drift, 4 channels | 30 | 4 | 18 | **30** |
| Paired, 16 or more channels | 60 | **22** | 18 | 19 |
| Paired, 4 channels | 3 | 0 | 0 | 0 |

**tidesort is weak on recordings with 4 channels.** Part of the cause was an error that is fixed in version 0.2.0a6, which finds 37 of the 69 hybrid neurons with 4 channels. Lupin finds 62, so use Lupin for such recordings. The error was found with these recordings, so the 37 is not an independent result. Version 0.2.0a1 also failed on 16 of the 123 recordings, and each failure counts as an accuracy of 0. Later versions complete all of them. The hybrid recordings contain the same neurons in several channel layouts, so the rows are not independent of each other. The [protocol and full results](https://github.com/bendichter/tidesort/blob/main/bench/SPIKEFOREST.md) include the fixed versions and all settings.

### Speed

On the KS042 hybrid (45 minutes, 384 channels), with no other sorter running on the same Mac (M5 Max, 64 GB), tidesort took 78 minutes and Kilosort4 took 52 minutes. This Kilosort4 was a modified version with faster spike detection (see [Limits](#limits)). tidesort found 90 of 100 units. Kilosort4 found 83 in this run and 84 in an earlier one. KS042 was used for tuning, so that score is not a test result. The other runs shared the machine, so their times are not comparable. The densest recording, NYU-37, took tidesort 6.7 hours, partly with slower code.

## Test Protocol

- **Frozen code.** All settings were fixed at git tag `v1` before any test recording was sorted. Tag `v1-fast` is faster and can continue interrupted runs. Its output was identical to `v1` on every recording checked (`bench/check_match.py`, `bench/check_same.py`, `bench/check_resume.py`).
- **Tuning data.** Tuning used recordings from `bench/simulate.py`, the KS042 hybrid (whole and in two sections), and one short MEArec recording.
- **Test data.** The six [published simulations](https://janelia.figshare.com/articles/dataset/Simulations_from_kilosort4_paper/25298815), the NYU-37 and ZFM-01936 hybrids, and nine MEArec recordings with a new random seed were used for testing only. The medium-drift simulation had been sorted with Kilosort4 before the freeze, to check the baseline.
- **Shared material.** The tuning simulator uses the same public waveform library as the published simulations. Units, positions, spike trains, drift and noise differ. The MEArec test recordings use the same template library as the tuning recording. The two hybrid recordings are therefore the most independent test.
- **Score on the published recordings.** A unit counts as found when `1 - FP - FN >= 0.8`, with spikes matched within 0.2 ms. This is the definition in the [Kilosort4 paper](https://doi.org/10.1038/s41592-024-02232-7). The table was made with a version of the score that could count a duplicate spike in place of a missed one. With the rule of Kilosort's own code, and with a stricter rule that uses each spike only once, all numbers of units found at 0.8 are the same ([`results/rescored.json`](https://github.com/bendichter/tidesort/blob/main/results/rescored.json)).
- **Score on MEArec.** SpikeInterface compares each sorting with the ground truth, as in the [DARTsort preprint](https://doi.org/10.1101/2023.08.11.553023). A unit is well detected when its accuracy is at least 0.8.

## Limits

- **Sudden probe movements of more than about 55 µm are not measured correctly.** The program compares the positions of spikes in pairs of 2-second periods, up to a shift of 50 µm. Slow movements can be larger in total.
- **Only recordings sampled at 30 kHz have been benchmarked.** Time windows for firing statistics follow the sampling rate. The spike window (61 samples) and the shortest interval between two spikes of a unit during matching (20 samples) do not.
- **The Kilosort4 baseline was not the stock version.** It was [commit `d596b6a`](https://github.com/bendichter/Kilosort/commit/d596b6a) of Ben Dichter's fork, which is two commits ahead of [MouseLand `0e07514`](https://github.com/MouseLand/Kilosort/commit/0e07514). Those commits compute one maximum in spike detection faster and are written to give the same result. `bench/run_ks4.py` also replaces some functions while Kilosort4 runs, so that it works on an Apple GPU. Stock Kilosort4 was not timed.
- Kilosort4 and DARTsort ran on an Apple GPU or CPU, which neither project tests as its main platform. Kilosort4 reproduced its published medium-drift score (553 units here, 553 in its tutorial, 555 in its paper).
- DARTsort 0.5.35 is described by its authors as not ready for production. It ran on the MEArec recordings only, because it was too slow here for the full-length recordings.
- Lupin was added after the other results were known, using SpikeInterface at commit `3abd0b7`. It has not been run on the published recordings yet. Ben Dichter is a coauthor of Lupin.
- The DARTsort preprint gives only the lowest MEArec noise level (5 µV). The other two levels (10 and 20 µV) are choices made here, so these results cannot be compared with the numbers in the preprint.
- "False good" units have a clean refractory period but match no true unit. They cannot be counted on hybrid recordings, where most units are real neurons without ground truth.

## Use

```python
import numpy as np
from tidesort.preprocess import Recording
from tidesort.sort import Sorter

geom = np.load("geometry.npy")  # channel positions in µm, one row (x, y) per channel
rec = Recording("recording.bin", geom, n_file_channels=385)
Sorter(rec).run("output_folder", checkpoint="output_folder.ckpt")
```

The output folder holds `spike_times.npy` (samples), `spike_clusters.npy`, `amplitudes.npy` and `scores.npy`.

The checkpoint lets a stopped run continue. Use a separate checkpoint file for each recording and each set of settings. The program refuses a checkpoint when the recording, the settings or the version differ. It recognizes a recording by its size, format, channel positions and samples of its data, so small edits to a file may not be noticed.

## Benchmark Scripts

| Script in `bench/` | Purpose |
|---|---|
| `heldout.sh` | Runs a tagged version on test recordings and refuses changed code |
| `ks4sim_table.py`, `mearec_table.py` | Rebuild the result tables |
| `run_ks4.py`, `ks4_queue.sh`, `mearec_ks4.sh` | Kilosort4 baseline |
| `run_dartsort.py`, `dart_queue.sh` | DARTsort baseline |
| `mearec_recordings.py`, `simulate.py` | Generate recordings |
| `export_results.py` | Writes the files in `results/` |
| `rescore.py` | Compares three rules for matching spikes on the stored sorts |

The shell scripts read the location of the data from `BENCH_DATA`, the Kilosort4 Python from `KILOSORT_PYTHON`, and the DARTsort environment from `DARTSORT_VENV`. The benchmark recordings are not included here. Many scripts in `bench/` are one-off diagnostics from development.

## License

tidesort is released under the MIT License. Version 1 (tags `v1` and `v1-fast`) was released under the GNU General Public License, version 3 or later, and depended on `igraph` and `leidenalg`, which use the GPL. Later versions use `graspologic-native` for clustering, which has an MIT license.
