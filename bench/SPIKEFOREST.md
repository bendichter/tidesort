# SpikeForest Test Protocol

These rules were written on 2026-12-25, before any sorter was scored on these recordings.

## Recordings

The recordings are the SpikeForest subset in [DANDI:000618](https://dandiarchive.org/dandiset/000618). `sub-paired-english_ses-paired-english-m139-200114-222743_desc-ms5-units` is left out, because it holds the output of a sorter.

| Group | Ground truth | Role |
|---|---|---|
| Paired recordings with 16 or more channels (Boyden, English and Kampff laboratories) | One neuron per recording, recorded separately | Main test |
| Janelia hybrids with 16, 32 or 64 channels | 74 added units per recording | Main test |
| All recordings with 4 channels | As above | Reported separately, because tidesort was not designed for tetrodes |

No setting of tidesort was tuned on any of them. The Janelia recordings are not independent of each other: the same units appear with several channel layouts, durations and drift conditions. They are therefore reported by group, and the units are not added up into one headline number.

## Sorters

| Sorter | Version | Settings |
|---|---|---|
| tidesort | 0.2.0a1, installed from PyPI | Default |
| Kilosort4 | bendichter/Kilosort `77487fe` (MouseLand `99f31f6` with Apple GPU support and the rounding fix) | Default, with `nblocks` 0 and 1 |
| Lupin | SpikeInterface `3abd0b7` | Default, with motion correction off and on |

Each sorter is given the sampling rate and the channel positions. With fewer than 10 channels, Kilosort4's `nearest_chans` is set to the number of channels, because its default cannot be used. Kilosort4 and Lupin run twice on every recording. Both runs are reported, and in the summary the better setting is chosen for each group of recordings. tidesort runs once.

## Scores

- SpikeInterface compares each sorting with the ground truth, with a tolerance of 0.4 ms. The score is accuracy: matches / (matches + misses + false spikes). The score of a true unit is its accuracy with the sorted unit that fits it best.
- **Paired recordings:** the accuracy for the paired neuron, the number of neurons with an accuracy of at least 0.8, and the mean accuracy.
- **Hybrids:** the number of units with an accuracy of at least 0.8, among units with a signal-to-noise ratio of at least 8, which is the usual SpikeForest cutoff. The ratio is calculated by `spikeforest_prepare.py`.
- False units are not counted, because these recordings contain real neurons without ground truth.
- A run that fails or takes more than 60 minutes counts as an accuracy of 0 and is listed.

Every recording that is sorted is reported. If a fault in tidesort is found and fixed because of these recordings, the results of the original version stay in the report, and these recordings no longer count as a test for the fixed version.

## Changes to These Rules

- **2026-12-25, after early scores of 37 recordings were seen.** The first version of the scoring script used a SpikeInterface function that reports every accuracy below 0.5 as 0. The script now uses the accuracy itself. This changes the mean accuracies of all sorters, and none of the counts at 0.8.
- **2026-12-25, after scores of 77 recordings were seen.** On `paired-english-m15-190315-142052-cell1`, two worker processes of tidesort 0.2.0a1 used about 200 GB of memory each and stopped making progress. The run was stopped after 53 minutes, before the 60-minute limit, and counts as a failure of tidesort. From then on, a run of any sorter that uses more than 40 GB is stopped and counts as a failure (`run_guarded.py`).
- **2026-12-25, same time.** While that tidesort run was using up the memory, Lupin without motion correction failed on `hybrid-static-siprobe-rec-32c-600s-32` because its worker processes could not start. Lupin with motion correction stopped making progress on `hybrid-static-siprobe-rec-32c-600s-22` with the same system error. Both problems were most likely caused by the lack of memory, so both runs were repeated, and the repeated results count. Run times of all sorters between 17:05 and 18:00 are not reliable.

## Results

All 123 recordings were sorted. Each cell has the number of neurons with an accuracy of at least 0.8, and the mean accuracy in brackets. Hybrid neurons are counted only when their signal-to-noise ratio is at least 8.

| Recordings | Number | Neurons | tidesort 0.2.0a1 | tidesort, fixed | Kilosort4, `nblocks` 0 | Kilosort4, `nblocks` 1 | Lupin, no motion correction | Lupin, motion correction |
|---|---|---|---|---|---|---|---|---|
| Hybrid, static, 16 channels | 9 | 99 | 99 (1.00) | 99 (1.00) | 99 (1.00) | 98 (0.99) | 91 (0.96) | 88 (0.92) |
| Hybrid, drift, 16 channels | 9 | 95 | 91 (0.98) | 91 (0.98) | 49 (0.76) | 51 (0.79) | 58 (0.80) | 8 (0.46) |
| Hybrid, static, 32 channels | 9 | 231 | 231 (1.00) | 231 (1.00) | 229 (0.99) | 227 (0.99) | 223 (0.98) | 225 (0.98) |
| Hybrid, drift, 32 channels | 9 | 199 | 191 (0.98) | 191 (0.98) | 94 (0.75) | 152 (0.88) | 135 (0.84) | 161 (0.90) |
| Hybrid, static, 64 channels | 3 | 143 | 143 (1.00) | 143 (1.00) | 142 (1.00) | 142 (1.00) | 140 (0.99) | 141 (0.99) |
| Hybrid, drift, 64 channels | 3 | 135 | 134 (0.99) | 134 (0.99) | 64 (0.75) | 95 (0.85) | 98 (0.86) | 112 (0.92) |
| Hybrid, static, 4 channels | 9 | 30 | 4 (0.57) | 4 (0.57) | 18 (0.75) | 0 (0.00) | 30 (0.99) | 2 (0.59) |
| Hybrid, drift, 4 channels | 9 | 39 | 4 (0.56) | 4 (0.56) | 10 (0.63) | 0 (0.00) | 32 (0.88) | 6 (0.46) |
| Paired, boyden32c, 16 or more channels | 19 | 19 | 5 (0.30) | 9 (0.71) | 3 (0.45) | 3 (0.33) | 5 (0.57) | 2 (0.22) |
| Paired, english, 16 or more channels | 26 | 26 | 10 (0.56) | 10 (0.64) | 8 (0.55) | 9 (0.57) | 8 (0.58) | 10 (0.61) |
| Paired, kampff, 16 or more channels | 15 | 15 | 7 (0.59) | 7 (0.59) | 6 (0.55) | 6 (0.56) | 6 (0.60) | 6 (0.60) |
| Paired, english, 4 channels | 3 | 3 | 0 (0.00) | 0 (0.06) | 0 (0.18) | 0 (0.00) | 0 (0.14) | 0 (0.30) |
| All paired, 16 or more channels | 60 | 60 | 22 (0.48) | 26 (0.65) | 17 (0.52) | 18 (0.49) | 19 (0.58) | 18 (0.48) |
| Of these, signal-to-noise ratio of 8 or more | 21 | 21 | 15 (0.82) | 15 (0.82) | 14 (0.81) | 15 (0.83) | 12 (0.82) | 13 (0.79) |

- The column for tidesort 0.2.0a1 is the test. That version failed on 16 recordings, and each failure counts as 0.
- "tidesort, fixed" uses 0.2.0a2 or 0.2.0a3 on the recordings where a fix could change the result, and 0.2.0a1 on the others. These versions were made after the failures were seen, so this column is not an independent test.
- Kilosort4 with `nblocks` 1 failed on all 21 recordings with 4 channels. Lupin had no failures in the counted runs.
- tidesort is worse than Kilosort4 and Lupin on hybrid recordings with 4 channels. It was developed for probes with many channels.
- On two paired neurons with a high signal-to-noise ratio, tidesort is much worse than both other sorters: `paired-kampff-2015-09-03-Pair-9-0A` (0.40, others 0.95) and `paired-english-m139-200114-222743` (0.55, others 0.96 to 0.97). The cause is not known.
- The hybrid recordings are not independent of each other, as described above.
