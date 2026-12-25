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
