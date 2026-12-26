# Algorithm

This document describes how tidesort works and how it differs from Kilosort4 and Lupin. The descriptions of those two sorters come from reading their source code: Kilosort4 at commit `99f31f6` and Lupin in SpikeInterface at commit `3abd0b7`, both with default settings. Neither description has been checked by the authors of those sorters.

## Overview

The main idea is that a template is a function of probe position. When the probe moves, tidesort moves the templates and leaves the data alone. Kilosort4, and Lupin when its motion correction is on, do the opposite: they estimate the motion, shift the data by interpolation, and then use fixed templates.

The second idea is repetition. tidesort goes through the recording eight times. Each round uses the current templates to improve the spikes, the units and the motion estimate, and then searches the remaining signal for missed units.

## tidesort Step by Step

### 1. Preprocessing

- The data are high-pass filtered at 300 Hz, and the median across channels is subtracted.
- A temporal whitening filter is estimated from the autocorrelation of the data.
- A spatial whitening filter is estimated for each channel from its 32 nearest channels.
- The result is scaled so that noise has a standard deviation of 1. All later thresholds are in these units.

### 2. Detection

- Eight temporal components are learned from isolated events. Every waveform is then described by 32 channels × 8 components.
- Artifacts are left out. An artifact starts where the mean absolute signal of a channel over 5 ms exceeds 15 noise standard deviations, and lasts while this mean stays above 3. It is left out on all channels within 100 µm. Spikes are too short to reach this level: a neuron of 50 standard deviations that fires every 3 ms reaches about 10.
- Spikes are detected with a set of universal templates: up to 12 waveform shapes (8 negative and up to 4 positive) at 4 spatial sizes. The threshold is 6 noise standard deviations.
- The noise level is measured in windows of 0.1 seconds on each channel, from the median output of three spike-shaped filters, relative to the median over the recording. Where it is more than 1.2 times the usual level, the thresholds for detection and matching rise with it. The rise is complete from 1.4 times. Smaller rises are ignored, because moments with many real spikes look the same.
- When a recording has fewer than 400 negative-going events in the 12 two-second pieces that are examined first, more pieces are read. If there are still too few, one shape is learned per 50 events, and three standard shapes are used when there are fewer than 50. In these quiet recordings, the pieces of each unit are merged before small units are removed, and missed units are searched for at a threshold of 6, not 5. Whitening reduces noise along spike shapes when spikes are frequent, so 5 is a safe threshold only in recordings with many spikes.
- Each spike gets a position from the Gaussian spatial profile that fits it best.

### 3. First Motion Estimate

- Spikes are binned by time (2 s), depth and amplitude.
- Every pair of time bins is cross-correlated in overlapping 250 µm depth windows.
- The motion that best explains all the pairwise shifts is found by weighted least squares. Outliers are down-weighted, and windows with little evidence are pulled toward their neighbors.

### 4. First Units

- Spikes are grouped in overlapping depth windows. Their features are shifted to a common probe position for this step only.
- A nearest-neighbor graph is clustered with the Leiden algorithm, at a resolution that produces too many clusters.
- Clusters are merged when their union has a single peak along the direction that separates them best.

### 5. Templates

- Each unit has a template at 81 probe displacements, from −40 to +40 µm in steps of 1 µm.
- The templates come from a Gaussian process fitted to the unit's average waveform at each displacement where it was observed.
- The model assumes that the waveform mostly moves along the probe without changing (97% of the variance), with a small part that does not move. Displacements that were rarely observed borrow from the others.

### 6. Matching

- For each 2-second chunk, every unit uses its template at the current displacement. A chunk is divided further if the probe moves more than 1.5 µm within it.
- Spikes are taken greedily, largest improvement in fit first. Each spike is subtracted exactly, including its effect on overlapping spikes of other units.
- The amplitude of each spike is fitted, with a penalty for being far from the unit's normal amplitude (standard deviation 10%).
- Each spike's features are computed again with all other spikes subtracted.

### 7. Splitting and Merging

- **Splitting.** The template is subtracted from each spike of a unit. If what remains has more structure than noise would have, and the structure has separate peaks, the unit is split. Parts that share a refractory period stay together.
- **Merging.** Two units are compared at the displacements where both were seen, at time shifts of up to 5 samples. They are merged when their spikes form a single peak along the difference between their templates, or when they clearly share a refractory period.
- **Shared refractory period.** After the last round, two units with nearly the same waveform (similarity above 0.9) and the same distribution over the channels are joined when they almost never fire within 1.5 ms of each other and this has a probability below 0.001 for two independent neurons.
- **Bursts.** In a burst, the later spikes of a neuron can be so much smaller and wider that they form a unit of their own. Both templates are kept during sorting, because both are needed to subtract the spikes. The two units are joined after the last round when many spikes of one come 2 to 15 ms after a spike of the other, or most spikes of the other are followed by one, few are in the opposite order, and the two almost never fire within 1 ms of each other. The templates must also be similar, or have the same distribution over the channels. When the two units fire together as often as expected by chance, they are different neurons and stay separate.
- **Joining across time.** Two units with similar templates that are active at different times can be joined, because a sudden displacement can divide one neuron into two units.

### 8. Motion Refinement and Missed Units

- From the second round on, the motion is estimated again. Each matched spike shows which displacement of its template fits it best, and the evidence is combined every 0.2 s.
- In the first six rounds, all matched spikes are subtracted from the recording, and detection and clustering are repeated on the rest at a lower threshold (5). New groups become new units.
- On long recordings, the first six rounds use a sample of the chunks. The last two rounds use the whole recording.

### 9. Final Cleaning

- Units that follow a larger unit at a fixed delay are removed, because they are parts of its waveform.
- Spikes near the threshold are removed from a unit when noise probably outnumbers real spikes there.
- Units with a median spike score below 5.4 noise standard deviations are removed.

## Comparison

| Step | tidesort | Kilosort4 | Lupin |
|---|---|---|---|
| Temporal whitening | Yes | No | No |
| Spatial whitening | 32 nearest channels | 32 nearest channels | Channels within 100 µm |
| Motion estimate | All pairs of time bins, then refined from matched spikes | Each batch aligned to an average, once | DREDge, once; off by default |
| Depth resolution of motion | Varies along the probe | One value for the probe; more with `nblocks` | Varies along the probe |
| Motion correction | Templates move | Data are interpolated | Data are interpolated |
| Detection | Up to 12 shapes × 4 sizes, both polarities | 6 shapes × 5 sizes, both polarities | One average shape at several spatial extents, negative peaks |
| Spikes used for clustering | Up to 30,000 per depth window | All | Up to 5,000 per channel on average |
| Clustering | Leiden on a neighbor graph, then merging | Graph clustering, then a merge tree with splitting rules | Recursive Isosplit |
| Template | Function of displacement | One average waveform | One average waveform |
| Amplitude in matching | Fitted, standard deviation 10% | Fitted, no penalty | Fitted, standard deviation 100% |
| Timing in matching | Whole samples | Whole samples | 1/8 of a sample |
| Matching passes over the data | 8 | 1 | 1 |
| Search for missed units | Yes, in six rounds | No | No |
| Changes to units after matching | Split and merged in every round but the last | Clustered again once, then merged | Merged |
| Evidence for merging | Feature distribution, refractory period, activity over time | Template similarity and refractory period | Template similarity and cross-contamination |
| Hardware | GPU and CPU | GPU | CPU |

## Main Differences from Kilosort4

tidesort is closest to Kilosort4. Both use universal templates, features in a small set of temporal components, graph clustering, and matching with subtraction. The main differences are:

- **Interpolation.** Kilosort4 shifts every batch of data to a reference position. Interpolation between channels loses detail when the channels are far apart compared with the size of a spike. tidesort learns what each unit looks like at each position.
- **Feedback.** Kilosort4 estimates motion once, before it knows any units. tidesort uses the units to correct the motion, and the corrected motion to improve the units.
- **Second chances.** In Kilosort4, a unit that is missing after the first clustering can appear only if its spikes were matched to another unit's template. tidesort searches the unexplained signal for such units.
- **Matching order.** In each step, Kilosort4 takes at most one spike within ±61 samples, over the whole probe, and it does up to 100 steps per batch. tidesort takes spikes one at a time, in order of fit, without a limit on the number of steps.

## Main Differences from Lupin

Lupin is built from interchangeable SpikeInterface components, so each step can be replaced or studied alone. tidesort is a single program whose steps depend on each other.

- **Order of work.** Lupin goes through its steps once: detection, clustering, templates, matching, merging. Templates are not updated after matching.
- **Motion.** Lupin's motion correction is off by default. When it is on, the data are interpolated, as in Kilosort4.
- **Clustering.** Lupin divides the spikes of each channel recursively with Isosplit, which tests for separate peaks. tidesort makes too many clusters and joins them with a similar kind of test.
- **Matching.** Lupin uses Wobble, which places spikes between samples. tidesort uses whole samples. Both fit the amplitude of each spike, but tidesort allows much less variation (10%, compared with 100%).

## Where the Design Costs More

- **Time.** Eight rounds are slower than one. See [Speed](README.md#speed).
- **False units.** On recordings with drift, tidesort leaves more false units than on static ones. On the fast-drift simulation it reported 195, compared with 102 for Kilosort4.
- **Range of motion.** Templates cover ±40 µm. Larger motion is not handled.
- **Complexity.** The steps depend on each other, so an error in one can spread, and the thresholds were tuned together.

## What Has Not Been Shown

The differences above describe the code. They do not show which ones cause the differences in accuracy. That would need tests in which one part of tidesort is changed at a time, and those have not been done systematically.

## Apple GPU Version

The version under development runs the matching step on the GPU of a Mac. It takes many spikes at once, as long as they do not interact. It also skips a final pass in which the CPU version moves each overlapping spike to the best nearby time and unit. Other hardware uses the CPU version.
