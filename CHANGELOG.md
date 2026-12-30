# Changelog

## Unreleased

- The MEArec results for Lupin are corrected. They came from a different set of recordings. The README of versions 0.2.0a1 to 0.2.0a6 has the wrong numbers.

An outside review of 0.2.0a6 found the following errors. All of them are corrected.

- **Motion.** When two parts of a recording were shifted by more than the search range of 50 µm, the estimated displacement could become thousands of µm, and spikes were then lost. The estimate now stays inside the range. Sudden jumps of more than about 55 µm are still not measured correctly.
- **Short recordings.** When a recording was slightly longer than 60,000 samples (2 seconds at 30 kHz), the noise was measured on padding, and all of the signal could be removed. Only recorded samples are used now. Recordings with at least 90,000 samples were not affected.
- **Channels without a signal** no longer give infinite values when the common reference is off.
- **Saved detections (`cache`).** A sort that reused them could lose units in recordings with few spikes, and it ignored changes in the noise level. Everything is now restored. Saved detections of another recording, version or setting are replaced.
- **Checkpoints.** A checkpoint silently replaced the settings of the new run, and could belong to another recording. The program now stops with an error that names the differences. Checkpoints of earlier versions are refused.
- **Matching during probe movement.** Where the displacement changed within a chunk, up to 16 samples next to the change were compared with the wrong templates. Overlapping spikes on both sides of a change are now also subtracted correctly.
- **Sampling rate.** The time windows for refractory periods and bursts were fixed numbers of samples, correct only at 30 kHz. They now follow the sampling rate.
- **Benchmark score.** The score counted sorted spikes near a true spike. Kilosort's own code counts true spikes near a sorted spike, so a duplicate could hide a missed spike. The score now follows Kilosort. No number of units found at 0.8 changes on the published recordings (`results/rescored.json`).
- **Benchmark of an empty result.** A sort without any units is now scored as zero units found. It stopped the benchmark before.

## 0.2.0a6 (2026-12-25)

- Units are now merged on probes with fewer than 8 channels. In earlier versions, two units were compared only when they shared at least 8 channels, so on these probes nothing was merged and most neurons were split.
- Results on probes with 8 or more channels do not change.

## 0.2.0a5 (2026-12-25)

- Neurons that fire in bursts are no longer split when the later spikes of a burst are smaller and wider than the first. Such units are now joined at the end.
- Large neurons whose waveform varies from spike to spike are split less often. Two units with nearly the same waveform at the same place are joined at the end when they never fire together, although chance predicts it.
- Results do not change when no units are joined.

## 0.2.0a4 (2026-12-25)

- The thresholds for detection and matching now follow the local noise level. When the noise became louder for part of a recording, as in some awake animals, earlier versions found many false spikes and units there.
- The scores in `scores.npy` are relative to the local noise level.
- Spike times are correct again when the first temporal component does not peak at sample 25 of the spike window. In 0.2.0a3, all spike times of such a recording were shifted by the difference, usually one sample. Earlier versions were correct.

## 0.2.0a3 (2026-12-25)

- Recordings with large artifacts no longer use up the memory of the computer. In 0.2.0a2 and earlier versions, artifacts became units, their templates grew without limit, and a later step could then ask for hundreds of gigabytes.
- Artifacts are now left out before sorting, on the affected channels only. The program reports the fraction of the signal that was left out, and saves it in `time.json` as `artifact_fraction`. No spikes are reported there. `Recording(..., blank=False)` turns this off.
- The size of a template is limited to four times that of the unit's typical waveform, and the size of a spike's waveform is limited by what was recorded.
- This version introduced an error in spike times for some recordings, which is corrected in 0.2.0a4.
- The results of recordings without artifacts do not change. This was checked on 30 seconds of two tuning recordings, where all spikes and amplitudes were identical to 0.2.0a2.

## 0.2.0a2 (2026-12-25)

- Recordings with few spikes no longer stop the program with "need at least one array to concatenate". The spike shapes used for detection are now learned from more of the recording, and from fewer spikes. Standard shapes are used when there are almost no spikes.
- Recordings with few negative-going spikes and many positive-going ones were sorted with positive-going shapes only. Negative-going shapes are now used as well.
- When there are few spikes, the pieces of a unit are joined before small units are removed, and the search for missed units uses a higher threshold. Without these two changes, such recordings lost real units and gained false ones.
- A recording in which no unit is found gives empty result files, not an error.
- The results of recordings with enough spikes (400 negative-going events in the 12 two-second pieces that are examined first) do not change.

## 0.2.0a1 (2026-12-25)

This is the first version on PyPI. It is an alpha version, and its benchmark results on the test recordings are not available yet.

- The license changed from the GPL to the MIT License.
- Clustering uses `graspologic-native` in place of `leidenalg` and `igraph`.
- Automated tests run on Linux and macOS, and include a complete sort of a small simulated recording.
- The MEArec results include Lupin.
- `tidesort.__version__` gives the installed version.

## Tags `v1` and `v1-fast` (2026-12-25)

The code behind the published results, under the GNU General Public License, version 3 or later. It was not published on PyPI.
