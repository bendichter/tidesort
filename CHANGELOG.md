# Changelog

## Unreleased

- The MEArec results for Lupin are corrected. They came from a different set of recordings. The README of versions 0.2.0a1 to 0.2.0a6 has the wrong numbers.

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
