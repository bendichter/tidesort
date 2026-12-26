# Development Record

## Authorship

An AI model wrote tidesort. Claude, made by Anthropic, designed the method, wrote all the code, ran the benchmarks and wrote the documentation, working in [Claude Code](https://claude.com/claude-code). Every commit message that names a co-author gives the model version.

The commits list Ben Dichter as author because Claude worked on his computer with his git settings. His part was the request, the computer and the decision to release. The complete request was:

> build a state-of-the-art spike sorter using the same metrics as, or benchmarks as Kilo Sort 4 and Dart Sort.

He gave no other technical direction. The session that produced this code did not include a human review of the code, the method or the results. Please read the results with that in mind, and please report mistakes as issues.

## Timeline

The work took about 24 hours, from the morning of December 24 to the morning of December 25, 2026 (US Eastern time), on one Mac with an M5 Max chip and 64 GB of memory. Much of that time was spent waiting for sorters to run.

| Step | Commit or tag |
|---|---|
| First version, with a simulator and a scorer | `38b548c` |
| Development on tuning data | `38b548c` to `73e08a8` |
| Method frozen | tag `v1` (`73e08a8`) |
| Speed and restart changes, with output checked against `v1` | tag `v1-fast` (`2add2b3`) |
| Results | `622fb17` |

The history is published unedited, so the order of these steps can be checked.

## Sources of Ideas

The design uses ideas from published work, including the [Kilosort4 paper](https://doi.org/10.1038/s41592-024-02232-7) and the [DARTsort preprint](https://doi.org/10.1101/2023.08.11.553023). Universal templates, graph clustering, decentralized motion registration, drift-dependent templates and matching pursuit all existed before this project.

Claude read parts of the Kilosort4 and DARTsort source code while getting both programs to run on an Apple computer. No code was knowingly copied from either one. `bench/run_ks4.py` and `bench/run_dartsort.py` replace some functions of those programs while they run, so that they work on an Apple GPU.

## Tuning

Settings were chosen by looking at scores on these recordings:

- simulations made with `bench/simulate.py`
- the KS042 hybrid, whole and in two sections
- one 1-minute MEArec recording

The last choices before the freeze were the match threshold and the floor on a unit's median spike score. They were picked by comparing scores on six tuning recordings.

The first set of nine MEArec recordings shared units with the MEArec tuning recording. It was replaced with a new set from a new random seed before any sorter ran on it.

## Changes After the Freeze

The dense NYU-37 recording was too slow for `v1`, and long runs were being stopped by a 2-hour limit on background jobs. The code was made faster and able to continue a stopped run. The new code gave exactly the same spikes, units and amplitudes as `v1` on two complete tuning recordings, and the same matching output on parts of two published recordings.

- The medium-drift simulation and all nine MEArec recordings were sorted with `v1`.
- NYU-37 was started with `v1` and finished with later versions.
- The other published recordings were sorted with `v1-fast`.

No setting was changed after a test score was seen, and every test recording that was sorted is reported.

## License Change

Version 1 depended on `leidenalg` and `igraph`, which use the GPL, and was released under the GPL. Later versions are released under the MIT License. Two things were done for this:

- Clustering was moved to `graspologic-native`, which has an MIT license. On 13 windows of real spikes it reached nearly the same modularity (0.5100, compared with 0.5107) and was about four times faster.
- The source was compared with the Kilosort4 and DARTsort sources, token by token, because both are cited as sources of ideas and Kilosort4 uses the GPL. The only matches were short generic fragments, such as lists of strings.

The two versions were compared on five simulated tuning recordings of 150 units each. The new version found 722 of the 750 units, and the old version found 724. A comparison on two sections of the KS042 hybrid is not finished. The test recordings have not been sorted again with the new version, so the results in the README are for version 1.

### Quiet Recordings

A test on SpikeForest recordings showed that 0.2.0a1 stopped with an error when a recording had few spikes. All benchmark and tuning recordings until then had many. The error was in the step that learns spike shapes for detection.

The fix was developed on simulated quiet recordings only. Removing the error alone was not enough: in simulations with two units, the program then found either no units or up to 70 false ones. With the final version, nine simulated quiet recordings gave exactly their true units, two recordings of noise gave no units, and a five-second recording with 30 spikes gave no units, because a unit needs at least 40 spikes. These simulations have white noise and well-isolated units, so real recordings are harder.

The failed SpikeForest runs count as failures of 0.2.0a1. Results of the fixed version are reported separately, because the failures on these recordings led to the fix.

### Artifacts

On one SpikeForest recording from an awake animal, two worker processes of 0.2.0a1 used about 200 GB of memory each. The cause was a chain of events. Artifacts became units. Their templates were too large, which made the waveforms of overlapping spikes too large, which made the next templates even larger. After several rounds the values were beyond the range of 16-bit numbers. The clustering step then received invalid values, returned thousands of clusters, and compared all of them at once.

The fix was developed on simulated recordings with five kinds of artifacts. With 0.2.0a2, sorts of these recordings ran out of a memory limit or grew to hundreds of units. With the fix, all ten neurons were found in each of nine simulated recordings. Six of these had no false units, two with clipped signals had one and two, and one with frequent jumps on single channels had 19.

The threshold for artifacts was first 20, then 10, and then 15. A test showed that 10 could remove bursts of very large neurons. The largest values in ordinary signal were 4.3 in the tuning recordings and 9.5 in the SpikeForest recordings, for which only the signal was examined.

The SpikeForest recording was sorted once with the finished fix, and it completed. Only 0.12% of its signal was left out, so the limits on templates and waveforms were needed as well. The accuracy for its known neuron was 0.69. The result had 178 units and 1.6 million spikes on 32 channels, so many of them are probably false.

### Changes in the Noise Level

In the SpikeForest recording described above, the number of spikes that 0.2.0a3 found followed the noise level closely (correlation 0.91). It found 540 spikes per second in the calmest half of the time and 18,700 in the loudest hundredth. Only the signal and the result of the sorter were used for this, not the ground truth.

The fix was developed on simulated noise and then compared with 0.2.0a3 on tuning recordings. In a simulation with 5,453 true spikes, 0.2.0a3 found 58,989 spikes in 53 units, and the new version found 5,453 in the 12 true units. On three 40-second pieces of real tuning recordings with added units, the new version found 65 of 81 units, and 0.2.0a3 found 61. In one of the three pieces the mean accuracy was slightly lower (0.870, compared with 0.878). In a simulation with weak neurons and bursts of noise shared between channels, about 3% of the true spikes were missed.

The finished version was then run once on three SpikeForest recordings, and nothing was changed afterwards. In the recording described above, the accuracy for the known neuron rose from 0.69 to 0.78, and the number of spikes fell from 1.64 million to 1.29 million. In `paired-boyden32c-915-10-1`, the accuracy fell from 0.86 to 0.81: precision rose from 0.90 to 0.95, but recall fell from 0.96 to 0.85. Most of the missing spikes were found but assigned to other units. The third recording gave the same result as before.

### Large Neurons With Varying Waveforms

In the SpikeForest test, 0.2.0a1 had an accuracy of 0.40 on `paired-kampff-2015-09-03-Pair-9-0A` and 0.55 on `paired-english-m139-200114-222743`, where Kilosort4 and Lupin had at least 0.95. In both recordings, all spikes were found, but the neuron was split into parts. The ground truth was used to find the causes, so these two recordings are no longer a test for later versions.

- **First recording.** The spikes become smaller and wider within a burst, so different spikes of the same bursts formed different units.
- **Second recording.** The two parts had almost the same waveform. Their distance was very close to the limit for merging, so small random differences decided the result.

In both, the result depended on chance. On the first recording, 0.2.0a4 had an accuracy of 0.95, 0.96 and 0.41 with three random seeds. On the second, 0.2.0a1 had 0.55 and 0.98 with two.

Version 0.2.0a5 joins such parts after the last round (see [the algorithm](ALGORITHM.md)). With the random seed that gave 0.41, the first recording now has 0.95. In the saved 0.2.0a1 result of the second recording, the two parts fulfill the new rule, and together they have an accuracy of 0.98.

The rules were developed on simulated neurons and then changed twice after looking at the first recording. They were checked for wrong joins:

- In 4,696 pairs of different known neurons in tuning recordings, the signs of a shared burst were far from the limits (at most 0.04, and the rules need 0.25 and 0.5).
- In 200 simulated pairs of independent neurons with the same waveform, where 90% of the colliding spikes were removed, no pair was joined.
- Simulated pairs in which one neuron drives the other with 30% of its spikes stayed separate. With 60% and almost equal waveforms, one pair was joined in a recording of 60 seconds.
- On sections of five tuning recordings (200 or 300 seconds, 511 known neurons), the scores did not change. Two pairs were joined, both real neurons without ground truth. In those pairs, 93% and 84% of the spikes of one unit followed a spike of the other. This check ran before the rule for small leading units was added.

### Probes With Few Channels

In the SpikeForest test, 0.2.0a1 found 8 of 69 hybrid neurons on recordings with 4 channels. Two units were compared for merging only when they shared at least 8 channels, which is impossible there. The limit is now 8 or the number of channels in a template, whichever is smaller.

On simulated recordings with 4 channels, the number of neurons with an accuracy of at least 0.8 rose from 8 to 12 of 15. All 21 SpikeForest recordings with 4 channels were then sorted once with 0.2.0a5 and once with the fix:

| Recordings | Neurons | 0.2.0a1 | 0.2.0a5 | 0.2.0a6 | Kilosort4 | Lupin |
|---|---|---|---|---|---|---|
| Hybrid without drift | 30 | 4 (0.57) | 15 (0.75) | 23 (0.86) | 18 (0.75) | 30 (0.99) |
| Hybrid with drift | 39 | 4 (0.56) | 11 (0.69) | 14 (0.74) | 10 (0.63) | 32 (0.88) |
| Paired | 3 | 0 (0.00) | 0 (0.17) | 0 (0.07) | 0 (0.18) | 0 (0.14) |

Each cell has the number of neurons with an accuracy of at least 0.8, and the mean accuracy in brackets. Kilosort4 and Lupin ran without drift correction, which was their better setting for the hybrids. In one paired recording, `paired-english-m26-190524-100859-cell2`, the new version finds no units. All units there are close to the noise level, and the only unit of 0.2.0a5 had an accuracy of 0.25.

Sorting without motion correction was also tried on simulated recordings with 4 channels. It was not clearly better, so motion correction stays on.

### Wrong Recordings for Lupin

The first published MEArec results for Lupin came from the wrong recordings. As described under [Tuning](#tuning), the first set of nine recordings was replaced before testing, but its folder was kept. Lupin was added later and ran on that folder. tidesort, Kilosort4 and DARTsort ran on the test set. The mistake was found on 2026-12-25 while the recordings were prepared for another run.

Lupin was run again on the test set with the same version and settings. It found 465 of 576 units. The wrong number was 456. Without motion it found 181 of 192 units, more than the 177 of tidesort. `bench/export_results.py` now stops when results come from another folder.

## Known Gaps

- On recordings with 4 channels, tidesort finds far fewer neurons than Lupin. The remaining cause is not known.
- A neuron with a varying waveform is still split when the recording has too few of its spikes to exclude two separate neurons.
- Lupin has been compared on the MEArec and SpikeForest recordings only, and KIASORT has not been compared.
- There is no test by people who curate spike sorting.
- The Kilosort4 baseline was Ben Dichter's fork at commit `d596b6a`, which has two commits for faster spike detection on top of MouseLand `0e07514`. The first version of these documents did not say so. The speed of stock Kilosort4 was not measured.
- The Kilosort4 baseline had a rounding problem on the Apple GPU, found after the results were published. Kilosort4 learns its spike shapes from isolated peaks, and a few valid ones were left out. On a 1-minute tuning recording, the number of units found with and without the problem was the same (76 of 142 above 0.8 accuracy). The baseline has not been repeated with the fix yet.
- The baselines ran on Apple hardware with the changes described above. One Kilosort4 recording was repeated on the CPU, without the changes for the Apple GPU, and gave 30 well-detected units, compared with 26 on the GPU. The nearest-neighbor search was replaced in both cases.
- All benchmarks ran on Apple hardware. Automated tests sort a small simulated recording on the CPU, on Linux and macOS. CUDA has not been tested, and no full-length recording has been sorted on the CPU.
- The cause of the 195 false units on the fast-drift simulation has not been investigated.
- In the noisy SpikeForest recording described above, tidesort still finds about three times as many spikes as Kilosort4, also when the noise is low. The cause is not known.
- When most neurons around a channel fire at about 100 Hz at the same time, their spikes raise the measured noise level, and weak spikes can be missed there.
- The code is dense and has few comments.

## Releases

1. Set the version in `pyproject.toml`, describe the changes in `CHANGELOG.md`, and wait for the tests on `main` to pass.
2. Publish a GitHub release whose tag is `v` followed by the version, such as `v0.2.0a1`.

The release starts `.github/workflows/publish.yml`, which runs the tests, builds the package and uploads it to PyPI. PyPI trusts that workflow directly, so no password or token is stored. Tags `v1` and `v1-fast` mark the code behind the published results and are not package versions.
