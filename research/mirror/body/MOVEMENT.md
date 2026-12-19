# Neural variability can disappear at the servo

[Reproduce](../README.md) · [01a](EXPOSURE.md) · [01b](BURSTS.md) · [01c](BALANCE.md) · [01d optics](VISIBILITY.md)

**None of the three intact populations qualified across all eight simulated runs.** In the first population, all six command dimensions were represented in the activity, but the arm almost entirely drifted. Bursts reached the joints. Independent cells with the sensory pathway disconnected could do that too. Adding slower rate regulation reduced drift and also narrowed the range of poses. These are exploratory measurements with disabled synaptic learning. No body model is demonstrated.

## What came from the brain?

The [population builder](population.py) takes a seed and an experiment variant. It receives no mesh, servo table, joint order, calibration, actuator count or pairing of motor and sensory wires. Each draw places 384 heterogeneous cells at random locations in a three-dimensional volume. There are 308 excitatory and 76 inhibitory cells. Each receives 24 nearby and eight more distant inputs with distance-dependent delays. Six randomly sampled afferent fibers also reach each cell. A random sample of 96 excitatory cells forms the output. The graph, including cell order, contacts, initial weights, coordinates and terminal assignment, was identical across each pair of cable assignments. This tests independence from wiring within a given connector design. It does not establish generalization to another morphology.

The [adapter](exposure.py) supplies a constant tonic input and 96 shuffled sensory fibers. The 96 motor terminals have a separate permutation. At each 4 ms tick the graph receives the current quantized encoders and their one-step changes through fixed threshold receptors. Every motor discharge contributes one count in its wired direction to a position setpoint, eight cells per direction per servo. The adapter enforces control limits and advances two native 2 ms MuJoCo substeps. This interface supplies the number of channels, their scale, opponent signs and the mechanics. The brain receives no labels or score. There is no camera in this loop.

* **01a** uses heterogeneous integration, tonic drive, signed lateral recurrence and local activity-dependent suppression. In the protocol, “release 3.2” denotes the M0 modulatory input. Electrical release at that contact is zero.
* **01b** adds excitatory self-contacts to excitatory cells and changes tonic drive and the fast adaptation time course. The comparison to 01a bundles all three changes. Cuts within 01b isolate particular pathways.
* **01c** adds a slower threshold adjustment to every cell. Each receives the same tonic reference and its own discharge history. A rate reference is an innate prior. It has no access to a motor's polarity or the resulting movement.

The four development seeds were 11, 23, 44 and 77. Each pair of cables shared a start. The cohorts are paired, with 12 seconds per run and no resets. Eight runs yield 48 joint histories per condition. Joints and ticks are repeated measures. No confirmatory cohort was used.

## What actually moved?

| Intact comparison | 01a | 01b | 01c |
|---|---:|---:|---:|
| Original command and travel criteria, runs / 8 | 4 | 7 | 2 |
| Original plus repeated and late excursions, runs / 8 | 0 | 2 | 1 |
| Both directions in any 64 ms windows, rounded ±2, joints / 48 | 0 | 44 | 48 |
| Same rolling test with continuous positions, ±2 | 0 | 37 | 46 |
| Same rolling test with rounded positions, ±4 | 0 | 25 | 32 |
| Repeated and late excursions, rounded ±2, joints / 48 | 0 | 35 | 44 |
| Same repeated test with continuous positions, ±2 | 0 | 24 | 34 |
| Same repeated test with rounded positions, ±4 | 0 | 5 | 8 |
| Range in counts, min / median / max | 10 / 188.5 / 686 | 14 / 94 / 340 | 10 / 26.5 / 97 |
| Median absolute displacement divided by range | 1.000 | .988 | .799 |
| Median within-run SD of terminal spike counts | 77.53 | 33.58 | 9.38 |
| Varying position lines / 576 | 50 | 30 | 6 |
| Varying low / high increment lines, each / 96 | 62 / 0 | 96 / 0 | 96 / 0 |

The original test includes signed net motor events, travel of at least 16 counts per axis, a six-dimensional command distribution, clipping and torque limits and a response to cutting sensory input. Mean centering removes the constant component of commands. It does not remove slow changes in that mean. The later test also requires at least three nonoverlapping 64 ms windows of measured movement by two counts in **each** direction on **each** axis, and at least one per direction on a separate 64 ms grid starting at six seconds. This criterion was added after 01a and applied retrospectively to it. The rolling test needs just one window per sign at any time. Using continuous positions or four counts tests sensitivity to quantization.

| Seed / cable | 01a | 01b | 01c | 01b → 01c median displacement / range |
|---|---:|---:|---:|---:|
| 11 / 0 | 0 · 56 | 4 · 48 | 6 · 23 | 1.000 → .947 |
| 11 / 1 | 0 · 48 | 4 · 71 | 5 · 12 | .995 → .676 |
| 23 / 0 | 0 · 56 | 5 · 20 | 5 · 12 | .925 → .539 |
| 23 / 1 | 0 · 10 | 6 · 16 | 5 · 11 | .972 → .854 |
| 44 / 0 | 0 · 66 | 4 · 34 | 6 · 10 | .988 → .867 |
| 44 / 1 | 0 · 15 | 3 · 14 | 6 · 11 | .894 → .681 |
| 77 / 0 | 0 · 54 | 6 · 42 | 5 · 17 | .983 → .825 |
| 77 / 1 | 0 · 119 | 3 · 43 | 6 · 15 | 1.000 → .897 |

Each entry gives **joints meeting the repeated criterion · minimum range across the six joints**. The last column uses unrounded values for comparisons. Two intact 01a runs clipped setpoints on 7.63% and 2.73% of ticks. None of the intact 01b or 01c runs clipped. Across intact runs there were no torque saturation, contact or joint-limit events. The smallest applied singular-value ratios were .589, .231 and .276. The largest absolute autocorrelation per joint over lags from 8 ms to one second ranged from .066–.131, .179–.493 and .150–.368 respectively.

## What survived disconnection?

| Intervention | 01b · repeated joints / 48 | 01b · physical runs / 8 | 01c · repeated joints / 48 | 01c · physical runs / 8 |
|---|---:|---:|---:|---:|
| Intact | 35 | 2 | 44 | 1 |
| No sensory contacts | 36 | 1 | 46 | 3 |
| No lateral contacts | 48 | 8 | 48 | 6 |
| Neither sensory nor lateral contacts | 48 | 8 | 48 | 3 |
| No excitatory self-contact | 0 | 0 | 0 | 0 |
| No fast adaptation | 0 | 0 | 48 | 8 |
| No slow rate reference | — | — | 35 | 2 |
| Motor commands silenced | 0 | 0 | 0 | 0 |

The physical column applies the command, applied movement and safety thresholds without requiring a change after sensory disconnection. A circuit without sensory connections cannot demonstrate sensory use. The joint cut in 01b was an additional control declared with 01c. It retains the tonic drive, self-contacts and intrinsic adaptation. Independent oscillators suffice to pass this movement screen. The 01b lateral cut also changed its motor pattern when sensory input was removed, on 2,855–2,906 of 3,000 ticks per run. Neither finding establishes that sensory input was useful. Silenced controls moved at most one encoder count. Removing fast suppression in 01b produced 324 contact ticks and 825 ticks outside a joint range summed over runs, so its failure also involves altered mechanics.

The slow regulation reduced both terminal-count variability and the median displacement-to-range ratio in **all eight** comparisons with 01b. Its pooled median ratio still exceeded the .5 margin. Lower rate variation can come at the expense of useful sensory variation. In 01c only 0, 2, 0, 1, 1, 1, 0 and 1 of 72 absolute position fibers changed value within the eight respective runs. The 12 lower-threshold increment lines varied in every run. The upper-threshold lines never varied. A constant position code may distinguish different initial postures and incremental events still carry movement history. No impossibility of learning follows.

## Reproduction and limitations

All records include tick-by-tick receptor currents, packed spikes, motor outputs, commanded and actual trajectories, physical flags and sampled graded states. Recorded-input replay and midpoint neural forks reproduced spikes and sampled state exactly. Cutting the two slow contacts in 01c reproduced 01b discharges and physics exactly. Its recorded learning window differed because the two disabled ports still count toward the upper bound on t_ref. With η = 0 this has no effect on firing. Future comparisons with active plasticity must match the allocated port counts.

An initial verification of the M1 modulator recurrence failed because the observer used double precision for the reference amplitude. The stream stores that amplitude in float32 before accumulating it in float64. Using the delivered amplitude reproduced the traces within 1e−14 without changing the circuit. These checks concern fidelity. The [following study](VISIBILITY.md) measures which recorded movements actually supplied discriminable visual evidence.
