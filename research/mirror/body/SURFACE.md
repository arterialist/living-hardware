# Can another motor change what this joint feels?

[Reproduce](../README.md) · [01e comparison](VISIBILITY.md) · [01f protocol](CONTACT.md) · [MuJoCo instrument](contact.py)

**Yes, under some near-surface conditions.** In the 64 ms after new commands stopped, at least one joint showed a resolved dependence on commands to other joints in 88/271 loaded placements. This included 18/111 from intact populations and 70/160 from controls without sensory or lateral inputs. No design met the prespecified coverage criterion. This is a mechanical result. The populations never experienced these walls during development.

## A future target that one motor cannot explain

Start from the same physical state and compare two commands. One replays the original six-servo sequence. The other replays only the target servo's increments and holds the five remaining setpoints fixed. The target's applied position setpoint matches at every substep. The MuJoCo position servo continues to apply torque, which can differ across the two movements. Repeat this comparison for every joint and in free space. A predictor restricted to the starting history and target setpoint sequence must give the same prediction for that joint in the two branches. A future separation in joint angle is physically possible because other motors and the environment can also affect that joint.

The observer used the 40 recordings in 01e and all 12 preselected starts per recording. For each start it placed a single vertical panel 0.5 mm outside the full arm collision geometry on each of four sides, in separate simulation copies. The panel remained stationary during each trial. The distant-panel replay reproduced the original recorded full and quiet trajectories. The setup deliberately samples near a surface. No spontaneous frequency of approaching a wall can be inferred.

Command histories last 160 ms. Final setpoints then remain fixed. A loaded trial exceeds .15 N mean wall-normal force on the full branch over a sliding 20 ms window during the commands. The later test samples positions at 164, 168, …, 224 ms. It requires a difference of at least three measured encoder counts, over two continuous counts and a matched sign for two consecutive samples. The same requirement must also hold after subtracting the free-space difference on that joint. The earliest completed positive pair ends at 168 ms. No free-space comparison passed in either interval.

## All conditions

Each row covers 384 surface placements, comprising 12 starts, four sides and two cables for each of four neural seeds. Entries under seeds are **resolved after the commands / loaded**. The final column excludes placements where the quiet hold also loaded the arm. A quiet hold can still move because the arm has velocity and its servos have targets.

| Recorded population | Loaded | During / loaded | After / loaded | Seed 11 | Seed 23 | Seed 44 | Seed 77 | After, quiet holds excluded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 01a | 40 | 0 / 40 | 0 / 40 | 0 / 4 | 0 / 13 | 0 / 13 | 0 / 10 | 0 / 20 |
| 01b | 46 | 5 / 46 | 11 / 46 | 5 / 12 | 4 / 12 | 1 / 7 | 1 / 15 | 3 / 17 |
| 01c | 25 | 3 / 25 | 7 / 25 | 3 / 10 | 3 / 7 | 0 / 6 | 1 / 2 | 2 / 12 |
| 01b, both cuts | 89 | 16 / 89 | 47 / 89 | 11 / 22 | 15 / 25 | 9 / 19 | 12 / 23 | 12 / 28 |
| 01c, both cuts | 71 | 6 / 71 | 23 / 71 | 3 / 23 | 5 / 14 | 7 / 19 | 8 / 15 | 10 / 28 |
| Total | 271 | 30 / 271 | 88 / 271 | | | | | 27 / 105 |

The fixed screen required at least six loaded comparisons and at least half resolved for **each** seed, including the clean subset. Every loaded comparison was clean by the physical criteria. The strongest pooled result, 47/89, missed the seed 44 criterion at 9/19. Two intact variants had seeds with fewer than six loaded opportunities. On the full grid, 34/1,920 placements resolved during commands and 104/1,920 afterward. Of the 104, 16 lacked qualifying load during the full command. A different branch can hit the panel when the original branch misses.

## What sets the limits?

* **Direction.** The −x placements gave 43/156 later effects among loaded trials, −y gave 45/115. Neither positive side produced a loaded trial. The fixed geometry and available starts strongly constrain the opportunities.
* **Joint.** The 88 resolved placements contained 114 joint results. Base rotation, shoulder pitch, elbow, wrist pitch, wrist roll and jaw accounted for 21, 27, 44, 19, 3 and 0. Intact populations gave 5, 6, 8, 3, 0 and 0. There is no evidence here of general coverage of all six joints. Full-branch contact partners among loaded placements included the fixed jaw in 217, wrist assembly in 31 and moving jaw in 26, with some overlap.
* **Timing.** In 166/271 loaded comparisons even a quiet hold produced load. The original movement still exerted some wall force after 160 ms in 67/88 later positive comparisons. Every resolved joint had some subsequent wall force on at least one branch. This is a post-command observation. It does not show persistence after separation from the surface.
* **Physical flags.** There were 70 branch replays with setpoint clipping across all five placements, all in 01a. No torque saturation, joint range violation or unrelated contact was observed. The peak 20 ms mean wall-normal force on a full branch was 23.96 N. The choice of contact solver, unvalidated mesh, 2 ms substeps and the chosen gap can affect these values. These numbers are simulated observations only. They establish no safe physical limit.

The comparison reveals an observable dependence on the other commands for particular histories. It cannot assign the dependency uniquely to internal arm mechanics or to the panel. The recordings were replayed without live feedback. A later predictive test must separate a previously sensed surface from an unobserved intervention, preserve the unsuccessful cases and score before the future observations arrive.

## Did the effect reach a neural input?

A post hoc replay of the encoder transduction separated an angle measurement from the signals it can produce. On **113/114** resolved joint comparisons, all absolute-position receptor outputs for that joint were identical between branches over the subsequent 16 ticks. In seven of those, the increment receptors also matched throughout that interval. This concerns a single joint’s transducers. Other sensory lines and earlier activity could still distinguish the trajectories.

One example is 01c, seed 11, cable 0, start tick 2125, −x panel, shoulder pitch. The full sequence ended four counts ahead of the shoulder-only control, and that offset persisted at every 4 ms sample from 164 to 224 ms. All the pitch receptor spikes in that interval were identical. The signed sums of **earlier** pitch increments during the command were +5 and +1. The quiet hold also produced load in this placement, so this example cannot establish that the command initiated contact.

In all 114 comparisons, the largest per-tick change on the target axis was one count. Thus for these sequences, the sum of positive low-threshold increment spikes minus negative ones is exactly the encoder displacement since the start. From a shared initial angle in encoder counts, accumulating those increments reconstructs every recorded target sample on both branches. This is an observer calculation with the true channel identity, sign and initial count. It supplies no such information to the graph. It is a concrete reason to test whether neural activity preserves information from the preceding movement. In those seven comparisons, a readout cannot reconstruct both distinct encoder trajectories from identical post-command receptor records of that joint alone. The calculation establishes neither an acquired cable association nor successful integration by PAULA.
