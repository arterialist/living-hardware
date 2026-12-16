# The four-key instrument | What the fingertip can actually measure

This is physical calibration in MuJoCo 4.0.0. Every command here was prescribed. No PAULA choices, general motor skill or clearance to move real hardware follow from these results.

[Apparatus and C1](INSTRUMENT.md) · [C2 plan](CONTACT_TIMING.md) · [mechanics](src/indicator_body.py)

## Endpoints are a demanding test of contact

A signed pair of torque inputs on either yaw or wrist pitch can move the tip against a slider. Its displacement moves a pointer through an interchangeable connection. An active endpoint requires the corresponding joint sign beyond 32 virtual counts, slider displacement above 2 mm, pointer angle above .12 rad and tip compression above .15 N. The gauge measures **normal load in N**. Inferring pressure in Pa would require an area.

Five placements, five possible inputs including silence and all nonempty prefixes through three movements give 775 distinct physical prefixes. Their endpoint criterion passed **774 times**. A second mapping of the pointers gave the same results with identical arm and slider dynamics. It is a paired control on the same histories.

| Transition | Joint criterion | First load above .15 N on the intended key |
|---|---:|---:|
| Rest or quiet to active | 140/140 | 118–182 ms |
| Continue active | 120/120 | 0–2 ms |
| Opposite direction on the same joint | 120/120 | 192–248 ms |
| Change driven joint | 239/240 | 100–202 ms |
| Active to quiet | 120/120 | Old contact only |
| Rest or quiet to quiet | 35/35 | None |

Use partner-resolved contact rows to measure onset. The first load in the generic onset column can belong to the previous key. All 360 changes carry an earlier activation and a later one in the same 360 ms interval. No two contacts were simultaneous. In 68 changes a new key was already displaced while the previous indicator remained above threshold. A learner binding every key to every indicator throughout a movement could therefore reinforce a false relation. Even a genuine contact can vanish and reappear within one actuation. Consecutive sensor crossings are not independent initiations.

The stiff control failed the full criterion on all four drives. All touched a key, but none moved a pointer far enough. The maximum normal force in the main experiment, 5.58478 N, occurred on the edge of key 3 during sequence 313 at fixture 3. The axial component was only 2.60849 N. The largest face-only normal force was 1.61062 N. No unintended contacts or sensor clipping were observed. This is a separate event from the missed endpoint.

## A single terminal sample is unreliable

In the failed 012 sequence at fixture 3, the final key displacement was 9.944 mm and the pointer rotated .4721 rad. At 356 ms the tip was loaded at .724 N, at 358 ms it read zero. Retain the failed endpoint. [C2](scripts/indicator_resolution.py) varied the integration step on those same histories after C1 identified this example. The first row reproduced C1 bit for bit. The first two counts below include both missing load during an active request and nonzero load after a quiet request. Only the tip load decision is assessed here. Every error was a missed active load.

| Step | Errors at 358 ms | Errors at last sample | Errors using final 20 ms mean | 012 at 358 ms, N | 313 peak, N | Mean impulse, N·s |
|---|---:|---:|---:|---:|---:|---:|
| 2 ms | 1 | 1 | 0 | 0 | 5.585 | .178321 |
| 1 ms | 1 | 2 | 0 | .7255 | 5.225 | .178158 |
| .5 ms | 1 | 3 | 0 | .7285 | 5.206 | .178071 |
| .25 ms | 4 | 0 | 0 | .7270 | 5.117 | .178023 |

Each row covers 775 endpoints. The final 100 ms mean also separated all active and silent requests. With successive refinements the mean absolute change in interval impulse fell from .000306 to .000165 to .000082 N·s. Individual force traces did not converge comparably. At the finest comparison their maximum matched-time difference still reached 1.435 N. Sampling phase matters. As an additional exploratory check, the final ten samples on a common 2 ms grid included at least nine readings of 16 centinewtons or more for every active command and none for quiet commands. Every active-to-quiet release also contained an earlier window that met that occupancy criterion. This is distinct from integrated force. Timing relative to action matters even if a neural reader can count occupied samples perfectly. An integrated-load observer can be informative, but passing its answer into a brain would bypass the proposed test of neural temporal processing.

## What a passive intervention can control

Across all 24 permutations of the key-to-indicator wires in each of five placements, external taps produced the designated measured slider and pointer signals without arm contact. Open-clutch arm histories were identical to silence at the joints and tip. Some angles drift during settling. The final two sensor samples per condition matched all quantized sham channels. There can still be a sub-count mechanical tail. Across all 480 fresh, single-command branches the joint criterion passed, as on 20 silent-control branches. Changing the pointer wiring had no detectable mechanical effect on the arm or keys. This tests physical opportunity. Net motor work varied substantially between yaw and wrist, about .17–.20 versus .45–.51 J in the first active interval. Later action comparisons must retain the imbalance and match the initial conditions.

The passive calibration used nonzero electrical requests with the clutch open and compared them to zero torque from silent commands. Neither is an executed action. The generic endpoint flag for a disconnected request is irrelevant to the separate passive criterion. Later neural comparisons need matched disconnection and explicit treatment of efference during the gap. Diagonal commands remain outside this calibration.

## Verification and reproduction

C1 retains 646,800 substeps and 208,730 contact rows, including the deliberately stiff control, shams, branch copies, settling and passive exposures. Independent checks recovered normal loads from geometry and world forces and verified slider and pointer force balances at every substep. Pointer motor columns store input before the .7 N·m/m transmission. C1 and C2 each reproduced their complete recorded arrays and hashes on the second pass.

Run with the 59ce79c checkout, MuJoCo 4.0.0 and the original NumPy build to check the original manifest. C2 requires the C1 SHA-256 `b4d4d4292edaf1c9dc55c1cb9c27098a3b76f1767fe2b501adc397d7f15b2f1b`. The exact digest includes environment and source identity. Independent replications on another host must cite their own C1 digest and audit that change before using the C2 checker.

```sh
dir=$(mktemp -d)
python scripts/calibrate_indicator.py "$dir/C1"
python scripts/calibrate_indicator.py "$dir/C1" --verify
mkdir "$dir/C2"
for n in 0 1 2 3 4
do
  python scripts/indicator_resolution.py "$dir/C2" "$dir/C1" "$n"
  python scripts/indicator_resolution.py "$dir/C2" "$dir/C1" "$n" --verify
done
```
