# Moving an indicator takes a burst

**C3 is a MuJoCo calibration.** All electrical activity in this report was prescribed. It establishes conditions for a future neural test of spontaneous movement. It confers no clearance for hardware. The two driven axes have springs and four supported joints. They are far from an unrestricted six-axis arm.

[Registration](FREE_MOVEMENT.md) · [Measurement checks](MECHANICAL_CHECKS.md) · [Physical interface](src/controllable_body.py) · [Recording](scripts/calibrate_armature.py) · [Independent arithmetic](scripts/armature_trace.py)

## A matched impulse can miss the switch

Give the same actuator 120 events at two different spacings, starting from rest. **All 20 consecutive trains** moved the intended indicator beyond its receptor threshold at some point. **None of the 20 spaced trains did.** Both produced detectable joint stretch on every attempt. The spaced inputs reached physical contact in four cases, never reaching the threshold of the load receptor. Five placements by four directions are dependent combinations of the same design. This is a deterministic physical distinction.

Each sample lasts 2 ms. Consecutive inputs cover rows 0–119. Spaced inputs occupy even rows 0–238. The accumulated absolute moment on the driven axis across 600 samples was 0.4416 N·m·s for yaw or 0.6720 N·m·s for wrist, under both schedules to the precision shown. In contrast, net and absolute work depend on movement during application. For a signed moment a at step i the work increment is aᵢ(qᵢ₊₁ − qᵢ). Absolute work sums the magnitudes of these increments by axis. Neither quantity is an electrical energy estimate. The following are observed ranges across all four directions and five placements.

| Input | Any slider | Any pointer | All three at row 179 | Net work, J | Absolute work, J |
|---|---:|---:|---:|---:|---:|
| Single event | 0 | 0 | 0 | .00000149–.00008485 | .00000254–.00008485 |
| Consecutive 120 | 20 | 20 | 13 | .1502–.4017 | .1541–.4088 |
| Spaced 120 | 0 | 0 | 0 | .0492–.1337 | .0508–.1380 |
| Consecutive 180 | 20 | 20 | 20 | .1644–.4787 | .1723–.4942 |
| Omit 60 of 180 | 8 | 4 | 0 | .1156–.2987 | .1266–.3239 |
| Move 60 later | 20 | 20 | 0 | .1606–.4332 | .1746–.4640 |
| Oppose for 60 | 3 | 0 | 0 | .1899–.4893 | .2104–.5308 |

All three means exactly the intended signed stretch, slider and pointer in the same row. Any slider or pointer means a **count threshold** crossing over the observation period. Even the smallest stimulus changed the applied moment. For a single event the area was .00368 or .00560 N·m·s. Raw deflection below threshold is still a physical effect.

## What an efference copy would have to predict

Index 0 is the first electrical event. The standard 180-sample train continues for 360 ms. Its first applied moment is at row 1. The first analog change in measured joint positions relative to silence is at row 2, followed by a change of at least one encoder count at rows 9–12. Latch one further sample for a neuron to receive the measurement. Thus a prediction made on the first spike has to bridge **208–262 ms** to the first suprathreshold pointer input. Its cause is still unfolding over much of that interval.

| Sensor | First analog crossing of nominal threshold | First counted event | Last counted event |
|---|---:|---:|---:|
| Signed stretch | — | 51–74 | 260–325 |
| Slider | 83–109 | 84–109 | 230–252 |
| Pointer | 102–130 | 103–130 | 254–277 |
| Normal load | 76–100 | 76–100 | 216–236 |

The nominal thresholds were 2 mm, .12 rad and .15 N. The count thresholds were 33 joint, 201 slider, 79 pointer and 16 load counts. The sensor data for each placement follow. Each four-entry column is ordered yaw negative, yaw positive, wrist negative, wrist positive. Contact rows include repeated branches, altered cables and the switching experiment. Peak force covers all challenges.

| Placement | First joint match | Last pointer | Load onsets | Contact pairs over time | Peak N | Soft-stop cases |
|---|---|---|---|---:|---:|---:|
| 0 | 113 113 122 110 | 270 270 260 273 | 3 3 5 7 | 21,362 | 10.039 | 0 |
| 1 | 117 105 113 113 | 263 271 261 266 | 3 5 5 6 | 22,056 | 14.796 | 3 |
| 2 | 105 117 125 103 | 271 263 254 272 | 5 3 4 7 | 22,218 | 14.804 | 3 |
| 3 | 121 112 130 109 | 269 275 259 277 | 5 3 6 9 | 20,368 | 11.007 | 1 |
| 4 | 112 121 121 117 | 275 269 264 272 | 3 5 7 9 | 20,327 | 10.494 | 2 |

Every standard direction crossed the three thresholds with a positive load reading at 179 and all sensors were below threshold for rows 550–599. Peak normal force ranged from .779 to 1.301 N in these trains. Rebound took the slider 23–66 µm below its rest position. One movement produced three to nine threshold onsets in load and just one in each of the other modalities. Assigning the same learning credit on every load onset would weight some movements three times as heavily as others.

| Width in events | Any slider /20 | Any simultaneous match /20 | Match at 179 /20 |
|---|---:|---:|---:|
| 1, 4, 8, 16, 32 or 48, each | 0 | 0 | 0 |
| 64 | 1 | 0 | 0 |
| 80 | 14 | 7 | 0 |
| 96 | 20 | 19 | 0 |
| 112 | 20 | 20 | 2 |
| 120 | 20 | 20 | 13 |
| 128 | 20 | 20 | 19 |
| 144, 160, 180, 200, 240 or 300, each | 20 | 20 | 20 |

All width cases cleared by the final 50 samples. These discrete widths bound useful timings on these fixtures. They do not locate a universal minimum.

## Counterfactuals from the same physical state

Before step 75, copy the whole state of each standard attempt. Withhold events 75–134, move them to 180–239, or reverse their sign during those 60 ticks. Every intervention first changed applied moment at 76 and recorded position at 77. The first analog difference in a pointer appeared at steps 79–103. Delaying events preserved total input and moment area but reduced intended angle at step 179 by .4320–.6867 rad. All 20 delayed pointers eventually crossed threshold. An outcome measured too early can make an effective movement look ineffective. Reversing preserved event count alone. Absolute applied moment area was .5408–.8229 N·m·s compared with .6624–1.0080 for uninterrupted drive.

All 20 unchanged early copies and 20 further copies before step 179 reproduced the uninterrupted history. All later copies had an existing contact. Opposed bits on both axes for 60 steps from step 180 caused the same physical history as silence after 180 active steps, including residual actuator current. All 160 signed cable comparisons reproduced their corresponding physical histories. The repeated singleton patterns agreed with the originals.

In the 60 direct changes after 180 events the second direction met all three criteria at 359 in every case, with load present in 54. Six of the 40 transitions between different axes had the second slider active while the old pointer still read high. No such overlap occurred in the 20 reversals on one axis. A change of motor direction does not supply a clean sensory boundary.

## Which signal belongs to the arm?

The wiring experiment had one donor tape and sixteen recipient cases per placement. Switching between live and recorded slider sources left arm, key and contact trajectories unchanged within each recipient condition. With all leads external, all pointers differed from disconnection and the active and quiet recipient had identical pointer trajectories. In each of 40 single-live-lead comparisons only the corresponding pointer changed relative to the fully external case. All switches, including the alternating condition, reproduced the assigned coil signals from one-sample-old measured deflections. The donor was synchronized with the recipient in this test. A genuine test of self-produced effects must break that synchrony and control occupancy.

On the stiff setup each attempt made contact and reached the correct stretch threshold. Three reached the key and load thresholds at row 179. **No pointer crossed threshold at any time.** Peak angles in command order were .1061, .1061, .0049 and .1174 rad, the last close to .12 rad. This omits a thresholded effect while changing the mechanics. It cannot isolate changes in prediction from changes in afference.

## Adverse loads and interpretation

The ordinary 180-event criterion passed on all five placements. No unanticipated collision, arm or indicator joint limit excursion, clipped support, coil clipping or loss of clearance occurred across the recorded trials. The minimum conservative distal clearance bound was 97.61 mm. Maximum arm speed was 1.519 rad/s and peak absolute arm actuator moment was 2.80 N·m. The largest discrepancy in filter activation was 4.45 × 10⁻¹⁶ N·m or less. The maximum motion discrepancy was below 2.23 × 10⁻¹⁶ in SI units. The measured normal force matched the sum over fingertip contacts exactly.

In a descriptive check after recording, none of the 20 diagonal drives had a threshold load at 179. Fourteen subsequently exceeded 5 N, including eight over 10 N. All samples over 5 N fell at rows 232–275, or 104–190 ms after input ended. The peak on the rest of the trial set was 2.647 N. These cutoffs describe this recording. Contact stiffness, geometry and solver resolution can all affect edge loads. Recheck them before extrapolating peak values.

**Nine diagonal challenges crossed the lower soft stop** of a slider at −1 mm, with 250 out-of-range coordinate samples. In bit-mask order they were placement 1 masks 5, 9 and 10, placement 2 masks 6, 9 and 10, placement 3 mask 6, and placement 4 masks 5 and 10. The minimum was −2.6323 mm on placement 2 mask 10. Peak normal force there reached 14.8044 N at row 245, **after electrical release**. Placement 1 mask 9 was the only case with simultaneous contact on different keys, over four samples. Any free-run report must disclose these loads, including rebound, even if the stimulation has already ceased. No result establishes that arbitrary motor sequences stay within the stops.

## Replication

The registration was committed at `4f7607d`. Use study revision `9b3d22192862c78290aeaa8ada062f58048a8105` for the checks, mechanics and driver. Run the table exporter at the report revision after the two simulation passes. Use the locked environment with Python 3.13.12, NumPy 2.4.4 and MuJoCo 4.0.0, on macOS arm64 here. The directory supplied to record must be new.

```sh
python -m scripts.calibrate_armature /path/to/new-c3 record
python -m scripts.calibrate_armature /path/to/new-c3 verify
python -m scripts.armature_tables /path/to/new-c3 /path/to/c3.csv
```

The fresh simulation reproduced all saved fields and summaries for 890 trials, 585,000 steps and six separate 1,000-step settling histories. The 106,561 contact rows are repeated measurements. Record and verification took 16.02 and 11.45 s of wall time, 15.65 and 11.48 s of CPU and 194,740,224 and 193,757,184 bytes peak resident memory. Archive metadata and system timing can vary. The assignment SHA-256 here was `0cfba286955cb5d091d4ea5fe7b266dcd2744f7e294b754d3a5fe055e27f7b3f`. The optional 890-row CSV includes both axis-specific sums and the physical checks. Its local SHA-256 was `7eb437a70ebce5e0444e1ef124da037a0ee9b3dd1df6cbf87769f946870e82fd`. Empty cells denote unavailable or inapplicable measures. Sensor latencies use the zero-based row of the recorded measurement.

The columns `joint_ticks`, `joint_179` and `joint_touch` indicate a unique three-way match over time, at row 179 and with concurrent load respectively. Compare all channels in physical slider order, including each dial after the nominal wire permutation. These are coincidences. Even a donor can produce a coincident effect. An earlier descriptive table used uncorrected index equality in those three columns on 40 affected rows. Correcting the order and two transposed yaw onset counts in the placement table left the study outcomes unchanged.
