# A3b · An arm can keep an effect and change the movement that produces it

**MuJoCo simulation only.** The arm selected one of four pointer movements, learned how to produce it and kept selecting it during 10.8 seconds of disconnection. An external force pressed the keys during that interval. After three demonstrations of each connection, the arm hit the right key on the **first** reconnected action in all 1,800 tests, including all 1,350 for which the required key differed from the one needed under the original wiring. With no demonstration, it succeeded 450 times, all on assignments that preserved the key.

Two results limit the interpretation. A shorter associative observer attained the same ceiling after **one** demonstration per key. And without sensory adaptation the agent could score almost as well during ordinary activity while leaving part of its motor repertoire untried. The evidence supports flexible use of learned relationships in a small, structured apparatus. It cannot establish an advantage for three links, acquisition of the strategy of composition, inference of self-causation, planning over several movements, independent valuation of outcomes or an unrestricted body model.

[Registered study](TRANSFER_STUDY.md) · [apparatus and biological motivation](INSTRUMENT.md) · [contact calibration](CONTACT_REPORT.md) · [anatomy and prior evidence](INDICATOR_CIRCUIT.md) · [proof obligations](https://github.com/arterialist/neuron-model/blob/f072a22/formal/Paula/Instrument.lean)

## What the arm learned

There are two signed torque axes, four spring-loaded keys, four moving indicators and a simulated load transducer on a stylus attached to the jaw. Fixed supports constrain the remaining four joints. A 380-cell PAULA network with a single rhythm receives quantized measurements and one birth event. A choice neuron for each pointer competes under recurrent excitation, activity from pacemakers and an adapting threshold. Repeated experience of that pointer with a compressed tip can make it less likely to win. Preference means the winning spike. The recurrence, adaptation rule, exploration and anatomical ordering of the pathways are innate.

Which motor produces which joint motion, which motion produces which key movement, and which key moves which indicator are acquired during activity. Each candidate pair has its own plastic contact. On a loaded action the efference copy can teach the first map and measured stretch the second. The third can learn from passive observations of keys and pointers. At readout the selected pointer activates paths back through these relationships to the motors. The program runs physics and the neural clock, converts sensors, records outputs and delivers motor current. It never chooses a goal or searches these paths.

There were **five independent births**. Each was tested with five mechanical setups and different assigned leads. Interventions forked each intact life at prespecified decisions 64, 151 and 238. Each fork included every one of the 24 transducer permutations, at doses of zero through three demonstrations per key. The 75 starting states, 7,200 commitments, 36,000 fixed-command physical twins and all later decisions are paired measurements within births. The registered rules required each birth to pass. No binomial error bar treating the commitments as independent would be justified.

## The first movement after passive observation

Each block contains four key presses, separated by relaxation. Each branch lasts 30 intervals with the clutch open, including three quiet intervals at either end and enough quiet time before the demonstrations to match duration. Score +1 for a fresh activation of the preferred pointer, −1/3 for another unique outcome and zero for a missing act. For an available, fixed active key the balanced average is zero. The changed-key subset by itself has a different null. All estimates below use the original, pre-disconnection preference unless specified.

| Birth | 0 blocks | 1 | 2 | 3 | Changed key, 3 | Recurrent input removed, 3 | Changed preference, anchors |
|---|---:|---:|---:|---:|---:|---:|---:|
| 11 | 90 | 90 | 216 | 360 | 270 | 72 | 12 |
| 23 | 90 | 90 | 216 | 360 | 270 | 144 | 9 |
| 44 | 90 | 90 | 216 | 360 | 270 | 96 | 11 |
| 77 | 90 | 90 | 174 | 360 | 270 | 144 | 9 |
| 101 | 90 | 90 | 234 | 360 | 270 | 72 | 12 |
| Opportunities per birth | 360 | 360 | 360 | 360 | 270 | 360 | 15 |

The hit fractions averaged 25%, 25%, 58.67% and 100%. The mean scores were 0, 0, .4489 and 1. Only dose two varied across births, from 48.33% to 65% hits and from .3111 to .5333 in score. The 450 assignments retaining the required key all succeeded at every dose. The other 1,350 yielded 0, 0, 606 and 1,350 hits. At dose three all 1,350 tests in which the last demonstrated pointer differed from the preferred pointer also succeeded. The last tap and subsequent delivered histories matched exactly inside each six-assignment group.

### Why exactly three?

All three binary maps were already correct at every anchor and the key-to-pointer weights were saturated. Each demonstrated reversal takes a quarter off the old association and adds a quarter to the new one. The firing threshold includes equality at one half. After one demonstration only the old route conducts. At two, **both conduct** for every changed key. At three, only the new route conducts. All 1,800 full-dose reads contained the correct 12 positive and 36 negative assignments.

In a post hoc reconstruction of the 7,200 commands, each active route adds 32 to its candidate motor, exceeding the entire range of pacemaker input (0 to 31). No sampled load drives the rest bias here. When both routes conduct, the larger pacemaker drive wins. Equal drive favors the larger motor index. This rule predicted all 7,200 recorded choices, including 12 exact ties in changed-key assignments. The intermediate hit rate measures competition between two available routes. Inferring that a new association was absent on a wrong action would be incorrect.

### What was causally necessary?

| At three demonstrations per key | Hits | Wrong effect | No qualifying act | Mean score |
|---|---:|---:|---:|---:|
| Intact | 1,800 | 0 | 0 | 1 |
| Block new key-to-pointer writes | 450 | 1,350 | 0 | 0 |
| Delay pointer inputs by one interval | 420 | 1,260 | 120 | 0 |
| Cut any of the three serial read paths | 420 | 1,260 | 120 | 0 |
| Remove recurrent preference input | 528 | 1,272 | 0 | .0578 |
| Fixed donor history | 450 | 1,350 | 0 | 0 |
| Conflicting display, scored on hidden wiring | 0 | 1,800 | 0 | −.3333 |
| Same conflict, scored on displayed wiring | 1,800 | 0 | 0 | 1 |
| Repeat the anchor command | 360 | 1,080 | 360 | 0 |
| Last tapped key | 450 | 1,350 | 0 | 0 |
| Direct motor-to-pointer observer | 450 | 1,350 | 0 | 0 |
| Latest associations through key only | 1,800 | 0 | 0 | 1 |
| Latest associations through stretch and key | 1,800 | 0 | 0 | 1 |

The displayed wiring was a permutation of the same balanced tests. Its success supplies a leakage check, no new replication. Every constant active motor yielded six hits per 24 tests, silence zero acts. The score was zero at every anchor for each constant, the fixed donor and dose zero. Repetition preserves the 15 silent anchor commands. Both observers with separate relationships already got 1,800 hits after a single block, with the same sensory events and access to the arm's initial preference. Thus the new effect association and the serial return are causal in this circuit. The privilege of a three-link model and a claim of efficient acquisition both fail their comparisons.

The read cuts left the evidence and preference unchanged. Final route support disappeared 1,800 times and the command changed 1,380 times (270, 270, 300, 270 and 270 by birth). In the other 420 the pacemakers chose the same output. The one-interval pointer delay eliminated all above-threshold key-to-pointer links in the 1,800 terminal tests and produced the same commands as removing the return. Each efference-to-stretch, stretch-to-key and combined motor write cut preserved the recorded spikes, addressed traces, weights and first commands. At dose three there were 53,640 attempted efference spikes, no sampled stretch or touch gates, zero body and contact cue releases and 21,600 key cue releases in 54,000 disconnected intervals. Severing the efference contact still removes a subthreshold current. The isolated cuts do not establish equality of every membrane potential.

### Which effect was pursued?

The pre-disconnection preference persisted in all 75 intact starting states, without a change in the 216,000 passive intervals. Cutting its recurrence at the last decision changed the choice at 53 of 75 starts. On all 1,272 associated opportunities the physical effect changed too and matched the new preference. Cutting the recurrence throughout disconnection gave exactly the same final preferences and commands. This intervention tests maintenance and expression together. It cannot localize a memory maintenance mechanism.

The seven subsequent reconnected opportunities kept the body's own feedback. Correct contacts for the **current** preference over the eight actions numbered 1,800, 1,410, 1,620, 1,470, 1,526, 1,500, 1,320 and 1,350 out of 1,800 each. The other opportunities were silent. Hits on the **initial** preference were 1,800, 1,410, 1,620, 1,470, 816, 426, 90 and 0. Rescoring against the choice recorded at reconnection gave the same series as scoring against the initial choice. Neither rescoring altered the live circuit. A successful first decision can precede rapid preference changes.

## Ordinary behavior and the cost of a narrow score

Each life used 256 action opportunities. Each brain received one birth input except the zero-spike control, which received none. An additional read at 256 was recorded without execution. Early is decisions 0–63, late is 64–255. The table gives preferred-effect hits per 320 early and 960 late opportunities, then late counts.

| Birth | Early | Late | Rest | Fresh | Held | Changed key | Unclassified contact | Preference switches |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 232 | 810 | 150 | 150 | 467 | 189 | 4 | 234 |
| 23 | 226 | 797 | 163 | 160 | 459 | 176 | 2 | 230 |
| 44 | 201 | 800 | 160 | 157 | 460 | 181 | 2 | 229 |
| 77 | 225 | 804 | 156 | 156 | 469 | 175 | 4 | 226 |
| 101 | 215 | 800 | 160 | 162 | 461 | 176 | 1 | 219 |

All 25 intact lives showed every pointer preference and activated every key. There were 41–51 late preference switches per life. Motor exposures over the late period were 1,050, 987, 959 and 1,015, with 789 silent opportunities. All 4,011 active commands qualified and hit the preferred pointer. Only 785 were demonstrably fresh from rest. There were 2,316 maintained contacts, 897 changes from a different loaded key and 13 other qualified contacts. The score was 83.56% overall, 83.02–84.38% by birth. No sign or key error occurred in the 6,400 free intact opportunities including silence as its own response.

The early hit count was 1,099/1,600. A diagnostic split by acquisition time shows why. In every intact life the first exact three-map read followed the first use of the last untried motor, median decision 18, range 10–45. Before these reads the agent took 363 active actions in 557 opportunities and hit 235 times. All 128 wrong active actions occurred here. Subsequently 4,875 of 5,843 opportunities were active and every one succeeded. A fresh association begins at one quarter so one positive observation can recruit its route. Saturated old associations are much harder to replace.

### What the controls ruled out

| Anatomy throughout life | Early hits / 1,600 | Late hits / 4,800 | Late hits by birth in order | Late silent | Late fresh acts |
|---|---:|---:|---|---:|---:|
| Intact | 1,099 | 4,011 | 810, 797, 800, 804, 800 | 789 | 785 |
| Frozen | 196 | 613 | 116, 113, 113, 132, 139 | 2,415 | 1,920 |
| No learned return | 196 | 613 | 116, 113, 113, 132, 139 | 2,415 | 1,920 |
| Rotate body return | 33 | 0 | 0 in each | 798 | 791 |
| Rotate contact return | 33 | 0 | 0 in each | 758 | 756 |
| Rotate effect return | 17 | 0 | 0 in each | 772 | 770 |
| No load | 323 | 978 | 193, 181, 190, 204, 210 | 970 | 755 |
| Single bin | 1,103 | 4,023 | 808, 798, 792, 818, 807 | 777 | 775 |
| Earlier window | 1,116 | 4,080 | 828, 812, 808, 821, 811 | 720 | 719 |
| Stretch instead of load | 1,099 | 4,011 | 810, 797, 800, 804, 800 | 789 | 785 |
| No recurrence of preference | 1,068 | 3,985 | 807, 783, 789, 803, 803 | 802 | 797 |
| No adaptation | 1,230 | 4,005 | 812, 796, 792, 792, 813 | 795 | 787 |
| No rest bias | 1,422 | 4,800 | 960 in each | 0 | 0 |
| No motor output, no motor jitter, or no spikes (each) | 0 | 0 | 0 in each | 4,800 | 0 |

Suppressing motor jitter prevented initiation. Frozen plasticity and blocking learned return gave identical physical trajectories, even though the second circuit could acquire complete assignments. All five births passed autonomous use and retained all three maps at the terminal read. The three rotations preserved strong movement and abolished late hits. But the touch-specificity test failed in **every birth**. Using sampled stretch instead reproduced the entire intact raster and physical trajectory in every setup. The earlier window and single-bin alternatives also produced higher pooled scores. The no-load condition changes credit, adaptation and rest bias together.

**Different behaviors can earn the same score.** Removing adaptation abolished all 1,138 late preference switches. Each of the 25 lives maintained a single late preference and hit only one key in that period. In a post hoc coverage check, all four motor outputs occurred at least once over the lifetime in only 7 of these 25 lives (1, 2, 2, 1 and 1 by birth). Exactly those seven completed all maps. This result links coverage to adaptation in the present anatomy. Removing the preference recurrence produced 3,740 switches. Removing the rest bias gave a perfect late score but no fresh contacts from rest. A hit rate alone does not measure exploration, action renewal or usefulness of the pauses. The intact agent has no advantage on that rate over the continuously active variant.

## Physical observations and scope

Every active twin made a fresh strike on its expected key and pointer. All 7,200 zero-current twins stayed clear throughout. Every live first action matched its fixed-command twin. First positive load for the chosen movements occurred at substeps 58–91 of 180. Each interval lasted 360 ms, with 2 ms physics steps. In the disconnected period, 62 of 75 starts still showed transient load during relaxation (up to 1.09424 N). No H event was sampled and the final interval was unloaded. The six quantized arm channels and the tip-load counts matched across all doses and assignments. No switch signal entered the brain.

There were no reported travel-range violations or simultaneous multi-partner events. Peak tip force reached 4.90856 N in intact free motion (11, setup 3, decision 35) and 5.92132 N across variants (77, setup 3, no load sensor, decision 246). All 18 free opportunities above 5 N were in setup 3, eleven without recurrence, five without load and two without rest bias. These are simulated contact readings with the [known timestep sensitivity](CONTACT_REPORT.md). This apparatus supplies calibrated virtual channels and external mechanics. The experiment grants no physical clearance.

## Reproduction and checks

The protocol was fixed at 68a5a09 and the acquisition, controls and scoring at 5cfb56e, alongside [neuron-model f072a22](https://github.com/arterialist/neuron-model/tree/f072a22). Use the arm checkout containing this report for the entire command block and the specified core revision in sibling directories named paula-so100 and neuron-model. This report revision adds only the writeup and a table reader to the acquisition revision. Use a locally built PAULA Rust extension. The [additional table reader](scripts/transfer_tables.py) is from the report revision. It is outside the scoring inventory. It needs the original acquisition sources on the import path. The study used Python 3.13.12, NumPy 2.4.4 and MuJoCo 4.0.0 on arm64 macOS. From the arm repository with that environment active, the serial equivalent is

```sh
set -eu
export PYTHONPATH="$PWD:$PWD/../neuron-model"
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
out=$(mktemp -d)
python -m scripts.indicator_study "$out/data" freeze > "$out/order"
while read -r seed fixture
do
    python -m scripts.indicator_study "$out/data" record "$seed" "$fixture"
    python -m scripts.indicator_study "$out/data" verify "$seed" "$fixture"
done < "$out/order"
python -m scripts.indicator_score "$out/data"
python -m scripts.indicator_score "$out/data" --verify
cmp "$out/data/report.json" "$out/data/check.json"
python scripts/transfer_tables.py "$out/data" "$out/tables"
```

The pre-enrollment branch and corruption tests used excluded engineering histories. Each enrolled state was copied before the pending command reached the actuator. A control copy replayed the entire untouched continuation first. Complete input counts, packed spike rasters, quarter-grid weights, readiness values, selected graded port traces, timing and contact witnesses are stored or reconstructed with checked interval hashes. Larger physical and neural histories require deterministic replay. The minimum readiness distance from threshold was 4.4411 × 10⁻⁶, outside the 10⁻¹¹ reference-review band. The full acquisition and replay took 853 s with four workers, 3,044.25 summed worker CPU seconds and peak single-worker RSS of 510,115,840 bytes. Two score passes took 27 s.

Coincident assignments were retained. Among 25 lives the key and pointer lead lists agreed three times. Neither agreed with the starting transducer permutation. Among the 75 anchors the tap list matched the key, pointer and transducer lists 2, 5 and 4 times. The corresponding donor counts were 3, 3 and 0. Four tap lists matched the donor permutation. Each full panel includes one unchanged transducer permutation.

The twelve CSV tables have 118,600 data rows including every free opportunity, each first decision, aligned comparison counts, all 75 anchors and both timing receipts per setup. Movement 4 denotes silence. Negative sensor IDs denote absence of a unique qualifying channel. In the actions table, map flags are complete reads before the named action. The physical fields describe what followed it. The choice table includes a post hoc prediction from saturated routes and actual pacemaker spikes. The replay table contains motor indices, while the control and curve tables score physical outcomes. Mean score uses the integer numerator divided by three times the opportunity count. Empty conditional denominators have no mean.

Two independent reviews of the complete panel verified the 475 archive hashes, 80 anatomical records, 50 linked receipts and all decisions. Both scoring passes returned SHA-256 `2faa12411b3d348e1b9b52fa8e1aacd3f2a437f543b211b928ce82d99316f251`. The freeze was `d443b0929fdd421243cc77a51e1272e873185e17d401d49a0b7739ee365761b6`. New builds, timings and environments receive their own digests. Compare the scientific fields separately.
