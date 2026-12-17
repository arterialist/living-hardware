# One movement can change the choice at another joint

A6b · MuJoCo · [Frozen design and biological motivation](https://github.com/arterialist/living-hardware/blob/eda93856c290d2b2dfa9333fabe4a68a28c95899/TWINS.md) · [Earlier attribution test](MIRROR_REPORT.md) · [One-brain rules](https://github.com/arterialist/neuron-model/blob/0993ef3680bef7410d8da47dcdca2f094483bb47/RESEARCH_PROTOCOL.md)

After a short base movement, a PAULA circuit could use its feedback to choose a wrist direction. Exchanging a single feedback event reversed the direction of a later movement under the same preference in **seven cases from four of 128 independent starts**. This met the minimum criterion for a causal pathway. It rarely worked at the first opportunity, and the learned reliability signal failed to improve the overall choice score against a simpler control. The broad transfer claim failed.

Each subject had one 1,031-cell PAULA connectome. The two sensory banks carried signed base and wrist angles from one powered arm and one recording. A recording was made before the subject was born. In two matched worlds, either side could be the powered one. The initial rhythms matched, and the first departure from the recording was identical across worlds. The brain received no camera image or cue about the wiring. The 3D graphics and all of the scores below are observations made afterwards.

## Counting base movements identifies the powered arm

A viewer spotted an apparent rhythm in the excluded pilot. We checked whether simply choosing the arm making more sideways excursions worked on the full panel. Sample the base encoder at 25 Hz. Count each entry into one of the two ranges at or beyond ±73 counts (about 6.42 degrees). A return through the centre and a new excursion in the same direction counts again. Give ties half credit. No motor command or wrist reading enters this observer.

| Time watched | Powered busier | Recording busier | Tied | Half-credit accuracy | Both assignments strictly correct |
|---|---:|---:|---:|---:|---:|
| 10 s | 4 | 0 | 252 | 50.8% | 2/128 |
| 20 s | 42 | 11 | 203 | 56.1% | 20/128 |
| 30 s | 123 | 36 | 97 | 67.0% | 58/128 |
| 40 s | 166 | 33 | 57 | 76.0% | 77/128 |
| 57.6 s | 222 | 17 | 17 | 90.0% | 105/128 |
| 96 s | 253 | 2 | 1 | 99.0% | 125/128 |

This was an exploratory human-inspired check. Each of the two wiring assignments contributes a comparison, and the pair is the statistical unit. The four block accuracies at 96 seconds were 99.2%, 100%, 98.4% and 98.4%. Across the 40 historical settings they averaged 95%. The original alternative of counting reversals between **opposite** excursions scored 63.9% on the fresh panel. Longest alternating sequence, time outside centre, total travel and higher interval regularity scored 37.7%, 98.0%, 98.4% and 18.0%. Those directions are fixed here. Activity is the stronger cue.

The powered subjects made 6,455 late movement starts across the two opposing assignments. Their donors made 2,540. A donor lacked the return path that recruits movement. Matching initial clocks left a large difference in activity after the systems diverged. This makes the human guessing game a poor recognition test. It does not tell us how the circuit reached a decision. The [new optical task](SWITCH.md) uses two powered bodies, an actual reflected image shared by both brains and unannounced cable changes.

## What happened inside a successful pair?

The first fully successful example was birth 8,100,070, the 71st in the frozen order. It was selected for illustration **because it passed**. The wrist was the target joint X, and base movements Y could update reliability for both banks. The same wrist lead moved the powered wrist in opposite directions in the two worlds. Both conflicting predictions were already present before the experiment below.

| Time in the recording | Event |
|---|---|
| 23.232 s | Both brains make the same first departure from the recording, a base movement. |
| 23.460 s | The two worlds give different receptor spikes. |
| 23.812 s | The base prediction is checked against each sensory bank. Only the powered bank confirms it. |
| 23.840 s | The intact circuit reports 6 and 4. In the measuring copies the local reliability estimates first differ between normal and exchanged feedback. |
| 23.848 s | In the measuring copies the report changes from a tie of 5 and 5 cells to 6 and 4, favoring the bank that confirmed the movement. Exchanging only this feedback swaps the two counts. |
| 23.928–23.972 s | The signals for a matching prediction, support and a wrist proposal diverge in that order. |
| 24.580 s | The accepted wrist command changes. |
| 24.584 s | The muscles fire. On the original path both worlds produce the same preferred wrist direction by issuing opposite leads. |

In the first world the wrist reached −146 encoder counts. Substituting the exchanged receipt led to +155. In a physical copy without the responding command it reached +20. In the other world the corresponding values were −155, +147 and −20. The wrist crossed the ±73 threshold only with the command. The preference remained wrist-negative. An acute cut of the return to X removed the supported proposal and decision, while a Y cut, a sham and a late X cut preserved it. All continuations used their own subsequent sensory consequences. The diagnostic instrument adds two ticks to the local update and shortens the outgoing delays by two. The unmodified commands and mechanics match the uninstrumented life.

Birth 8,100,000 had the same assignment, signs and free space. Its first departure was not a new Y movement. The failure remains visible as the second illustration. Across all fresh starts, 65 failed at that first step, 38 lacked prior conflicting X predictions, 21 lacked a qualifying next movement on X, one had other X evidence and one lacked complete causal mediation. Only **two** passed in both worlds, below the required four. Both used a base cue, a wrist response and no posts.

## A gate can change without changing what the arm does

In opposition, 478 eligible base or wrist events had conflicting outcomes. Another 347 confirmed on both sides. Exchanging the two confirmations in those 347 never changed the gate or the motor train. In agreement the corresponding counts were 474 conflicting and 348 matching, again with no effect of exchanging identical confirmations. Every fresh birth supplied events of both types in both scenes. Eligibility used the observed effects of Y and the already asserted prediction. It imposed no successful future X response.

For these local reliability synapses, a confirmed prediction sends a bit y = 1, a miss sends y = 0. The paid normalized state changes by

    v′ = (49 v + 15 y) / 64.

The fifth of eight comparisons opens a pathway when v′ ≥ 9/16. A single confirmation versus a miss can change that decision exactly for 3/7 ≤ v < 36/49. The lower end includes equality. The upper end excludes it. These boundaries follow from the update and the threshold, independently of the data. The [formal analysis](https://github.com/arterialist/neuron-model/blob/0993ef3680bef7410d8da47dcdca2f094483bb47/formal/Paula/Counterfactual.lean) describes conditional statements about this circuit.

How frequently does each step matter? Among those 478 discordant events in opposition, 69 had neither prior in the sensitive interval, 152 had one there and 257 had both. The **409** cases with at least one sensitive bank were exactly the ones whose permission changed on exchange. A later motor command differed within the recorded branch in **248**. The signed score of the next non-pause response changed in **52**, including ten effective reversals. Only **seven** from four births passed the full tests of retained X predictions, unchanged preference, temporal order and projection-specific necessity. There were no discrepancies between the reconstructed fractions and the eight actual comparison bits in these checks.

All seven strict cases began at 79/128 in both banks. This value follows from one confirmed update starting at 1/2. A second hit reaches 5791/8192 and a miss reaches 3871/8192. The resulting reports are 6/8 and 4/8. The same starting pair occurred 194 times. Only 44 of those instances had the required conflicting X predictions already learned. This post hoc pattern suggests a timing problem for local learning. Useful cross-joint transfer needs the window in which a new observation can still change a gate to overlap the window in which the other joint already has informative predictions. The sensitive prior alone was common. There were no strict cases in the 64 fresh settings with posts. The design cannot attribute that difference to contact alone.

## What generalized?

The primary unit is an independent starting phase draw. Four blocks of 32 births covered all 32 physical configurations once each. Means and sample standard deviations below use the 128 birth groups. Each interval is the frozen descriptive percentile interval from 10,000 resamples within assignment. Membership of the interval alone does not determine a pass.

| Registered comparison | Mean | SD | 95% interval |
|---|---:|---:|---:|
| Reliability assignment with half credit for ties | .975978 | .066493 | .966375 to .985099 |
| Signed target effect per query T | .022157 | .006695 | .021138 to .023175 |
| Advantage over opening both gates | .000270 | .006131 | −.000684 to .001217 |
| Both learning pathways, advantage over opening both gates | .000684 | .005765 | −.000191 to .001536 |
| Advantage over a recipient with unrelated rhythms | −.000597 | .009491 | −.002076 to .000923 |
| Grouping interaction D in opposition | .011235 | .003686 | .010667 to .011806 |
| D in agreement | .010223 | .003690 | .009694 to .010776 |
| D in opposition minus D in agreement | .001012 | .002503 | .000644 to .001366 |
| Total effect of exchanging discordant feedback in opposition | .187500 | .473719 | .121094 to .261719 |
| Exchange effect beyond agreement | .203125 | .656396 | .105469 to .304688 |
| Total effect of withholding that feedback | .046875 | .202713 | .019531 to .078125 |

**Assignment passed.** At 119,657 of 125,696 late queries only the correct bank had permission. The wrong bank never had permission alone. Both were accepted at 4,515 queries and neither at 1,524. The four tie-weighted block means were .95677, .98468, .98041 and .98205. The movement count above was an exploratory rule. We did not measure human accuracy.

To put the two on a similar clock we repeated the exploratory entry count at each late query, using only samples available up to that tick. It scored 93.34% with half credit for ties. At the tick of the earlier neural report used for this decision (Q − 17) it scored 93.32%. This visible cue remains strong, although the neural report also succeeds in many cases where activity is misleading. Allowing the observer through Q + 4, it picked the recording at 5,958 queries. In 5,774 of these only the correct bank had neural permission. These are repeated comparisons within the same births.

**Allocation failed.** Over 491 late opportunities in each of the two opposing worlds, T sums the effective preferred movements on X minus their opposites and divides by the full number of opportunities. The recording's mean signed score was zero. Open gates already reached .021886. The paired differences from open were −.001082, zero, +.000859 and +.001305. Giving both joints permission to train the gate also failed the required benefit despite a .99821 assignment score. A recipient with unrelated rhythms averaged .022753.

The physical setup made it particularly easy to retain an accurate prediction. In the restricted opposing lives all 5,247 completed X movements gave the powered bank its expected sign at the check, absent in the quiet control. The action forecast starts at 1/2. One hit raises it to 23/32, above 9/16. Further hits keep it there. By the first late query 432 of the 512 combinations of life and X direction had already received that update. This helps explain the small room for improvement over open gates. The action forecast and the reliability estimate above use different update rates.

**Grouping failed.** The difference of the two interactions was positive in every block. It fell below .002. The agreement interaction was well outside the required ±.002 interval. A shared channel can help associate timing and general reliability even when the two sides initially predict the same direction. The manipulation does not isolate useful grouping of conflicting movements.

The restriction applies to which movement starts the update. A Y movement can still predict an X event on the recording. In the two opposing assignments 97 of 979 updates admitted on the tape side concerned X alone. Nine of those changed immediate permission. The strict single-event comparison requires a Y-only prediction for that particular payment. Earlier history can still reflect both axes. Equal polarity also leaves timing information intact when a recording stops following the subject.

This failure has a concrete explanation in the signed event totals. With normal bank alignment and with both crossings together, opposition scored 2,785 and 2,884, versus 2,814 and 2,894 in agreement. The combined difference is −39. With only the reliability connection crossed, opposition scored −1 versus 302. With only the sensory connection crossed it scored 21 versus 266. Those mismatched controls deteriorated by 548 events combined. The entire interaction difference of (548 − 39) / 502,784 comes from greater impairment of those controls despite slightly worse performance in the aligned conditions.

**Single-event mediation passed.** Each birth contributes the sum of its signed response differences divided by the two assignments, with absent effects kept at zero. The mean benefit of keeping the original receipt instead of exchanging it was .1875 per pair, compared with −.015625 in agreement. The four opposition means were .203125, .203125, .1875 and .15625. Omission differences were .046875, .046875, .0625 and .03125. Four qualifying independent births meet the exact minimum. These are conditional demonstrations of a pathway. The joint criteria for useful transfer and the separate earliest-departure claim failed.

There is an important separation in time. The seven strict results are four independent source movements, with three occurring in both matched worlds. All four preceded the late utility window. A successful early intervention cannot substitute for a later benefit. In the late comparison open gates trailed the restricted model by only 34 net events out of 125,696 queries. The block differences in events were −34, 0, +27 and +41.

## Physical coverage and costs

A target preference was active at 58,898 of 125,696 opposing queries (46.86%). There were 3,190 X starts, 2,977 of which had a target preference. Of these, 2,881 achieved the preferred effect and 96 its opposite. This yields 96.78% preferred among X starts with a target preference, 90.31% among all X starts and 4.89% per target preference opportunity. The calendar score keeps every query. Another 150 starts across these lives were too close to the end for the prescribed calendar and endpoint.

The table reports both direct assignments for each condition. Starts and effective outcomes count the late window. Command dose integrates the absolute command over 96 seconds. Work integrates absolute torque times angular speed on the two driven axes. Both are means per complete physical life. The same 128 births underlie every row.

| Condition | Movement starts | X starts | Preferred X | Opposite X | Command dose (N m s) | Absolute work (J) |
|---|---:|---:|---:|---:|---:|---:|
| Opposing | 6,455 | 3,190 | 2,881 | 96 | 29.736 | 9.556 |
| Agreeing | 6,434 | 3,202 | 2,904 | 90 | 29.560 | 9.496 |
| Both gates open | 6,320 | 3,175 | 2,835 | 84 | 30.870 | 9.874 |
| Both pathways learn | 6,416 | 3,230 | 2,918 | 81 | 30.587 | 9.817 |
| Unrelated phases | 6,351 | 3,246 | 2,935 | 75 | 29.275 | 9.417 |
| Recorded donors | 2,540 | 1,316 | 307 | 307 | 16.713 | 5.240 |

Of the 256 opposing direct lives, 128 had contact. The records include 336,458 substeps with contact in that condition. Peak absolute pan and wrist speeds were 0.681 and 0.692 rad/s. Absolute work ranged from 5.175 to 13.632 J. No active actuator reached its force limit.

**Historical checks.** The 40 settings reuse five familiar phases. The assignment score was .97977, the signed score .02195, the difference from open .00076 and the interaction difference .00067. In opposition there were 151 conflicting and 101 concordant receipts. Two strict events came from the same paired case at phase 23. The four-birth threshold was assessed only on the fresh panel.

## Reproduction and limits

The [arm snapshot](https://github.com/arterialist/living-hardware/tree/eda93856c290d2b2dfa9333fabe4a68a28c95899) and [neuron snapshot](https://github.com/arterialist/neuron-model/tree/0993ef3680bef7410d8da47dcdca2f094483bb47) generated 4,200 lives and a complete repeat. The first pass used 15,214.68 CPU seconds and the repeat 15,184.53. The elapsed interval from first launch to last repeat, measured by the external start and end logs, was 7,243 seconds with overlapping workers. Peak individual resident memory was 641,204,224 and 620,134,400 bytes respectively. All 336 execution receipts matched their inventories. The primary decision file has SHA-256 `0e6d8a807af7411c19245d551644042e3a39742f8f6aba1b5167f811b4f8b8fe`.

First run the [registered commands](TWINS.md#reproduce) using the frozen packages and compiled PAULA kernel. Run the following observer scripts from the same environment and frozen working directory, with `tools` set to the absolute path of the newer arm checkout and `base` set to the run directory. They read the sealed data and write outside the source tree.

```sh
python -B "$tools/scripts/twin_tables.py" "$base/data" "$base/analysis" "$base/tables"
python -B "$tools/scripts/twin_motion.py" "$base/data" "$base/analysis" "$base/motion.json"
python -B "$tools/scripts/mirror_playback.py" "$base/trials.json" --data "$base/data" --analysis "$base/analysis"
cd "$tools/mirror-replay"
npm ci
node verify.js "$base/trials.json"
npm run pack -- "$base/trials.json" "$base/Which-arm.html" "$base/motion.json"
```

The result is evidence of a specific, limited cross-joint pathway. A spontaneous departure supplies evidence, but nothing here establishes that the brain sought that evidence deliberately. A self-directed experiment, vision, body-directed mark use and transfer to a physical robot require separate tests.
