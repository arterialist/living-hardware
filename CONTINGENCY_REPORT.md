# A3a · A learned motor map can survive loss of its behavioral effect

**Simulation only.** One spiking PAULA network learned which of six motor lines moved each simulated SO-ARM100 joint and in which direction. The circuit could still acquire this information when the projection back to the motor population was disconnected. Then only 35.26% of late intended joint events occurred. Intact agents achieved 98.61%. Here an intention is the sign or silence selected in advance by a neural competition. The preference for particular patterns of self-motion is innate.

A stricter question is what the simulated agents know about their own dynamics. The task makes coarse sign predictable almost mechanically. The network overpredicted effects on other joints, recovered slowly when wiring changed and lost to a matched exponential estimate on fine movement. A rule that continued the preceding direction reproduced almost every late decision attributed to predicted speed.

## Design and scope

[Registration and engineering checks](CONTINGENCY_STUDY.md) · [Acquisition source at aa299c8](https://github.com/arterialist/living-hardware/tree/aa299c8ff66bb5129d45fa3de6a0440749f542ff) · [Core at a510c37](https://github.com/arterialist/neuron-model/tree/a510c37fd004f9d5d77ac0255682900cc6520b4b)

Five neural seeds crossed four initial postures and wiring families, seven regimes and 17 circuit conditions. All 2,380 lives ran for 960 decisions plus the final sensory return. Each was verified by exact replay including probes. There are 13,949 cells and 45,957–46,147 contacts in the intact graph, with 24 neural ticks per 160 ms and 80 MuJoCo substeps. The only changing sensory inputs come from quantized joint positions and their increments. The apparatus supplies no wiring, change marker, target or reward.

Each 320-decision epoch has an early and a late window of 80. In each family the initial epoch is shared across regimes. The middle epoch of the third-map condition duplicates that of the mixed condition. Count these only once, leaving 14 epoch histories per family and 89,600 decisions per arm condition. The five seeds share mechanics and the six simultaneous commands are interdependent. Counts are repeated measures. The following ranges describe variation across the specified seeds and matched physical families.

## Acquisition, use and the cost of replacing a map

The readout finds the unique strongest signed contrast independently for each motor. A tie or absent signal fails. The motor competition itself receives local spikes only. A correct assignment is distinct from realizing the intended motion, which requires the measured encoder change to cross eight counts in the intended direction or be quiet when intended.

| Neural seed | Late events matched / 26,880 | Lowest late agreement across 21 regime epochs | Family range of late matches / 6,720 | Target matches after cut / 112 | Median recovery, PAULA / last 16 |
|---|---:|---:|---:|---:|---:|
| 11 | 26,466 | .9807 | 6,611–6,627 | 43 | 112.5 / 48 |
| 23 | 26,519 | .9818 | 6,624–6,633 | 62 | 109 / 50 |
| 44 | 26,464 | .9766 | 6,578–6,633 | 21 | 117 / 46.5 |
| 77 | 26,432 | .9781 | 6,590–6,625 | 57 | 107 / 48 |
| 101 | 26,649 | .9859 | 6,656–6,670 | 33 | 102 / 48 |

All 134,400 late assignments were correct. So were all 134,400 in the separate full-life no-return control, which had its own motor and sensory history. The latter identified the wiring while acting from exploratory drive alone. The clearest evidence for use comes from the matched predecision copies. At the last two anchors per epoch the single-row cut reduced intention agreement on the affected joint from 560/560 to 216/560. For active intentions alone it fell from 286/286 to 123/286. No other command or coarse movement changed in 2,800 other joint opportunities. Raw displacements differed on 21 of those joints. The intervention removes all pursuit and vigor influences on one motor. It cannot distinguish their separate contributions.

| Circuit throughout life | Late assignments | Late agreement | Desired sign reached ≥18 counts | Clipped requests |
|---|---:|---:|---:|---:|
| Intact | 134,400 | 132,530 | 53,198 | 0 |
| Frozen | 0 | 47,390 | 9,671 | 2,357 |
| No commitment echo | 0 | 47,390 | 9,671 | 2,357 |
| Rotated credit | 0 | 45,300 | 4,662 | 26,507 |
| No learned return | 134,400 | 47,390 | 9,671 | 2,357 |
| Shuffled return | 133,819 | 36,471 | 4,511 | 42,990 |
| Identity reflex | 59,745 | 21,366 | 5,803 | 79,428 |
| Stop credit after epoch one | 97,600 | 105,593 | 40,046 | 11,522 |
| No omission | 134,400 | 132,531 | 53,222 | 0 |
| Without context for speed | 134,400 | 133,126 | 53,385 | 0 |
| Continue prior direction | 134,400 | 132,534 | 53,284 | 0 |
| No vigor | 134,400 | 131,462 | 51,814 | 0 |
| No persistence | 134,400 | 132,075 | 30,123 | 0 |
| No stretch | 134,381 | 118,835 | 47,040 | 5,399 |
| No satiation | 134,400 | 132,748 | 63,940 | 0 |
| Motor disconnected | 0 | 5,064 | 0 | 0 |
| All silent | 0 | — | — | 0 |

Each column counts out of 134,400 possible motor or joint events. An all-silent network has no intention. Late agreement beat frozen, no echo, rotated credit, no return, shuffled return and identity reflex by more than .15 in every seed. Frozen, no echo and no return coincide behaviorally. Counting them as independent confirmations would be misleading.

### Causal effect of learning after a switch

Differences are late agreement on changed routes, intact minus arrest after the first epoch, as fractions. The brackets enclose the minimum and maximum across families. The final column counts matched events pooled across seeds for each method with the denominator in parentheses.

| Intervention | 11 | 23 | 44 | 77 | 101 | Intact / arrest (each) |
|---|---|---|---|---|---|---|
| Flip three signs | .710 [.642–.762] | .723 [.658–.800] | .618 [.600–.658] | .651 [.633–.688] | .670 [.629–.700] | 4,719 / 1,482 (4,800) |
| Change destinations | .767 [.758–.781] | .777 [.767–.788] | .739 [.710–.765] | .744 [.717–.767] | .748 [.735–.765] | 9,455 / 2,208 (9,600) |
| Swap two | .730 [.700–.756] | .709 [.637–.781] | .728 [.706–.744] | .720 [.688–.756] | .784 [.762–.800] | 3,142 / 792 (3,200) |
| Change both | .733 [.700–.756] | .753 [.733–.765] | .726 [.710–.735] | .720 [.688–.756] | .744 [.710–.767] | 9,455 / 2,398 (9,600) |
| Independent third map | .741 [.698–.771] | .739 [.673–.796] | .730 [.696–.767] | .728 [.669–.790] | .735 [.725–.760] | 9,470 / 2,417 (9,600) |

New wiring gave 36,241/36,800 against 9,297/36,800. Restoring the original wiring produced the opposite **early** comparison. In the first 80 decisions the continuously adapting graph matched 11,617/27,200 against 26,680/27,200 with arrested credit. Keeping the original mapping helps when that mapping returns. The third map demonstrates repeated acquisition. A claim of transfer would require an additional comparison to a fresh learner.

There were 180 changed epochs, with 800 changed motor rows across them. Recovery is the end of the first 40-decision window with ≥90% correct assignment across changed motors. Engineering observers see each exact PAULA command and preceding measured effects. None sends signals into the network.

| Method | Positions 1–16 / 12,800 | 17–32 / 12,800 | Early / 64,000 | Late / 64,000 | Median end [range] | Censored / 180 |
|---|---:|---:|---:|---:|---|---:|
| PAULA | 0 | 67 | 17,002 | 64,000 | 108.5 [71–213] | 0 |
| Previous 16 signed products | 4,726 | 12,230 | 54,531 | 63,575 | 48 [41–87] | 0 |
| Command exponential | 646 | 8,120 | 46,342 | 64,000 | 60 [50–102] | 0 |
| Command KT | 3,132 | 3,874 | 21,502 | 31,067 | 62 [40–313] among successes | 99 |
| Latest response | 2,938 | 4,423 | 19,561 | 23,402 | none | 180 |

The apparent retention advantage over a short window costs a long reacquisition delay. The command exponential matched late identification and recovered earlier. This rules out a general speed advantage under the enrolled interventions.

## What an isolated motor command predicts

At 2,240 distinct anchors, each motor could take all three command values, with partners held at their own factual vector or at an independent ternary draw. The 13 executions per panel share a base condition. Each execution has a second interval with no setpoint change. The direct assignment appears only in the evaluator. Comparisons use the immediate event, with all three unordered pair differences kept. Both panels give the same **coarse** error totals. The 40,320 direct pairs in each panel include every epoch. A normalized score is one minus total squared error divided by the error of predicting no effect.

| Predictor | Direct mean squared error | Other 201,600 pairs | Direct skill, seed range |
|---|---:|---:|---:|
| Broad PAULA | .147814 | .059490 | .9240–.9277 |
| PAULA conditional | .372489 | .083569 | .8093–.8197 |
| Command exponential | .053720 | .122912 | .9708–.9745 |
| Previous 16 products | .018204 | .000268 | .9814–.9943 |
| Latest response by command | .006200 | 1.213522 | .9943–.9991 |
| Zero effect | 1.993056 | 0 | 0 |

Off-route effects have exactly zero coarse variance under substitution. A normalized score there is undefined. The last-response rule shows why assessing only the correct destination would be misleading. It also predicts large effects on unrelated joints. Changing partners altered the raw counts in 1,115/40,320 direct responses, the two-count events in four, the eight-count events in zero and the 18-count events in 117. All delayed movements stayed below the coarse threshold in the recorded second interval. This is a favorable identification apparatus with little coarse mechanical coupling.

### Fine predictions and actual choices

Each number below is late mean squared error for one binary direction, averaged over positive and negative directions. The three panels use 134,400 executed direct events and 10,080 balanced direct events per partner panel. Columns in each pair correspond to two and 18 counts. Smaller is better.

| Method | Executed 2 | Executed 18 | Factual partners 2 | Factual partners 18 | Random partners 2 | Random partners 18 |
|---|---:|---:|---:|---:|---:|---:|
| Broad PAULA | .055861 | .073856 | .073028 | .097142 | .073028 | .097241 |
| PAULA conditional | .007616 | .012584 | .014329 | .027291 | .014329 | .027415 |
| Passive transition KT | .143861 | .084528 | .242286 | .114329 | .242286 | .114370 |
| Matched command and history KT | .025788 | .019501 | .044815 | .036312 | .044815 | .036368 |
| Matched latest | .000138 | .017139 | .000248 | .035317 | .000248 | .035268 |
| Matched exponential | .000646 | .009259 | .001234 | .021514 | .001234 | .021602 |

Conditional predictions beat the broad and passive comparisons at both fine thresholds for every seed. The matched exponential wins both in all seeds and panels. At eight counts the broad network made zero direct errors late, even on substitutions. Its conditional counterpart made 32 sign errors (30 ties) on executed events and five (all ties) in each balanced late panel. At 18 counts on executed events, conditional and broad sign error rates were 2.60% and 44.03%. A coarse threshold can hide the very dynamics the experiment seeks.

The intact agent attained 53,198 brisk events in the intended direction out of 134,400 late opportunities, including quiet opportunities in the denominator. A flat, context-free speed projection achieved 53,385 and continuation achieved 53,284. In exact-state probes, replacing the prediction by continuation changed only 10 commands and gave 53,195 matches. A flat replacement gave 53,253 and removing vigor gave 52,151. A separate spike-path cut at late anchors gave 1,312/3,360 versus 1,342/3,360 uncut, with two seeds tied. The behavioral test fails.

The early omission manipulation also fails. In the first 80 turns after each wiring change, full-life runs matched 27,105/64,000 changed-route events with the omission pathway and 26,286 without it. At the two early anchors per changed epoch, matched copies gave 662/1,600 against 667/1,600. The five paired intact advantages in events were +2, −8, −1, +6, −4. The early advantage between full-life arms would have suggested the wrong direction at the tested decisions.

## Motor activity and physics

Across all 537,600 intact opportunities, 332,550 commands were active (165,937 negative and 166,613 positive), 205,050 requested holds, and 1,077 met a limit. There were 86,162/89,600 decisions with at least two active requests and 86,091 with at least two measured movements. The intended event changed in 181,676/537,480 adjacent comparisons. Agreement across the entire lifespan was 484,604/537,600. The lowest seed-by-axis fraction was .8848, and the lowest seed-by-active-direction fraction .8924.

| Sign in physical joint coordinates | Intended | Measured | Matched |
|---|---:|---:|---:|
| Negative | 164,701 | 165,921 | 147,971 |
| Quiet | 210,075 | 205,974 | 189,034 |
| Positive | 162,824 | 165,705 | 147,599 |

The observed intact position ranges in encoder counts were [−599,599], [−1400,−938], [605,1101], [−337,340], [−586,586] and [131,847]. The intact numerical absolute work proxy summed to 2,916.1 J across distinct intervals. No contacts occurred. Across all conditions the torque and speed maxima were 2.5101 N m and .32421 rad/s and minimum conservative table clearance was .04708 m. The substitutions, acute manipulations and matched speed forks also had no contacts. This experiment did not establish contact handling, force control, independent goal formation, or readiness to operate a physical arm.

## Reproduction

Use a checkout containing this report and its analysis scripts. The acquisition files are unchanged from aa299c8. Put neuron-model at a510c37 beside this checkout with a local build of its Rust extension. Registration used Python 3.13.12, NumPy 2.4.4, MuJoCo 4.0.0 and arm64 macOS. Use a new directory outside either source tree. Every step is simulation or read-only analysis. An archive is tied to its own environment, native binary, source versions and layout.

```sh
sh <<'SH'
set -eu
run=$(mktemp -d "${TMPDIR:-/tmp}/paula-a3.XXXXXX")
python=.venv/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
cases=$("$python" -c 'from scripts.exp_contingency import CASES; print(" ".join(CASES))')
for seed in 11 23 44 77 101
do
    for arm in $cases
    do
        "$python" scripts/exp_contingency.py "$run/data" "$seed" "$arm"
        "$python" scripts/exp_contingency.py "$run/data" "$seed" "$arm" --verify
    done
    "$python" scripts/contingency_observer.py "$run/data" "$run/instrument" "$seed"
    "$python" scripts/contingency_observer.py "$run/data" "$run/instrument" "$seed" --verify
done
"$python" scripts/summarize_contingency.py "$run/data" "$run/instrument" "$run/scores"
"$python" scripts/contingency_tables.py "$run/data" "$run/scores" "$run/tables"
SH
```

The `layouts` table gives every signed mapping, starting pose and imposed load. Motor columns use one-based signed destinations. The `movement` and `recovery` tables carry `include` for pooling shared prefixes once. Recovery end −1 means censored. The other tables already exclude repeated prefixes. In the `interventions` table altered commands include the targeted change, with untargeted commands counted separately in the last column. In `predictions` a tie is an error. Weight the Brier values by n, split by route, threshold, window and method. In `effects` sum n times each mean before division. Accuracy windows, controls and early-to-late changes remain paired within family. Inspect family values before pooling, particularly for the partial swap. The full additive per-epoch comparisons, physical traces and sensor checks are retained in the verified archives and score arrays.

Summed job times including the matched-state observer were 6,026.1 s acquisition and 6,064.3 s verification, with 10,921.4 s summed process CPU and a maximum per-job resident size of 218,071,040 bytes. The 85 main jobs and their replays ran in four workers in about 49 minutes. These sums exclude calibration, plotting, test and scoring time. The combined SHA-256 for 2,716 archived files is `3192bb12a103a2b80d98a24ddcae8d6b5aab6d91f17ae316e62a944847150170`. Sort the relative paths lexicographically first. Then hash the concatenated lines of file SHA-256, two spaces, relative path under data, instrument or scores including the top-level directory and a newline. Timing and resource fields vary across reruns.
