# When a visible effect hides the wrong explanation

[Reproduce](../README.md) · [Movement](MOVEMENT.md) · [01d design](OPPORTUNITY.md) · [01e control](COUPLING.md) · [01f contact](SURFACE.md)

**In 480 paired optical comparisons, a control that omitted other servos’ concurrent command effects reproduced every binary visibility call at the main threshold.** The actual signed interaction images differed in 453 comparisons. Visibility is too coarse to establish that a model has learned simultaneous cross-joint effects.

These are offline measurements of the opportunity to learn. The neural population in the movement study received encoder signals. It never received these images, action alternatives, joint identities, scores or the physical state. The images are rendered from the six-axis simulator through a centered planar reflection. Ordinary perspective projection can make the same movement look different across poses. This grid included no separate direct-view control.

## 01d · What if the arm had issued a different command?

Take two 160 ms motor histories A and B from the same run, six seconds apart. Cross them with both starting states. Each state gets both commands, an additional hold branch and the original actuator constraints. The original continuation must reproduce the archived mechanics. Repeat at two fresh settled postures. There are six pairs per 12 s recording and two wiring harnesses per seed. The table covers 96 recordings across 12 variants. It uses the same four development seeds throughout. Comparisons share hardware, command histories, poses and optics.

For each start x compute the signed command effect D(x) = I(x,A) − I(x,B) and compare the two effects using J = D(x) − D(x′). Each of the two D images and J must meet or exceed the [measurement margin](MEASUREMENTS.md) in at least two pixels for two consecutive frames. The five frames end at 32, 64, 96, 128 and 160 ms. These measurements are **during** the command. The detector is a retrospective sensor check. It makes no forecast. A visited state includes ongoing velocity and prior servo targets.

| 104 × 64 · threshold 32/255 | Visited, by seed 11 / 23 / 44 / 77 | Visited / 48 | Settled / 48 | Original vs hold / 96 |
|---|---|---:|---:|---:|
| 01a | 10 / 9 / 12 / 12 | 43 | 37 | 93 |
| a · sensory cut | 11 / 11 / 11 / 10 | 43 | 34 | 92 |
| a · lateral cut | 9 / 11 / 11 / 11 | 42 | 31 | 94 |
| 01b | 12 / 5 / 11 / 11 | 39 | 41 | 74 |
| b · sensory cut | 11 / 12 / 11 / 11 | 45 | 44 | 69 |
| b · lateral cut | 12 / 12 / 12 / 12 | 48 | 48 | 88 |
| b · both cuts | 12 / 12 / 12 / 12 | 48 | 48 | 87 |
| 01c | 11 / 7 / 8 / 8 | 34 | 35 | 52 |
| c · sensory cut | 11 / 7 / 8 / 9 | 35 | 35 | 52 |
| c · lateral cut | 12 / 12 / 12 / 12 | 48 | 48 | 95 |
| c · both cuts | 12 / 12 / 12 / 12 | 48 | 48 | 93 |
| c · fast adaptation cut, post hoc | 8 / 10 / 9 / 11 | 38 | 38 | 57 |

For intact 01a the clean visited result was 38/41 after excluding seven comparisons with clipping. Intact 01b and 01c had no flagged pairs. Settled counts for the three intact variants were 10/8/10/9, 12/6/11/12 and 9/8/9/9 by seed. The per-seed screen required half of the pairs in every seed, on both visited and settled starts and again on the clean subsets. At 32/255 the fine image cleared this screen for intact 01a and 01c. Intact 01b missed it on seed 23. At 64/255 no variant cleared both screens. At 26 × 16 and 32/255 no comparison passed. Cutting both sensory and lateral contacts left **all** fine 32/255 pairs distinguishable in both populations tested. The movement needed for this result can come from independent cells.

### What did the sensory fibers distinguish?

In a post hoc check of the 34 resolved visited pairs from intact 01c, none had identical raw encoder counts at the two starts. Yet 26 had identical spikes on the 72 absolute position lines. Including the 24 increment lines left 16 with identical instantaneous sensory input. Using the last 4, 8 or 16 ticks, including the current one, left 8, 4 and 0 identical histories respectively. Only 14 of 34 pairs had both original movements visible against their own holds. A difference between actions need not make each action visible against a hold.

There is a narrow consequence for prediction. A deterministic predictor that only sees the current 96 binary receptor values and the command under consideration must predict the same D at two identical receptor patterns tested with the same A and B. It therefore predicts J = 0 on those 16 pairs. Distinct 64 ms histories remove that particular ambiguity in this sample. They might encode phase, drift or trial identity. They give no evidence of neural retention or generalization. A model receiving images, raw counts or earlier motor signals would have different information.

## 01e · Remove concurrent command effects

For each of the three intact and two double-cut populations, restore the full physical state for each action. Drive just servo j and read j's coordinate. Repeat independently for all six and project the assembled pose through the original camera. The observer gives this surrogate exact mechanics, starting state, camera geometry and joint identities. Its single-servo runs retain passive coupling to the rest of the arm. It omits the effect on each coordinate of issuing the *other five* simultaneous commands. It is a privileged control and could not run inside the agent.

Each of the 40 recordings contributes six pairs in each of two contexts. The main test compares the **same** pairs. A second test applies the complete two-effects-plus-interaction criterion to the residual between actual and surrogate.

| Resolution and threshold | Actual positive | Surrogate positive | Both positive | Disagree | Resolved residual |
|---|---:|---:|---:|---:|---:|
| 104 × 64 · 16 | 451 | 451 | 451 | 0 | 45 |
| 104 × 64 · 32 | 421 | 421 | 421 | 0 | 2 |
| 104 × 64 · 64 | 165 | 169 | 165 | 4 | 0 |
| 26 × 16 · 16 | 3 | 2 | 2 | 1 | 0 |
| 26 × 16 · 32 | 0 | 0 | 0 | 0 | 0 |
| 26 × 16 · 64 | 0 | 0 | 0 | 0 | 0 |

Each entry counts pairs out of 480. At the primary threshold, 421 positive and 59 negative calls were identical. The two resolved residuals both came from the 01b double cut, one visited and one settled, in different seeds. Both were physically clean. No intact residual cleared this criterion. Of 480 pairs, 473 were clean. The seven exclusions involved setpoint clipping, comprising 14 full and 14 isolated command branches. No contact, torque saturation or joint-limit events were observed.

A post hoc magnitude check found that only 12/240 visited and 15/240 settled interactions had identical signed image arrays. The ratio of the pooled Euclidean norm of the difference to the norm of the actual interaction was .141 for visited starts and .120 for settled ones. The binary detector misses most of this discrepancy.

### Residuals on the actual sensory channels

The largest single-state signed residual in continuous joint position was .339 encoder count across all variants. The largest residual interaction was .151 count. No pair met the encoder amplitude criterion. The three intact variants had peak single-state residuals of .0695, .198 and .1994 count across starts. Small displacements can nevertheless shift the tick on which a receptor fires.

Across 1,920 sequences of 40 ticks, 912 had an identical full 96-fiber spike record. There were 15 differences among 1,163,116 active position entries and 4,138 among 31,741 active increment entries. The denominator is the union of events. A timing shift can count as both a missing and an extra event. A timing-sensitive predictor could use information invisible to the amplitude test.

**Conclusion.** The visibility criterion is inadequate for requiring the effect of simultaneous motor commands. The experiment does not establish that six independent learned predictors could reproduce the raw observations. The [contact instrument](SURFACE.md) tests whether the **future** reading on a single joint can depend measurably on what the other five did, holding that joint's own command history fixed.
