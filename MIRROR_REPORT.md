# Which of two sets of joint readings follows my movements?

A6a · MuJoCo · [Registered design](MIRROR_STUDY.md) · [Wiring](MIRROR.md) · 17 December 2026 UTC

**PAULA learned which encoder bank followed its motor commands and used that estimate to choose movements.** A simple external observer could identify the bank perfectly. Letting both banks influence movement throughout life beat the learned gate in one of the five births. The experiment supports sensor attribution and causal use of the learned signal. The stronger claim that learning the reliability gate improves behavior fails.

There was **no camera or mirror** in this experiment. One simulated SO-ARM100 sent its pan and wrist readings to one bank. An earlier arm's recording went to the other. PAULA received eight opponent currents and a birth pulse. It had neither the assignment nor access to the observer's 3D view. See [the optical experiment](GLASS.md) for a different question.

## What an individual birth contributed

Five independent draws of intrinsic rhythms. Each kept the same initial phases across the two physical settings, eight signed motor assignments and both stream orders. Each of the 3,780 registered lives lasted 96 seconds and has a matched re-execution. The second run and the exchange of bank names add no independent evidence. All counts below collapse those duplicates. The 80 main intact scenarios supply 8,000 early and 7,856 late queries per birth. Tables use the second 48 seconds except where labeled early.

A powered-only assertion scores one. A tape-only assertion scores zero. Simultaneous or absent assertions score half. A score of .99 is an average across opportunities. The same brain can assert a bank repeatedly.

| Birth | Early | Late | Unrelated tapes | Starts | Movements | Net per start | Both gates open per start | Net per movement |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | .705 | .990 | .402 | 484 | 362 | .649 | .687 | .867 |
| 23 | .777 | .969 | .500 | 486 | 392 | .679 | .657 | .842 |
| 44 | .793 | .990 | .517 | 488 | 418 | .770 | .618 | .900 |
| 77 | .771 | .949 | .500 | 494 | 426 | .781 | .641 | .906 |
| 101 | .780 | .954 | .503 | 491 | 402 | .717 | .657 | .876 |

Starts include active neural pauses. “Net” credits a movement if it caused the previously preferred effect and debits it if it caused its opposite. Off-axis and ineffective movements contribute zero. The preference dynamics and grouping of effects by sensor bank are innate.

In physical copies we removed the pulse from each actual movement. All 2,000 crossed the appropriate signed receptor threshold with the pulse and missed it without the pulse. Of these, 1,816 caused the preferred effect, 58 its opposite and 126 neither. The signed yield per 1,000 opportunities rose from 16.5–25.0 early to 40.0–49.1 late.

## Does the signal reach the motors?

Keep afferents, opportunity, preference, memory and pending events fixed. Interrupt the axons from just one reliability estimate. Count only the next proposal window. This tests use at retrieval. The score credits the motor sign without inferring the physical success of a new movement on a diverging trajectory.

| Birth | Eligible | Changed on live cut | Original net | Live cut | Tape cut | Both cut | Redirected | Reversed |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 11 | 646 | 300 | 314 | −2 | 314 | −6 | 36 | 16 |
| 23 | 670 | 318 | 330 | 8 | 332 | 8 | 42 | 6 |
| 44 | 644 | 370 | 376 | −4 | 376 | −4 | 18 | 10 |
| 77 | 646 | 374 | 386 | −2 | 388 | −6 | 40 | 20 |
| 101 | 641 | 341 | 352 | −5 | 358 | 0 | 46 | 16 |

Most of the 1,703 changed choices after removing the powered signal were lost starts (1,186). Eight created a start, 327 exchanged movement and pause, and 182 redirected a movement, including 68 reversals. Another 45 changed only the timing. The late cut preserved the choice.

The tape signal occasionally hurt. Cutting it changed just seven choices, all improvements. At birth 101 the tape cut improved the sum by 6 over 641 windows. Another point would have failed the registered .01 tolerance. In the open rig at Q = 12,529 with cable 0, the preference favored positive pan. The intact brain initiated lead 1 at tick 12,551. Removing the tape estimate produced the opposite lead at 12,557, in the preferred direction.

## What the comparisons rule out

* **Activity alone.** The intact signed yield per start (.649–.781) beat the six predeclared controls in every birth on all three measures. The corresponding ranges were 0 without the return, −.028–0 with equal return, −.807 to −.752 with exchanged muscles, 0 with exchanged credit, −.781 to −.665 with exchanged forecasts and 0–.013 with exchanged reliability. Directional wiring matters. Swapping a direction can drive the score negative without a change in overall effort.
* **Keeping both gates open throughout life.** This stronger comparison fails at birth 11. The open version achieved 332/483 against 314/484 per start. Its 332 signed matches also beat 314 on the calendar. The intact circuit did better per movement. An exact symmetric decomposition into movement frequency and net per movement assigns −3.90 points per thousand queries to frequency and +1.61 to selection. An acute effect after learning does not establish that keeping the gate during development was worthwhile.
* **Choice between two conflicting sources.** Late, the powered bank was always above threshold. PAULA endorsed it alone on 36,969 queries and endorsed both on 2,311. No late query endorsed just the tape or neither bank. There is a ceiling. A causal observer tracking consistency of each channel after each command, with no access to the labels, achieved 1 in all five births. The observer given the eight possible motor wirings also achieved 1. Activity alone gave .000–.718 and motion .007–.802. The tape can be more active. A human who counts sideways sweeps in a different comparison can exploit a different cue.
* **Knowing control is still present.** With both streams replaced by identical tapes and the same birth, the neural and action history reproduced exactly. The same high attribution score survived disconnection. Matching a past action history is insufficient evidence of present control.

### Carrying evidence from one motor pair to the other

Restrict the source of the reliability estimate while both pairs predict their own outcomes. Entries are differences in net effects per preferred-axis query for direct versus exchanged access. Each support count is the minimum of the four matched cell counts. Splitting the two joints of one arm between opposite banks makes the learned grouping misleading.

| Birth | First shared | First split | Support | Second shared | Second split | Support |
|---:|---:|---:|---:|---:|---:|---:|
| 11 | .0394 | −.0224 | **16** | .0288 | −.0512 | 32 |
| 23 | .0532 | −.0467 | 38 | .0352 | −.0459 | 40 |
| 44 | .0524 | −.0502 | 40 | .0497 | −.0518 | 44 |
| 77 | .0557 | −.0552 | 40 | .0508 | −.0546 | 24 |
| 101 | .0467 | −.0416 | 59 | .0424 | −.0354 | 52 |

The second pair passed as a source. The first missed the minimum of 20 at birth 11. The sign reversal is consistent, but **reciprocal transfer fails the registered test**. Anatomy groups sensations by bank in advance. The destination pair has its own experience.

## Forecasts

Score a forecast issued before a start against the outcome seven queries later. Lower is better. These are equal-birth means of the late Brier scores. The 2,443 starts supplied 19,544 bits, of which 3,211 were positive. The positive stratum is descriptive and selected using outcomes. It cannot evaluate calibration alone.

| Predictor | All | Powered | Positive |
|---|---:|---:|---:|
| PAULA | .06807 | .00601 | .25141 |
| Independent reconstruction | .06807 | .00601 | .25141 |
| Always zero | .16429 | .20461 | 1 |
| Half | .25000 | .25000 | .25000 |
| Persistence | .18843 | .20461 | .89690 |
| Last | .09185 | .00348 | .27080 |
| Recent four | .06831 | .00348 | .26726 |
| Action | .06359 | .00899 | .25653 |
| Context | .06472 | .00899 | .22809 |
| Fast | .06694 | .00660 | .25019 |
| Slow | .08600 | .04088 | .23282 |
| Slow rounded | .08772 | .04308 | .23389 |
| Clock | .11425 | .14199 | .56239 |
| Clock and action | .05799 | .01624 | .29431 |
| Adaptive mixture | .05181 | .00829 | .24579 |
| Known wiring family | .11981 | .00020 | .28202 |

PAULA's total error ranged from .0543 to .0817. The mixture (.0399–.0644) beat PAULA in **every birth**. The average error on the recorded bank was .13013 for PAULA and .09534 for the mixture, computed as twice the all-bank mean less the powered mean. The greater obstacle was the other arm. Better next-event prediction and better signed motor allocation remain separate problems.

## Mechanics and replication

Both rigs registered 1,000 effective late movements. The unobstructed rig gave a net 878 over 1,221 starts, the posts 880 over 1,222. Every post-equipped intact life had a contact. Across the 40 such lives there were 95,397 contact substeps with peak normal force 16.33 N and total impulse 297.57 N s. Yet 39 of 40 matched pairs had identical complete motor spike trains and late intervention tables. All 9,772 isolated candidate movements in the late intact comparison reached their nominal receptor effect. This rig tests access to a reliable motor mapping. It barely tests adaptation to mechanical disruption.

Full intact lives reached at most 0.679 and 0.690 rad/s on pan and roll. The drive approached 1 N m. Neither joint reached its limit. Absolute work over both active axes was 6.79–11.54 J per life. There were 51 censored starts and 51 bouts still active at the end. These are simulator measurements only.

One original graph had 1,031 cells. Its four motor outputs have 443 structural ancestors including themselves. The remaining 588 are parallel levels of estimates and reports outside those paths. In an offline projection preserving all incoming synapses in order, every one of 850,560,000 ancestral spike checks matched across the 80 intact lives. All 344,536 rational readout checks on those lives agreed. Dense physical trajectories and the 14 graded contacts reproduced exactly.

[Arm sources at lock](https://github.com/arterialist/living-hardware/tree/c1cee006bb5022efd9901369ff1d6027bcff9f75) · [Neuron sources at lock](https://github.com/arterialist/neuron-model/tree/ba70e08ef4f5a84b7430cfac73d379345d79f0ab). Follow [the study commands](MIRROR_STUDY.md) first. The acquisition and its repeat took 4,881 s wall time with five workers. Profile entries sum to 11,344 and 12,564 s CPU, with maximum individual RSS 787 and 479 MB. The canonical late decision file hashes to `df5cfc1b7036d1a1b3c6837af68559ee07e2008aaae42649a84eb4795e20f3a5` (SHA-256).

From the arm package, use the supplemental observer in this revision on the completed recordings. The destination must be new. The tables include every control, assignment, rig, early and late score, raw error sum, grouped sensor state, movement rate decomposition and joint range. The script verifies both receipts before analysis. The supplied scores and snapshots are never inputs to a living brain.

```sh
python -m scripts.mirror_tables "$root" "$root/analysis" "$root/tables"
```

The next [joint-sensor conflict test](TWINS.md) starts with both streams equally consistent. An [optical test](GLASS.md) supplies the same actual reflection to two separately powered subjects. Each addresses a shortcut the present experiment leaves open.
