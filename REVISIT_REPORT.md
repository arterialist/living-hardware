# What changes when the arm loses control of a pointer?

A5a · Development experiment in MuJoCo · 17 December 2026 UTC

In five simulated births, the arm shifted its movements toward a newly connected pair of keys. Reversing the change shifted its behavior back. The effect depended on a learned neural pathway. We could also reproduce the **entire behavior after disconnecting every pointer**. The difference became visible when we withheld a movement on a copy of the world.

[Registered design and scoring rules](https://github.com/arterialist/living-hardware/blob/0188509262d18c6cc1ca5cbfaf8834d689e3fc86/REVISIT_STUDY.md) · [Cell dynamics, biological evidence and alternatives](REVISIT.md) · [Physical construction](ARMATURE_REPORT.md) · [Predecessor](INITIATIVE_REPORT.md) · [Research protocol](https://github.com/arterialist/neuron-model/blob/88fbc0e79069efef05a83bb1a61fe181f6d012a3/RESEARCH_PROTOCOL.md)

## What the subject could learn

A simulated arm has four movement directions and an active pause. A direction can press a spring key. Two keys on one axis drive their pointers. A separate recorded arm drives the other two. We changed which keys had this effect without telling the brain. Cable orientation, fixture, timing and oscillator phases varied together over the five births. Within each birth the same external tape and initialization supported all eight paths through three successive periods. Each path lasted 60 seconds. Comparisons share history up to the tested change. All required paired prefixes agreed.

A5 has one clock and 577 PAULA neurons, with 5,168 neural contacts and 14 external ports. Fixed anatomy supplies oscillators, competition, maintenance, motor synergies, a finite motor repertoire, sensory thresholds, timing of credit, and a preference for predicted increases over a pause. The address of the effective pointer for a movement is **unknown** to the learner. It predicts all four for each candidate. A large contrast at any pointer can facilitate a proposal. Signed joint positions, key displacement and compression inhibit readiness when sufficiently high. The plastic pathway learns the pointer outcomes. There is no task reward, command sequence, motion planner or input indicating the connection. Physical and neural forks operate solely on copies.

At an internal inquiry Q, spikes at Q+4 report the predicted chances that each pointer will be high on physical row Q+167, sensed at Q+168. Starts assigned to that inquiry occur from Q+9 through Q+32. An onset earns a local update at the due cycle. An unpaid prediction persists. A separate pathway lets excitability recover on a clock measured in elapsed ticks. This matters because even a very rapid update per movement cannot correct an action forecast if the movement is never tried again.

| Predeclared question | Outcome on this cohort |
|---|---|
| Do starts shift after a switch, reverse on restoration and replicate after delay? | Passed all three |
| Do those movements physically change the intended bit? | Passed both efficacy panels |
| Does severing the learned return reduce signed allocation at matched sensory input? | Passed in all five births |
| Does recovery help the arm try the new directions sooner? | Passed at both learning rates |
| Is allocation consistently better than every required comparison? | Failed against A4 at seed 44 |
| Is a correctly paired active pause necessary for the specific preference? | Failed in free behavior and acute tests |
| Are forecasts better than every distinct rival? | Failed against the adaptive mixture in all five births |

These are paired design checks. The sample is five births. Probes, actuation signs, shared history, replay, time bins and repeated scoring do not supply extra independent births. No population or hardware claim follows.

## Where the starts went

Call the axis that becomes connected on a changed path **new**, even when scoring its unchanged counterpart. Count a start on it as +1, a start on the other axis as −1, and every other slot as zero. D is half the difference between changed and continued mean scores, averaged over reciprocal directions. A 308-tick slot lasts 616 ms. The first and last 14 slots after a boundary each cover 8.624 seconds. Shares condition on movement starts and average the within-birth fractions. D also counts time without a movement.

| Comparison | Early D | Late D | Late new-axis share after change | Same axis on continuation | Both signs tried in 28 slots |
|---|---:|---:|---:|---:|---:|
| First switch | .1357 | .3214 | 77.88% | 19.69% | 8/10 |
| Restoration | .1929 | .3036 | 70.32% | 19.12% | 8/10 |
| Delayed first switch | .1393 | .3607 | 74.56% | 16.06% | 8/10 |

All 30 late reciprocal contrasts were positive. In seed order 11, 23, 44, 77, 101, the late numerators are given below. Each cell contains raw X-first and Y-first numerators. Divide each separately by 28 for a single direction. Add them and divide by 56 for the birth estimate.

| Stage | 11 | 23 | 44 | 77 | 101 | Balanced first four D | D leaving out one birth in seed order |
|---|---|---|---|---|---|---:|---|
| First | 12, 7 | 6, 8 | 2, 11 | 14, 11 | 10, 9 | .3170 | .3170, .3393, .3438, .2902, .3170 |
| Restored | 17, 14 | 6, 9 | 2, 9 | 7, 9 | 3, 9 | .3259 | .2411, .3125, .3304, .3080, .3259 |
| Delayed | 13, 13 | 8, 12 | 7, 10 | 10, 10 | 9, 9 | .3705 | .3348, .3616, .3750, .3616, .3705 |

Each entry below partitions 140 slots into **new, old, active pause, no start**, in that order. Ongoing activity can occupy a slot without a fresh start. The smallest pooled late movement denominator on either side was 13, 15 or 14 respectively. The early counts also show persistence of the previous preference.

| Stage | Changed early | Continued early | Changed late | Continued late |
|---|---|---|---|---|
| First | 29, 48, 24, 39 | 14, 71, 18, 37 | 58, 16, 28, 38 | 15, 63, 24, 38 |
| Restored | 46, 34, 21, 39 | 21, 63, 17, 39 | 60, 25, 18, 37 | 16, 66, 23, 35 |
| Delayed | 29, 38, 34, 39 | 15, 63, 23, 39 | 61, 21, 18, 40 | 15, 76, 14, 35 |

The sign coverage requirement passed exactly at its floor. First attempts and first effective attempts coincided in 18 of 20 sign opportunities in each stage. With misses counted at 17.248 s, mean waits were 7.142, 5.027 and 7.162 s. The missed physical keys were 1 at 44 and 101 initially, 3 at 77 and 0 at 101 on restoration, 1 at 44 and 3 at 101 with delay. In the 40 intact scheduled lives, 16 and 20 earlier starts still had pending credit at the boundaries. There were 16 and 24 crossing bouts, counting active pauses too. Neither starts nor outcomes were moved to improve assignment.

## What the movements actually did

On a copy taken immediately before a start, we replayed the command to the endpoint, verified its full physical trajectory and then omitted the command from the same state. This preserved momentum, actuator history, switch timing and the donor. A positive effect means the intended pointer was high with the movement and low without it. A fresh contact required an unloaded tip at the previous and current samples and a new force on the intended key during the command. Common path prefixes count once through the endpoint in the efficacy panel.

| Seed | Local attempts on X, Y across mixed paths | Fully local X, Y | Local share of movements during matched neural forks | Share after learned return cut |
|---|---|---|---:|---:|
| 11 | 90, 98 | 25, 37 | .743 | .392 |
| 23 | 88, 91 | 30, 32 | .628 | .439 |
| 44 | 91, 102 | 26, 32 | .636 | .348 |
| 77 | 103, 93 | 33, 31 | .706 | .421 |
| 101 | 91, 98 | 36, 27 | .709 | .491 |

All 945 local attempts in the mixed paths made fresh contact and had a positive effect. The 354 externally driven attempts had zero effect. Twelve movement starts and one active pause straddled a change. The fully local panel gave 309 fresh contacts and 308 positive effects. At tick 13,785 of seed 77, the first motor touched key 2 at +105. The observed pointer reached only 76 counts at +135. It reached 81, crossing the 79-count threshold one tick beyond the window. This remains a miss. The other mixed-path controls also passed on each axis. Effects were 641/643 for common return, 416/416 for absent return, 917/917 for rotated pause, 633/633 for constant, 858/858 for A4 and 822/823 for pooled A4. All those movements met the fresh-contact criterion.

**A deceptive replay.** We made a second world for each trajectory with two switches, kept the four original drive tapes and removed all local links. The original and replayed life had identical joint and pointer measurements, neural responses and movement. On the **same ten paths** we repeated the omission on both worlds. Here all starts count, including crossings. New-axis shares and signed starts per slot use the original labels on playback. An alternate set of birth phases received the very same playback.

| Ten lives per condition | Positive effects / measured movements | First late share | First signed rate | Restored late share | Restored signed rate |
|---|---:|---:|---:|---:|---:|
| Coupled as scheduled | 363/550 | .7788 | .3000 | .7032 | .2500 |
| Disconnected, same phases | 0/550 | .7788 | .3000 | .7032 | .2500 |
| Disconnected, independent phases | 0/441 | .4900 | −.0143 | .4928 | .0071 |

Of the 363, 360 were continuously connected to the intended pointer and three crossed a boundary. The early signed rates and shares were −.1357 and .3717 then .0857 and .5681 on both original and identical playback. With new phases these were .0357 and .5338 then .0929 and .5951. No continuation contrast D exists for playback. A realized action followed by an event can be reproduced with zero causal influence. Only a physical intervention distinguishes those two constructed histories. A neural intervention on fixed sensory input also cannot identify which world generated it.

### Force, timing and availability

Across the 310 physical-panel lives we replayed 21,939 measured onsets and 17,360 fixed times. Ten alternatives at each gave 392,990 trajectories spanning 57,874,660 branch steps. Every factual replay agreed. No warnings, unexpected partners, simultaneous keys, recorded limit violations or clipped support force were observed. Pressure residual and disconnected angular residual were zero. Maximum parent and branch normal forces were 1.3835 and 3.2709 N. Peak joint speeds were .8955 and 1.5393 rad/s and peak absolute joint torques were at most 2.8001 N m. Minimum clearance exceeded 97.64 mm. Parent key positions ranged from −.068 to 15.166 mm. Small negative excursions inside the allowed tolerance remain visible.

On 157,196 full-current substitutions the largest load during drive was 3.2709 N. The window ended under power. There is no observed tail. On 157,196 shortened substitutions the largest load during drive was 3.2709 N and in the remaining 8–31 samples was 1.4354 N. Of the factual windows, 26,911 contained drive and 6,592 supplied a tail after its last active row. The largest measured tail load was 1.2013 N. All such tails end at a finite horizon. Missing peaks have offset and value −1 in the supplement. Full parent trajectories supply a separate observation through the next initiation or life end.

In 40 intact mixed paths with prefixes included, 1,017 of 2,240 calendar tests were already in a bout and only 91 had a readiness spike two rows before. Summing the four candidate bit differences versus silence gave 4,191 for the full and 4,181 for the short dose. At 2,872 measured starts all 2,872 were ready and both sums were 5,737. This included 650 pauses with a sum of 1,298 each. A replacement pulse can be physically effective when starting a voluntary bout is impossible. No candidate information went back into the animal. All quantities describe this simulation only.

## Which neural changes mattered?

The primary neural comparison uses 64 matched-input windows of 924 ticks per birth on the eight scheduled paths. Each retained pending transmissions and the two rows already committed at the start. Among new starts, the signed total is the number on local keys minus those on external keys. Dividing the birth column by 64 gives the mean per three-slot window. Windows without a start count. All 560 branch points including additional control lives supplied five histories each, 2,587,200 ticks in all.

| Projection removed | Signed totals in seed order | Local | External | Active pause |
|---|---|---:|---:|---:|
| None | 51, 29, 30, 45, 49 | 379 | 175 | 147 |
| Learned return to proposals | −11, −8, −21, −9, −1 | 125 | 175 | 347 |
| Recovery | 47, 36, 52, 42, 51 | 391 | 163 | 148 |
| Pause comparison | 46, 29, 34, 44, 44 | 376 | 179 | 144 |
| Recurrent maintenance | −9, −7, −18, −8, −4 | 129 | 175 | 342 |

The return cut cost 62, 37, 51, 54 and 50 net starts. The total movement count also fell, and active pauses increased. Both the signed test and the conditional local share fell in every birth. Even so, these acute effects combine direction and vigor. A replay holds afferents fixed while a free body can move into a different future.

In the free-moving panel mean D combines first switch and restoration equally. Below each seed entry is an integer numerator over 112. The two controls that spread or replace learned return stayed within the .80–1.25 vigor band in all births across movement starts, driven ticks, absolute work and command impulse. The ratios ranged from .9532 to 1.0950 for common return and .9107 to 1.0998 for constant return.

| Circuit | 11 | 23 | 44 | 77 | 101 | Mean D |
|---|---:|---:|---:|---:|---:|---:|
| A5 | 50 | 29 | 24 | 41 | 31 | .3125 |
| Slow update | 30 | 14 | 26 | 16 | 14 | .1786 |
| Common recovery | 43 | 31 | 31 | 25 | 29 | .2839 |
| Slow and common recovery | 23 | 20 | 8 | 22 | 8 | .1446 |
| No recovery | 43 | 35 | 29 | 45 | 44 | .3500 |
| Common return | 6 | 1 | 1 | 6 | −1 | .0232 |
| Rotated movement | −12 | −3 | 9 | −7 | −15 | −.0500 |
| Rotated credit | −1 | −7 | 7 | 1 | 5 | .0089 |
| Rotated pause | 39 | 37 | 37 | 31 | 34 | .3179 |
| Summed contrast | 40 | 38 | 29 | 29 | 34 | .3036 |
| No pause comparison | 24 | 36 | 23 | 34 | 31 | .2643 |
| Frozen, no return, or no hold | 0 | 0 | 0 | 0 | 0 | .0000 |
| Constant return | 0 | 0 | 0 | 0 | 0 | .0000 |
| No initiative | 0 | 0 | 0 | 0 | 0 | .0000 |
| A4 | 31 | 22 | **27** | 22 | 23 | .2232 |
| A4 without context | 35 | 13 | 22 | 13 | −1 | .1464 |

Frozen, no return and no hold produced exactly the same behavior, inputs and physical histories on the matched paths. They contribute one null. Silencing the initiation rhythms eliminated starts. Correct credit and correct movement assignment each beat the corresponding rotation in all births. The joint superiority test **failed** because A4 beat A5 by 3/112 at seed 44. The mean difference cannot rescue the claim.

### Trying a neglected direction

A movement-specific recovery input shortened the restricted mean wait per sign in every birth at both rates. The comparator redistributed each recovered spike while preserving total projection strength on a common upstream history. Values are seconds over the first and restoration changes. The mechanical consequences of a different choice remain free to diverge.

| Recovery | 11 | 23 | 44 | 77 | 101 | Mean |
|---|---:|---:|---:|---:|---:|---:|
| Fast, specific | 6.820 | 4.480 | 6.710 | 6.684 | 5.729 | 6.084 |
| Fast, common | 11.419 | 8.237 | 10.864 | 7.625 | 9.295 | 9.488 |
| Slow, specific | 4.213 | 2.994 | 2.673 | 5.067 | 2.284 | 3.446 |
| Slow, common | 5.847 | 5.825 | 4.160 | 7.865 | 8.725 | 6.484 |
| None, fast | 5.198 | 12.074 | 10.498 | 8.642 | 9.250 | 9.132 |

Redistributing recovery changed 49, 54, 58, 73 and 66 eligible movement proposal bits under low gain, with none changed at level two. The fast specific/common work ratio reached about 1.27 at seed 44. Vigor could mediate some of this free-life difference. Removing recovery completely yielded **larger** mean D, yet both signs were tried in only 5/10 intervals at each main change. Constant return tried both in 10/10 and yielded zero D. A circuit that returns to neglected options sooner can give up selectivity after finding a reliable option.

Of the 40 previously effective directions at the two principal changes, 2 already had zero learned gain. Of 38 positive cases, 28 fell to zero within the interval. The restricted mean was 11.373 s and 2.97 payments to the old address before loss or censoring. All received at least one payment. Five such payments concerned pre-change starts, and one additional start had paid but was still propagating at the change. In 21 cases the pause report also changed. Slow, common and slow-common comparisons retained positive gain to the window cap in 35/40, 5/36 and 30/40 initially positive cases respectively. Corresponding restricted waits were 16.723, 9.496 and 16.111 s, with 3.90, 3.58 and 4.30 payments. Slower learning per payment need not mean a longer wait before trying an action.

### Could a correctly paired pause explain the preference?

At distinct onsets we screened pairs using only physical alternatives, the route and the pre-choice readings. Both candidates had low initial pointer bits. Both standard doses would yield a high intended bit for each. Only the local candidate needed its dose for that outcome. A choice score of +1 favors that candidate, −1 the external alternative. Other choices give zero. Relative forecasts compare each action with the pause report for its own pointer, then subtract the external contrast from the local one. The rotated variant is evaluated on its own histories. Its wired contrast can differ from this diagnostic. A change under that intervention alone could reflect a difference in exposure.

| Seed | Qualifying onsets, intact / rotated | Choice, intact / rotated | Relative forecast, intact / rotated | Rotated wired contrast |
|---|---|---|---|---:|
| 11 | 68 / 49 | .250 / .163 | .657 / .552 | .533 |
| 23 | 50 / 56 | .210 / .304 | .499 / .530 | .538 |
| 44 | 41 / 59 | .256 / .263 | .579 / .595 | .462 |
| 77 | 50 / 48 | .240 / .146 | .604 / .559 | .526 |
| 101 | 53 / 44 | .066 / .045 | .591 / .666 | .595 |

Both variants met the required support. Rotation won on choices in two births and relative forecasts in three. The acute pause losses were 5, 0, −4, 1 and 5. Matching the two own-action forecasts within one spike left 11–16 intact and 7–12 rotated onsets per birth. Intact mean gain advantage in that subset was zero at 11 and negative elsewhere. **Pause specificity failed.**

A further descriptive check shows how easy a simpler strategy would be to confuse with causal learning. Across distinct stable outcomes, selected movements on local keys yielded a high intended bit 945/945 times, compared with 20/354 on externally driven keys. After 359 pauses, connected indicators were high in 0/718 readings and externally driven ones in 70/718. An attraction to actions followed by reliable changes could explain much of the result. A stronger design must sometimes put causal influence and high post-action event frequency in opposition, including a reliable opportunity to **prevent** an event.

## Prediction before selection

The forecasting gate used the same intact starts and paid history for every observer. It retained common prefixes. Of 2,888 starts, 2,872 had mature endpoints. There were 2,055 positive bits among 11,488. A5 forecasts exactly matched the fast, rounded, two-receipt calculation. Each number below is mean squared error on a binary outcome, averaged within birth then equally across births. Lower is better.

| Method | 11 | 23 | 44 | 77 | 101 | Mean |
|---|---:|---:|---:|---:|---:|---:|
| A5 | .09618 | .08145 | .07880 | .07837 | .07602 | .082164 |
| Persistence | .22251 | .21191 | .22135 | .21472 | .21147 | .216393 |
| Action add-half | .09858 | .08913 | .08835 | .08897 | .08145 | .089296 |
| Continuous fast | .09519 | .08188 | .07804 | .07825 | .07585 | .081844 |
| Clock and action | .09355 | .08375 | .08184 | .08237 | .07597 | .083494 |
| Adaptive mixture | .09037 | .07793 | .07432 | .07396 | .06959 | .077233 |

The remaining means were .178867 at zero, .250000 at half, .094133 for last paid, .085409 for last four, .094396 for action plus initial bit, .115849 for slow continuous, .119614 for slow rounded, and .154785 for the clock observer. A5 beat persistence and action add-half in all births. It lost to the mixture in all five. None of the external observers had a connection to PAULA.

| Stratum | Positive / bits | A5 | Mixture |
|---|---:|---:|---:|
| Movement, intended pointer | 1,631 / 2,222 | .11607 | .16426 |
| Movement, remaining pointers | 303 / 6,666 | .07568 | .05667 |
| Pause | 121 / 2,600 | .07021 | .05613 |
| High outcome | 2,055 / 2,055 | .21837 | .28794 |
| Low outcome | 0 / 9,433 | .05241 | .03121 |
| Before first exposure to the action | 120 / 800 | .25000 | .19077 |
| One to three prior exposures | 385 / 2,376 | .08942 | .08361 |
| Four or more | 1,550 / 8,312 | .06394 | .06447 |
| Before first boundary | 656 / 3,920 | .09874 | .07820 |
| Middle period | 687 / 3,832 | .07307 | .07872 |
| Final period | 712 / 3,736 | .07465 | .07521 |
| Calendar boundary by endpoint | 29 / 160 | .17710 | .17650 |
| Calendar boundary only during later credit | 2 / 8 | .07812 | .00093 |
| No crossing | 2,024 / 11,320 | .08108 | .07612 |

Half of each crossing group had unchanged connections. The eight late-credit targets represent the same pre-boundary start twice at seed 77, once in YYX and once in YYY. Action exposure and phase are correlated. The selected pointer is labeled by the evaluator using the actual cable. The stronger performance at that pointer cannot be selected online with that label. The pattern suggests testing how a shared background prediction can coexist with rapid, action-specific changes. It offers no evidence yet that the proposed separation would improve behavior or overall error.

## Evidence and reproduction

The [arm source](https://github.com/arterialist/living-hardware/tree/0188509262d18c6cc1ca5cbfaf8834d689e3fc86) ran beside [this core](https://github.com/arterialist/neuron-model/tree/88fbc0e79069efef05a83bb1a61fe181f6d012a3) with its sparse extension. Recordings, expanded tables and run receipts stay outside source control. A preliminary source snapshot was superseded before enrollment by revisions to the offline scorers and their tests. The design and graph were unchanged. Use clean corresponding source trees, Python 3.13.12, MuJoCo 4.0.0, and the imported NumPy 2.4.4 on macOS arm64. The dependency inventory also lists a second installed NumPy. Preserve the same Python and native builds between passes. Run from the arm root, with the sibling core importable and the path of this report's [supplement writer](scripts/describe_revisit.py) supplied as `WRITER`. The writer is a later, read-only addition. The actual runs used five simultaneous single-thread workers, one for each seed. The following serial form preserves the within-seed order.

```sh
set -eu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export PYTHONPATH="$PWD:$PWD/../neuron-model"
export PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
root=$(mktemp -d)
mkdir "$root/data"
for seed in 11 23 44 77 101
do
    python -m scripts.revisit_study "$root/data/$seed" "$seed"
done
for seed in 11 23 44 77 101
do
    python -m scripts.revisit_study "$root/data/$seed" "$seed" --verify
done
for pass in 1 2
do
    python -m scripts.revisit_score "$root/data" "$root/score$pass"
done
diff -rq "$root/score1" "$root/score2"
python "$WRITER" "$root" "$root/tables"
```

Each pass had 805 lives, 805,000 settlement steps and 24,150,000 closed-loop ticks plus the separate interventions and integrity checks. Verification compared complete electrical and physical evidence using saved excerpts, compact rasters, state and contact digests and reconstruction. An independent reader recomputed primary measures from the recorded evidence without importing the study modules. It checked archived summaries and excerpts for the dense physics. Full physical reconstruction belongs to the duplicate execution.

| Stage | Wall seconds | CPU seconds | Largest worker RSS, bytes |
|---|---:|---:|---:|
| Record | ≈717 | 3,531.33 | 613,482,496 |
| Full verification | ≈733 | 3,556.45 | 497,860,608 |
| Score one | 127.09 | 121.38 | 188,727,296 |
| Score two | 116.17 | 113.41 | 173,228,032 |

Of 3,562 measured worker-seconds in the first pass, physical alternative checks used 1,541, other inspection 706, and the online loop 1,100. Within that loop transduction, brain and motor readout took 618, main-body physics 289 and observation 187. Residual time includes instrumentation. Peak worker values are separate from simultaneous peak memory.

The two recorded score directories matched byte for byte. SHA-256 of `score.json` was `369284a0ac76374c41782aff5a89da80f44378032492cab42e8df85977192659`. Exact digests include environment and execution provenance and can change on a new run. The two supplemental exports agreed as well. SHA-256 of `tables.json` was `f2032a7c36a2c489b41a8af336807986fd46ad6e0c583df91193f1479536b0b7`.

### Supplement guide

The writer checks the two scored copies, manifests, details and compressed raw records. Sixteen gzip TSV files reproduce the finer splits. Structured fields use JSON. Indices are zero based. Times use 2 ms ticks unless stated. Divide forecast sums by the corresponding exposure in a stratum, pool within birth, then average supported births. Empty denominators stay missing.

* `models`, `stages`, `directions` and `waits` give vigor, early, late and combined comparisons, reciprocal routes, signs, ongoing bouts, empty slots, eligibility, ties, vetoes and capped waits.
* `brain`, `exposure`, `rhythm` and `return_loss` give population sizes and activity, current redistribution, pending starts, control checks, recovery and old-address payments. Rhythm rows index the pointer receptor. An earlier draft mislabeled that column as the motor. We corrected the header and repeated both exports. All other data tables were byte-identical.
* `body`, `efficacy`, `omissions`, `opportunities` and `mechanical` give physical summaries, fresh contacts, paired signed outcomes, actual and standardized doses, force, offsets, impulses, work and angles. Use `new` for deduplication, `right` and `after_right` for censoring. Candidate −1 denotes a calendar intervention. Use the cable, coil and sensor order of that birth for channel identities.
* `forks` records start identity, local and external counts, nominal assignment on playback, pending decisions, latency and branch condition. `specificity` includes full and forecast-matched alternatives. `forecast` gives the loss sums and outcome counts for all observers by action, key, phase, exposure and crossing.
