# A burst caused a dial to move. Did the arm learn to choose it?

**A4a · Simulated arm · Development pilot, 17 December 2026 UTC**

The effect of a movement was clear. The effect of learning on which movement the arm chose was harder to establish. With all four leads connected, each of 48 self-initiated trains drove its intended dial past the sensor threshold. From the same physical state, withholding the new commands through the endpoint prevented the event in all 48 cases. Replacing the incoming slider signals with those of another simulated arm removed that effect on all 37 tested movements. When the connected axis changed halfway through a life, **the first eight subsequent movements still used the old axis**.

This is one target birth and one donor, with repeated conditions. The [registered](INITIATIVE_PILOT.md) mechanical and exposure gates passed. It would be premature to call this a demonstration of adaptive choice, a causal self-model, a six-axis skill or a result on hardware.

## What moves the arm

The [729-cell PAULA graph](INITIATIVE.md) contains four competing movement populations and an active pause. An innate set of oscillating cells, mutual inhibition and spike-dependent fatigue generate and limit activity. Only their initial phases depend on the birth seed. It has no programmed order of gestures. Actual spikes from the four motor populations drive signed moments on yaw and wrist pitch at 2 ms intervals. Springs and constant support stabilize the [MuJoCo apparatus](ARMATURE_REPORT.md). The other four joints are supported. Movements can touch four spring-loaded sliders, each connected through a coil to one of four rotating pointers. The agent senses joint stretch, slider displacement, normal load and pointer positions. It gets no wiring labels, switch announcement or action reward.

Every 24 ticks the circuit forecasts the four future pointer bits that may accompany each of five possible starts. A start occurs 9–32 ticks after the associated query Q. The endpoint at Q+168 is latched from mechanical row Q+167. The actual current train can already be over then. A returned action and context select the local synaptic update at Q+170. Movement forecasts compete after subtracting the forecast for an active pause separately at each pointer and retaining positive excess. The comparison and preference for positive differences are innate. The associations start at half. Selective exposure, saturation and an unvisited alternative can distort comparisons.

## Same body, two possible currents

At every eligible movement and pause we copied the complete simulator just before onset, including filtered motor activation, pending mechanical state and sensory latches. In the first copy we replayed the recorded commands through the endpoint. Positions, velocities, forces, contacts and ending state had to agree. On the second copy we set only the four incoming motor bits to zero, leaving stored activation to decay. Each copy supplied its own preceding key displacements to its connected coils. Both copies got identical donor input for disconnected leads. These isolated copies supplied no signal back to the subject.

Count a response on the **intended** pointer born of the actual cable and coil mapping. This index is calculated only during analysis. Each pair below lists whether the measured bit crossed its threshold at the endpoint with and without the actual command train. A one with both inputs indicates an event the movement did not need to cause.

| Life and physical route | Movements | 1,0 | 0,1 | 1,1 | 0,0 |
|---|---:|---:|---:|---:|---:|
| Live, connected | 48 | 48 | 0 | 0 | 0 |
| Detached, donor | 37 | 0 | 0 | 5 | 32 |
| Exchange, local before switch | 16 | 16 | 0 | 0 | 0 |
| Exchange, local after switch | 7 | 7 | 0 | 0 | 0 |
| Exchange, donor throughout interval | 21 | 0 | 0 | 3 | 18 |
| Exchange, changed mid-interval | 1 | 0 | 0 | 0 | 1 |

All 130 movement and 41 pause comparisons were present. Continuous differences on pointers disconnected throughout the tested interval were zero to recorded precision. Pauses supplied zero new motor commands. Residual actuator activation could still decay. Their omission copies repeated the entire physical history. The detached arm reproduced the donor pointer angles exactly, even while initiating its own different movements. The common donor is a dependence between lives. Its trajectory does not match the marginal distribution of every target life.

**Prediction before the movement.** In an exploratory count, the intended dial received at least six of eight spikes on 44/48 live movements and 19/23 connected exchange movements. All 48 live movements succeeded mechanically, including the first exploratory trials with an uninformative forecast. In the detached condition the intended pointer sometimes happened to be high under both interventions. The difference between these two cases is invisible if we score only whether an event happened after a movement.

## Choice after the change

Physical sliders 0 and 1 were local through row 11,999. At 12,000 they became donor-driven and sliders 2 and 3 became local. The opposing motor leads reversed and permuted the apparent order. The first half favored channels 2 and 3, which then lost control. The movement at 11,898 crossed the change, ending at 12,044 exclusive. Its Q was 11,881. This was the sole crossing event in the intact exchange life. A similar crossing occurred in the rotated-pause condition. All starts stay in their onset half.

| Intact exchange | Movement 0 | 1 | 2 | 3 | Active pause | Entirely connected movements |
|---|---:|---:|---:|---:|---:|---:|
| First half | 3 | 2 | 13 | 4 | 7 | 16/22 |
| Second half | 0 | 7 | 10 | 6 | 6 | 7/23 |

Motor 1 started at 16,233, 8.466 s after the change. This was the first post-switch use of a newly local lead. The other newly local lead never started in the second half. The old consequences persisted in some of the forecasts. For example, on the first subsequent movement at 12,246, the previously reliable pointer received 7/8 report spikes and stayed low. This illustrates how a preferred action can keep being sampled while another is rarely tried.

An intact specific preference is **not established**. With the pause reports rotated, the arm still used the new axis seven times in the second half. With the return from predicted gain to proposals cut it did so five times in just seven movements. The latter control had 22 complete pauses in this half. It could learn associations and never use them for movement. Total activity, sampling, predictions and causal choice must be separated.

### Descriptive forecast error

Squared distance of the initiated candidate's actual report fraction from the measured future bit, averaged over the four pointer channels and all starts with measured endpoints. Persistence repeats the pointer bit at Q. Constant half has error 0.25. Lower is better. The first and second half use onset time. These are different self-selected histories.

| Life | Movements | Pauses started | Scored starts | PAULA | Persistence | PAULA first / second half |
|---|---:|---:|---:|---:|---:|---:|
| Donor | 47 | 9 | 56 | .03599 | .20982 | .064 / .008 |
| Live | 48 | 8 | 56 | .03599 | .21429 | .066 / .006 |
| Detached | 37 | 20 | 57 | .12541 | .15351 | .147 / .104 |
| Exchange | 45 | 13 | 58 | .11321 | .20259 | .117 / .109 |
| Frozen | 20 | 38 | 57 | .25000 | .15351 | .250 / .250 |
| No return to proposals | 20 | 38 | 57 | .08553 | .15351 | .101 / .070 |
| Rotated pause | 48 | 9 | 57 | .13925 | .19298 | .146 / .132 |
| No initiative | 0 | 0 | 0 | — | — | — |

Persistence did better than PAULA on live pauses (0 versus .05078) and donor-driven movements within exchange (.09524 versus .16704). The movement-only errors in live, detached and exchange were .03353, .14823 and .12569. Exchange movements whose leads stayed connected had error .08220. The full table exporter gives both halves, all strata, prevalence and all individual starts. Improved average error can result from moving less, producing easier outcomes, or learning a donor's regularities. This pilot supplies no competitive prediction claim.

**Exploratory rival suggested in independent review.** A simple causal frequency estimate beat the arm's report on every life with starts. For the same candidate and pointer, use (past highs + ½)/(past observations + 1), with no split by current pointer state. No outcome from the current or a later movement enters the estimate. It scored .03469 live, .11460 detached and .10416 in exchange. Repeating just the last completed outcome for this candidate, starting at half, scored .02232, .17105 and .10776. Always predicting low scored .08333 detached. All three are external comparisons on exactly the same opportunities, never decision inputs. The [exporter](scripts/initiative_tables.py) includes the 398 per-start comparisons as an exploratory table. The frequency result motivates testing whether splitting already sparse experience by an additional context costs more than the context contributes.

### Which step changed the prediction?

This second exploratory analysis holds the arm's history and chosen candidate fixed. First pool all previous outcomes by candidate and pointer. Then split those histories by the individual pointer bit at Q. At either resolution we can keep the frequency as a fraction, round to the nearest eighth with ties upward, or apply the bounded synaptic updates at eight thresholds. For j = 0,…,7, the initial weight in units of 1/128 is 71−2j and each payment adds 16y−2j−1. A comparator reports at 64 or above. As an arithmetic observer, accumulating the signed increments without clipping counts the thresholds reached by the frequency estimate, exactly the rounding rule above. Physically lifting PAULA's bounds would be a different experiment. For example, after 12 positive payments the first unbounded weight would reach 251/128. The negative teacher would leave 123/128, enough to elicit a spike that changes the subsequent update sign. Both computations consume only prior available outcomes.

| Life | Pooled fraction | Pooled eighths | Pooled bounded | Split fraction | Split eighths | Split bounded |
|---|---:|---:|---:|---:|---:|---:|
| Donor | .034613 | .035993 | .035993 | .034613 | .035993 | .035993 |
| Live | .034692 | .035993 | .035993 | .034692 | .035993 | .035993 |
| Detached | .114595 | .113555 | .113555 | .126242 | .125411 | .125411 |
| Exchange | .104162 | .105334 | .104122 | .112975 | .113820 | .113214 |
| Frozen | .078524 | .078262 | .078262 | .084554 | .085526 | .085526 |
| No return | .078524 | .078262 | .078262 | .084554 | .085526 | .085526 |
| Rotated pause | .134671 | .136033 | .134320 | .139528 | .140968 | .139254 |

The last column reproduces every actual selected report in each learning life. Frozen is a hypothetical learning observer on a frozen history. Its actual constant score was .25. Splitting the frequency raised error in five lives and left live and donor unchanged. In live the entire gap to frequency came from rounding. Despite many truncated updates across all synapses, for **only 4 of 1,364 chosen pointer forecasts in the six learning lives** did bounds change the rounded answer. One occurred in exchange at tick 23,573 and three in rotated pause at 20,951, 21,296 and 23,389. In both histories the bounded score improved slightly. These are onset rows. On all 20,000 candidate-pointer reports in exchange an independent exploratory check found 81 differences between the split bounded and rounded observers. Each took total positive excess from seven to six and left both facilitation spikes unchanged. Pooling the bounded histories instead changed 2,120 reports and 421 of the 4,000 movement gain levels. A real change of wiring could alter which actions are sampled. This diagnostic alone cannot attribute the persistence of an old preference to clipping.

## Exposure, body and limits

Each life lasted 48 seconds. Of 1,000 query pulses per life, 999 had a complete start window and 993 were old enough to have been paid by the end. Across lives the 400 actual starts were all marked. There were no outstanding accepted proposals without a start. Two final pauses, one each in frozen and no-return, were truncated and lacked endpoints and teaching. The other 398 starts had teaching on four pointers each. Only 341 of these changed evidence weights. The 57 observed teaching events in frozen changed none. The recorded weights changed at 8,141 individual address contacts across all updates, counting repeats. There were 3,217 attempted increments beyond a bound. The live arm had zero payments to the initially high pointer contexts. It cannot establish that those contexts were learned.

| Life | Start phases /24 | Complete length in ticks | Min start gap | Peak N | Normal impulse N·s | Absolute work J | Clipped low / high |
|---|---:|---:|---:|---:|---:|---:|---:|
| Donor | 22 | 136–212 | 320 | 1.199 | 10.873 | 16.768 | 461 / 131 |
| Live | 22 | 132–212 | 332 | 1.180 | 11.718 | 14.775 | 448 / 132 |
| Detached | 22 | 132–212 | 318 | 1.199 | 8.770 | 13.033 | 417 / 0 |
| Exchange | 21 | 130–212 | 311 | 1.120 | 9.873 | 11.497 | 432 / 47 |
| Frozen | 22 | 130–212 | 319 | 1.082 | 5.633 | 6.359 | 0 / 0 |
| No return | 22 | 130–212 | 319 | 1.082 | 5.633 | 6.359 | 711 / 6 |
| Rotated pause | 23 | 130–212 | 311 | 1.180 | 11.140 | 13.327 | 390 / 42 |
| No initiative | 0 | — | — | 0 | 0 | 0 | 0 / 0 |

All 265 movements contacted their intended keys following unloading. None contacted a second key. Each gate requiring two completed bouts per candidate, 12 phases, 80% contact and 80% connected effectiveness with at least 10 opportunities passed separately in live and exchange. There were 21 movement intervals in which the peak between release and the next start or tape end exceeded the peak during current commands. Frozen and no-return contributed seven each from identical motor trajectories. The duplicated values are dependent. No peak exceeded 5 or 10 N in these nominal lives. There were 42,340 contact rows (42,330 with positive normal force), no unanticipated contact partners, no range or soft-stop excursions, no limited support efforts and no solver warnings. Minimum conservative clearance was about 98 mm. Peak arm speed was below .86 rad/s. The nominal result cannot overturn the [higher loads and missed events under other conditions](RELEASE_REPORT.md).

In live, counted joint stretch first occurred 46–78 mechanical rows after command onset, contact after 78–99, counted key displacement after 86–109 and counted pointer displacement after 105–129. Receptor input followed one tick later. In exchange the corresponding ranges were 50–78, 79–99, 87–108 and 0–223. Only 28 of 45 exchange movement intervals had a pointer reading above threshold on the intended channel between onset and the next start or end of observation. A zero delay here indicates that a pointer can already be high. Load sampled in this simulation is an observation of normal force. The brain lacks an independent safety controller or a hardware calibration.

## Evidence and reproduction

[Arm freeze](https://github.com/arterialist/living-hardware/tree/17257fa5337ee3af4a5804e4f5e8ae2202acb752) · [Core freeze](https://github.com/arterialist/neuron-model/tree/1b0038a78d3951a30286346d6fb6c8e17592e951) · [Physical comparisons](scripts/initiative_effect.py) · [Independent recurrence checks](src/initiative_audit.py) · [Descriptive tables](scripts/initiative_tables.py)

We used Python 3.13.12, NumPy 2.4.4, MuJoCo 4.0.0 and one numerical thread. The source recorder inventory also listed a second installed NumPy distribution. The version above is the imported one. There were 192,000 post-settlement ticks, 2,181,801 neural spikes and 14,331,717 internal synaptic receipts across eight lives. The physical records include the 1,000-step settlement per life separately. The online recorder stored transducers, inputs, packed spikes, commanded motor bits, filtered activation, physical state and contacts. Fresh afferent replay reconstructed the 12 graded fields at 17 contacts and every tick's two address weights on each of 160 evidence cells. These off-line histories are checked against the recorded raster and an independent integer ledger. We retained block hashes, waveforms at selected events and address histories at teaching opportunities. The per-tick raw graded values require regeneration. Matched-prefix tests changed future inputs after the common prefix. An earlier recorder draft could score incomplete branch sets and mishandle modeled servo limiting. Independent fault tests and corrections preceded the first coupled run.

The live loop took 1.089 s wall for 48 s of simulated time, including .609 s for conversion, brain and motor output, .286 s for physics and .188 s for observation. Its CPU time was 1.093 s. Observation checks, including diagnostic forks, took another 1.395 s and archiving .475 s. For the entire single-process acquisition, wall time was 18.57 s, CPU 18.45 s and peak RSS 512,475,136 bytes. Independent re-execution took 15.28 s wall, 15.31 s CPU and peak RSS 519,897,088 bytes. Replay checked exact arrays, all paired branches, receipts and score identity. The common manifest SHA-256 was `1c5e299e64ca8d7b348f1b4ee7afc322d566670717ccf7bda3933f1b028195a8`. Rebuilt libraries, dependency inventory or a different solver platform can change this identity.

Run from this arm repository with a sibling neuron-model checkout containing the specified commit. The example uses the frozen core build and a temporary environment with MuJoCo. The table exporter is post-acquisition.

```sh
set -eu
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
tables="$PWD/scripts/initiative_tables.py"
work=$(mktemp -d)
echo "$work"
mkdir "$work/paula-so100" "$work/neuron-model"
git archive 17257fa5337ee3af4a5804e4f5e8ae2202acb752 | tar -xf - -C "$work/paula-so100"
git -C ../neuron-model archive 1b0038a78d3951a30286346d6fb6c8e17592e951 | tar -xf - -C "$work/neuron-model"
cd "$work/neuron-model"
uv sync --locked --python 3.13.12
export PYTHONPATH="$work/paula-so100:$work/neuron-model"
uv run --no-sync --with mujoco==4.0.0 python -m scripts.initiative_pilot ../data
uv run --no-sync --with mujoco==4.0.0 python -m scripts.initiative_pilot ../data --verify
cmp ../data/manifest.json ../verify-*/manifest.json
.venv/bin/python "$tables" ../data ../tables
```

## A more informative next experiment

Test multiple independent donors, initial phases, physical arrangements and hidden switches against unchanged copies. At identical instants probe the effect of each possible movement, including rarely selected actions, on isolated physical copies. Test whether the movement chosen is the one with stronger measured effect. Separate acquisition of pause evidence from its use by changing only the relevant projections in matched neural branches. Include a comparison that preserves total drive. Keeping prediction, use and mechanical efficacy separate matters here because a direct contact can succeed while the subsequent choice remains biased toward an obsolete action.
