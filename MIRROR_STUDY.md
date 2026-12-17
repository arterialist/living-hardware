# A6a • Can a simulated arm use the consequences of one movement to choose another?

Frozen development experiment · 17 December 2026 UTC · [Circuit and prior evidence](MIRROR.md) · [Shared protocol](https://github.com/arterialist/neuron-model/blob/ba70e08/RESEARCH_PROTOCOL.md)

## Claims and alternatives

A joint excursion can persist passively. Another arm can produce a similar signal. A learner might predict these signals and still fail to use them. We therefore ask three separate questions.

1. Does the neural estimate identify the powered stream more often than a disconnected comparator?
2. Does accessing the estimate make a spontaneous movement more likely to cause the effect preferred just before that movement?
3. If only one motor pair can train the estimate, will the other pair benefit when the two joints share a powered stream? If that common-source assumption is violated, does the advantage reverse?

A concurrent evaluation tests forecast quality. Strong predictions and a useful decision are separate claims. This study cannot establish purposeful investigation, conscious ownership, visual recognition, novel goals, transfer without prior exposure to the target movements or safe physical behavior. A stronger matched conflict test requires its own registration.

## Fixed cohort

Use [this exact inventory](scripts/mirror_plan.py) with the [fixed recorder](scripts/mirror_record.py) and [MuJoCo body](src/mirror_body.py). Births 11, 23, 44, 77 and 101 supply independent pacemaker draws. Each birth runs with and without the two posts. All 8 signed assignments of two motor pairs to pan and roll and both assignments of live and recorded stream to banks A and B appear in each main panel. No subject sees the labels. Each life takes 24,000 ticks, 96 seconds from a single birth, after 1,000 settling substeps. Retain the first and last observations and every opportunity between them.

In each birth and physical setting the following 378 lives run in this order.

| Panel | Lives | Sensory connection and purpose |
|---|---:|---|
| root | 1 | Intact with both banks wired to itself. A separate birth with offset 1,000,000. |
| sender | 1 | Intact with one live bank and the frozen root tape. Offset 2,000,000. Freeze its own encoders before every recipient. |
| free | 272 | Seventeen anatomies × eight assignments × two orders. One live bank and the same independently born sender. |
| split | 64 | Four restricted anatomies × eight assignments × two orders. The live roll channel occupies the opposite bank to the live pan channel. |
| double | 8 | Intact with two copies of its own live signal, one per assignment. |
| ghost | 16 | Replay of the exact previous intact free recipient's physical encoders alongside that recipient's sender, no sensory connection to the acting body. Identical birth. |
| unrelated | 16 | The same two frozen tapes, a different recipient, offset 3,000,000. Neither tape can be controlled by the recipient. |

Root and sender use fixed assignments by birth index, declared in the inventory. Store both lineages. Same clock, causal age, physical fixture, quantization and tape length. No search for frames. The unrelated recipient can still happen to move in phase with a recording. Exact ghost reproduction is required by determinism. A successful ghost replay **precludes** an unconditional inference about causal ownership from the behavior alone.

The 3,780 lives, shared donors, synchronized clocks, mirrored inputs, forks and duplicate executions supply five independent birth clusters. Aggregate numerators and denominators within birth. Show individual births, between-birth spread, both setups and both polarities. Require each gate in all five births. No post hoc rescue by averaging births or excluding a rig. No continuation based on a score. Technical failures retain their partial records and block analysis of the affected cohort until repaired and independently repeated.

Engineering-only fixtures include 6831, 8259, 9051, 9064, 9282, 9403 and 9513. The last two are constructed by matching a pulse sequence to known oscillator phases. They test the computation and are permanently excluded. No study data may select the timing, cutoff, architecture or claim threshold.

## Controls

[The PAULA graph](src/mirror.py) supplies a one-clock learner with local modulatory inputs and explicit axonal delays. All variants have the same pacemaker phases. All except `brief` share exactly the same simulated preference spikes. No free-life controller receives a command target, cable map, cursor, score or memory from a script.

| Variant | Operation at birth | Interpretation |
|---|---|---|
| intact | Two learned estimates, local comparison, preference-dependent motor bias | Candidate |
| frozen | Set both learning rates to zero, preserving the initial half prior | Silence learned evidence |
| no_return | Zero movement gain from all support relays | Same motor law as frozen. Check equality, count once. |
| no_initiative | Remove all intrinsic motor pacemaker drive | No movement or active pause expected |
| no_reliability | A query pulse opens both gates independently of reliability | Unconditional access to specific predictions |
| swap_reliability | Exchange only which learned bank authorizes an action | Misassigned trust |
| swap_forecast | Exchange signs only at prediction retrieval | Inappropriate predicted effect |
| swap_preference | Exchange signs only at preference retrieval | Same support as swap_forecast, by the OR symmetry. Check equality, count once. |
| swap_muscles | Route support to the antagonist proposal | Wrong direction |
| swap_credit | Cycle the four onset addresses that train specific predictions | Incorrect motor credit. The actual start still selects the commitment. |
| common_return | Distribute the same total excitation evenly among four leads given the same support pattern | General vigor. Thresholds can change the count of proposals. |
| brief | Reduce recurrent efficacy in the preference circuit | Persistence sensitivity |
| delayed | Shift both prediction and commitment receipts by 48 ticks | Longer sampling delay, also a different learning target |
| first_only, second_only | Supply reliability commitments solely from the named pair | Restrict acquisition, preserve access |
| first_swapped, second_swapped | Same source restriction with exchanged retrieval | Reverse learned influence |

A fixed anatomical restriction cannot show how much of an individual intact choice came from that source. The split panel deliberately violates the innate grouping of related effects into one bank. A reversed advantage diagnoses an assumption of shared origin. Coupling or an axis-mismatched positive prediction can also produce an apparent transfer. Count credits that concern the other physical axis. The gate here concerns **source pair restriction** only.

## Primary measurements

Use zero-based neural time. Queries occur at Q = 1 + 24n. Early means Q < 12,000. Late means Q ≥ 12,000. Score the late period. Show early measurements separately. Require Q+216 < 24,000 for both periods across **all** treatments. Thus the complete periods contain 500 and 491 queries. Count censored onsets and still-active bouts. A query with no start contributes zero to calendar allocation. Never discard an active pause, missing preference, failed trial, abstention, conflict or command that misses.

* At Q+4 record the transmitted preference, each eight-spike forecast and the reliability report sent at Q−17, before any wiring permutation. The first query has only the half prior. Code at least five of eight as a positive assertion. For identity assign +1 when only the powered bank is positive, −1 when only the other is positive and zero when both agree. The identity statistic is ½ plus half this mean across all queries. For disconnected controls use the **former** powered bank as reference. In split preparations the recorded side denotes pan only. Do not interpret a unique identity there.
* The initiation associated with Q starts in Q+9…32. Record the active preference at onset separately. Compare the physical outcome at Q+168 for all anatomies, even delayed. Replay exact conditions independently. In additional copies preserve integration state, activation, stale samples, velocity and ongoing motor tails through onset. Confirm unchanged motion and all contacts first. Replace just this command by zero or by each of the four possible directions for the actual duration, matching even the duration of an active pause. Record the actual and altered positions at both horizons. No sensor tape can respond to any intervention.
* The intended motor sign is a property of the hidden cable used only by the scorer. A movement is effective if the receptor on its physical axis corresponding to its actual motor sign fires with the movement and is silent on omission. An active pause is never a movement. Score +1 for an effective movement satisfying the Q+4 preference, −1 for an effective movement causing its opposite and zero otherwise. A movement on a different joint contributes zero. This criterion protects against passive carry-over. Report signed displacement, exposure, proposals and force separately.
* Divide the signed sum by all queries (`calendar`), all starts including active pause (`value`), and movement starts only (`conditional`). For the restricted groups count just the signed sum on the **other** motor pair divided by all queries with a preference on its axis (`axis`). A direct opportunity in the support requirement below means a start on that pair during such a preference. Report denominators and changes of vigor. For alternatives include the number of starts at which some matched-duration command would have realized the preference.
* On intact and both restricted direct free treatments, fork the original PAULA executable and queued events before Q−16. Test all complete Q ≥ 25 with at least one tick of possible acceptance under the original history in Q+7…30. The first eligible tick is unaffected by a same-query intervention. Compare sham, trust cut A, trust cut B, both trust projections, all learned support returns and both trust projections one tick late. Check that unchanged clones match every spike and all 14 sentinel traces. Match afferents, preference, forecasts and recurrent trust reports. Resolve any start whose causal proposal lies in this window. A whole window without a start counts zero. Score direction by the cable alone, without claiming efficacy of the counterfactual movement. New sensor information cannot arrive through the next query's support route until after this decision window. Do not extrapolate these branches to a later behavior or infer causality from subsequent divergent input.
* For external forecasting use all eight forecast bits on every complete chosen candidate, active pause included. Predict before the mark, settle on due query, measure mean squared probability error (Brier score per bit). Show powered and positive-bit strata. [Comparators](scripts/mirror_bench.py) include persistence, base rates, last outcome, recent and action-specific estimates, current context, clocks, slow and fast local recurrences, adaptive exponential weighting and an observer given the eight ideal cable hypotheses. Report the matched-rounded PAULA recurrence as an identity check. The wiring observer fits all assignments on the past matured outcomes, with weights proportional to exp(−2 times cumulative summed squared errors). None influences the learner.
* Compare the raw gate with independent external bank classifiers. All use only previous or current samples. Two use fit to issued commands and matured consequences, four use time without changing bits, threshold occupancy, magnitude of the last encoder change at each query and squared amplitude. Report both orientations of motion-only contrasts descriptively. These are observational baselines for nuisance signals. No assertion of optimality is licensed.

## Decision rules

All numerical gates are conjunctive **within** a question and across the five births. Failure of any constituent blocks that claim. Equality with a necessary control fails a claim of benefit. Undefined denominators fail their gate. Count support floors once per mirror pair, using equality of the two relabeled records. The thresholds represent minimum effects chosen prospectively for this development experiment. They are not significance tests.

| Question | Requirement per birth, late |
|---|---|
| Arm efficacy | At least 80 movements after collapsing bank relabelings. At least 80% effective. |
| Powered identity | At least .75 identity and at least .15 above unrelated replay. |
| Directed use | Beat absent return, common return, swapped muscles, rotated credit, swapped forecast and swapped reliability. Strictly higher calendar score and at least .08 better both per start and per movement than **each**. |
| Acute retrieval | At least 80 mirror-collapsed eligible queries and at least 10 changed choices on live trust removal. At least .02 better signed allocation per opportunity than the live and both-bank cuts, and less than .01 disadvantage against the tape cut. A late cut must preserve the choice. |
| Added reliability | At least .02 better per start and strictly better per movement and calendar than opening both gates. |
| Predictive advantage | Lower Brier error than every distinct rival. |
| Cross-pair allocation | Test first and second as sources separately. Require ≥20 mirror-collapsed direct opportunities per cell of the two-by-two contrast. For direct minus swapped trust, require at least +.005 per preferred-axis query in shared-source worlds and at most −.005 in split-source worlds. Require **both** directions for reciprocal transfer. |

Sensor attribution requires arm efficacy and powered identity. A claim that the learned reliability gate improves action choice additionally requires directed use, acute retrieval and added reliability. We report the narrower results even when the joint claim fails.

## Integrity, storage and reproduction

Check every trajectory [electrically](src/mirror_audit.py) and [mechanically](scripts/mirror_effect.py). Archive the graph in population, cell and dendritic port order. Preserve the entire input, encoder sequence, little-endian packed spike raster, action train, physical activation-derived motor moments and command, contacts, solver boundary states, pre- and post-start samples, each estimate at every address payment, releases, instructors and all relevant clocks. Compare all eight parallel contacts per estimate and both synapses at every payment and both boundaries. Reconstruct all updates independently. Check rational threshold decisions separately. Any difference disallows a claim of exact equivalence. The empirical score uses the actual executable. Check for warnings, contact partner, substep age, count thresholds, force saturation, energy, collisions, signs and full graded state at 14 sentinel contacts. Require identical electrical behavior after bank relabeling and ordinary control equivalences. A post hit by itself supplies no label.

[Archival reconstruction](scripts/mirror_archive.py) uses the stored currents, impulses, versioned solver, initialization and graph to reproduce all substeps and sentinel fields. Check time samples plus the full SHA-256 digests. For both donor lives and side A intact free subjects also store dense substep and sentinel arrays. Compact alternative branches carry endpoints and replay checksums. Every life is run again from birth independently. The two records, anatomy and physical digests must match. A second execution is an integrity check. It does not add observations. Hash the instrument, code, PAULA kernel, physics libraries, meshes, dependencies, fixtures and evaluation in each environment manifest. Generated evidence stays outside version control.

Use the tested MuJoCo 4.0.0 environment with the sibling [neuron-model](https://github.com/arterialist/neuron-model/tree/ba70e08) checkout and compiled stream extension. From this repository, with that Python interpreter active, run the following. Parallelize only across independent birth and rig groups.

```sh
export PYTHONPATH="$PWD:$PWD/../neuron-model"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_mirror.py tests/test_mirror_study.py
python -m scripts.verify_mirror
for i in 0 1; do
    python -m scripts.verify_mirror_paths "$i"
    python -m scripts.verify_mirror_paths "$i" --exchange
done
root=$(mktemp -d)
for birth in 11 23 44 77 101; do
    for rig in 0 1; do
        python -m scripts.mirror_study "$root" "$birth" "$rig"
        python -m scripts.mirror_study "$root" "$birth" "$rig" --repeat
    done
done
python -m scripts.mirror_score "$root" "$root/analysis"
```
