# Which arm is mine when both move together?

A6b • Registered MuJoCo development study • [PAULA circuit](MIRROR.md) · [First design](MIRROR_STUDY.md) · [Research protocol](https://github.com/arterialist/neuron-model/blob/ba70e08/RESEARCH_PROTOCOL.md)

A recording made by another arm can appear perfectly linked to a new brain. Give both arms the same intrinsic rhythms and start them together. Reverse one of the muscles' connections. For a while both fit exactly. If the brain passively watches them, no method can tell which will obey a new movement.

The crucial test is what happens **after the brain does something the recording did not**. Can feedback from that deviation change how it uses the other muscle? And would a change to just that piece of evidence reverse what happens next?

## Why this is a different question

[Motor and proprioceptive signals in mormyrid fish](https://pubmed.ncbi.nlm.nih.gov/25429151/) and [turn-related input to fly visual neurons](https://pubmed.ncbi.nlm.nih.gov/26237362/) make the timing and direction of a predicted sensation important. [Infant–mobile coordination](https://pubmed.ncbi.nlm.nih.gov/37722059/) motivates examining pauses as well as movement. [Human cursor experiments](https://pubmed.ncbi.nlm.nih.gov/17500645/) separate control from successful performance. A [recent iCub study](https://pubmed.ncbi.nlm.nih.gov/42647591/) also explores sensorimotor contingencies through play. None establishes this robot's mechanism.

A6a asks whether a novel recording of spontaneous movement can be distinguished from a live source. Here *both* streams initially fit, including their timing. The [same 1,031 PAULA neurons](src/mirror.py) make predictions and allocate movement. No derivative, agency label, inverse controller, camera, script or external action selector is available. No contact or adaptation of a donor during a subject's life. The graph supplies intrinsic activity, preference, grouping of channels by bank, competition and two local learning opportunities. Choice of the cue for information gain is a separate question. A spontaneous departure followed by use of what it revealed is insufficient to establish that the departure was chosen to learn.

## Paired worlds

X is the target motor pair. Y is the source motor pair. They can actuate either physical joint, with unknown orientation. The scorer knows which is which. A restricted anatomy has its reliability commitment axons on Y alone. X and Y still both learn their own outcomes. An active pause makes no commitment in this anatomy. Both banks use the same encoder coordinates.

1. Independently generate two `no_return` donor recordings from the same pacemaker draw, with their own encoder signals duplicated. The motor trains have to match in full. Y has the same polarity on both. X has opposite polarity. Freeze both recordings before the other trials. This common birth creates statistical dependence by design.
2. In an opposing pair of worlds, power the arm with wiring A in one world and the arm with wiring B in the other. Substitute the other arm's fixed tape. X from A always occupies the first bank and X from B the second. A tied sensory plug keeps the Y channels in the same order. A split plug interchanges Y channels only. Crossing the plug never changes motor wiring.
3. In agreement, use physical wiring A for both bodies, with the matching A tape. Repeat the live side assignment, plug and neural assignment manipulations. Agreement still permits timing differences after a departure.
4. For each pairing compare the ordinary restricted return with the same reliability estimates connected in reverse. These are prespecified **anatomies**, fixed at birth. The opposing tied direct, opposing split direct, opposing tied reverse and opposing split reverse experiences test whether allocation follows the origin of Y evidence. A fully open gate, unrestricted intact learner, unrelated recipient and a playback with both physical links disconnected serve as controls. The unrelated case changes phases only, retaining both **the live connection and the donor**. That differs from A6a unrelated.

The first departure is the first difference in the four actual muscle commands from the donor schedule. A missing movement counts. An active pause versus quiescence alone does not count. Through that tick inclusive both paired brains have identical afferents, spikes, selected graded fields and motor outputs. Their corresponding powered bodies match their own archived histories up to dispatch. Require those identities even if neither ever departs. The [conditional proof](https://github.com/arterialist/neuron-model/blob/0993ef3680bef7410d8da47dcdca2f094483bb47/formal/Paula/Counterfactual.lean) describes the information limit. For an opposing choice with the same desire, a rule based solely on the common history cannot be right in both worlds. A first different action relative to the tape can cause a distinction, but cannot itself use the resulting evidence.

## Frozen schedule

Use the [ordered design](scripts/twin_plan.py) without exclusions. All worlds have constant wiring, fixed drag, springs, actuator gain, joint support and table. Half have the posts. Same sensors, birth, timestep and horizon as A6a. No intervening resets. Each completed life has 24,000 neural ticks and 48,000 mechanical substeps. Per group run two recording lives, eight opposing and eight agreement lives (live side × plug × readout), two ordinary unrestricted, two open, two with a new recipient and one fully disconnected playback. Total 25.

* The primary 128 independent birth seeds run from 8,100,000 through 8,100,127. Each block of 32 is a fixed independent permutation of source motor pair, target physical axis, X orientation, Y orientation and presence of posts. No favorable phase or frame search.
* Separately display seeds 11, 23, 44, 77 and 101 in eight environments each. These forty groups are a replication across familiar phases. Never count them toward the primary gates. Count neither identical prefixes nor multiple environments as independent births.
* The 168 groups give 4,200 lives and a second complete execution from birth. All analyses require a successful match of the complete independent runs. Keep a failed acquisition and its partial evidence. Technical defects require a repair and new independent execution of affected records. Stop at the registered horizon. No score-driven continuation or changes.
* Prior electrical and engineering fixtures remain excluded. At seed 9064 the 14,400-tick probe fixture uses different mechanics. The 1,104-tick custody check uses standard posts. The 9403 and 9513 electrode challenges have a causal effect but their first departure is **not** an eligible Y start. They do not answer the paired question.

## What counts as use

For each trial preserve late queries Q ≥ 12,000 with Q+216 < 24,000. Divide the sum of signed X effects by all 491 query opportunities. Score +1 only when a movement on X realizes its preferred signed physical displacement event at Q+168 and the event disappears on omission. Score −1 for causing its opposite. All other outcomes including Y, an unavailable opportunity or a missing preference count zero. Use the signal transmitted at Q+4. Also report intent coverage, active starts, dose, work and the proportion correct among X starts. All closures use the same mechanical tests as A6a.

Let T be the equal-weight mean over the two powered assignments in one condition. The interaction within an opposing or agreement group is

$$D=(T_{tied,direct}-T_{tied,reverse}-T_{split,direct}+T_{split,reverse})/4.$$

This tests sensitivity to the shared bank assumption. A positive interaction alone can arise from a simple co-occurrence readout. We also require agreement specificity and direct intervention. The separate identity statistic remains the proportion with unique correct permission plus half of ties. Ties include both banks silent. In agreement, the two sides of playback are symmetric before a deviation. In the split control the two joints have no common identity.

## A single local confirmation

In both direct tied restricted pairs score **all** qualifying Y receipts, never just successful future choices. Identify them after a life. The Y start at t must leave 2,400 ticks plus 168 ticks for observation. It must have committed to the same single Y sign on each bank and nothing else, that sign must match the motor's actual wiring, and the live effect must disappear under physical omission. A discordant receipt is one where the recorded side fails to confirm. A concordant receipt confirms on both sides. These conditions use only information through P = Q+168. No minimum future response, trust or X memory is required for enrollment.

Build an [electrical instrument](scripts/mirror_exchange.py) in a separate copy only. Fifteen PAULA cells route admission and valence between local comparisons and their reliability learners. Conduction through these cells takes two ticks. Delay the reliability oscillator taps by two and shorten their outgoing dendritic delays by two, so ordinary motor timing does not change. Before intervention require equality of all original spikes (36 cell histories appropriately delayed), and the corresponding 14 sentinel fields. Verify every sampled physical state and unchanged branch first. No host change to any live weight or membrane.

* A terminal block immediately before P+1 interrupts the repeated query signal on one axon. The current copy fails to arrive alongside the delayed previous one. The falling edge at P+2 routes just this one pair of packets to opposite banks. All later packets take their original paths. The omission control additionally cuts the crossed outputs. Sham cuts on the unused route and the same block one tick late must leave the original state unchanged in every subject cell. The late block affects the next empty packet.
* Look separately at the committed sign, gate value, incoming positive instructor, paid weight, new permission and the anatomically isolated projection. The actual instrumented payment is P+7,8 with readout P+9. At Q of a factual later X response, acutely cut either pair's return from reliability **before Q−14**, and X again before Q−13. A delayed positive potential is already on its way in the last case. Compare all delivered inputs through the first divergent command. This projection check conditions on a factual X choice. It cannot estimate an unconditional treatment effect.
* The pre-receipt trust v permits a change of the fifth comparator under a hit versus a miss exactly when 3/7 ≤ v < 36/49 in rational arithmetic. Rebuild each prior independently from all its actual earlier payments and check all eight bits. Preserve discrepancies from finite precision. With equal post-receipt permissions the first subsequent non-pause movement and all intervening active pauses must agree because no intervening movement can yet train either gate.
* In the three physical continuations (original, exchanged and omitted), let the subject keep receiving the actual consequences of its own movements until t+2,568 exclusive. Keep the recordings fixed. A branch must regenerate all mechanical samples. Evaluate its first new non-pause start before t+2,400, using that start's own preference. Retain pauses and no-response cases. Give Y zero credit, even if it satisfies a Y preference. Score the signed X effect against a new mechanical omission at that response. No movement or intervening Y scores zero.
* Within each pairing sum the original minus exchanged scores for discordant receipts, divide by two for equal exposure to both physical assignments, and repeat for omission. No receipt gives zero. This measures total influence per enrolled pair, including variation in how many exposures occur. Show conditional rates alongside it. Agreement retains potential timing information. Swapping two concordant signals should never change the motor train.

### Strong witnesses

A single-receipt witness in opposition requires that before Y both antagonists on X already predicted exactly their respective signs for the two banks with no other asserted effects. The new exchange has to reverse which bank alone is licensed. The same X forecast populations must still be present for both decisions. The ordinary response has to realize the aim, the other has to realize its opposite, both on X and effective relative to physical omission. Require the same sustained aim from each relevant Q+4 to its response, and the same aim at intervening query reports. Require unique matched support in each case, with the first change ordered from reliability estimate to report, match, X support, X proposal, acceptance and command. No earlier changed Y proposal or other motor divergence. Suppressing only the X projection must remove its support, the specific proposal and that decision in the ordinary window. Y and late cuts must preserve the choice. Report a missing mechanism even if the coarser signed score rose.

The strongest **paired first-departure witness** also requires all of the following in the direct tied opposing pair.

1. The first departure was a common new Y movement. Both worlds already had the conflicting two-sign X forecasts. The departure yielded qualifying discordant receipts in both and licensed the appropriate side in each.
2. The next non-pause response in both was on X. No preceding command divergence between recipients and no different X receptor spike through the first divergent command.
3. Both responses realize a common aim, maintained across their query reports. Each response must independently meet the single-receipt criterion, including the physical reversal under the exchange.

Record the first failed requirement for *every* pair. A later positive witness cannot substitute for this earliest one. For illustration use the first primary pair in registration order meeting the strongest achieved level, then the first failing example with a relevant opportunity. Label any illustration conditioned on success.

## Acceptance

Use [the scorer](scripts/twin_score.py) on the entire primary panel. A positive contrast requires a positive mean in every balanced block **and** a positive lower endpoint of a descriptive 95% percentile interval. Bootstrap 10,000 samples (seed 91907), drawing four independent births with replacement within each of the 32 physical assignments. Resample the entire group and every control together. A numerical guard of 10⁻¹² applies at zero and interval edges. These checks describe sensitivity to the simulated birth distribution. They are not population-level discovery claims.

| Question | Prospective gate |
|---|---|
| Bank assignment | In opposition, tied direct identity ≥ .75 in all four blocks |
| X allocation | In opposition, tied direct T ≥ .002. Positive T and positive differences from recorded absent-return movements and from opening both gates. |
| Grouping | Opposing D and opposing minus agreement D both positive and ≥ .002. Agreement D interval wholly within ±.002. |
| Unrestricted use | Ordinary unrestricted learner has identity ≥ .75 in every block with positive X-score differences from both open and absent return. |
| One-receipt mediation | At least 32 births with discordant receipts in each scene. Positive opposing exchange effect, positive opposing minus agreement exchange effect and positive opposing omission effect. At least four independent births with strict single-receipt witnesses. |
| First departure | Strong paired first-departure witnesses at four or more independent births. |

A claim of useful restricted cross-pair transfer requires assignment, allocation, grouping and mediation. The unrestricted and earliest-departure gates stand separately. No result establishes selective information seeking. Do not equate a positive signed choice with conscious self-recognition.

## Reproduce

Use the same software as [A6a](MIRROR_STUDY.md) with the [additional formal checks](https://github.com/arterialist/neuron-model/blob/0993ef3680bef7410d8da47dcdca2f094483bb47/formal/Paula/Counterfactual.lean). From the arm repository run with the activated interpreter. Group computations may run concurrently with bounded resources. Complete both runs before reading scores.

```sh
export PYTHONPATH="$PWD:$PWD/../neuron-model"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q tests/test_twins.py tests/test_twin_study.py
for id in 0 1; do
    python -m scripts.verify_mirror_exchange "$id"
    python -m scripts.verify_mirror_exchange "$id" --exchange
done
root=$(mktemp -d)
for id in $(seq 0 167); do
    python -m scripts.twin_study "$root" "$id"
    python -m scripts.twin_study "$root" "$id" --repeat
done
python -m scripts.twin_score "$root" "$root/analysis"
```

[Storage](scripts/twin_study.py) follows the compact A6a format. The two commands run the *entire* clocks, including the [coupled diagnostic branches](scripts/twin_cause.py), independently. Retain ordered graph parameters, currents, spikes, dose, driver trajectories, contact records, every local payment, boundaries, samples and digests of complete graded and physical streams. The fixed sources and recorded impulses can reconstruct dense values. Require identical samples and checksums. No real arm is connected.
