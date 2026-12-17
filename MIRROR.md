# Two streams of movement, one set of muscles

A6 · Prospective mechanism · MuJoCo only

[Shared protocol](https://github.com/arterialist/neuron-model/blob/ac288fc/RESEARCH_PROTOCOL.md) · [Earlier result](REVISIT_REPORT.md) · [Physical model](src/mirror_body.py) · [Neural model](src/mirror.py)

## Question

Can the consequences of movements made through one pathway influence which signals PAULA trusts when planning **another** movement? In the earlier apparatus, disconnecting a physical effect and replaying its exact measurements left the arm's behavior unchanged. Observing a correlation from outside a brain tells us little about whether that brain will act on it. Here the question concerns a neural population that learns from its own predictions and can alter later motor choices.

There is a hard limit. Two worlds with identical delivered receptor histories and the same birth state have the same brain state, by induction on neural time. No movement-free test can tell permanently indistinguishable worlds apart. Prior work includes [robots learning the appearance of their own bodies](https://www.sciencedirect.com/science/article/pii/S0921889008001085) and [adaptation through self-modeling](https://pubmed.ncbi.nlm.nih.gov/17110570/). Our preparation involves proprioception and self-generated motor commands. It has no camera, visual self-recognition claim or implication about consciousness.

## Biological starting points

* Combined motor and proprioceptive input contributes to the adaptive filter in the [mormyrid electrosensory lobe](https://pubmed.ncbi.nlm.nih.gov/25429151/). In [human movement adaptation](https://doi.org/10.1371/journal.pone.0322627), a motor prediction can matter even without ordinary movement feedback. These motivate a collateral of initiation and a subsequent local comparison. A present afferent, a motor command and its earlier predicted consequence have different origins.
* [Joint recordings of climbing-fiber and local inhibitory activity](https://www.nature.com/articles/s41586-026-10220-4) and [experiments on synchronized cerebellar input](https://www.nature.com/articles/s41593-026-02268-2) motivate separating a prediction from the conditions under which it affects other cells. The proposed comparison is a computational hypothesis. We make no claim of reproducing that cell physiology.
* [Recurrent activity in a frontal–thalamic loop](https://doi.org/10.1038/nature22324) motivates maintaining an intended effect until a movement opportunity. [Zebrafish exploratory turns](https://pubmed.ncbi.nlm.nih.gov/27003593/) motivate competing pools with intrinsic activity. We reuse the existing [initiative mechanism](INITIATIVE.md) and specify an additional competition that is independent of the motor leads. There is no optimization of a supplied reward.

## Apparatus

One simulated six-joint SO-ARM100 receives an efferent volley every 4 ms. Two antagonist pairs innervate pan and wrist roll under an unknown signed permutation. Exactly one motor population may be active, or none. Torque is ±1 N m before a 24 ms first-order filter. A quiet command supplies zero drive to this filter. Both axes have passive springs and damping. The other four retain constant mechanical support at the same neutral configuration. Support gets no neural or sensory feedback from the experimenter. The fixed jaw carries a light probe. In some worlds it can physically contact two posts. Mechanics use two 2 ms integration steps per neural tick. After 1,000 settling substeps the clocks start once. The setup is a simulated preparation. There is no physical-arm interface here.

Two **anonymous** banks each carry just the two virtual encoders. One comes from the powered arm. The other is a fixed tape of a separately born arm with the same support, sampling, units and motor opportunities. A hidden connector assigns the live wire to A or B. Both streams are sampled at the same rate, one integer count per $2\pi/4096$ radians. The joint sensors expose the pre-integration state, 2 ms before the current mechanical state. Each signed count enters two opposing receptor currents at ⅛ unit per count. The receptor threshold is 72½ counts. There are no speed, contact, command success, configuration, tape age or live identity inputs. The two banks share coordinate conventions. This is prior knowledge. A second physical arm would be optional for a later human interaction study. The JK01 and camera are outside this test.

A donor tape is frozen before the recipient life. Experimental links and perturbations are specified independently of activity. Unchanged replays, omissions, deafferentation and altered transmission belong to isolated controls. A source can appear informative by chance, resonance, mechanical coupling or a shared clock. Such confounds require matched tests.

## One clock and two kinds of learning

The original [initiation and fatigue circuit](INITIATIVE.md) permits a movement or active pause to begin without an external command clock. Here the readiness cell has only the common post-bout suppression and tonic input. Neither bank has a privileged veto. Neural queries occur at $Q=1+24n$. A predicted effect is a signed excursion on one sensor after a start in $[Q+9,Q+32]$. As before, the physical measurement is taken on row $Q+167$, and the receptors discharge at $P=Q+168$. The delay from a physical start to sampling varies with phase. The outcome is position, so passive persistence can contribute.

For all five possible starts, each of the eight excursions has a separate recurrent prediction. This is a one-brain population of PAULA cells. The same [local compensated doublet](REVISIT.md) supplies both forms of plasticity below. Given one valid receipt and a binary instructor $Y$, the unrounded estimate obeys

$$v'=(1-\eta)^2 v+\eta(2-\eta)Y.$$

Eight thresholds $(j+1/2)/8$ and a recurrent readout turn the estimate into a population response. Initial value is ½. No prediction or reliability arithmetic occurs on the host.

1. **Specific outcome.** The initiation detector and delay line address the consequence of the actual start. The measured positive excursion supplies its local instructor. The estimate uses $\eta=1/4$. A forecast arriving at $Q+4$ can influence an ensuing start. The two update receipts for its actual outcome occur at $P+2,P+3$. A future prediction remains unchanged between addressed events.
2. **Reliability across actions.** For a forecast of at least five of eight spikes, the conjunction with a later start mark forms a prospective commitment. The commitment names the projected effect. Its axon arrives at $P+1$, together with the local measured instructor. At $P+2$ matched excitatory and inhibitory pathways distinguish confirmed from contradicted positive forecasts. The bank gets one doublet if any such prediction was issued. A strict majority of confirmations supplies its positive instructor. No forecast gives no update. Ties in a bank with conflicting evidence count against it. This is reliability **on asserted positives**. Silence, true negatives and undetected effects do not establish reliability. The estimate uses $\eta=1/8$. The address and instructor are formed locally. No output of a critic, causal score or learned inverse solver is supplied.

The two estimates need different experiences. A previously untried action can first alter its forecast after its outcome. Only a later forecast can test what was learned. A reliability change can influence an even later start, including one on another joint. A first movement cannot be explained by reliability acquired from its own consequence.

## Timing and intent

| Phase | Physical computation |
|---|---|
| Q+4 | Forty prediction assemblies report. Each candidate shares an outcome coordinate with each bank, with no predetermined mapping to a motor lead. |
| Q+5 | A three-input coincidence requires a forecast of at least five spikes, the active effect preference at Q+4 and five reliability spikes from Q−17. |
| Q+6 | A single relay per movement combines the eight possible matched routes. |
| Q+7 to Q+30 | This relay biases its own proposal by 1.5, below the proposal threshold of 2.5. Pacemakers and competition still matter. |
| Q+9 to Q+32 | Motor starts in this interval are detected one tick later. Pause remains a candidate. |
| Q+34, Q+35 | A start mark and the earlier forecast jointly select a commitment. Two 60-tick segments and one 14-tick segment bring it to P+1. |
| P+3 | After the local match or contradiction, bank-specific relays signal any eligible receipt and a positive majority. |
| P+4, P+5 | A doublet, together with the instructor on its first volley, reaches the reliability cells one tick later. |
| P+7 | The new recurrent reliability report is available. Its axons can conduct to the three-input cells at P+29. |

A separate competition produces one of four sustained effect preferences or silence. Independent pacemaker coincidences seed activity. Recurrent excitation maintains it until recent firing raises its threshold. Current and rival starts inhibit new starts. The preference uses no sensory or motor input. This disconnect is deliberate. Intent can be identical in an intact and a lesioned life, even if all later movements differ. Preferences are an innate motivational system. The agent has to learn how to bring about the selected effect. Nothing binds a preferred coordinate to a specific motor. Relabel the muscles without changing any preference axons.

The reliability projection groups effects by physical sensor bank. This anatomical prior is a risk. A noisy channel could unfairly suppress a useful neighbor. An accidental correspondence could be reinforced. A pure action forecast with no reliability gate could suffice. Removing reliability without cost defeats a claim of useful transfer. Muting, exchanging, delaying and restricting this route should separate bank-specific transfer from a change in vigor. A successful use of a learned model alone cannot establish that the arm chose a movement for its information value.

## What the comparison means

The [conditional circuit proofs](https://github.com/arterialist/neuron-model/blob/ba70e08/formal/Paula/Mirror.lean) cover timing, the geometry of paired positive assertions, the reliability rule, sensitivity and two equivalent control projections. They rely on the [earlier local update proof](https://github.com/arterialist/neuron-model/blob/ba70e08/formal/Paula/Revisit.lean). The experimental checks concern a finite binary64 implementation. A comparator on an exact arithmetic trajectory can disagree with its floating point implementation arbitrarily near a threshold. One such example is in [the tests](tests/test_mirror.py). We separately audit all observed payments and rational decisions.

* For a particular candidate and axis, the two opposing estimates start at one in sum. The two measured polarities are mutually exclusive, so the sum cannot increase above one after an update. Thus at most one can be at least 9/16. There are at most two assertions in one bank per start. Its nominal majority requires **every asserted sign** to be right. One spurious assertion can prevent a correct one from earning credit. Claims on two axes create a different selection pressure from claims on one.
* Reliability starts at 1/2. A first success raises it to 79/128. A first failure lowers it to 49/128, and one success following that failure is insufficient. Three consecutive paid failures suffice to close even a fully confident gate. Four consecutive paid successes suffice to open it from zero. Both worst case counts are sharp. Without payment the estimate can persist indefinitely.
* Anatomies `first_only` and `second_only` admit reliability claims only from an initiation on leads 0–1 and 2–3, respectively. Active pause cannot earn reliability in these anatomies. All candidates still learn all outcomes. This restriction is on **motor identity**. A movement on the permitted pair can predict an outcome on either sensor axis. The corresponding `_swapped` version reverses which reliability bank licenses an action. The primary preparation admits claims from both pairs and active pause.
* Ground truth for the choice is the preference sent at Q+4. The signal can expire before the start. Active pause, conflicted proposals, missing preference and silence remain distinct. The first Q has no prior reliability transmission. We log its nominal prior for display. No gate can open on it. A later report can first affect a proposal at P+31. The minimum inter-start interval of 308 ticks still precludes immediate execution. An earlier projection already delivered to a dendrite cannot be canceled by cutting its axon after arrival.
* The threshold for a positive displacement is 73 counts and the initial crossing angle is about 0.111 radians. From the first physical command to the ordinary endpoint the delay is 542–634 ms. A command can continue after this. The 24 ms actuator filter means zero drive preserves residual torque. Position at the endpoint alone cannot identify the responsible exposure. Contact forces can also differ while both positions give the very same receptor event.

[Registered design and scoring rules](MIRROR_STUDY.md) · [Neural observer](src/mirror_audit.py) · [Physical counterfactuals](scripts/mirror_effect.py)
