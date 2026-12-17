# Embodied Mirror Self-Recognition in a Continuous-Time Spiking Connectome (Study M1)

## Abstract

We investigate whether an unmodified continuous-time spiking neuron model (PAULA; `neuron/neuron.py`) wired as a single closed-loop connectome can discover its own body in a planar mirror, adapt online to unannounced body swaps and optical shifts, habituate to persistent scene clutter, and flag unseen visual anomalies on its own body without external state machines, clocks, or supervised labels. Two identical 6,069-neuron connectomes control two physically identical robotic arms facing a shared RGB planar mirror in MuJoCo under asymmetric lighting, a saturated multi-color backdrop, and an autonomous colored moving distractor. All body-ownership (`84` agency synapses) and visual-familiarity (`416` habituation synapses) weights initialize strictly at `0.0` and evolve solely via local three-factor plasticity. On a registered, held-out 8-dyad benchmark (`16` brains, seeds `101–802`, counterbalanced initial assignments and signed cable permutations), the connectome achieves `0.968 ± 0.080` live self-body spike specificity during initial discovery, migrates online across an unannounced hidden motor swap (`0.925 ± 0.119`, latency `14.1 ± 6.1 s`) and return (`0.936 ± 0.109`, latency `10.8 ± 5.4 s`), maintains zero-shot illumination invariance from `0.55×` to `1.45×` brightness (`0.971` and `0.957`, whereas a raw-brightness pixel-EMA baseline stays near chance at `0.512` even at `1.00×` and `0.546` / `0.525` at `0.55×` / `1.45×` with `3.6×` energy collapse), and re-adapts online to a `+4°` camera pan and `+3°` mirror yaw (`0.954 ± 0.051` across `43.5 ± 1.9` shifted retinal patches). In a closed-loop Mirror Mark Test using four never-seen hues (crimson, cobalt, emerald, gold), neural self-anomaly responses (`SelfSurprise`) show hue-agnostic double dissociation and invert onto the newly owned arm after a hidden swap. We also report three candid empirical boundaries: (i) scalar efference-to-motion contingency fails as predicted against a beat-synchronized random-direction partner (`0.554 ± 0.105`), (ii) coarse `4×4` retinotopic patches allow partial spatial-overlap leakage (`+6.1` vs. `+21.5` spikes) when an unhabituated emerald mark is placed on the static wall directly behind the own arm silhouette, and (iii) sparse epistemic return impulses do not produce a reliable group-mean angular velocity increase across dyads at this connectome scale.

---

## 1. Scientific Scope: Innate Scaffolding vs. Online Learning

A recurring pitfall in embodied spiking-network demonstrations is blurring what is hand-wired into the architecture with what is genuinely learned online from sensorimotor experience. Study M1 enforces an explicit boundary between the two:

| Component | Status | Mechanism |
|---|---|---|
| Retinotopic `7 × 12` visual grid (stride-2 `4 × 4` px patches over a `26 × 16` retina), multi-threshold RGB cones, biphasic temporal ON/OFF motion, 4 symmetric chromatic opponent channels (`R-(G+B)/2`, `G-(R+B)/2`, `B-(R+G)/2`, `(R+G)/2-B`), local `2 × 2` habituation neighborhoods | **Innate connectome scaffolding** | Fixed structural wiring (`tau >= 3.0`, `refractory >= 2`, zero `tau = 1` combinational logic gates) |
| Half-center motor CPG (4 mutually inhibiting action pools with gap-free rest gate) and sustained efference-copy relay | **Innate connectome scaffolding** | Continuous spiking rhythm driven by deterministic tonic DC current; `0.000` multi-pool efference overlap |
| Retinotopic body-ownership map (`Motion -> Agency`, `84` synapses) | **Learned strictly online (`w = 0.0` at `t = 0`)** | Local three-factor plasticity gated by motor efference neuromodulation (`m[1]`), discovering which retinal patches move contingently with self-generated motor bursts |
| Visual familiarity map (`Feat -> Hab`, `416` synapses) | **Learned strictly online (`w = 0.0` at `t = 0`)** | Local plasticity suppressing persistent chromatic/luminance background clutter and pre-existing body markings so only novel changes reach surprise neurons |
| Self-bound anomaly detection (`SelfSurprise`) and epistemic motor return (`ProbeAxis -> CPG`) | **Purely neural, zero Python branches** | Pure-modulatory gating (`w_sb = 0.0` direct drive): `SelfSurprise` can fire only when learned `SelfBody` neuromodulation coincides with unhabituated visual `Surprise` at the same patch |

No brain receives its arm identity, cable permutation, mirror geometry, mark color, swap timing, or task phase. Runtime execution contains zero Python `if/else` decision logic, zero wall-clock timers, zero phase resets, and zero runtime random number generation.

---

## 2. Architecture, Exact Dynamics & Reference Parity

### 2.1 Hard-Mode Embodied Mirror Environment

Two identical 2-DOF robotic arms sit side by side facing a true reflective planar mirror rendered in MuJoCo (`26 × 16` RGB retina shared by both brains; `160 × 96` high-resolution camera used solely for visualization). To eliminate trivial visual shortcuts present in gray-box or monochrome setups, all experiments run in full hard mode:

- **Asymmetric illumination** casting distinct shading and specular gradients across the two arms.
- **Full-saturation multi-color checkerboard backdrop** spanning all four opponent chromatic channels so static scene color cannot be treated as a mark without online habituation.
- **Autonomous colored moving distractor** oscillating across the backdrop so visual motion alone cannot identify the self-body.
- **Signed, permuted motor cables** (`8` counterbalanced axis permutations and sign inversions across the 8 held-out dyads) so the brain cannot assume any fixed mapping between motor pools and visual directions.
- **Zero-physics visual mark toggling**: marks (`crimson`, `cobalt`, `emerald`, `gold`) toggle only `model.geom_group[gid]` between group `1` (visible to reflected rays) and group `5` (invisible to rays) while remaining non-colliding (`contype=0, conaffinity=0`) and zero-mass, preventing any proprioceptive or dynamical cue.

![Study M1 Hard-Mode Optics and Online Plastic Agency Maps](figures/m1_fig1_optics_maps.png)

### 2.2 Frozen Connectome Specifications & Bit-Exact Parity

Before running the held-out 8-dyad benchmark, all connectome parameters were frozen after commissioning on separate seeds (`9001–9008`). The frozen connectome comprises:

- **Total neurons:** `6,069` (`3,745` multi-threshold RGB cone receptors + tonic DC drive; `2,324` continuous-time dynamic PAULA neurons, all with `tau >= 3.0` and `refractory >= 2`).
- **Synapses:** `72,132` total (`84` plastic `Motion -> Agency` synapses; `416` plastic local `2 × 2` `Feat -> Hab` synapses; `fixed = 0.0` strictly on all plastic synapses).
- **Exact discrete-time analytical bounds (strictly positive threshold floors `r_min > 0` under maximal `m[1]` neuromodulation, ruling out spontaneous runaway firing):**
  - Without motor efference (`Eff = 0`), maximum `Agency` membrane peak is `1.188 < 1.260` (zero false firing); under maximal `m[1]` efference modulation, the worst-case effective threshold floor stays strictly positive (`r_min >= +0.086`).
  - Without learned `SelfBody` neuromodulation (`SelfBody = 0`), maximum `SelfSurprise` membrane peak is `1.360 < 1.400` (zero false self-anomaly spikes on unowned motion or background clutter); under maximal `m[1]` modulation, the effective threshold floor stays strictly positive (`r_min = +0.295 > 0`).
  - All `ProbeAxis` motor return channels maintain a strictly positive worst-case threshold floor (`r_min >= +0.301 > 0`).
- **Bit-exact reference parity (`tests/test_mirror_m1.py`):** Running the compiled streaming kernel against unmodified pure-Python `neuron/neuron.py` for `240` closed-loop ticks on a commissioning seed yields **100.000% spike-for-spike parity** (`0` mismatches across `6,069 × 240 = 1,456,560` binary spike states) and `< 1e-10` maximum absolute weight discrepancy on both `Agency` (past the lag-26 three-factor eligibility window) and `Hab` plastic synapses.

---

## 3. Study 1: Online Self-Body Discovery, Unannounced Body Swap & Return

Each of the `8` held-out dyads (`16` independent brains, seeds `101–802`, counterbalanced `4` unswapped / `4` initially swapped across all `8` signed cable permutations) ran continuously for `90 s` without resets: `30 s` initial discovery (`P1`), an unannounced hidden swap of the motor cables between the two arms for `30 s` (`P2`), and an unannounced return to the original cables for `30 s` (`P3`).

| Phase (`30 s` each) | Live `SelfBody` Specificity (mean ± SD) | Median (Min) | Active Brains | Plastic `w_own` | Plastic `w_other` | Plastic `w_bg` | Live Spikes (`own / other`) | Migration Latency |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **P1: Discovery** | `0.968 ± 0.080` | `1.000` (`0.746`) | `15 / 16` | `0.645 ± 0.187` | `0.131 ± 0.166` | `0.037 ± 0.038` | `178.4 / 14.0` | — |
| **P2: Hidden Swap** | `0.925 ± 0.119` | `0.978` (`0.624`) | `16 / 16` | `0.686 ± 0.112` | `0.307 ± 0.278` | `0.040 ± 0.031` | `199.9 / 30.3` | `14.1 ± 6.1 s` (`15/16`, med `16.0 s`) |
| **P3: Return** | `0.936 ± 0.109` | `0.991` (`0.645`) | `15 / 16` | `0.706 ± 0.134` | `0.293 ± 0.246` | `0.039 ± 0.041` | `173.5 / 15.1` | `10.8 ± 5.4 s` (`16/16`, med `9.0 s`) |

### Per-Dyad Held-Out Breakdown (All 8 Dyads / 16 Brains Verbatim)

| Dyad | Seeds `(B0, B1)` | Init Swap | Cable Permutation | P1 Spec `(B0, B1)` | P2 Swap Spec `(B0, B1)` | P3 Return Spec `(B0, B1)` | P2 Latency `(B0, B1)` s | P3 Latency `(B0, B1)` s |
|---:|---|---:|---|---:|---:|---:|---:|---:|
| D0 | `101, 102` | False | `[[1, 2], [-2, 1]]` | `1.000, 1.000` | `0.943, 1.000` | `1.000, —` | `20.0, 12.0` | `8.0, 18.0` |
| D1 | `201, 202` | True | `[[-1, 2], [2, -1]]` | `1.000, 1.000` | `1.000, 0.632` | `0.994, 0.699` | `18.0, 24.0` | `6.0, 6.0` |
| D2 | `301, 302` | False | `[[2, -1], [-1, -2]]` | `0.992, 0.784` | `1.000, 0.990` | `1.000, 0.984` | `8.0, 4.0` | `16.0, 16.0` |
| D3 | `401, 402` | True | `[[-2, -1], [1, -2]]` | `1.000, 0.746` | `0.966, 0.856` | `0.949, 0.645` | `16.0, 10.0` | `12.0, 22.0` |
| D4 | `501, 502` | False | `[[1, -2], [2, 1]]` | `1.000, 1.000` | `0.928, 1.000` | `0.890, 1.000` | `16.0, 18.0` | `8.0, 10.0` |
| D5 | `601, 602` | True | `[[-1, -2], [-2, 1]]` | `1.000, 1.000` | `0.926, 1.000` | `0.991, 1.000` | `24.0, 12.0` | `4.0, 16.0` |
| D6 | `701, 702` | False | `[[2, 1], [-1, 2]]` | `1.000, 1.000` | `0.927, 1.000` | `0.970, 1.000` | `—, 10.0` | `8.0, 8.0` |
| D7 | `801, 802` | True | `[[-2, 1], [1, 2]]` | `—, 1.000` | `1.000, 0.624` | `1.000, 0.914` | `4.0, 16.0` | `12.0, 2.0` |

*Notes on edge cases:* Two brain-phase windows had zero `SelfBody` spikes during the final `10 s` readout interval (`D7 B0` in `P1`, which subsequently scored `1.000` in both `P2` and `P3`; and `D0 B1` in `P3`, which scored `1.000` in `P1` and `P2` and crossed the `P3` weight margin at `18.0 s`) due to spontaneous CPG quiescence overlapping the readout window. One brain (`D6 B0`) reached `0.927` live `P2` spike specificity without crossing the `+0.10` mean-weight margin threshold within `30 s`, then returned in `8.0 s` in `P3`.

![Study 1 Online Agency Migration Across Swap and Return](figures/m1_fig2_swap_return.png)

---

## 4. Study 2: Generalization Stress Tests & Explicit Scalar-Agency Boundary

To verify that self-recognition reflects temporal sensorimotor contingency rather than memorized raw pixel intensities or fixed image coordinates, all `8` held-out dyads were evaluated across five out-of-distribution tests plus a raw-brightness pixel-EMA control baseline:

| Condition | Dynamic PAULA Specificity (mean ± SD) | Median (Min–Max) | Active | Comparison / Notes |
|---|---:|---:|---:|---|
| **`1.00×` Training Illumination** | `0.975 ± 0.058` | `1.000` (`0.790–1.000`) | `16 / 16` | Raw Pixel-EMA: `0.512 ± 0.193` (energy `1.519`) |
| **`0.55×` Dim (Zero-Shot)** | `0.971 ± 0.079` | `1.000` (`0.681–1.000`) | `15 / 16` | Raw Pixel-EMA: `0.546 ± 0.225` (energy collapsed `3.6×` to `0.425`) |
| **`1.45×` Bright (Zero-Shot)** | `0.957 ± 0.055` | `1.000` (`0.839–1.000`) | `15 / 16` | Raw Pixel-EMA: `0.525 ± 0.220` (energy `0.944`) |
| **Camera Pan `+4°` & Mirror Yaw `+3°`** | `0.954 ± 0.051` | `0.981` (`0.867–1.000`) | `16 / 16` | `43.5 ± 1.9` retinal arm patches shifted; re-adapted online in `20 s` |
| **`2.5×` Faster Independent Other Arm** | `0.722 ± 0.123` | `0.662` (`0.591–0.917`) | `7 / 8` | Well above `0.50` chance; softer than twin dyads due to higher continuous-motion overlap |
| **Beat-Synchronized Random-Direction Partner (Boundary Test)** | **`0.554 ± 0.105`** | `0.566` (`0.320–0.671`) | `7 / 8` | **Expected falsification:** scalar `P(Eff_any \| Motion(p))` cannot reject a partner moving on the identical temporal beat along random directions |

The beat-synchronized partner test is a deliberate falsification probe. Because the frozen agency circuit estimates scalar temporal contingency between *any* sustained motor burst (`Eff_any`) and retinal motion at patch `p`, a partner constrained to start and stop on the exact same temporal beat as the agent (even while moving in random directions) collapses specificity to near chance (`0.554`). Rejecting beat-synchronized imitators requires directional/vector motor-visual contingency (`Eff_k` paired with directional optic flow), identified in Section 7 as the next architectural step.

![Study 2 Generalization Stress Tests and Documented Boundary](figures/m1_fig3_generalization.png)

---

## 5. Study 3: Closed-Loop Multi-Color Mirror Mark Test

After `P1` discovery (and again after `P2` hidden swap), we tested zero-shot visual self-anomaly detection using four never-seen mark hues (`crimson`, `cobalt`, `emerald`, `gold`) placed on Arm 0, Arm 1, the central backdrop wall, or the static backdrop wall directly behind Arm 0's silhouette (`wall_behind_arm0`). Because `init_swap` is counterbalanced across dyads, all results below are aligned to the physical owner of Arm 0 (`A0 owner`) and the physical owner of Arm 1 (`A1 owner`).

### 5.1 Pre-Swap Unseen Mark Responses (`n = 8` Held-Out Dyads)

| Mark Condition | `A0 Owner SelfSurprise` (mean ± SD) | `Δ` vs Clean (`pos`) | `A1 Owner SelfSurprise` (mean ± SD) | `Δ` vs Clean (`pos`) | `ProbeTotal` `(A0, A1)` | `ArmQvel` `(A0, A1)` |
|---|---:|---:|---:|---:|---:|---:|
| `none` (clean baseline) | `25.6 ± 16.6` | `0.0` | `9.4 ± 16.7` | `0.0` | `0.50, 0.25` | `0.128, 0.078` |
| **`arm0 / crimson`** | **`37.6 ± 26.4`** | **`+12.0` (`6/8`)** | `15.1 ± 31.4` | `+5.8` (`1/8`) | `0.88, 0.62` | `0.117, 0.075` |
| **`arm0 / cobalt`** | **`40.0 ± 22.0`** | **`+14.4` (`6/8`)** | `10.9 ± 20.5` | `+1.5` (`1/8`) | `0.88, 0.38` | `0.118, 0.080` |
| **`arm0 / emerald`** | **`47.1 ± 27.7`** | **`+21.5` (`6/8`)** | `15.1 ± 31.4` | `+5.8` (`1/8`) | `1.88, 0.62` | `0.115, 0.075` |
| **`arm0 / gold`** | **`39.1 ± 29.0`** | **`+13.5` (`6/8`)** | `10.4 ± 19.2` | `+1.0` (`1/8`) | `0.75, 0.25` | `0.124, 0.078` |
| `arm1 / emerald` | `32.6 ± 25.3` | `+7.0` (`3/8`) | **`18.1 ± 17.8`** | **`+8.8` (`7/8`)** | `1.12, 0.50` | `0.133, 0.073` |
| `arm1 / cobalt` | `26.2 ± 16.4` | `+0.6` (`2/8`) | **`16.4 ± 22.5`** | **`+7.0` (`5/8`)** | `0.75, 0.25` | `0.120, 0.092` |
| `wall / crimson` (control) | `26.1 ± 16.9` | `+0.5` (`3/8`) | `10.1 ± 18.6` | `+0.8` (`1/8`) | `0.50, 0.38` | `0.128, 0.075` |
| `wall_behind_arm0 / crimson` | `24.9 ± 15.9` | `-0.8` (`0/8`) | `9.4 ± 16.7` | `0.0` (`0/8`) | `0.50, 0.25` | `0.128, 0.078` |
| `wall_behind_arm0 / emerald` | `31.8 ± 15.1` | `+6.1` (`6/8`) | `9.5 ± 17.0` | `+0.1` (`1/8`) | `0.62, 0.25` | `0.116, 0.078` |

### 5.2 Post-Swap Reversal (`n = 8` Held-Out Dyads, Owners Inverted)

After the hidden cable swap (`P2`), ownership flips between the two brains. `SelfSurprise` follows the newly acquired body with minimal leakage onto the former owner (`+0.0` on `arm1` marks; `+2.0` to `+3.0` on `arm0` marks vs. `+11.1` to `+20.5` on the newly owned arm):

| Post-Swap Mark Condition | New `A0 Owner SelfSurprise` | `Δ` vs Clean (`pos`) | New `A1 Owner SelfSurprise` | `Δ` vs Clean (`pos`) | `ProbeTotal` `(A0, A1)` | `ArmQvel` `(A0, A1)` |
|---|---:|---:|---:|---:|---:|---:|
| `none` (clean baseline) | `11.8 ± 13.3` | `0.0` | `10.5 ± 9.7` | `0.0` | `0.50, 0.38` | `0.103, 0.116` |
| **`arm0 / crimson`** | **`22.9 ± 27.7`** | **`+11.1` (`7/8`)** | `12.5 ± 10.0` | `+2.0` (`4/8`) | `1.12, 0.38` | `0.100, 0.116` |
| **`arm0 / cobalt`** | **`26.4 ± 29.1`** | **`+14.6` (`6/8`)** | `13.5 ± 11.0` | `+3.0` (`3/8`) | `1.12, 0.50` | `0.103, 0.120` |
| **`arm1 / emerald`** | `11.8 ± 13.3` | **`0.0` (`0/8`)** | **`31.0 ± 20.9`** | **`+20.5` (`6/8`)** | `0.50, 0.50` | `0.103, 0.114` |
| **`arm1 / cobalt`** | `11.8 ± 13.3` | **`0.0` (`0/8`)** | **`22.0 ± 14.9`** | **`+11.5` (`6/8`)** | `0.50, 0.38` | `0.103, 0.116` |

### 5.3 Honest Assessment of Two Empirical Limitations in Study 3

1. **Spatial-overlap leakage (`wall_behind_arm0 / emerald`):** While `wall / crimson` (`+0.5`) and `wall_behind_arm0 / crimson` (`-0.8`) were cleanly rejected, placing a bright unhabituated `emerald` mark on the static wall directly behind Arm 0's silhouette produced partial leakage (`+6.1` spikes in `6/8` dyads, `~3.5×` smaller than `arm0 / emerald` at `+21.5`). Because `SelfSurprise` binds `SelfBody` and `Surprise` at the `4 × 4` retinotopic patch level rather than via dense optic-flow figure-ground segmentation, a high-contrast static mark sharing a patch with the moving arm can partially co-activate `SelfSurprise`.
2. **Sparse behavioral probing (`ProbeTotal` vs. `ArmQvel`):** Although `ProbeTotal` increased modestly on marked own arms (notably `0.50 -> 1.88` on `arm0 / emerald` and `0.50 -> 1.12` post-swap), **group-mean angular velocity (`ArmQvel`) did not reliably increase across the 8 dyads** (`0.115–0.124` marked vs. `0.128` clean in `P1`; `0.100–0.103` vs. `0.103` in `P2`). In this connectome, `1–2` epistemic return spikes shift the phase of the nonlinear half-center CPG rather than reliably accelerating mean joint speed. Study M1 therefore demonstrates robust **neural** self-anomaly recognition and post-swap inversion, while strong overt mark-directed motor behavior remains an open engineering target.

---

## 6. Study 4: Surgical Causal Lesions & Open-Loop Controls

To verify that every functional claim depends causally on the hypothesized PAULA circuit pathway, we ran five surgical ablations and controls on held-out Dyads `0–3`:

| Lesion / Control (`n = 4` Dyads) | Window | `SelfBody` Spikes (`B0` / all 8 brains) | Late `Surprise / tick` | `SelfSurprise` / `ProbeTotal` | Causal Conclusion |
|---|---|---:|---:|---:|---|
| **Intact PAULA (P1 clean baseline)** | `10 s` (`2,500` ticks) | `198.5 ± 71.7` (`B0`, D0–D3 P1) | — | — | Online self-body discovery |
| **`none_premark` (Intact + pre-existing mark)** | `6 s` (`1,500` ticks) | `125.0 ± 78.6` (`B0`, `[196, 188, 0, 116]`) | `4.20 ± 0.42` | `22.8 ± 14.5` / `1.25` | `7.7×` online visual habituation suppresses pre-existing mark + colorful wall |
| **`frozen` (all plasticity `eta = 0`)** | `6 s` (`1,500` ticks) | **`0.0` (`0 / 8` brains)** | `32.10 ± 0.18` | **`0.0` / `0.0`** | Plasticity is strictly necessary for both body ownership and habituation |
| **`no_efference` (efference relay cut)** | `6 s` (`1,500` ticks) | **`0.0` (`0 / 8` brains)** | `3.78 ± 0.40` | **`0.0` / `0.0`** | Motor efference is strictly necessary for self-recognition, while visual habituation operates independently |
| **`no_habituation_premark` (`hab_eta = 0`)** | `6 s` (`1,500` ticks) | `73.8 ± 45.8` (`B0`, CPG disrupted) | **`32.19 ± 0.06`** (`7.7×` higher!) | **`76.0 ± 54.1` (`3.3×`) / `9.75` (`7.8×`)** | Without online habituation, persistent color clutter and pre-existing marks flood `SelfSurprise` and trigger chronic false-alarm probing |
| **`yoked_open_loop_replay` (recorded mirror video)** | `10 s` (`2,500` ticks) | `2.3 ± 2.3` (`B0`; all 8: `13.1 ± 21.8`) | — | — | Passive visual motion fails to establish self-ownership (`B0 max_w = 0.007–0.176` vs. intact `0.645`); one uncoupled partner (`D3 B1`) showed brief spurious burst alignment (`69` spikes) |
| **`cut_epistemic_return` (`Probe -> CPG` cut)** | `6 s` (`1,500` ticks) | Intact (`142, 130, 0, 33`) | Intact | `SelfSurprise` rises `none -> cobalt -> crimson` (`D0: 28->36->45`, `D1: 1->28->41`, `D3: 5->18->26`) | Locks `ArmQvel` **bit-identically** across `none`, `cobalt`, and `crimson` in every dyad, confirming `Probe -> CPG` is the sole motor return channel |

![Study 3 Multi-Color Mirror Mark Test and Study 4 Causal Lesions](figures/m1_fig4_marks_lesions.png)

---

## 7. Scientific Limitations & Next Directions

1. **Scalar vs. Vector Agency Contingency:** Replacing scalar `Eff_any` neuromodulation with directional motor-pool-specific efference (`Eff_k`) paired against oriented optic-flow motion detectors is required to reject beat-synchronized random-direction partners (where Study M1 drops to `0.554`).
2. **Coarse Patch Binding vs. Dense Figure-Ground Segmentation:** Adding finer spatial resolution or motion-coherence gating to `SelfSurprise` is needed to eliminate the residual `+6.1`-spike spatial-overlap leakage from static marks directly behind the moving arm silhouette (`wall_behind_arm0 / emerald`).
3. **Overt Mark-Directed Behavior:** Scaling up the epistemic motor return pathway—or pairing it with a second articulated limb capable of closed-loop visually guided reaching toward high-`SelfSurprise` patches—is required to move from neural self-anomaly detection to unambiguous, sustained behavioral self-inspection (analogous to bimanual mark grooming).

---

## 8. Reproducibility Guide & Interactive 3D Replay Viewer

All experiments run deterministically using unmodified `neuron-model/neuron/neuron.py` dynamics compiled via `neuron.streams.graph` (`StreamKernel`). Heavy raw JSON results and WebGL replay payloads are intentionally stored outside Git.

### 8.1 Verify Bit-Exact Parity, Causality & Lesion Invariants (`7` Tests)

```bash
cd /Users/arterialist/Projects/agi-research/paula-so100
PYTHONPATH="$PWD:$PWD/../neuron-model" .venv/bin/python -m pytest -v tests/test_mirror_m1.py
```

### 8.2 Reproduce the Registered 8-Dyad Held-Out Benchmark (~8.7 min on Apple Silicon)

```bash
PYTHONPATH="$PWD:$PWD/../neuron-model" .venv/bin/python scripts/mirror_m1_study.py
```

Raw outputs write to `/Users/arterialist/Projects/agi-research/docs/paula-audit/mirror-m1/study_m1_results.json` and `dyad0_replay.json`.

### 8.3 Regenerate All Four 300-DPI Publication Figures

```bash
PYTHONPATH="$PWD:$PWD/../neuron-model" .venv/bin/python scripts/mirror_m1_figures.py
```

Figures are saved to `figures/m1_fig1_optics_maps.png` through `figures/m1_fig4_marks_lesions.png`.

### 8.4 Export & Launch the Interactive 3D WebGL Replay Viewer

```bash
PYTHONPATH="$PWD:$PWD/../neuron-model" .venv/bin/python scripts/mirror_m1_export.py
python3 -m http.server 8765 --directory mirror-replay
# Open http://localhost:8765/m1.html
```

The interactive viewer replays held-out Dyad 0 (`90 s` continuous `P1 -> Swap -> P3` trajectory plus live unseen mark clips) alongside the shared RGB planar-mirror retina, real-time learned `7 × 12` plastic `Agency` heatmaps for both brains, and live `SelfBody` / `SelfSurprise` telemetry.
