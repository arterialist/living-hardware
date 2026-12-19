# Living Hardware

Embodied robotics experiments running **PAULA** (a strictly local spiking neural substrate from [arterialist/neuron-model](https://github.com/arterialist/neuron-model)) on a low-cost 6-DOF **SO-ARM100** desktop robot arm and in **MuJoCo** physics simulations, with no backpropagation, no pretraining, and no GPU.

PAULA neurons are imported from `../neuron-model/`.

## Limits of the arm experiments

The arm has **not demonstrated visual self-recognition or a learned body model**. These experiments are engineering controls. In the [joint-angle study](TWINS_REPORT.md), counting sideways excursions alone identified the active arm in 253 of 256 comparisons. The agent received encoder readings. It had no camera.

The [optical experiment](GLASS.md) gives two simulated arms a shared reflected image. The designer supplies the motor rhythms, two active axes per arm, a fixed prediction interval, a separate moving average for each command and pixel, and a preference for restoring missing light. The [experimenter compares the two bodies](SWITCH.md) in physical copies. Even perfect agreement in this comparison would leave open whether the agent learned a representation of its body or used one to act.

## Current research in simulation

[Single-arm sensorimotor studies](research/mirror/README.md) separate available sensory evidence, motor-copy prediction and exploration under independently shuffled wiring. [Six-axis measurement study](research/mirror/body/MEASUREMENTS.md) · [Population experiments](research/mirror/body/MOVEMENT.md)

[Which arm can PAULA move?](mirror-replay/README.md) is an offline 3D replay of simulated joint motion, neural forecasts and interventions on a single feedback event. The [mirror study](MIRROR_STUDY.md) tests which of two encoder streams the arm learns to trust. The [synchronized pair study](TWINS.md) gives the recording the same starting rhythm as the acting arm. These are proprioceptive tests in MuJoCo.

[What changes when the arm loses control of a pointer?](REVISIT_REPORT.md) presents five paired births with changes in how a movement affects the world. It includes a disconnected replay that reproduces the arm’s behavior, neural interventions and failed prediction tests. [Circuit](REVISIT.md) · [Study design](REVISIT_STUDY.md) · [Strict PAULA protocol](https://github.com/arterialist/neuron-model/blob/master/RESEARCH_PROTOCOL.md). These experiments use simulated contact. They provide no hardware clearance.

## What's Inside

- **Living Mimosa Flower (`src/paula_flower_circuit.py`, `scripts/run_flower_physical.py`, `scripts/exp_flower_mujoco.py`):** A single end-to-end 424-neuron `PAULAConnectome` running on one clock on CPU, with zero external Python predictive-error or plasticity bridges. The arm stands upright swaying in the breeze via spiking half-center CPGs, cancels its own self-motion online through inhibitory dendritic synapses, recoils smoothly on touch or mid-climb obstruction, regrows through spike-frequency adaptation, and curls into resting sleep when its petals are pinched.
- **Physical SO-ARM100 reflexes & continual learning (`scripts/exp_h1_*.py`, `scripts/exp_r*.py`):** Online self-motion learning on a laptop CPU, touch-triggered compliant reflexes verified by causal spike-zeroing lesions (`O_h = 0`), real-hardware zero-replay continual learning, and cue-free spiking rule switching.
- **MuJoCo tabletop arm (`scripts/exp_v1_*.py`, `scripts/exp_s*.py`):** Vision-based reaching and prism-inversion adaptation, blind grasping across fragile/heavy/slippery objects, perturbation reflexes, and continual executive switching.
- **MuJoCo humanoid (`scripts/exp_g*.py`):** Balance push recovery, asymmetric leg-fault adaptation, and obstacle-detour experiments on a 29-DOF Unitree G1 model.

Every active experiment includes a causal spike-zeroing lesion control (`O_h = 0`) to confirm PAULA's spikes drive the behavior directly.

## Quick Start (Physical Arm)

Always run the read-only safety check before enabling motor torque:

```bash
# 1. Read-only check (calibration, Torque_Enable=0, voltage >= 4.6V, temperature)
OMP_NUM_THREADS=2 .venv/bin/python scripts/exp_h1_human_tap_reflex.py --check

# 2. Living Mimosa Flower (continuous interactive touch & petal-hold sleep)
OMP_NUM_THREADS=2 .venv/bin/python scripts/run_flower_physical.py --continuous

# 3. Interactive human-tap reflex + built-in spike-zeroing lesion
OMP_NUM_THREADS=2 .venv/bin/python scripts/exp_h1_human_tap_reflex.py --label human_touch --phase2-s 18
```

## Hardware Safety Rules

- Power the Waveshare STS3215 board with a **5V** barrel supply only (never 12V).
- Motion is speed-capped, uses smooth table-clearing unfold/park trajectories, and parks automatically to `rest_pose` with `Torque_Enable = 0` on normal exit or `Ctrl+C`.

## Directory Layout

- `config/robot_config.json`: Serial port, calibration status, safety caps, and rest pose.
- `src/`: Safe arm controller (`safe_so100.py`), unified Mimosa Flower circuit (`paula_flower_circuit.py`), MuJoCo environments, and embodied PAULA modules.
- `scripts/`: Hardware and simulation experiment runners.
- `assets/`: MuJoCo models for SO-ARM100 and Unitree G1.
