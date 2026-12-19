# Single-arm sensorimotor experiments

**Can the same neural population learn a body through unfamiliar wiring?** The experiments below test prerequisites in simulation. A coherent learned body model and mirror-guided self-recognition remain unestablished.

| Study | Question | Finding |
|---|---|---|
| [M1 optical pilot](PILOT.md) | Does a mark change motor output on live and static images? | Live responses varied across seeds. A static photograph also removes movement. |
| [C1 prediction](coherence/README.md) | Can internal motor copies predict later motion? | Some directional association, loss of separation on restoration and no advantage over a temporal filter. |
| [B0 measurement](body/MEASUREMENTS.md) | Which context-dependent responses clear a sensor margin? | Direct motion was clear. Off-axis encoder interactions fell below the margin. An optical control reproduced binary payload detections. |
| [01a–c movement](body/MOVEMENT.md) | Does the same population generate usable movements across anonymous cables? | Motor spikes, physical reversals and changing position signals came apart. Disconnected cells could meet the physical criteria. |
| [01d visibility](body/VISIBILITY.md) | If the arm had a camera, could different actions it took be distinguished in different states? | Tests crossed recorded motor sequences at visited and fresh physical states. The camera is an offline instrument here. |
| [01e simultaneous commands](body/VISIBILITY.md) | Does the optical test require the effect of other motors on each joint? | A privileged control omitted those command effects and matched 480/480 binary calls at the primary margin. |
| [01f contact](body/SURFACE.md) | Can another servo alter the future position of a given joint under identical setpoints for that joint? | 88/271 loaded comparisons resolved. No design reached the prespecified coverage. |

The legacy optical pilot and C1 have two active axes. The B0 and 01 studies use all six native servos. A camera allowing the experimenter to distinguish two conditions does not imply that an agent has done so. These development studies do not establish a benefit of deep local learning, consciousness or a particular biological circuit.

## Reproduce in simulation

Start in the root of living-hardware. No website, viewer, GPU or arm is needed. These commands use an isolated study environment with Python 3.13, uv and a Rust toolchain for the native PAULA stream kernel. Use a fresh sibling checkout of [neuron-model](https://github.com/arterialist/neuron-model/tree/dce33604142e62b78260ab6ba640cc557d2dc58d) at the revision below. A source archive keeps any local edits and editable installs out of the build. The minimal install uses the study's runtime dependencies. The full neuron-model development environment has its own uv.lock.

```sh
set -e
unset PYTHONPATH
logs=$(mktemp -d)
mkdir "$logs/neuron-model"
rev=dce33604142e62b78260ab6ba640cc557d2dc58d
git -C ../neuron-model archive "$rev" -- neuron rust snn_classification_realtime README.md pyproject.toml uv.lock > "$logs/source.tar"
tar -xf "$logs/source.tar" -C "$logs/neuron-model"
uv venv --python 3.13 "$logs/venv"
py="$logs/venv/bin/python"
uv pip install --python "$py" numpy==2.4.4 mujoco==4.0.0 loguru==0.7.3
uv pip install --python "$py" --no-deps "$logs/neuron-model"
```

For the B0 measurements alone, NumPy, MuJoCo and the included meshes are sufficient. Run the following in the same shell. Each program prints its new directory on the first line of its log.

```sh
"$py" -B -m research.mirror.body.calibrate > "$logs/mechanics"
b0=$(head -1 "$logs/mechanics")
"$py" -B -m research.mirror.body.vision "$b0" > "$logs/optics"
"$py" -B -m research.mirror.body.matched "$b0" > "$logs/matched"
```

For the movement and visibility experiments use the following commands. Keep all three movement runs. The optical comparison pairs each with its own delivered movements. The final command writes per-run, per-joint and per-seed CSV files for review. In coupling.csv, each row includes the same physical and event fields for each resolution and threshold. Filter on one setting before totaling those fields.

```sh
"$py" -B -m research.mirror.body.exposure > "$logs/base"
"$py" -B -m research.mirror.body.exposure --bursts > "$logs/bursts"
"$py" -B -m research.mirror.body.exposure --balanced > "$logs/balance"
a=$(head -1 "$logs/base")
b=$(head -1 "$logs/bursts")
c=$(head -1 "$logs/balance")
"$py" -B -m research.mirror.body.opportunity "$a" "$b" "$c" > "$logs/images"
images=$(head -1 "$logs/images")
"$py" -B -m research.mirror.body.coupling "$a" "$b" "$c" "$images" > "$logs/separate"
"$py" -B -m research.mirror.body.contact "$images" > "$logs/contact"
"$py" -B -m research.mirror.body.summarize "$a" "$b" "$c" "$images" "$(head -1 "$logs/separate")" "$(head -1 "$logs/contact")"
"$py" -B -m unittest research.mirror.body.test_measurements
```

For the older [single-arm pilot](SINGLE_ARM.md) and shutter calibration use the commands below. See [C1 reproduction](coherence/README.md) for acquisition, replay, controls and the local C1 report.

```sh
"$py" -B -m research.mirror.single_arm
"$py" -B -m research.mirror.calibrate_view
```

Raw traces and scores stay under the ignored `results/mirror/` directory. Follow the [strict PAULA research protocol](https://github.com/arterialist/neuron-model/blob/master/RESEARCH_PROTOCOL.md). Simulation gives no physical clearance.
