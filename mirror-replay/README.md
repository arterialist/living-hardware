# Which arm can PAULA move?

A self-contained viewer for the [synchronized-arm study](../TWINS.md). After building, open the HTML file in a recent browser. No server or robot is involved. The view is 3D with WebGL 2. A joint diagram uses the same kinematics if 3D is unavailable.

1. Play the recordings. Drag either arm to rotate both views. Choose A or B to reveal which arm received motor pulses. The starting side is random. Through the first change of command, both assignments feed identical signals to the brain.
2. Switch to the world where the other arm is powered. The two neural histories can now diverge. Compare the latest reliability report with the one used to initiate each movement under **Look inside PAULA**.
3. When a qualifying event exists, **Test one signal** shows copies of the powered arm after an outcome. Compare normal feedback to exchanging the banks' updates or withholding them. The two mechanical futures are recorded separately. The viewer has no input to the simulations.
4. **Experiment** explains measurements and shows the panel results, selection and failure counts. The arm motion is proprioceptive. No camera input, visual recognition, intentional search or physical-arm readiness is inferred here.

Space starts or pauses. Left and right step by 4 ms. With the scene focused use arrow keys to orbit, plus and minus to zoom and Home to reset. Choose **Probe** for close inspection.

## Build from the repository root

Use the locked Python environment for [A6b](../TWINS.md) and Node 22 with npm. `record` and `page` must be new paths. Keep generated evidence out of the repository.

```sh
export PYTHONPATH="$PWD:$PWD/../neuron-model"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=$(mktemp -d)
record="$out/observations.json"
page="$out/mirror.html"
python -m scripts.mirror_playback "$record" --data "$root" --analysis "$root/analysis"
cd mirror-replay
npm ci --ignore-scripts
node verify.js "$record"
npm run pack -- "$record" "$page"
```

Set `root` to the directory of independently replicated lives, as in TWINS.md. For a reproducible engineering fixture, replace the two input options by `--pilot`. This uses the excluded 9,064 birth for 14,400 ticks with altered mechanics. No registered result is shown in that mode.

## How the reconstruction is checked

The exporter recomputes the aggregate report before selecting examples. The first example uses the earliest birth at the strongest achieved level, in order of a paired first-departure certificate, a strict single-receipt witness, both accurate first responses, a differing receipt, any receipt and none. The second example uses the first other failure of the highlighted claim with a differing receipt where possible. If no witness or paired response exists it shows another failure. Per powered side, a strict receipt has priority followed by discordance, first departure and chronological order. Both sides are available even if only one has a witness. All illustrations are conditional. The trial count is never the example count.

The exporter reconstructs poses from the six joint angles at each encoder sample, including the penultimate substep of mechanical settling. Each new simulated branch reproduces its full signed checksum, including physical state, motor and neural histories. The unchanged electrical instrument delays reliability reports by two ticks and compensates at the next coincidence. The launch checks compare continuous poses at 25 times per trajectory against MuJoCo, every digital angle against the corresponding continuous pose, every command start against its proposal and acceptance, and all matched forecast inputs against subsequent support. `verify.js` injects known bad data. It must reject them. The embedded checksum tests file integrity. It conveys no proof of authorship.

The [SO-ARM100](../assets/trs_so_arm100/README.md) model and its license travel with the meshes. Translucent posts, a ruler on the table, materials, lighting and viewpoint are presentation choices. The visible probes are part of the simulated body. No display channels feed the neurons.

## Optical calibration replay

The [optical control](../GLASS.md) uses measured grayscale reflections. The brain has one moving average per command and photosite. A viewer can inspect the light path, these predictions and the consequences of one interrupted signal. The observer computes the assignment after the run. This does not demonstrate visual self-recognition, use of a body representation or a physical robot.

The supported example is the excluded calibration pair from [SWITCH.md](../SWITCH.md). Keep the original paired receipts and the locked source packages. From the frozen arm package with `PYTHONPATH` and thread limits as above, set `tools` to the arm checkout containing the viewer and `base` to the experiment directory. The destinations must be new.

```sh
python -B "$tools/scripts/glass_playback.py" "$base/data" "$base/optics" --pilot
cd "$tools/mirror-replay"
npm ci --ignore-scripts
node check-glass.js "$base/optics"
node build-glass.js "$base/optics" "$base/Through-the-mirror-pilot.html"
```

Open the HTML locally. Select a pixel to inspect its path and compare the camera image with the display of the simulated room. The separate study export requires every registered pair, both execution orders and matching analysis. The calibration example is excluded from that analysis.
