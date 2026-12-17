# Large loads after release survive finer simulation

The [C3 calibration](ARMATURE_REPORT.md) found a delayed force peak after two simultaneous drives stopped. The [C4 check](RELEASE_CHECK.md) repeated the applied moments at four integration steps and two small changes of key size. **Twelve of the same twenty diagonal inputs exceeded 5 N in every configuration.** Every such measurement occurred after the electrical drive ended, 100.5–192 ms after offset over the full experiment. Only four of the twenty patterns satisfied the stricter quantitative peak criterion. This is a sensitivity test of prescribed stimulation within MuJoCo. No neural decision or hardware activity was involved.

## Resolution and geometry

Use a fixed input interval of 2 ms and a 24 ms current time constant in the source records. For refinement hold the actual moment applied during each original interval on both axes and give the unfiltered actuator this moment at every substep. The current can remain almost at full strength after electrical offset. Each refined simulation supplies its own measured key displacement to its pointer coils one original interval later. The original settling state, signed and absolute drive impulse, elapsed time and constant support commands agree across copies. The arms can do different work. The refined integration differs from running the actuator filter and a controller at the finer rate.

The first column names the integration step. The last two conditions change both transverse **half widths** of each key together at the finest step. The start and end of an electrical drive stay at the same physical times.

| Step in ms | Size change | Test cases | Diagonal >5 N /20 | >10 N /20 | Slider soft stop /20 | Highest N | Loaded turns /60 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0 | 140 | 14 | 8 | 9 | 14.804 | 54 |
| 1 | 0 | 140 | 14 | 7 | 9 | 14.869 | 58 |
| .5 | 0 | 140 | 14 | 5 | 9 | 14.278 | 57 |
| .25 | 0 | 140 | 14 | 3 | 9 | 14.340 | 60 |
| .25 | −250 µm | 40 | 12 | 3 | 9 | 14.399 | — |
| .25 | +250 µm | 40 | 14 | 8 | 10 | 14.264 | — |

The three-part endpoint survived on every 180-event single at 358 ms. All 20 reached the intended stretch, slider and dial with a counted load in each configuration. For the nominal geometry at each integration rate the 20 consecutive 120-event trains all reached their respective pointer threshold. The 20 spaced trains with the same input count never reached any. Every direct turn met the second three-part criterion at 718 ms. Whether load also exceeded its threshold there depended on step size. The 120-event cases and turns were only registered for the nominal geometry. Across the entire study the set of pointer channels ever exceeding threshold was identical between native and common sampling for each trial.

Sampling the gauge every 2 ms could miss a brief force. Two wider-key cases, placement 0 masks 9 and 10, reached 1.708 and 1.782 N respectively, each for just one substep above .15 N. Neither produced a suprathreshold reading at the 2 ms sample times. A quiet load receptor can miss a real contact in the simulator. Load here is normal force. No contact area was measured.

## A large load can push the wrong way

The maximum in each configuration came from placement 2 mask 10, at the **side face** of key 3. In box coordinates the center of the spherical tip extended beyond the positive second half dimension alone. It was within the first and third. This is a side impact under the registered geometric definition. A geometric edge would require the center to extend beyond two faces. The component of the full contact force along the positive slider axis was negative throughout these peaks.

| Step, size | Peak after offset, ms | Axial N at peak | Normal impulse, N·s | Impulse from release, N·s | Minimum slider, mm |
|---|---:|---:|---:|---:|---:|
| 2 ms | 130.00 | −.88475 | .35927 | .32328 | −2.63229 |
| 1 ms | 134.00 | −.57350 | .35662 | .32070 | −2.58536 |
| .5 ms | 129.50 | −.88277 | .35509 | .31962 | −2.59101 |
| .25 ms | 133.75 | −.56412 | .35514 | .31986 | −2.56802 |
| .25 ms, smaller | 135.50 | −.56389 | .34608 | .31287 | −2.56367 |
| .25 ms, larger | 132.25 | −.55548 | .36706 | .32948 | −2.57199 |

All minima in this table occurred on key 3. The largest lower-stop overshoot was 1.63229 mm beyond the nominal −1 mm stop. The same nine diagonal patterns crossed the stop in all six configurations. Wider keys added placement 2 mask 5. There were no non-diagonal soft-stop crossings. The highest non-diagonal load was 2.647 N.

### Paired sensitivity

An individual diagonal peak was stable only with nonzero load, matching partner, geometric class and threshold categories in all six copies, within max(.25 N, 5% of the finest nominal value) of its own finest nominal value. Four qualified, placement 1 mask 10, placement 2 mask 10, placement 3 mask 10, and placement 4 mask 5. The third of these stayed below 5 N. Fifteen patterns had positive peaks in all six copies, one in five, two in one, and two in none.

At the finest step, placement 4 mask 6 had peaks 2.764, 9.143 and 13.243 N as the key size increased. The largest absolute shift relative to the nominal finest value was 6.380 N. In the 100 diagonal comparisons excluding each reference against itself, the partner set changed seven times. Among the 79 comparisons with two positive peaks, the peak partner changed five times and the sign of its axial force changed five times. Every sign change involved a different dominant key. The largest diagonal shift of peak time when both existed was 352.25 ms. In that comparison, placement 1 mask 6 with smaller keys, first analog load shifted by only .50 ms. The largest load moved to a different part of the trajectory.

Relative to the finest nominal member of each set, the largest absolute changes in total and post-offset normal impulse were .03985 and .03918 N·s, both for wider keys at placement 2 mask 5. The largest absolute change in minimum slider coordinate was .72225 mm at placement 0 mask 5 with wider keys. The largest peak-time change including turns was 367.25 ms at placement 3, turn 0 to 2 at 1 ms. All comparisons use matching inputs and placement. A repeatable large impact does not establish stable timing or a useful measure of actuation.

## Integrity and reproduction

The original 140 copies replicated before each finer pass. Each full pass had 1,644,000 integration steps, 347,370 contact rows, 5,760 named field digests and 640 combined trace digests. Exact replay succeeded. No unexpected geometry pair, solver warning, arm or dial limit excursion, or support clipping occurred. Minimum distal clearance bound exceeded 97.60 mm. The gauge agreed exactly with the sum of normal forces. Independent nearest-box geometry agreed within 1.12 × 10⁻¹⁶ m and unit normal components within 6.14 × 10⁻¹⁵. The axial comparison away from slider stops agreed within 1.12 × 10⁻¹⁵ N. The maximum Euler coordinate residual was below 1.12 × 10⁻¹⁶ in SI units.

Use [the prescribed protocol](RELEASE_CHECK.md) at `3cc5476` and [the replay code](scripts/release_check.py) at `fa7a92783ce4da73ec0eb65a4104df0ec553ee98`. Start in the C4 repository root with the locked environment. See [C3](ARMATURE_REPORT.md) for the source recording. Set C3 to its absolute data directory, C3_SOURCE to the original directory used to produce it and C4 to a new results directory. The original XML contains an absolute mesh location. The verifier checks asset and source digests and reconstructs the original path for those hashes.

```sh
set -eu
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m scripts.release_check "$C3" "$C4" record --c3-source "$C3_SOURCE"
python -m scripts.release_check "$C3" "$C4" verify --c3-source "$C3_SOURCE"
```

Times below are full process measurements. Each panel records native contact and peak indices, the common-grid first load count in `sensor_first`, SI times, and peak and sample witnesses. `results.json` includes all nominal and paired signed changes, ordered by fixture and input, then by refinement factor and size shift in µm. Null times mark missing events. Empty size-variant categories have zero coverage by design. Archive digests depend on the exact paths and source environment. The local results SHA-256 was `c668e4130dff9e60ce25cc38d129133a28081d6f2f7d818ebee03a98e4f78244`. Record and verification took 26.60 and 26.55 seconds elapsed, 26.64 and 26.60 CPU seconds and 247,660,544 and 228,687,872 bytes peak resident memory. The same integrator, material model and sharp box representation were used throughout. This establishes neither arbitrary motor reliability nor physical safety.
