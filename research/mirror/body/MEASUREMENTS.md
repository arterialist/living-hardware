# What can a six-servo arm reveal?

[Studies](../README.md) · [B0 mechanics](B0.md) · [B0v optics](B0_VISION.md) · [B0m matched control](B0_MATCHED.md)

**A posture-dependent prediction is measurable in the fine simulated image. The off-axis encoders alone gave no such evidence at these settings.** A payload effect that looked equally visible was confounded by passive displacement. These are instrument checks with paired physical copies. No learning system is being scored.

## Three ways to see a movement

Use a positive and a negative command on copies of the same state. For each signal, subtract the two resulting paths to get D. Subtract D in one context from D in another to get J. A static posture term plus any fixed command effect predicts J = 0. A posture × command interaction can still be explained by a simple nonlinear map or by image projection.

Four development seeds 11, 23, 44 and 77 set the postures. Each gave eight starting postures, two payloads and six driven joints. Each context comparison pairs two states, giving 48 comparisons per seed and factor. The same trajectories appear across instruments and viewing angles. Repeated samples, image pixels and branches are not independent subjects. No blind confirmation was run.

| Strong pulse · resolved J by seed | 11 | 23 | 44 | 77 | All / 192 |
|---|---:|---:|---:|---:|---:|
| Posture · non-driven encoders | 0 | 0 | 0 | 0 | 0 |
| Posture · simulated inertial sensor | 35 | 32 | 40 | 36 | 143 |
| Posture · centered 26 × 16 image | 5 | 8 | 3 | 8 | 24 |
| Posture · centered 104 × 64 image | 47 | 47 | 48 | 48 | 190 |
| Payload · non-driven encoders | 0 | 0 | 0 | 0 | 0 |
| Payload · simulated inertial sensor | 25 | 25 | 23 | 25 | 98 |
| Payload · centered 26 × 16 image | 0 | 0 | 0 | 0 | 0 |
| Payload · centered 104 × 64 image | 47 | 47 | 47 | 48 | 189 |

B0 used the [A3a chassis](../../../src/contingency_body.py) with all six position servos. The driven encoder resolved the correct sign for 384/384 strong pairs. At the other joints the largest continuous interaction reached 0.393 count for posture and 0.565 for payload. A full turn is 4096 counts. Even before rounding, those peaks are below one count. Smaller pulses and passive perturbations also yielded zero off-axis detections. Static load offsets are different. In these equilibria, pitch and elbow positions had already shifted by two to four counts before the first command. The other encoders may be informative at a different resolution, under contact or over longer action sequences.

The passive jaw-mounted inertial instrument is a simulated sensitivity check. There is no assumption that the physical arm has one. It never enters the subsequent optical model or controller. It cleared the posture screen and missed the payload screen by one comparison on seed 44. First contributing samples ranged from 4 to 80 ms on posture and 4 to 68 ms on payload, with a further 4 ms needed to establish a consecutive pair. Median qualifying durations were 160 ms and 80 ms among resolved trials. No jaw-opening contrast resolved at this sensor for either factor. In 171/768 strong signed branches some servo torque reached the limit. There were no contacts or control or joint-limit violations. Shadow replay with the instrument absent matched mechanics at every recorded substep.

## How much does the view matter?

B0v applied the existing M1 planar reflection law to six-axis poses. A 208 × 128 pinhole grid is area averaged at a fixed field of view. The unmarked arm has a plain background. A difference needs at least two pixels with a channel change of 32 on an 8-bit scale in two successive frames. Both signed effects and their interaction must clear this margin. The channel tests and image tests have different units and thresholds. The counts are coverage checks, not a comparison of model accuracy.

| Camera offset | Coarse posture | Fine posture | Coarse payload | Fine payload |
|---|---:|---:|---:|---:|
| −20 cm | 17 | 180 | 0 | 182 |
| Center | 24 | 190 | 0 | 189 |
| +20 cm | 8 | 187 | 0 | 187 |

All entries above are out of 192. For the fine centered camera the first five actuators each gave 32/32 resolved posture interactions, the jaw 30/32. Jaw coverage fell to 20/32 at −20 cm and 27/32 at +20 cm. Coarse posture effects came only from the first three actuators. Every one of the 96 paired fine starting views already differed across payloads at two or more pixels by 32 or more. A seed-specific starting image could be a shortcut.

## Matched starts change the conclusion

B0m started the loaded and bare branches from identical integration states. Compare the loaded movement with an optical control whose arm settles like the loaded arm but responds to every action by **exactly the unloaded displacement**. For the control, render the loaded zero-command pose plus the bare signed-command displacement from the bare zero-command pose at each time. Only the observer sees this nonphysical control. The camera, scene and entire initial pose are held fixed. Zero command means fixed position setpoint.

| Centered fine image | Small · .025 rad | Strong · .060 rad | Strong, unsaturated only |
|---|---:|---:|---:|
| Comparisons | 192 | 192 | 128 |
| Loaded vs bare | 178 | 190 | 126 |
| Optical control vs bare | 178 | 190 | 126 |
| Both tests above fire | 178 | 190 | 126 |
| Loaded vs optical control | 89 | 111 | 47 |
| Residual after command ends only | 80 | 103 | 39 |

The two binary tests fired on exactly the same comparisons. **This does not mean the images or dynamics were equal.** The 111 residual hits demonstrate that some differences remained. Every strong pitch and elbow comparison had at least one saturated branch. The unsaturated subset omits both joints. At the original cutoff, residual counts per seed were 24, 22, 19, 24 out of 48 for the small command and 12, 11, 11, 13 out of 32 for the unsaturated strong subset. Neither cleared half on every seed. At thresholds 16 / 32 / 64 the small residual hit counts were 112 / 89 / 0. The strong counts were 127 / 111 / 0. Neither wrist roll nor jaw opening had any residual hits at 32. All coarse comparisons were silent at 32.

The unannounced load switch is a measurement intervention. At the switch itself both worlds are observationally identical. It is invalid to require a learner to report a hidden load before receiving any informative evidence. A later experiment must also separate inertia, gravity and friction. The measurement margin is a design choice, with no physical sensor-noise calibration.

## The next question

An **exploratory follow-up** used the small bare pulses and the same 32/255 criterion on B0m data. In the centered fine view, 184/192 within-pose command contrasts resolved. Of 96 paired-posture comparisons, 90 resolved (23, 21, 23, 23 out of 24). On the final three frames alone, 89/96 did. Each of the first five joints gave 16/16. Jaw opening gave 10/16. No actuator saturated. In the coarse view the corresponding results were 0/192 and 0/96.

Use fresh postures and action combinations for a neural prediction test. Keep all six axes and reject solutions that predict only where an edge already sits. A successful prediction would still require independent tests of body boundaries, adaptation and behavioral use.
