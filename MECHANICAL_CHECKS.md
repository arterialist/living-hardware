# C3 measurement checks

Supplement to the [C3 registration](FREE_MOVEMENT.md), before the five calibration placements and stiff control. The timing, doses, actuator gains, gates and trial inventory are unchanged.

On a separate engineering placement (default geometry shifted horizontally by 0.2 mm) the 177-case driver ran twice and reproduced the same arrays. One diagonal electrical challenge showed a soft-stop excursion. An independent artificial change of a gauge sample or the angle or velocity trace could fail exact archive comparison but escape the preliminary summary flag. Keep these as explicit integrity checks.

* Compare the pressure signal against the sum of all normals involving the spherical fingertip at the same MuJoCo step. If they differ by more than 10⁻¹⁰ N at any sample, record the discrepancy and withhold the gauge claim pending investigation. Contacts at other geometries must be retained and checked separately.
* Check every velocity against the corresponding within-step position change using Euler integration. With angular and linear coordinates in SI units, require |q(i+1) − (q(i) + .002 v(i+1))| ≤ 10⁻¹². Include the final position.
* Retain violations as separate failure reasons. The controls inject a false .7 N sample or change an encoder angle or speed. These checks verify internal consistency of measurements within the simulator. Neither exact agreement nor absence of clipping validates a physical robot.
