# One-arm diagnostic plan

This is an exploratory test of unchanged M1, separate from the eight-pair study. No tuning, no test split, no mechanism or recognition claim. Preserve every condition. Keep the two-arm test and its same-beat failure.

[Kohda et al. 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC9963968/) tested mirror-experienced unmarked fish viewing marked self-photographs. Six of eight scraped their throats. The unmarked self and marked familiar fish were controls. A photo can evoke an action even when the photo cannot respond. [Sogawa et al. 2025](https://www.nature.com/articles/s41598-025-25837-0) also tested fish marked before first mirror exposure. This motivates varying experience before the first mark. These are analogies. A single visually anonymous arm lacks a validated familiar-other control and a natural scraping behavior.

Remove the second arm, its contacts and actuators in MuJoCo. Keep arm 0 at its existing location, standard four leads to two axes, full passive joints, colored backdrop and moving distractor. Neural seeds 11, 23, 44, 77. Each starts untrained. Fork before the first frame and again after 30 seconds of ordinary clean mirror input. At each fork, run exactly 1,500 ticks (6 s) in every cell of the following design.

- Live mirror or static picture captured from the identical starting pose. In photo trials the actual arm remains unmarked throughout exposure.
- Clean, cobalt wrist mark or cobalt wall mark behind arm 0. The wall is a spatial control. Visibility and retinal contrast can differ. Record initial pixel changes and flag invisible stimuli.
- Replay the clean mirror inputs into an independent copy from the same state. Require identical spikes, drives and physical trajectory. This is a fidelity control.

Compare each stimulus with the same medium's clean twin. Score cumulative SelfSurprise and probe spikes, count changed four-pool vectors, and peak absolute pan or pitch difference. A counterexample with equal motor vectors in a visible mark trial refutes a reliable command response across these seeds. No command change means no mark-driven inspection within that window. Any change is insufficient to identify a directed action, self-recognition or a model of image controllability. A frozen picture removes all motion, including distractor motion. A null result can reflect the motion gate. A positive result can reflect a local transient. Retain the observer outside cognition.

Stop after all 48 stimulus trials and 8 clean replay checks. No selective reruns or post-hoc threshold. Fix and document any instrumentation failure before interpretation. Save compact traces locally with source hashes.
