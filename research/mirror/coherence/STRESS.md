# C1b · Future velocity once the command has stopped

Exploratory follow-up after inspecting C1, on the same four development lives and 36 checkpoints. Keep the graph and C1 result fixed. No additional search or test set. One complete pass after replay checks. Goal is to distinguish ongoing command association from useful information about the subsequent coast. A signed lead association plus actuator inertia can do well here.

Read isolated opponent discharges at indices 20…39 as before. Stop all commands after index 39. Compare to mean velocity samples 41…60, skipping 40 to avoid the last integration interval. No future feedback, labels or updates from a branch enter the parent. Require exact replay of recorded physical observations, original C1 branch velocities and added population discharges. Log first physical difference. Score each family separately.

* C1 isolated equal-energy patterns
* Same spikes in reverse time order, keeping motor energy fixed
* Full 40-cell windows from prior M1 seed 23. For each pool take the first window whose mean drive reaches .30 and exceeds all other pools, otherwise its maximal dominance. Keep coactivity and disclose repeats. No selection on prediction or movement outcomes.

Report cosine on all six pairs, silent contrasts, mean absolute angular velocity error across both joints and all actions. Fixed scale for PAULA is .50 rad/s for seven net spikes per cell in 20 ticks, an uncalibrated engineering convention. Compare zero, persistence, a signed dominant axis per lead from past conditional means, and C1's lag filter with zeros after the burst. Weight signed directions by mean drive and .50 rad/s. Magnitude depends on the scale, cosine does not. Report both. Test the two-timescale candidate, matched lateral cut, and frozen-at-birth control. Positive late cosine in every seed and superiority to both signed and lagged controls across all three families required for an advantage. No causal role of recurrence unless cutting it degrades the result consistently. No inference to internally generated plans, unobserved mechanics, visual transfer or behavior.
