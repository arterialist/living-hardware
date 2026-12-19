# M1 · Single-arm photo pilot


The [fixed pilot design](SINGLE_ARM.md) kept the existing network and physically removed arm 1 from MuJoCo. All 48 conditions ran for six seconds. Each of eight additional clean replays matched across all saved arrays. All photos matched their live first frame. Wrist marks changed two or three pixels initially. Wall marks changed two.

| Prior clean mirror experience | Live wrist, changed drive ticks by seed 11 / 23 / 44 / 77 | Static wrist | Live and static wall |
|---|---|---|---|
| None | 0 / 0 / 240 / 0 | All zero | All zero |
| 30 s | 355 / 127 / 0 / 0 | All zero | All zero |

The null photo result concerns movement differences against the clean photo. Seed 44 after experience still produced two SelfSurprise spikes with the marked photo versus zero with its clean twin. For seed 11 after experience the live wrist mark reduced SelfSurprise from 51 to 39 and probe spikes from four to two. Its peak joint difference was 12.83°. Changes include suppression. The responding seeds changed between exposure conditions. Pose, habituation and motor phase also vary with experience. These data cannot isolate learning, demonstrate an attempt to inspect a mark, or establish that M1 understands why the picture cannot change.

The most informative next comparison keeps motion present while removing control over the image. Use an independent matched movie and a small predeclared mechanical disturbance, with optical exposure and sham controls. Compare a behavior with a directional prediction, such as recovering a view of the wrist after occlusion. Replaying the very same deterministic trial from the same state is a fidelity check. A separate familiar-other photograph would be needed to test visual identity.
