"""Checks of what the measurement can and cannot distinguish."""

import unittest

import numpy as np
from neuron.streams.graph import TRACE

from .bench import COUNT, HOME, plant
from .contact import score as score_contact
from .coupling import optical, sustained
from .exposure import Cable, record
from .opportunity import differences, physically_clean, simulate, verify, visited
from .population import develop
from .summarize import frequency_change


class MeasurementTests(unittest.TestCase):
    def test_both_actions_can_be_visible_without_an_interaction(self):
        # Pair 0 has the same effect in both states. Pair 1 reverses it.
        # Pair 2 differs in only one frame. Pair 3 has no detectable effect
        # in the first state, despite an interaction.
        frames = np.zeros((4, 2, 2, 5, 1, 2, 3), np.uint8)
        frames[0, :, 0, :2] = 255
        frames[1, 0, 0, :2] = frames[1, 1, 1, :2] = 255
        frames[2, 0, 0, 0] = frames[2, 1, 1, 0] = 255
        frames[3, 1, 1, :2] = 255
        result = differences(frames, 32)
        np.testing.assert_array_equal(result["interaction"], [0, 1, 0, 1])
        np.testing.assert_array_equal(result["both_and_interaction"], [0, 1, 0, 0])

    def test_surrogate_can_match_a_decision_but_change_the_image(self):
        a = np.zeros((1, 2, 2, 5, 1, 2, 3), np.uint8)
        a[0, 0, 0] = a[0, 1, 1] = 230
        b = a // 2
        self.assertEqual(
            optical(a, b)["32"],
            {"actual": [True], "surrogate": [True], "residual": [True]},
        )
        self.assertEqual(optical(a, a)["32"]["residual"], [False])
        q = np.array([[3], [-3], [3]])
        self.assertFalse(sustained(q, q, 2))
        self.assertTrue(sustained(abs(q), abs(q), 2))

    def test_contact_windows_and_matched_air_comparison(self):
        x = np.zeros((5, 8, 112, 30))
        # Force reaching the full branch for the last ten 2 ms substeps
        # should qualify. A later impact cannot supply the load criterion.
        x[1, 0, 70:80, 27] = 0.16
        x[2, 0, 80:, 27] = 1
        x[1, 0, 81:84, 1] = 4 * COUNT
        x[3, 0, 81, 1] = 4 * COUNT
        r = score_contact(x)
        self.assertEqual(r["load"], [True, False, False, False])
        self.assertTrue(r["after"][0][1])
        self.assertFalse(np.any(r["during"]))
        self.assertFalse(np.any(r["after"][2]))
        # If the effect was present in free space too, it is not a new
        # response to the surface.
        x[0, 0, 81:84, 1] = 4 * COUNT
        self.assertFalse(score_contact(x)["after"][0][1])

    def test_reversals_must_persist(self):
        pattern = np.repeat(np.tile([0, 2], 8), 16)
        early = pattern.copy()
        early[len(early) // 2 :] = 0
        motion = np.stack([pattern, early, np.arange(len(pattern))], axis=1)
        np.testing.assert_array_equal(frequency_change(motion, 2), [1, 0, 0])
        np.testing.assert_array_equal(frequency_change(motion, 4), [0, 0, 0])

    def test_cut_isolates_input_and_keeps_lateral_dynamics(self):
        graph = develop(11, balanced=True)
        brain_id = graph.fingerprint()
        model = plant()
        copies = []
        for edition in (0, 1):
            harness = Cable.attach(model.nu, 11, edition)
            copies.append(record(graph, model, harness, HOME, "cut_sense", ticks=256))
        self.assertEqual(graph.fingerprint(), brain_id)
        left, right = copies
        self.assertTrue(np.any(left["current"] != right["current"]))
        self.assertTrue(np.any(left["delta"] != right["delta"]))
        np.testing.assert_array_equal(left["motor"], right["motor"])
        np.testing.assert_array_equal(left["trace"], right["trace"])
        self.assertTrue(np.any(left["trace"][:, :, TRACE.index("M1")] != 0))

    def test_real_diagonal_replay_and_silent_counterfactual(self):
        model = plant()
        harness = Cable.attach(model.nu, 44, 0)
        raw = record(
            develop(44, bursts=True), model, harness, HOME, "intact", ticks=200
        )
        origin = visited(model, raw)[125]
        ctrl = origin.ctrl.copy()
        actions = raw["delta"][125:165]
        history = simulate(origin, actions)
        verify(history, raw, 125)
        hold = simulate(origin, np.zeros_like(actions))
        np.testing.assert_array_equal(hold[:, 18:24], np.broadcast_to(ctrl, (80, 6)))
        np.testing.assert_array_equal(origin.ctrl, ctrl)
        self.assertGreater(np.max(abs(history[:, 18:24] - hold[:, 18:24])), COUNT)
        grid = np.stack([history, hold])[None, None]
        self.assertTrue(physically_clean(grid)[0])
        for k, value in ((12, -3.5), (24, 1), (25, 1), (26, 1)):
            flagged = grid.copy()
            flagged[0, 0, 0, 0, k] = value
            self.assertFalse(physically_clean(flagged)[0])


if __name__ == "__main__":
    unittest.main()
