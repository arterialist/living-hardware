"""No hardware. Synthetic spikes, passive MuJoCo checks and isolated branches."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts import exp_somatic as exp
from src.somatic_agent import Agent, TICKS, SENSES, decode, afferents
from src.somatic_analysis import inspect, performance, replay_motion, read, sensory_only
from src.somatic_body import Body


class SomaticTests(unittest.TestCase):
    def test_body_contact_and_clones(self):
        for plate in (True, False):
            b = Body(892, plate=plate)
            np.testing.assert_array_equal(b.advance(np.zeros(6)).counts, 0)
            c = exp.clone(b)
            old = b.data.qpos.copy()
            contacts = 0
            for i in range(10):
                buf = np.empty((100, 20))
                m = c.advance(np.eye(6)[0], record=buf)
                self.assertEqual(m.contacts, buf[:, 18].sum())
                self.assertEqual(m.plate_contacts, buf[:, 19].sum())
                self.assertEqual(m.touching_steps, np.count_nonzero(buf[:, 19]))
                contacts += m.plate_contacts
                self.assertLessEqual(m.force.max(), 3.5)
            self.assertEqual(plate, bool(contacts))
            np.testing.assert_array_equal(b.data.qpos, old)
            with self.assertRaises(ValueError):
                c.advance(np.ones(6))

    def test_replay_and_altered_timing(self):
        a = Agent(892)
        n = 160
        x = np.zeros((n, 13))
        x[0, -1] = 1
        # Deliberately incompatible stimulus trains stress the motor rhythm.
        x[:, :SENSES] = np.random.default_rng(892).integers(0, 2, (n, SENSES))*15
        s = a.engine.run(x, TICKS)
        packed = s.packed.reshape(n, TICKS, -1)
        motive, cmd, sense, q = inspect(packed, a.anatomy, x)
        np.testing.assert_array_equal(q, replay_motion(sense, cmd))
        self.assertTrue(q.any())
        with self.assertRaises(ValueError):
            read(np.roll(packed, 1, axis=1), a.anatomy.motor, 7)
        self.assertTrue((cmd.sum(axis=0) > 0).all())
        self.assertTrue((motive.sum(axis=0) > 0).all())
        sham = a.engine.branch().run(x, TICKS)
        cut = a.engine.cut_branch(a.anatomy.return_ports).run(x, TICKS)
        np.testing.assert_array_equal(sham.packed[:6], cut.packed[:6])
        self.assertTrue((sham.spikes(a.anatomy.motor) != cut.spikes(a.anatomy.motor)).any())

    def test_perturbation_in_isolation(self):
        agent = Agent(892)
        arm = Body(892)
        for t in range(6):
            pre = agent.engine.branch()
            cmd, event, sensory = agent.step(np.zeros(6))
            act = exp.fork_test(t, agent, arm, sensory, np.eye(6), event, cmd, pre)
            np.testing.assert_array_equal(act["counts"][0], exp.clone(arm).advance(cmd).counts)
            np.testing.assert_array_equal(act["counts"][1], 0)
            self.assertGreater(np.abs(act["counts"][2]).max(), 7)
            self.assertEqual(agent.engine.tick, (t+1)*TICKS)

    def test_sensor_and_direction(self):
        with self.assertRaises(ValueError):
            afferents([np.nan]*6)
        a = Agent(892)
        x = np.array([7, -8, 19, 4, -14, -100])
        cmd, trial, _ = a.step(x)
        self.assertLessEqual(np.abs(cmd).sum(), 1)
        np.testing.assert_array_equal(trial.spikes(a.anatomy.graph.regions["spindle"])[0],
                                      [0, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 1])
        onehot = trial.spikes(a.anatomy.motor)[7]
        on = int(onehot.argmax())
        if on < 12:
            self.assertEqual(cmd[on//2], 1-2*(on % 2))

    def test_scoring_matches_previous_transition(self):
        turns = np.arange(exp.N)
        goal = np.eye(12, dtype=np.uint8)[turns % 12]
        s = np.roll(goal, 1, axis=0)
        cmd = np.column_stack((goal, np.zeros(len(goal))))
        summary = performance(goal, cmd, s, goal.astype(float), goal)
        for window in summary.values():
            self.assertEqual(window["hits"], window["n"])
            self.assertEqual(window["mse"]["prediction"], 0.)
            self.assertAlmostEqual(window["mse"]["persistence"], 2/12)
        changed = s.copy()
        changed[281:] = 1-s[281:]
        np.testing.assert_array_equal(sensory_only(s)[:281], sensory_only(changed)[:281])


if __name__ == "__main__":
    unittest.main()
