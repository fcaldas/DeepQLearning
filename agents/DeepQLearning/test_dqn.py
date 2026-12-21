import tempfile
import unittest
from pathlib import Path

import numpy as np

from neuralnet import LegacyNNet, NNet, bellman_targets
from replaybuffer import NStep, ReplayBuffer, reflect_cartpole
from run import Environment, train


class DQNTests(unittest.TestCase):
    def test_terminal_does_not_bootstrap_but_time_limit_can(self):
        actual = bellman_targets(np.array([2, 2]), np.array([True, False]),
                                 np.array([np.nan, 10]), .98)
        np.testing.assert_allclose(actual, [2, 11.8])

    def test_replay_wraps_and_does_not_sample_uninitialized_rows(self):
        replay = ReplayBuffer(2, np.random.RandomState(7))
        for state in range(3):
            replay.add(np.full(4, state), 0, 0, np.full(4, state), False)
        self.assertEqual(len(replay), 2)
        self.assertEqual({replay.sample(1)[0, 0] for _ in range(50)}, {1, 2})
        with self.assertRaises(ValueError):
            replay.sample(3)

    def test_nstep_flushes_on_truncation_without_crossing_into_next_episode(self):
        returns = NStep(3, .5)
        self.assertEqual(list(returns.add(0, 0, 2, 1, False, False)), [])
        self.assertEqual(list(returns.add(1, 0, 4, 2, False, True)),
                         [(0, 0, 4, 2, False, 2), (1, 0, 4, 2, False, 1)])
        self.assertEqual(list(returns.add(9, 1, 1, 10, True, False)),
                         [(9, 1, 1, 10, True, 1)])

    def test_reflection_matches_original_upright_physics(self):
        env = Environment("CartPoli-v0")
        try:
            state = np.array([.01, .1, .02, .08])
            action = .35
            env.reset(3)
            env.env.state = state
            next_state, reward, terminal, _ = env.step(action)
            row = np.array([[*state, action, reward, *next_state, terminal, 1]])
            reflected = reflect_cartpole(row, [True])[0]
            env.reset(3)
            env.env.state = reflected[:4]
            other, other_reward, other_terminal, _ = env.step(reflected[4])
            np.testing.assert_allclose(other, reflected[6:10], atol=1e-12)
            self.assertEqual((other_reward, other_terminal), (reward, terminal))
        finally:
            env.close()

    def test_legacy_batched_values_match_per_action_loop(self):
        model = LegacyNNet(16, np.linspace(-1, 1, 50), 3)
        try:
            states = np.random.RandomState(9).normal(size=(16, 4)).astype(np.float32)
            old = np.stack([
                model.session.run(model.output, {model.state: np.column_stack(
                    [states, np.full(len(states), action, dtype=np.float32)])}).ravel()
                for action in model.actions_discrete
            ], axis=1)
            np.testing.assert_allclose(model.values(states), old, atol=1e-6)
        finally:
            model.close()

    def test_target_copies_only_at_sync_steps(self):
        model = NNet(16, np.array([-1, 1]), 3)
        try:
            batch = np.zeros((16, 12), dtype=np.float32)
            batch[:, 4:6] = [-1, 100]
            feed = {model.state: batch[:, :4]}
            online, target = model.session.run([model.online, model.delayed], feed)
            np.testing.assert_array_equal(online, target)
            model.train(batch, model.target_interval - 1)
            online, delayed = model.session.run([model.online, model.delayed], feed)
            self.assertFalse(np.array_equal(online, delayed))
            np.testing.assert_array_equal(delayed, target)
            model.train(batch, model.target_interval)
            online, delayed = model.session.run([model.online, model.delayed], feed)
            np.testing.assert_array_equal(online, delayed)
        finally:
            model.close()

    def test_checkpoint_round_trip(self):
        first = NNet(16, np.array([-1, 1]), 3)
        second = NNet(16, np.array([-1, 1]), 4)
        try:
            state = np.ones((1, 4))
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "policy"
                first.save(path)
                second.load(path)
            np.testing.assert_array_equal(first.session.run(first.online, {first.state: state}),
                                          second.session.run(second.online, {second.state: state}))
        finally:
            first.close()
            second.close()

    def test_all_original_action_grids_and_seeded_resets(self):
        for name, count in (("CartPole-v1", 2), ("CartPoli-v0", 50),
                            ("CartPoli-v1", 7), ("CartPoli-v2", 30)):
            with self.subTest(name=name):
                env = Environment(name)
                try:
                    self.assertEqual(len(env.actions), count)
                    np.testing.assert_array_equal(env.reset(27), env.reset(27))
                    self.assertEqual(env.step(env.actions[0])[0].shape, (4,))
                finally:
                    env.close()

    def test_short_entry_point_is_reproducible(self):
        a = train("CartPole-v1", "dqn", 2, 300, 2)
        b = train("CartPole-v1", "dqn", 2, 300, 2)
        self.assertEqual(a["checkpoints"], b["checkpoints"])


if __name__ == "__main__":
    unittest.main()
