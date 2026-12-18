"""CPU-only supervision and control-loop invariants. No simulator download needed."""

import unittest

import numpy as np

from consequence.cube.data import TrainingCorpus
from consequence.cube.evaluate import rollout_episode
from consequence.cube.simulator import telemetry


class CubeTests(unittest.TestCase):
    def test_teacher_forcing_stays_within_episode(self):
        def example(index):
            offset = index * 10
            images = np.full((3, 2, 2, 3), offset, np.uint8)
            images[:, 0, 0, 0] += np.arange(3, dtype=np.uint8)
            return {"rgb": images, "goal_rgb": images[-1],
                    "proprio": np.full((3, 20), offset, np.float32),
                    "command": np.full((2, 5), 0.25 + index * 0.5, np.float32)}

        corpus = TrainingCorpus.__new__(TrainingCorpus)
        corpus.episode = example
        batch = corpus.collate([0, 1])
        for key, expected in (("move_mask", [True, True, False] * 2),
                              ("stop_target", [-1, -1, 1] * 2)):
            np.testing.assert_array_equal(batch[key], expected)
        np.testing.assert_array_equal(batch["previous_command_valid"][:, 0], [False, True, True] * 2)
        np.testing.assert_array_equal(batch["previous_command"][:, 0], [0, .25, .25, 0, .75, .75])
        np.testing.assert_array_equal(batch["goal_rgb"][:, 0, 0, 0], [2, 12])
        np.testing.assert_array_equal(batch["next_rgb"][:, 0, 0, 0], [1, 2, 0, 11, 12, 0])
        np.testing.assert_array_equal(batch["next_proprio"][:, 0], [0, 0, 0, 10, 10, 0])

    def test_telemetry_is_robot_only(self):
        info = {"proprio/joint_pos": np.arange(6), "proprio/joint_vel": np.arange(6, 12),
                "proprio/effector_pos": np.arange(12, 15), "proprio/effector_yaw": [0],
                "proprio/gripper_opening": [17], "proprio/gripper_contact": [18],
                "proprio/gripper_vel": [19], "privileged/block_0_pos": [999, 999, 999]}
        np.testing.assert_array_equal(telemetry(info), [*range(15), 1, 0, 17, 18, 19])

    def test_early_stop_is_diagnostic_and_terminal_probe_does_not_act(self):
        def observation(reached):
            return {"success": reached, "goal_distance": .03 if reached else .08,
                    "terminated": reached, "truncated": False}

        class Robot:
            moves = 0

            def step(self, command):
                self.moves += 1
                return observation(True)

        robot = Robot()

        def predict(obs, previous, valid, terminal):
            self.assertEqual(valid, terminal)
            return {"command": None if terminal else np.zeros(5), "stop_score": .5,
                    "policy_seconds": .01}

        result, arrays = rollout_episode(robot, observation(False), 30, predict)
        self.assertEqual(robot.moves, 1)
        self.assertTrue(result["success"])
        self.assertTrue(result["terminal_stop_requested"])
        self.assertFalse(result["ungated_first_stop_success"])
        np.testing.assert_array_equal(arrays["stop_boundary"], [0, 1])


if __name__ == "__main__":
    unittest.main()
