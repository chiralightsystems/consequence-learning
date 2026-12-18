"""CPU checks for hybrid supervision masks, packed frame targets and schedules."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from consequence.pusht.data import joint_loss
from consequence.pusht.engine import create_policy, learning_rate, supervision
from consequence.pusht.evaluate import COHORT, _score, _summary
from consequence.pusht.image_model import ImagePolicy
from consequence.pusht.train import restore


class PushTScoreTest(unittest.TestCase):
    def test_held_out_distribution(self):
        ids = COHORT["heldout_physics"]
        self.assertEqual(len(set(ids)), 150)
        counts = np.unique(np.array(ids) // 101, return_counts=True)
        np.testing.assert_array_equal(counts[0], np.arange(135, 150))
        np.testing.assert_array_equal(counts[1], np.full(15, 10))

    def test_goal_gate_and_deadlines(self):
        class Episode:
            ref = SimpleNamespace(episode_id=1, reset_seed=2, cog_seed=3, split="validation")
            goal_pose = np.zeros(3)

            def __len__(self):
                return 2

        # STOP at exact threshold is early. Accept on the 7th observation
        # after the forced HOLD, counting 7 executed moves in total.
        trace = dict(coverage=[0., .95, .7, .85, .90, .94, .96],
                     outputs=[[1], [-1], [1], [-1], [-1], [-1], [-1], [1]])
        short = _score(Episode(), trace, 3, "trial.npz")
        full = _score(Episode(), trace, 6, "trial.npz")
        self.assertTrue(short["timed_out"])
        self.assertFalse(short["ever_success"])
        self.assertTrue(full["stop_success"])
        self.assertEqual(full["first_success_tick"], 7)
        self.assertEqual(full["raw_first_stop"]["commands"], 2)
        self.assertFalse(full["raw_successful_stop"])
        self.assertEqual(_summary([full])["reaches_by_budget"],
                         {"1x": 0, "2x": 0, "3x": 0, "6x": 1})


class CommandTrainingTest(unittest.TestCase):
    def test_control_gradients_match_and_successors_are_detached(self):
        scores = torch.randn(5, 16, requires_grad=True)
        targets = torch.randn(5, 16)
        targets[:, 15] = torch.tensor([-1., 1., -1., -1., 1.])
        move = targets[:, 15] < 0
        base = joint_loss(scores, targets)
        masked = joint_loss(scores, targets, command_only=True)
        xy = (scores[move, :2] - targets[move, :2]).square().mean()
        stop = (scores[:, 15] - targets[:, 15]).square().mean()
        torch.testing.assert_close(masked["total"], (2 * xy + stop) / 15)
        g, = torch.autograd.grad(base["total"], scores)
        g[:, 2:15] = 0
        masked["total"].backward()
        torch.testing.assert_close(scores.grad, g)
        self.assertEqual(scores.grad[~move, :15].count_nonzero(), 0)
        self.assertFalse(masked["block_mse"].requires_grad)
        targets[:, 2:15] += 100
        targets[~move, :2] += 100
        other = joint_loss(scores, targets, command_only=True)
        torch.testing.assert_close(other["total"], masked["total"])

    def test_supervision_cannot_change_on_resume(self):
        self.assertEqual(supervision({}), "kinematics")
        with self.assertRaises(ValueError):
            supervision({"supervision": "unknown"})
        with patch("torch.load", return_value={"config": {}}):
            with self.assertRaisesRegex(ValueError, "supervision"):
                restore(None, None, None, {"supervision": "command_stop_only"})


class ImageTrainingTest(unittest.TestCase):
    def test_identical_start_for_common_parameters(self):
        torch.manual_seed(17)
        control = create_policy("command_stop_only")
        torch.manual_seed(17)
        image = create_policy("next_frame")
        image_state = image.state_dict()
        for name, value in control.state_dict().items():
            self.assertTrue(torch.equal(value, image_state[name]), name)
        self.assertEqual(sum(p.numel() for p in control.parameters()), 31_819_752)
        self.assertEqual(sum(p.numel() for p in image.parameters()), 35_135_595)

    def test_full_schedule(self):
        for step, lr in ((1, 2e-4), (256, 2e-4), (257, 1e-4), (4096, 1e-4),
                         (4097, 5e-5), (6144, 5e-5), (6145, 2.5e-5), (7168, 2.5e-5),
                         (7169, 1e-5), (8192, 1e-5)):
            self.assertEqual(learning_rate(step), lr)

    def test_terminal_and_chunk_boundaries(self):
        torch.manual_seed(17)
        policy = ImagePolicy()
        # The final MOVE of lane 2 crosses the 16-row checkpoint boundary.
        lengths = torch.tensor([4, 13])
        moves = torch.tensor([*range(3), *range(4, 16)])
        x = torch.randn(17, 512, requires_grad=True)
        targets = torch.randn(17, 16)
        targets[:, 15] = 1
        targets[moves, 15] = -1
        targets.requires_grad_()
        rgb = torch.randint(256, (17, 112, 112, 3), dtype=torch.uint8)
        weight = torch.zeros((17, 112, 112), dtype=torch.float16)
        weight[:, 4:22, 9:14] = 1
        weight[:, 4:22, 14] = 0.25
        losses = policy.image_loss(x, targets, rgb, weight, lengths)
        with torch.no_grad():
            score, prediction = policy._decode(x)
            command = (score[moves, :2] - targets[moves, :2]).square().mean()
            stop = (score[:, 15] - targets[:, 15]).square().mean()
            expected = rgb[moves + 1].permute(0, 3, 1, 2).float() / 255
            weights = weight[moves + 1, None].float()
            error = (prediction[moves] - expected).square() * weights
            image = (error.sum((1, 2, 3)) / (3 * weights.sum((1, 2, 3)))).mean()
            torch.testing.assert_close(losses["total"], image + (2 * command + stop) / 15)
        losses["total"].backward()
        self.assertEqual(torch.count_nonzero(targets.grad[:, 2:15]), 0)
        self.assertEqual(torch.count_nonzero(targets.grad[[3, 16], :15]), 0)
        self.assertEqual(torch.count_nonzero(policy.decoder.head.weight.grad[2:15]), 0)
        self.assertGreater(policy.decoder.image.rgb.weight.grad.norm().item(), 0)
        self.assertGreater(targets.grad[[3, 16], 15].abs().min().item(), 0)


if __name__ == "__main__":
    unittest.main()
