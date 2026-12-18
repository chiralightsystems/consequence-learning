"""Check published layer sizes and optional model files on CPU."""
from pathlib import Path
import unittest

import torch
from torch import nn

from consequence.config import load_json_object
from consequence.cube.model import CubePolicy, from_checkpoint
from consequence.pusht.engine import create_policy
from consequence.pusht.evaluate import load_policy
from consequence.stack import HybridStack


class PublishedModels(unittest.TestCase):
    def test_hybrid_stack(self):
        stack = HybridStack()
        self.assertEqual(sum(p.numel() for p in stack.parameters()), 11_035_400)
        self.assertEqual(len(stack.blocks), 2)
        for block in stack.blocks:
            self.assertIsInstance(block.gru, nn.GRU)
            for ffn in (block.ffn1, block.ffn2):
                self.assertIsInstance(ffn[2], nn.GELU)
                self.assertEqual((ffn[1].in_features, ffn[1].out_features), (512, 1024))

    def test_parameter_counts(self):
        for mode, expected in (("command_stop_only", 31_819_752),
                               ("kinematics", 31_819_752), ("next_frame", 35_135_595)):
            policy = create_policy(mode)
            self.assertEqual(sum(p.numel() for p in policy.parameters()), expected)
        cube = CubePolicy(torch.zeros(20), torch.ones(20))
        self.assertEqual(sum(p.numel() for p in cube.parameters()), 53_713_909)

    @unittest.skipUnless(Path("weights/cube.pt").is_file(), "Cube weights are optional")
    def test_cube_weights(self):
        policy = from_checkpoint("weights/cube.pt")
        self.assertTrue((policy.proprio_scale > 0).all())

    @unittest.skipUnless(Path("weights/pusht-rgb.pt").is_file(), "Push-T weights are optional")
    def test_push_weights(self):
        for name, spec in load_json_object("weights/manifest.json").items():
            if not name.startswith("pusht-") or not Path("weights", name).is_file():
                continue
            config = load_json_object(f"configs/{name.removesuffix('.pt').removesuffix('-5120')}.json")
            policy, step = load_policy(config, Path("weights", name), device="cpu")
            self.assertEqual(spec["step"], step)
            self.assertEqual(spec["supervision"], policy.supervision)
