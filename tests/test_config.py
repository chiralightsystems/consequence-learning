import tempfile
import unittest
from pathlib import Path

from consequence.config import load_json_object


class ConfigTest(unittest.TestCase):
    def test_strict_json(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'config.json'
            for raw in ('[]', '{"x":{"k":0,"k":1}}', '{"x":1e309}', '{"x":NaN}'):
                path.write_text(raw, encoding='utf-8')
                with self.assertRaises(ValueError):
                    load_json_object(path)
            path.write_text('{"x":0.003,"y":[1]}', encoding='utf-8')
            self.assertEqual(load_json_object(path), {"x":0.003,"y":[1]})
