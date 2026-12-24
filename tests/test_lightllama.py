import os
import sys
import tempfile
import unittest
from pathlib import Path

os.environ["LIGHTLLAMA_HOME"] = tempfile.mkdtemp()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lightllama


class LightLlamaTest(unittest.TestCase):
    def test_aliases_and_commands(self):
        self.assertIn("qwen4:35b-a3b", lightllama.ALIASES)
        self.assertEqual(lightllama.main(["list", "--remote"]), 0)
        self.assertEqual(lightllama.main(["show", "qwen2.5:0.5b"]), 0)
        self.assertEqual(lightllama.main(["version"]), 0)


if __name__ == "__main__":
    unittest.main()
