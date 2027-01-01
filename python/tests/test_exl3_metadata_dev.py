"""Real CPU-only EXL3 metadata regression, run inside the development image."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class Exl3MetadataTests(unittest.TestCase):
    def test_fitq_ws_a8_peak_shared_memory(self):
        # v10.0.0-rc1 GLM FITQ M, rtx-tp1 and tp1-rank0 m1024-a8
        # v41_exl3.json. A fresh process isolates each offline CUDA target.
        exporter = Path(__file__).resolve().parents[1] / 'tools/aot/export_b12x_exl3_aot.py'
        for capability, dtype, expected in [(120, 'fp32', 99584), (121, 'bf16', 97472)]:
            with self.subTest(capability=capability), tempfile.TemporaryDirectory() as output:
                args = [sys.executable, str(exporter), '--metadata-only', '--output', output,
                        '--capability', str(capability), '--hidden', '6144', '--intermediate', '2048',
                        '--experts', '256', '--topk', '8', '--capacity', '1024', '--swiglu-limit', 'none',
                        '--slot-class', 'M', '--slot-path', 'a8_prefill', '--ws-dynamic-tiles',
                        '--output-dtype', dtype]
                if capability == 121:
                    args.append('--shared-fc1-rotation')
                subprocess.run(args, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), check=True)
                path = Path(output) / 'v41_exl3.metadata.json'
                self.assertEqual(list(Path(output).iterdir()), [path])
                self.assertEqual(json.loads(path.read_bytes())['shared_memory_bytes'], expected)


if __name__ == '__main__':
    unittest.main()
