"""Real CPU-only EXL3 metadata regression, run inside the development image."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class Exl3MetadataTests(unittest.TestCase):
    def test_ernie_persistent_decode_profiles(self):
        package = Path(__file__).resolve().parents[1] / 'tools/aot/package_exl3_aot.py'

        def predict(*flags):
            with tempfile.TemporaryDirectory() as output:
                subprocess.run([sys.executable, str(package), 'build', '--metadata-only', '--output', output,
                                '--geometry', 'ernie55f', '--role', 'coordinator', '--codebook', 'mul1',
                                '--bits', '4', '5', '--capacities', '1,16,80,128,256,1024,2048,2752,4096', *flags],
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), check=True)
                return json.loads((Path(output) / 'exl3.metadata.json').read_bytes())

        base, enabled = predict(), predict('--ernie-persistent-decode')
        self.assertEqual(base.keys(), enabled.keys())
        self.assertEqual({key for key, meta in enabled.items() if meta.get('mul1_routed_decode')},
                         {f'rtx-tp{tp}/m{cap}' for tp in (1, 2) for cap in (1, 16, 80, 128)})
        for key, meta in enabled.items():
            with self.subTest(key=key):
                self.assertFalse(base[key].get('mul1_routed_decode'))
                if meta['capacity'] > 128:
                    self.assertEqual(base[key], meta)
                    continue
                self.assertFalse(meta['direct'])
                self.assertTrue(meta['requires_route_preparation'])
                self.assertEqual((meta['activation'], meta['output_dtype']), ('situ', 'fp32'))
                self.assertLess(meta['unique_execution_buffer_bytes'], base[key]['unique_execution_buffer_bytes'])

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
