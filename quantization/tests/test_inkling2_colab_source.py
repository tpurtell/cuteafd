"""CPU-only tests of public source metadata/transport, not numerical fixtures."""
import io
import json
from pathlib import Path
import struct
import tempfile
import unittest

from quantization.inkling2_mul1_colab import source_manifest as source
from quantization.inkling2_mul1_colab.shard_cache import ShardCache


class Response(io.BytesIO):
    def __init__(self, data, status=206, headers=None):
        super().__init__(data)
        self.status = status
        self.headers = headers or {}


class SourceTests(unittest.TestCase):
    def test_range_rejects_full_or_wrong_response(self):
        def bad(req, timeout):
            return Response(b"12345678", 200, {"Content-Length": "8"})
        with self.assertRaisesRegex(ValueError, "exact range"):
            source.read_range("mtp.safetensors", 0, 7, 100, opener=bad)

        def good(req, timeout):
            self.assertEqual(req.headers["Range"], "bytes=0-7")
            return Response(b"12345678", headers={"Content-Range": "bytes 0-7/100"})
        self.assertEqual(source.read_range("mtp.safetensors", 0, 7, 100, opener=good), b"12345678")

    def test_header_extent_is_complete(self):
        head = json.dumps({"a": {"dtype": "U8", "shape": [3], "data_offsets": [0, 3]}}).encode()
        raw = struct.pack("<Q", len(head)) + head
        self.assertEqual(source.parse_header("test", raw, len(raw)+3)[1], len(raw))
        with self.assertRaisesRegex(ValueError, "whole shard"):
            source.parse_header("test", raw, len(raw)+4)

    def test_cache_resume_and_pin(self):
        names = sorted(source.SHARDS)
        data = {name: (name.encode() + b"\n") for name in names}
        manifest = {"schema": "inkling2-colab-source-v1", "repo": source.REPO,
                    "revision": source.REVISION, "shards": {
            n: {"bytes": len(v), "sha256": source.sha(v), "data_offset": 2,
                "header_sha256": source.sha(v[:2])} for n,v in data.items()}}
        requests = []
        def opener(req, timeout):
            name = req.full_url.rsplit("/", 1)[-1]
            body = data[name]
            start, end = map(int, req.headers["Range"].split("=")[1].split("-"))
            requests.append((name, start, end))
            return Response(body[start:end+1], headers={"Content-Range": f"bytes {start}-{end}/{len(body)}"})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "cache"
            cache = ShardCache(root, manifest, budget_bytes=2*len(data[names[0]]), reserve_bytes=0, opener=opener)
            (root / (names[0]+".part")).write_bytes(data[names[0]][:3])
            with cache.phase([names[0],names[1]]) as paths:
                self.assertEqual(paths[names[0]].read_bytes(), data[names[0]])
                self.assertEqual(requests[0][1], 3)
                with self.assertRaises(RuntimeError):
                    cache.ensure(names[2])
            cache.ensure(names[2])
            self.assertFalse((root/names[0]).exists())
            self.assertTrue((root/names[1]).exists())
            self.assertTrue((root/names[2]).exists())
            again = ShardCache(root, manifest, budget_bytes=2*len(data[names[0]]), reserve_bytes=0, opener=opener)
            self.assertEqual(again.ensure(names[2]).read_bytes(), data[names[2]])
            self.assertEqual(len(requests), 3)
            (root/"foreign.txt").write_text("not owned")
            with self.assertRaisesRegex(ValueError, "unowned"):
                ShardCache(root, manifest, budget_bytes=2*len(data[names[0]]), reserve_bytes=0, opener=opener)

    def test_phase_reservation_evicts_cache_hits_before_output(self):
        from collections import namedtuple
        from unittest.mock import patch
        import quantization.inkling2_mul1_colab.shard_cache as mod
        names = sorted(source.SHARDS)
        body = b"fixed-size-transport-fixture"
        manifest = {"schema":"inkling2-colab-source-v1", "repo":source.REPO,
                    "revision":source.REVISION, "shards":{
            n: {"bytes":len(body), "sha256":source.sha(body),
                "data_offset":2, "header_sha256":source.sha(body[:2])} for n in names}}
        requests = []
        def opener(req, timeout):
            requests.append(req.full_url)
            return Response(body, headers={"Content-Range":f"bytes 0-{len(body)-1}/{len(body)}"})
        with tempfile.TemporaryDirectory() as tmp:
            cache = ShardCache(Path(tmp)/"cache", manifest, budget_bytes=3*len(body),
                               reserve_bytes=len(body), opener=opener)
            Extent = namedtuple("Extent", "total used free")
            total = 4*len(body)
            def diskusage(_path):
                used = cache._physical_bytes()
                return Extent(total, used, total-used)
            with patch.object(mod.shutil, "disk_usage", diskusage):
                for name in names[:3]:
                    cache.ensure(name)
                self.assertEqual(len(requests),3)
                with cache.phase([names[0]], reserve_bytes=2*len(body)):
                    self.assertEqual(cache._physical_bytes(),2*len(body))
                    self.assertTrue((cache.root/names[0]).is_file())
                    clock = cache.clock
                    for _ in range(5):
                        cache.ensure(names[0])
                    self.assertEqual(cache.clock, clock)  # no per-expert fsync
                    with self.assertRaisesRegex(RuntimeError, "outside active phase"):
                        cache.ensure(names[1])
                with self.assertRaisesRegex(RuntimeError, "cannot fit phase"):
                    with cache.phase([names[0]], reserve_bytes=total):
                        self.fail("admitted impossible reservation")
                self.assertEqual(len(requests),3)

    def test_tampered_hit_in_active_phase_fails_closed(self):
        names = sorted(source.SHARDS)
        body = b"fixed-size-transport-fixture"
        manifest = {"schema":"inkling2-colab-source-v1", "repo":source.REPO,
                    "revision":source.REVISION, "shards":{
            n: {"bytes":len(body), "sha256":source.sha(body),
                "data_offset":2, "header_sha256":source.sha(body[:2])} for n in names}}
        def opener(req, timeout):
            return Response(body, headers={"Content-Range":f"bytes 0-{len(body)-1}/{len(body)}"})
        with tempfile.TemporaryDirectory() as tmp:
            cache = ShardCache(Path(tmp)/"cache",manifest,budget_bytes=len(body),
                               reserve_bytes=0,opener=opener)
            name = names[0]
            with cache.phase([name]):
                path = cache.root/name
                path.write_bytes(b"x"+body[1:])
                with self.assertRaisesRegex(ValueError,"SHA differs"):
                    cache.ensure(name)


class FrontierTests(unittest.TestCase):
    def test_block_aliases_are_stable(self):
        from quantization.inkling2_mul1_colab.frontier import Frontier, frontier_payload_bytes
        current = Frontier.initial()
        for i in range(48):
            nxt, obsolete = current.advance()
            self.assertEqual(nxt.next_layer, i+1)
            self.assertEqual(current.partial in nxt.blocks, i % 6 == 0)
            self.assertEqual(obsolete, () if i % 6 == 0 else (current.partial,))
            self.assertEqual(Frontier.from_dict(nxt.as_dict()), nxt)
            current = nxt
        self.assertEqual(len(current.blocks), 8)
        self.assertEqual(frontier_payload_bytes(2048, current), 9*2048*4608*2)
        with self.assertRaises(ValueError):
            current.advance()


if __name__ == "__main__":
    unittest.main()
