"""CPU-only transport provenance tests (no model fixture payloads)."""
from pathlib import Path
import json
import tempfile
import unittest

from quantization.inkling2_mul1_colab.bundle import receive, seal


class BundleTests(unittest.TestCase):
    def test_content_identity_survives_transport(self):
        with tempfile.TemporaryDirectory() as d:
            r = Path(d).resolve()
            src = r/"source"
            (src/"frontier").mkdir(parents=True)
            (src/"frontier/partial").write_bytes(b"fixture checkpoint")
            (src/"group").write_bytes(b"fixture group")
            a,m = r/"segment.tar",r/"manifest.json"
            manifest = seal(src, ["frontier/partial","group"], a,m,identity="run",generation=1,max_payload_bytes=100)
            output = r/"received"
            receipt = receive(a,m,output,expected_identity="run",expected_generation=1,max_payload_bytes=100)
            self.assertEqual((output/"group").read_bytes(), b"fixture group")
            self.assertEqual(receipt["files"]["group"]["sha256"], manifest["files"]["group"]["sha256"])
            self.assertEqual(receipt["files"]["group"]["producer_file_identity"], manifest["files"]["group"]["producer_file_identity"])
            self.assertEqual(json.loads((output/"bundle-import-receipt.json").read_text()),receipt)
            with self.assertRaises(ValueError):
                receive(a,m,output,expected_identity="run",expected_generation=1,max_payload_bytes=100)

    def test_tampered_payload_cannot_publish_receipt(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d).resolve()
            src=r/"source";src.mkdir();(src/"data").write_bytes(b"fixture")
            a,m=r/"segment.tar",r/"manifest.json"
            seal(src,["data"],a,m,identity="run",generation=2,max_payload_bytes=100)
            raw=a.read_bytes()
            a.write_bytes(raw.replace(b"fixture",b"changed"))
            dest=r/"bad"
            with self.assertRaisesRegex(ValueError,"content differs"):
                receive(a,m,dest,expected_identity="run",expected_generation=2,max_payload_bytes=100)
            self.assertFalse((dest/"bundle-import-receipt.json").exists())

    def test_rejects_path_escape_and_budget_overrun(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d).resolve();src=r/"source";src.mkdir();(src/"data").write_bytes(b"fixture")
            with self.assertRaises(ValueError):
                seal(src,["../data"],r/"bad.tar",r/"bad.json",identity="run",generation=1,max_payload_bytes=100)
            with self.assertRaises(ValueError):
                seal(src,["data"],r/"bad.tar",r/"bad.json",identity="run",generation=1,max_payload_bytes=1)
            self.assertFalse((r/"bad.tar").exists())

    def test_received_stage_rebinds_only_derived_manifest(self):
        import hashlib
        from kimi_k3.core_k6.storage import StageStore
        from quantization.inkling2_mul1_colab.bundle import stat_identity
        from quantization.inkling2_mul1_colab.reattest import restore_stage

        with tempfile.TemporaryDirectory() as d:
            r = Path(d).resolve()
            src = r/"producer"
            layer = src/"activations"/"boundary-001"
            layer.mkdir(parents=True)
            # Opaque transport payload, not a numerical tensor fixture.
            data = b"sealed stage checkpoint bytes"
            payload = layer/"record.bin"
            payload.write_bytes(data)
            original = {"identity":"test-identity", "stage":"boundary-001",
                        "entries":[{"filename":"record.bin", "file_identity":stat_identity(payload),
                                    "hash_algorithm":"sha256", "sha256":hashlib.sha256(data).hexdigest()}],
                        "metadata":{}}
            producer_text = json.dumps(original)
            (layer/"manifest.json").write_text(producer_text)
            a,m = r/"segment.tar",r/"manifest.json"
            paths = ["activations/boundary-001/"+n for n in ("record.bin","manifest.json")]
            seal(src,paths,a,m,identity="test-identity",generation=1,max_payload_bytes=4096)
            dest = r/"received"
            receive(a,m,dest,expected_identity="test-identity",expected_generation=1,max_payload_bytes=4096)
            store = StageStore(r/"working","test-identity")
            restored = restore_stage(dest,m,"activations/boundary-001",store,identity="test-identity",generation=1)
            expected_payload = dest/"activations/boundary-001/record.bin"
            working_payload = store.directory("boundary-001")/"record.bin"
            self.assertEqual(working_payload.stat().st_ino,expected_payload.stat().st_ino)
            self.assertNotEqual(working_payload.stat().st_ino,payload.stat().st_ino)
            self.assertEqual(restored,store.load("boundary-001",checksum=True))
            self.assertEqual((dest/"activations/boundary-001/manifest.json").read_text(),producer_text)
            self.assertEqual((layer/"manifest.json").read_text(),producer_text)
            self.assertNotEqual(restored["entries"][0]["file_identity"],original["entries"][0]["file_identity"])

    def test_stage_rejects_stale_original_receipt(self):
        import hashlib
        from kimi_k3.core_k6.storage import StageStore
        from quantization.inkling2_mul1_colab.bundle import stat_identity
        from quantization.inkling2_mul1_colab.reattest import restore_stage
        with tempfile.TemporaryDirectory() as d:
            r=Path(d).resolve();src=r/"producer";stage=src/"boundary-001";stage.mkdir(parents=True)
            payload=stage/"record.bin";payload.write_bytes(b"stage data")
            meta={"identity":"run","stage":"boundary-001","metadata":{},
                  "entries":[{"filename":"record.bin","file_identity":stat_identity(payload),
                              "hash_algorithm":"sha256","sha256":hashlib.sha256(b"other data").hexdigest()}]}
            (stage/"manifest.json").write_text(json.dumps(meta))
            a,m=r/"bundle.tar",r/"manifest.json"
            seal(src,["boundary-001/record.bin","boundary-001/manifest.json"],a,m,identity="run",generation=1,max_payload_bytes=4096)
            dest=r/"received";receive(a,m,dest,expected_identity="run",expected_generation=1,max_payload_bytes=4096)
            store=StageStore(r/"working","run")
            with self.assertRaisesRegex(ValueError,"checksum differs"):
                restore_stage(dest,m,"boundary-001",store,identity="run",generation=1)
            self.assertFalse(store.directory("boundary-001").exists())

    def test_manifest_only_direct_transfer_does_not_duplicate_payload(self):
        import shutil
        from quantization.inkling2_mul1_colab.bundle import attest_files, seal_manifest
        with tempfile.TemporaryDirectory() as d:
            r=Path(d).resolve()
            src=r/"source";src.mkdir();(src/"group").write_bytes(b"opaque transport fixture")
            manifest=r/"manifest.json"
            sealed=seal_manifest(src,["group"],manifest,identity="run",generation=1,max_payload_bytes=1024)
            dest=r/"dest";dest.mkdir()
            shutil.copyfile(src/"group",dest/"group")
            inode=(dest/"group").stat().st_ino
            result=attest_files(dest,manifest,expected_identity="run",expected_generation=1,max_payload_bytes=1024)
            self.assertEqual(result["files"]["group"]["sha256"],sealed["files"]["group"]["sha256"])
            self.assertEqual((dest/"group").stat().st_ino,inode)
            self.assertEqual(set(p.name for p in dest.iterdir()),{"group","bundle-import-receipt.json"})
            bad=r/"bad";bad.mkdir();(bad/"group").write_bytes(b"xpaque transport fixture")
            with self.assertRaisesRegex(ValueError,"content differs"):
                attest_files(bad,manifest,expected_identity="run",expected_generation=1,max_payload_bytes=1024)
            self.assertFalse((bad/"bundle-import-receipt.json").exists())


if __name__ == "__main__":
    unittest.main()
