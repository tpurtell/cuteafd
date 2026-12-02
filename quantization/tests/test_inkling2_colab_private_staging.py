"""CPU-only private-HF protocol tests, no network or credentials."""
import hashlib
from pathlib import Path
import tempfile
import unittest

from kimi_k3.uniform_k2.storage import file_identity
from quantization.inkling2_mul1_colab.private_staging import PrivateStage


class FakeTransport:
    def __init__(self):
        self.private = True
        self.sha = "a" * 40
        self.trees = {self.sha: {".gitattributes": {"bytes": 1, "blob": "b" * 40}}}
        self.commits = 0
        self.corrupt = False
        self.lose_ack = False

    def head(self, repo):
        return self.sha, self.private

    def tree(self, repo, revision):
        return self.trees[revision].copy()

    def commit(self, repo, rows, parent):
        assert parent == self.sha
        assert self.private
        tree = self.tree(repo, parent)
        for name, row in rows.items():
            data = Path(row["path"]).read_bytes()
            assert len(data) == row["bytes"]
            assert hashlib.sha256(data).hexdigest() == row["sha256"]
            tree[name] = {"bytes": row["bytes"],
                          "blob": row["sha256"] if name.endswith(".safetensors") else row["git_blob"]}
        self.commits += 1
        self.sha = f"{self.commits:040x}"
        if self.corrupt:
            tree[next(x for x in rows if x.endswith(".safetensors"))]["blob"] = "x" * 64
        self.trees[self.sha] = tree
        if self.lose_ack:
            raise RuntimeError("simulated lost commit reply")
        return self.sha


class PrivateStageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        self.output = self.root / "output"
        self.output.mkdir()
        self.journal = self.root / "journal"
        self.transport = FakeTransport()
        self.identity = {"source": "pinned", "codebook": "mul1"}
        self.repo = "owner/approved-private-placeholder"
        self.initial = self.transport.sha
        self.label = "layer-000"
        self.file = self.output / "shared-layer-000-0001.safetensors"
        # Opaque fixture payload, no invented numerical model.
        self.file.write_bytes(b"generated weight payload")
        self.group = {
            "complete": True,
            "shards": [{"filename": self.file.name, "kind": "shared", "names": ["weight"],
                        "receipt": {
                            "identity": {"producer": self.identity, "group": self.label, "kind": "shared"},
                            "tensors": ["weight"], "file_identity": file_identity(self.file),
                            "sha256": hashlib.sha256(self.file.read_bytes()).hexdigest()}}],
        }

    def tearDown(self):
        self.tmp.cleanup()

    def stager(self, *, confirm=True, journal=None, recover=False):
        return PrivateStage(self.transport, self.repo, self.identity, journal or self.journal, self.output,
                            initial_commit=self.initial, confirmed_private=confirm, recover_existing=recover)

    def test_exact_ack_before_payload_retirement_and_no_ready_metadata(self):
        s = self.stager()
        with self.assertRaisesRegex(ValueError, "acknowledgement"):
            s.retire_group_payload(self.label)
        self.assertTrue(self.file.exists())
        ack = s.stage_group(self.label, self.group)
        self.assertEqual(ack["commit"], self.transport.sha)
        self.assertEqual(self.transport.commits, 1)
        # Acknowledgement is durable but local producer receipt is preserved.
        marker = self.output / (self.file.name + ".receipt.json")
        marker.write_text("producer evidence")
        self.assertEqual(s.retire_group_payload(self.label), [self.file.name])
        self.assertFalse(self.file.exists())
        self.assertTrue(marker.exists())
        self.assertEqual(s.retire_group_payload(self.label), [])
        self.assertEqual(s.stage_group(self.label, self.group), ack)
        self.assertEqual(self.transport.commits, 1)
        result = s.all_groups_verified([self.label])
        self.assertFalse(result["model_ready"])
        self.assertNotIn("config.json", self.transport.tree(self.repo, self.transport.sha))
        self.assertNotIn("model.safetensors.index.json", self.transport.tree(self.repo, self.transport.sha))

    def test_private_confirmation_and_remote_mutation_fail_closed(self):
        with self.assertRaisesRegex(ValueError, "explicit approved"):
            self.stager(confirm=False)
        s = self.stager()
        self.transport.private = False
        with self.assertRaisesRegex(ValueError, "remain private"):
            s.stage_group(self.label, self.group)
        self.transport.private = True
        self.transport.trees[self.transport.sha]["foreign"] = {"bytes": 1, "blob": "x"}
        with self.assertRaisesRegex(ValueError, "foreign paths"):
            s.stage_group(self.label, self.group)
        self.assertTrue(self.file.exists())
        self.assertEqual(self.transport.commits, 0)

    def test_bad_remote_digest_retains_payload_without_ack(self):
        s = self.stager()
        self.transport.corrupt = True
        with self.assertRaisesRegex(ValueError, "size/digest differs"):
            s.stage_group(self.label, self.group)
        self.assertTrue(self.file.exists())
        self.assertFalse((self.journal/"acks"/(self.label+".json")).exists())
        with self.assertRaisesRegex(ValueError, "acknowledgement"):
            s.retire_group_payload(self.label)

    def test_lost_commit_reply_recovers_without_reupload(self):
        s = self.stager()
        self.transport.lose_ack = True
        with self.assertRaisesRegex(RuntimeError, "lost commit"):
            s.stage_group(self.label, self.group)
        self.assertTrue(self.file.exists())
        self.transport.lose_ack = False
        ack = self.stager().stage_group(self.label, self.group)
        self.assertEqual(ack["commit"], self.transport.sha)
        self.assertEqual(self.transport.commits, 1)
        # New VM has no local journal. Adopt exact private group receipt.
        raw = (self.journal/"drafts"/(self.label+".json")).read_bytes()
        recovered = self.stager(journal=self.root/"new-journal", recover=True)
        recovered.adopt_committed_group(self.label, raw)
        self.assertEqual(recovered.all_groups_verified([self.label])["groups"], [self.label])
        self.assertEqual(self.transport.commits, 1)

    def test_local_replaced_payload_never_retired(self):
        s = self.stager()
        s.stage_group(self.label, self.group)
        self.file.write_bytes(b"changed payload")
        with self.assertRaisesRegex(ValueError, "changed local payload"):
            s.retire_group_payload(self.label)
        self.assertTrue(self.file.exists())
        self.assertEqual(self.file.read_bytes(), b"changed payload")

    def test_direct_writer_adapter_skips_payload_reload_after_retirement(self):
        from types import SimpleNamespace
        from quantization.inkling2_mul1_colab.private_staging import StagedWriter
        s = self.stager()
        writer = SimpleNamespace(identity=self.identity, output=self.output,
                                 state={"groups": {self.label:self.group}},
                                 state_path=self.output/"direct-write-state.json")
        adapter = StagedWriter(writer,s)
        self.assertFalse(adapter.group_complete(self.label))
        ack = adapter.stage_completed(self.label,retire_payload=True)
        self.assertEqual(ack["commit"],self.transport.sha)
        self.assertTrue(adapter.group_complete(self.label))
        self.assertFalse(self.file.exists())
        self.assertEqual(adapter.write_group(self.label,retire_payload=True),ack)
        self.assertEqual(self.transport.commits,1)
        with self.assertRaisesRegex(RuntimeError,"full-package validation"):
            adapter.finalize()


if __name__ == "__main__":
    unittest.main()
