"""CPU-only wiring contracts, no actual torch/model/device execution."""
import ast
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/"python/reference"),str(ROOT/"python/tools/lib"),str(ROOT/"scripts/tests")]
from families.qwen4_moe import e32_localization as loc
from test_qwen4_moe_init_telemetry import mock_cuda


class Wiring(unittest.TestCase):
    def test_actual_family_boundary_inventory(self):
        # Static fixture: confirm the actual source exposes the precise
        # optional observer boundaries, without loading even a meta model.
        p=ROOT/"python/reference/families/qwen4_moe/f32_golden.py"
        tree=ast.parse(p.read_text())
        family=next(x for x in tree.body if isinstance(x,ast.ClassDef) and x.name=="Family")
        ctor=next(x for x in family.body if isinstance(x,ast.FunctionDef) and x.name=="__init__")
        defaults=dict(zip((x.arg for x in ctor.args.kwonlyargs),ctor.args.kw_defaults))
        self.assertIsNone(defaults["init_observer"].value)
        marks=[x.value.args[0].value for x in ctor.body if isinstance(x,ast.Expr)
               and isinstance(x.value,ast.Call) and isinstance(x.value.func,ast.Name)
               and x.value.func.id=="mark"]
        self.assertEqual(marks,["payload_verified","runtime_verified","before_f32_configure",
                                "after_f32_configure","vendor_imported","before_rotary","after_rotary"])
        self.assertEqual(len([x for x in ast.walk(ctor) if isinstance(x,ast.Call)
                             and isinstance(x.func,ast.Attribute) and x.func.attr=="Qwen4MoeTextRotaryEmbedding"]),1)
        # The localizer does not invoke the independent explicit-init probe.
        own=ast.parse(Path(loc.__file__).read_text())
        calls=[x.func.attr for x in ast.walk(own) if isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute)]
        self.assertNotIn("init_rotary_probe",calls)
        self.assertNotIn("synchronize",calls)
        self.assertNotIn("init",calls)

    def records(self,artifact):
        return [json.loads(line) for line in (artifact.directory/"events.jsonl").read_bytes().splitlines()
                if line]

    def test_real_artifact_with_injected_context_transition(self):
        cuda=mock_cuda()
        owner=Mock(return_value={"rows":[]})
        with tempfile.TemporaryDirectory() as tmp:
            a=loc.Artifact(Path(tmp)/"actual_artifact")
            obs=loc.InitObservation(a,host=lambda:{"metadata_fixture":"mock"},cuda=lambda:cuda,owner=owner)
            for phase in ("native_tokenizer_begin","native_tokenizer_end","family_init_begin","payload_verified",
                          "runtime_verified","before_f32_configure"):
                obs(phase)
            cuda.mem_get_info.assert_not_called()
            cuda.init.assert_not_called()
            owner.assert_not_called()
            # Simulate context already established by existing configure
            # operation; observer itself must not initialize anything.
            cuda.initialized=True
            for phase in ("after_f32_configure","vendor_imported","before_rotary","after_rotary",
                          "family_init_end","greedy_init_begin","greedy_init_end"):
                obs(phase)
            cuda.init.assert_not_called()
            owner.assert_called_once_with()
            rows=self.records(a)
            self.assertEqual(len(rows),14)
            self.assertEqual([r["init_point"] for r in rows[6:11]],
                             ["after_f32_configure","vendor_imported","before_rotary",
                              "external_compute_apps","after_rotary"])
            self.assertTrue(all(r["cuda"]["fields"]=={} for r in rows[:6]))
            self.assertTrue(obs.complete)
            count=len(rows)
            obs.failure(ValueError("later mock parity failure"))
            self.assertEqual(len(self.records(a)),count)
            self.assertLess(a.total,loc.TOTAL_CAP)
            self.assertEqual(a.raw,0)

    def test_owner_skip_if_context_not_established_and_no_retry(self):
        cuda=mock_cuda()
        owner=Mock()
        with tempfile.TemporaryDirectory() as tmp:
            a=loc.Artifact(Path(tmp)/"actual_artifact")
            obs=loc.InitObservation(a,host=lambda:{},cuda=lambda:cuda,owner=owner)
            obs("before_rotary")
            cuda.init.assert_not_called()
            cuda.mem_get_info.assert_not_called()
            owner.assert_not_called()
            self.assertEqual(self.records(a)[-1]["observation"]["reason"],
                             "context not established; skipped")
            with self.assertRaises(ValueError):
                obs("before_rotary")
            owner.assert_not_called()

    def test_init_failure_receipt_first_and_no_forced_context(self):
        cuda=mock_cuda()
        with tempfile.TemporaryDirectory() as tmp:
            a=loc.Artifact(Path(tmp)/"actual_artifact")
            obs=loc.InitObservation(a,host=lambda:{},cuda=lambda:cuda)
            obs("before_rotary")
            obs.failure(RuntimeError("first mock rotary failure"))
            rows=self.records(a)
            self.assertEqual(rows[-2]["init_point"],"init_error")
            self.assertEqual(rows[-2]["after_point"],"before_rotary")
            self.assertEqual(rows[-2]["error"]["message"],"first mock rotary failure")
            self.assertEqual(rows[-1]["init_point"],"init_error_observation")
            cuda.mem_get_info.assert_not_called()
            cuda.init.assert_not_called()

    def test_span_retains_primary_if_artifact_error_write_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            a=loc.Artifact(Path(tmp)/"actual_artifact")
            primary=RuntimeError("mock initialization error")
            original=a.emit
            def emit(event,*args,**kwargs):
                if event=="error":
                    raise OSError("secondary telemetry failure")
                return original(event,*args,**kwargs)
            a.emit=emit
            with self.assertRaises(RuntimeError) as caught:
                with a.span("family_init"):
                    raise primary
            self.assertIs(caught.exception,primary)


if __name__=="__main__":
    unittest.main()
