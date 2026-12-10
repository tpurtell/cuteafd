"""CPU-only telemetry contract tests; all device/owner calls are injected.

Mock values are telemetry shape/error fixtures, never reference score rows.
Actual config and pinned vendor-source excerpt are verified as files only.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT/"python/reference"),str(ROOT/"python/tools/lib")]
from families.qwen4_moe import init_telemetry as init, sources

CONFIG=os.environ.get("QWEN559_INIT_CONFIG")
EXCERPT=os.environ.get("QWEN559_INIT_VENDOR_EXCERPT")


def mock_cuda(initial=False):
    """Strict dependency injection: getters raise if test calls before init."""
    c=Mock()
    c.initialized=initial

    def guarded(ret):
        def call(*_args):
            if not c.initialized:
                raise AssertionError("device getter called before context")
            return ret
        return call

    c.is_initialized.side_effect=lambda:c.initialized
    c.init.side_effect=lambda:setattr(c,"initialized",True)
    c.current_device.side_effect=guarded(0)
    prop=type("Device",(),{"name":"test-only","total_memory":1024,"major":12,"minor":1,
                             "uuid":"GPU-test","is_integrated":True})()
    c.get_device_properties.side_effect=guarded(prop)
    c.get_allocator_backend.side_effect=guarded("native")
    c.mem_get_info.side_effect=guarded((128,1024))
    c.memory_allocated.side_effect=guarded(32)
    c.memory_reserved.side_effect=guarded(64)
    c.max_memory_allocated.side_effect=guarded(48)
    c.max_memory_reserved.side_effect=guarded(96)
    c.memory_stats.side_effect=guarded({"num_ooms":1,"num_alloc_retries":2,"active_bytes.all.current":32})
    return c


class HostTelemetry(unittest.TestCase):
    def test_allowlist_bytes_and_missing(self):
        files={"/proc/meminfo":"MemFree: 2 kB\nMemAvailable: 7 kB\nCached: 3 kB\nDirty: 4 kB\nSecret: 999 kB\n",
               "/proc/self/status":"VmRSS: 6 kB\nRssAnon: 4 kB\nUid: 1 1 1 1\n",
               "/proc/self/cgroup":"0::/work/job\n",
               "/sys/fs/cgroup/work/job/memory.current":"12\n",
               "/sys/fs/cgroup/work/job/memory.max":"max\n",
               "/sys/fs/cgroup/work/job/memory.events":"oom 0\noom_kill 1\n",
               "/sys/fs/cgroup/work/job/memory.stat":"inactive_file 4\nfile_dirty 2\n",
               "/sys/fs/cgroup/work/memory.current":"25\n",
               "/sys/fs/cgroup/work/memory.max":"26\n"}
        h=init.host_snapshot(files.__getitem__,{"CUDA_VISIBLE_DEVICES":"0","PRIVATE_TOKEN":"not logged"})
        self.assertEqual(h["meminfo_bytes"]["value"]["MemFree"],2048)
        self.assertEqual(h["meminfo_bytes"]["value"]["MemAvailable"],7168)
        self.assertEqual(h["meminfo_bytes"]["value"]["Cached"],3072)
        self.assertEqual(h["meminfo_bytes"]["value"]["Dirty"],4096)
        self.assertIsNone(h["meminfo_bytes"]["value"]["AnonPages"])
        self.assertNotIn("Secret",h["meminfo_bytes"]["value"])
        self.assertNotIn("Uid",h["process_bytes"]["value"])
        self.assertNotIn("PRIVATE_TOKEN",h["env"])
        self.assertIsNone(h["env"]["PYTORCH_ALLOC_CONF"])
        cg=h["cgroup_v2"]["value"]["ancestors"]
        self.assertEqual(cg[0]["memory_max_bytes_or_max"]["value"],"max")
        self.assertEqual(cg[0]["memory_events"]["value"]["oom_kill"],1)
        self.assertIsNone(cg[0]["memory_events"]["value"]["oom_group_kill"])
        self.assertEqual(cg[1]["memory_max_bytes_or_max"]["value"],26)
        self.assertIsNone(cg[2]["memory_max_bytes_or_max"]["value"])
        self.assertIsNotNone(cg[2]["memory_max_bytes_or_max"]["error"])

    def test_bad_fields_and_unavailable_cgroup(self):
        with self.assertRaises(ValueError):
            init.parse_kib_fields("MemFree: 0 kB\nMemFree: 2 kB",init.MEM_KEYS)
        with self.assertRaises(ValueError):
            init.parse_kib_fields("MemFree: 1 MB",init.MEM_KEYS)
        with self.assertRaises(ValueError):
            init.cgroup_v2(lambda _:"0::/../outside")
        h=init.host_snapshot(lambda _:(_ for _ in ()).throw(PermissionError("test only")),{})
        self.assertIsNone(h["meminfo_bytes"]["value"])
        self.assertEqual(h["meminfo_bytes"]["error"]["type"],"PermissionError")
        self.assertIsNone(h["cgroup_v2"]["value"])

    def test_owner_tool_explicit_bound_and_no_command_line(self):
        runner=Mock(return_value=subprocess.CompletedProcess([],0,"123, GPU-test, [N/A]\n456, GPU-test, 4\n",""))
        result=init.compute_apps(runner)
        args=runner.call_args.args[0]
        self.assertEqual(args[0],"nvidia-smi")
        self.assertIn("--query-compute-apps=pid,gpu_uuid,used_gpu_memory",args)
        self.assertEqual(runner.call_args.kwargs["timeout"],5)
        self.assertIsNone(result["rows"][0]["used_memory_reported_MiB"])
        self.assertEqual(result["rows"][1]["used_memory_reported_MiB"],4)
        runner.return_value=subprocess.CompletedProcess([],0,"x"*(init.MAX_TOOL_OUTPUT+1),"")
        with self.assertRaises(ValueError):
            init.compute_apps(runner)
        runner.return_value=subprocess.CompletedProcess([],1,"","test denied")
        with self.assertRaises(RuntimeError):
            init.compute_apps(runner)


class InitContract(unittest.TestCase):
    def test_no_context_no_getters(self):
        c=mock_cuda()
        got=init.cuda_snapshot(c)
        self.assertIs(got["context_initialized"],False)
        self.assertEqual(got["fields"],{})
        self.assertEqual([x[0] for x in c.method_calls],["is_initialized"])
        self.assertIsNone(init.cuda_snapshot(None)["context_initialized"])

    def test_after_context_per_field_error_and_missing(self):
        c=mock_cuda(True)
        c.mem_get_info.side_effect=RuntimeError("test-only unavailable")
        got=init.cuda_snapshot(c)
        self.assertTrue(got["context_initialized"])
        fields=got["fields"]
        self.assertIsNone(fields["raw_cuda_mem_get_info"]["value"])
        self.assertEqual(fields["raw_cuda_mem_get_info"]["error"]["type"],"RuntimeError")
        self.assertEqual(fields["allocated_bytes"]["value"],32)
        self.assertIsNone(fields["allocator_stats"]["value"]["inactive_split_bytes.all.current"])
        self.assertEqual(fields["allocator_stats"]["value"]["num_ooms"],1)

    def run_probe(self,c,rotary,emit,owner=None):
        return init.init_rotary_probe(c,rotary,emit,lambda:{"mock":True},
                                      deadline=1,clock=lambda:0,owner_probe=owner)

    def test_one_explicit_init_and_one_rotary(self):
        c=mock_cuda()
        seen=[]
        owner=Mock(return_value={"rows":[]})
        rotary=Mock(return_value={"inv_freq_shape":[32],"inv_freq_dtype":"torch.float32","inv_freq_device":"cuda:0"})
        self.run_probe(c,rotary,lambda phase,**kw:seen.append((phase,kw)),owner)
        c.init.assert_called_once_with()
        rotary.assert_called_once_with()
        owner.assert_called_once_with()
        self.assertEqual([p for p,_ in seen],["before_context","external_compute_apps","context_init_begin",
            "context_init_end","after_context","rotary_begin","rotary_end","terminal"])
        self.assertEqual(seen[0][1]["cuda"]["fields"],{})
        self.assertFalse(seen[-1][1]["passed"])
        self.assertNotIn("E32",seen[-1][1]["status"])

    def test_preexisting_context_not_reinitialized(self):
        c=mock_cuda(True)
        rotary=Mock(return_value={"inv_freq_shape":[32],"inv_freq_dtype":"torch.float32","inv_freq_device":"cuda:0"})
        emit=Mock()
        self.run_probe(c,rotary,emit)
        c.init.assert_not_called()
        rotary.assert_called_once_with()
        self.assertIn("context_already_initialized",[x.args[0] for x in emit.call_args_list])

    def test_init_error_no_retry_no_device_getters(self):
        c=mock_cuda()
        primary=RuntimeError("first mock context failure")
        c.init.side_effect=primary
        rotary=Mock()
        seen=[]
        with self.assertRaises(RuntimeError) as e:
            self.run_probe(c,rotary,lambda phase,**kw:seen.append((phase,kw)))
        self.assertIs(e.exception,primary)
        c.init.assert_called_once_with()
        rotary.assert_not_called()
        c.mem_get_info.assert_not_called()
        self.assertEqual(seen[-2][0],"context_init_error")
        self.assertEqual(seen[-2][1]["error"]["message"],str(primary))

    def test_rotary_error_preserves_primary_despite_receipt_failure(self):
        c=mock_cuda()
        primary=RuntimeError("first mock rotary failure")
        seen=[]
        def emit(phase,**kw):
            seen.append((phase,kw))
            if phase.endswith("_error") or phase.endswith("_error_observation"):
                raise OSError("secondary mock telemetry failure")
        rotary=Mock(side_effect=primary)
        with self.assertRaises(RuntimeError) as e:
            self.run_probe(c,rotary,emit)
        self.assertIs(e.exception,primary)
        c.init.assert_called_once_with()
        rotary.assert_called_once_with()
        self.assertEqual(seen[-2][0],"rotary_error")
        self.assertEqual(seen[-2][1]["error"]["message"],str(primary))

    def test_expired_and_unknown_state_stop_without_init(self):
        c=mock_cuda()
        rotary=Mock()
        with self.assertRaises(TimeoutError):
            init.init_rotary_probe(c,rotary,Mock(),Mock(),deadline=0,clock=lambda:0)
        c.init.assert_not_called()
        rotary.assert_not_called()
        c.is_initialized.side_effect=RuntimeError("mock unknown")
        with self.assertRaises(ValueError):
            self.run_probe(c,rotary,Mock())
        c.init.assert_not_called()
        c.mem_get_info.assert_not_called()

    def test_new_receipt_and_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            f=Path(tmp)/"receipt.jsonl"
            r=init.Receipt(f)
            r.emit("metadata_begin",host={"fixture":"mock"})
            row=json.loads(f.read_bytes())
            self.assertEqual(row["schema"],init.SCHEMA)
            self.assertEqual(row["prior_qualification"],"RED")
            self.assertTrue(row["diagnostic_only"])
            with self.assertRaises(FileExistsError):
                init.Receipt(f)
            before=f.read_bytes()
            with self.assertRaises(ValueError):
                r.emit("too_large",sample="x"*init.MAX_RECEIPT_BYTES)
            self.assertEqual(f.read_bytes(),before)


class AuthenticMetadata(unittest.TestCase):
    @unittest.skipUnless(CONFIG and EXCERPT,"exact original metadata and sealed actual vendor excerpt paths required")
    def test_original_config_and_vendor_source_identity(self):
        geometry=init.config_geometry(Path(CONFIG))
        self.assertEqual(geometry,{"head_dim":256,"partial_rotary_factor":.25,"rotary_dim":64,
                                   "logical_arange_elements":32,"logical_arange_F32_bytes":128})
        self.assertEqual(init.CONFIG_SHA,sources.METADATA["config.json"])
        self.assertEqual(init.VENDOR_SHA,sources.FP8_LOCK["transformers_files"]["models/qwen4_moe/modeling_qwen4_moe.py"])
        excerpt=Path(EXCERPT).read_text()
        self.assertTrue(excerpt.startswith(init.VENDOR_SHA))
        self.assertIn("torch.arange(0, dim, 2, dtype=torch.float)",excerpt)
        self.assertIn('dim = int(head_dim * partial_rotary_factor)',excerpt)

if __name__=="__main__":
    unittest.main()
