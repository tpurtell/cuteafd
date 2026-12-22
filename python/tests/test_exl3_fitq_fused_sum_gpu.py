"""Packaged SM121 FITQ WS A16 programs on a GB10, bitwise against the FITQ oracle (#679).

At pin 2b084e9d (#647) the SM121 FITQ WS A16 FC2 finalizes the exact top-k sum where it
fits, so those variants ship a core without a sum object. This drives installed package
variants the way the engine binds them (pointer and scalar slots by name, packed route
preparation, then every shipped object; the fused core reads `down_svh_ptr` and writes
`output_ptr`), with synthetic FITQ t4/q4k6 experts at the export's real geometry, and checks:

- each variant is bitwise equal to SparkInfer's independent FITQ oracle;
- fused and separate-sum variants give the same bytes for the same rows;
- repeated launches and a CUDA graph replay of a fused core are exact (its arrival
  counters are re-armed every launch).

Opt-in: CUTEAFD_EXL3_FITQ_AOT is an os.pathsep list of package variant directories (for
example .../exl3-glmf-k4q4k6-fitq/tp2-rank0/m256:.../m1024:.../m2048), run on an SM121 GPU in
the Spark dev image with the pinned SparkInfer at third_party/sparkinfer.
"""
import ctypes as ct
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
SPARKINFER = ROOT / "third_party/sparkinfer"


def _sparkinfer_oracle():
    """SparkInfer's FITQ test fixtures and oracle (`tests.moe.test_fitq_routed_experts`)."""
    if "tests" in sys.modules and not str(getattr(sys.modules["tests"], "__path__", [""])[0]).startswith(str(SPARKINFER)):
        raise RuntimeError("another 'tests' package is imported; run this file on its own")
    sys.path.insert(0, str(SPARKINFER))
    return importlib.import_module("tests.moe.test_fitq_routed_experts")


@unittest.skipUnless(os.environ.get("CUTEAFD_EXL3_FITQ_AOT"), "opt-in SM121 FITQ package qualification")
class FitqFusedSumGpuTests(unittest.TestCase):
    def test_fused_and_separate_sum_variants_match_the_oracle_and_each_other(self):
        import torch

        roots = [Path(p) for p in os.environ["CUTEAFD_EXL3_FITQ_AOT"].split(os.pathsep) if p]
        metas = [json.loads((root / "v41_exl3.json").read_text()) for root in roots]
        torch.cuda.set_device(0)
        props = torch.cuda.get_device_properties(0)
        self.assertEqual([props.major, props.minor], [12, 1])
        fused = [bool(meta.get("fitq_ws_a16_fused_sum")) for meta in metas]
        self.assertTrue(any(fused) and not all(fused), f"want fused and separate-sum variants, got {fused}")
        for key in ("hidden", "intermediate", "experts", "top_k", "bits", "fitq_abi", "output_dtype", "swiglu_limit", "codebook"):
            self.assertEqual({json.dumps(meta[key]) for meta in metas}.__len__(), 1, key)
        oracle = _sparkinfer_oracle()
        fixture = self._fixture(metas[0], oracle, torch)
        rows = sorted({1, 7, 129, min(meta["capacity"] for meta in metas)})
        results = []
        for root, meta in zip(roots, metas):
            with self.subTest(variant=str(root)):
                results.append(self._run_variant(root, meta, fixture, rows, oracle, torch))
        for row in rows:
            first = results[0][row]
            for other in results[1:]:
                self.assertTrue(torch.equal(first, other[row]), f"fused and separate-sum outputs differ at m={row}")

    def _fixture(self, meta, oracle, torch):
        """Eight synthetic FITQ experts (three projections each, over both tiers) inside the
        export's full expert range, routed top-k among themselves."""
        hidden, width, experts, topk = (int(meta[k]) for k in ("hidden", "intermediate", "experts", "top_k"))
        bits = tuple(int(b) for b in meta["bits"])
        assert meta["fitq_abi"] == 1
        srow_dtype = torch.float32
        device = torch.device("cuda", 0)
        active = 8
        gate_tiers = tuple(e % 2 for e in range(active))
        up_tiers = tuple((e + 1) % 2 for e in range(active))
        down_tiers = tuple((e // 2) % 2 for e in range(active))
        gate = [oracle.FitqProjection(hidden, width, bits[gate_tiers[e]], 67_900 + 3 * e, device, srow_dtype=srow_dtype) for e in range(active)]
        up = [oracle.FitqProjection(hidden, width, bits[up_tiers[e]], 67_901 + 3 * e, device, srow_dtype=srow_dtype) for e in range(active)]
        down = [oracle.FitqProjection(width, hidden, bits[down_tiers[e]], 67_902 + 3 * e, device, srow_dtype=srow_dtype) for e in range(active)]
        rotations = oracle.MixedTrellisRotations(
            intermediate=torch.cat((torch.stack([p.svh for p in gate]), torch.stack([p.svh for p in up]),
                                    torch.stack([p.suh for p in down])), dim=1).contiguous(),
            gate_suh=torch.stack([p.suh for p in gate]).contiguous(),
            up_suh=torch.stack([p.suh for p in up]).contiguous(),
            down_svh=torch.stack([p.svh for p in down]).contiguous())
        gen = torch.Generator(device="cpu").manual_seed(679)
        capacity = 256
        x = (torch.randn((capacity, hidden), generator=gen) * 0.05).to(device=device, dtype=torch.bfloat16)
        ids = torch.stack([torch.randperm(active, generator=gen)[:topk] for _ in range(capacity)])
        ids = ids.to(device=device, dtype=torch.int32).contiguous()
        weights = torch.softmax(torch.randn((capacity, topk), generator=gen), dim=-1).to(device).contiguous()
        return dict(active=active, tiers=(gate_tiers, up_tiers, down_tiers), gate=gate, up=up, down=down,
                    rotations=rotations, x=x, ids=ids, weights=weights, experts=experts)

    def _run_variant(self, root, meta, f, rows, oracle, torch):
        from b12x.moe._shared.kernels.w4a16.mixed_trellis import _descriptor_bits, fitq_row_scale_table
        from b12x.moe._shared.kernels.w4a16.prepare import prepare_trellis256_moe_weights

        device = torch.device("cuda", 0)
        props = torch.cuda.get_device_properties(0)
        hidden, width, experts, topk = (int(meta[k]) for k in ("hidden", "intermediate", "experts", "top_k"))
        bits = tuple(int(b) for b in meta["bits"])
        tile = tuple(int(t) for t in meta["tile"])
        out_dtype = torch.bfloat16 if meta["output_dtype"] == "bf16" else torch.float32
        raw_view = torch.uint16 if out_dtype == torch.bfloat16 else torch.int32
        labels = [entry["label"] for entry in meta["objects"]]
        fused = bool(meta.get("fitq_ws_a16_fused_sum"))
        self.assertEqual(labels, ["v41_exl3_core"] if fused else ["v41_exl3_core", "v41_exl3_sum"])
        active, (gate_tiers, up_tiers, down_tiers) = f["active"], f["tiers"]
        rot = f["rotations"]

        tiers = []
        for tier, tier_bits in enumerate(bits):
            g = [e for e in range(active) if gate_tiers[e] == tier]
            u = [e for e in range(active) if up_tiers[e] == tier]
            d = [e for e in range(active) if down_tiers[e] == tier]
            w13 = torch.stack((torch.stack([f["gate"][e].trellis for e in g]),
                               torch.stack([f["up"][e].trellis for e in u]))).contiguous()
            w2 = torch.stack([f["down"][e].trellis for e in d]).contiguous()
            # Preparation only wraps the native tiles; the codebook id is the export's (FITQ).
            prepared = prepare_trellis256_moe_weights(
                w13, w2, hidden_size=hidden, intermediate_size=width, num_experts=len(g), activation="silu",
                fc1_tile_n=tile[1], fc2_tile_n=tile[3], params_dtype=torch.float16,
                w13_layout="trellis_t256_proj", trellis_bits=tier_bits, codebook="fitq",
                gate_suh=rot.gate_suh[:len(g)].contiguous(), up_suh=rot.up_suh[:len(g)].contiguous(),
                intermediate_rotations=rot.intermediate[:len(g)].contiguous(),
                down_svh=rot.down_svh[:len(g)].contiguous(), tile_config=tile)
            tiers.append(dict(
                w13=prepared.w13.contiguous().view(torch.int32).reshape(-1).clone(),
                w2=prepared.w2.contiguous().view(torch.int32).reshape(-1).clone(),
                w13_srow=fitq_row_scale_table([f["gate"][e].srow for e in g] + [f["up"][e].srow for e in u],
                                              device=device),
                w2_srow=fitq_row_scale_table([f["down"][e].srow for e in d], device=device),
                slots=len(g)))

        desc_bits = _descriptor_bits(experts)
        descriptor = torch.full((3, 2 * experts), -1, device=device, dtype=torch.int32)
        for row, proj_tiers in enumerate((gate_tiers, up_tiers, down_tiers)):
            counters = [0, 0]
            for expert, tier in enumerate(proj_tiers):
                descriptor[row, expert] = (tier << desc_bits) | counters[tier]
                counters[tier] += 1
        expert_map = torch.full((experts,), -1, device=device, dtype=torch.int32)
        expert_map[:active] = torch.arange(active, device=device, dtype=torch.int32)

        def padded(table, columns):
            out = torch.zeros((2 * experts, columns), device=device, dtype=torch.float16)
            out[:active].copy_(table)
            return out

        intermediate_rotations = padded(rot.intermediate, 3 * width)
        gate_suh, up_suh, down_svh = (padded(t, hidden) for t in (rot.gate_suh, rot.up_suh, rot.down_svh))

        buffers = {}
        for name, spec in meta["buffers"].items():
            if name == spec["allocation"]:
                tensor = torch.empty(spec["shape"], dtype=getattr(torch, spec["dtype"].removeprefix("torch.")),
                                     device=device)
                self.assertEqual(tensor.numel() * tensor.element_size(), spec["bytes"])
                if spec["zero_on_create"]:
                    tensor.zero_()
                buffers[name] = tensor
        for name, spec in meta["buffers"].items():
            buffers[name] = buffers[spec["allocation"]]
        if fused:
            words = int(meta["fitq_ws_a16_fused_sum"]["workspace_words"])
            self.assertGreaterEqual(buffers["workspace"].numel() * buffers["workspace"].element_size(), words * 4)

        lut_raw = (root / "trellis_lut.bin").read_bytes()
        self.assertEqual(hashlib.sha256(lut_raw).hexdigest(), meta["trellis_lut"]["sha256"])
        lut = torch.frombuffer(bytearray(lut_raw), dtype=torch.float16).to(device)
        x, ids, weights = f["x"], f["ids"], f["weights"]
        pointers = dict(buffers)
        pointers.update(
            rotation_input_ptr=x, raw_topk_ids=ids, topk_weights_ptr=weights, descriptor_map_ptr=descriptor,
            global_to_combined_ptr=expert_map, intermediate_rotations_ptr=intermediate_rotations,
            gate_suh_ptr=gate_suh, up_suh_ptr=up_suh, trellis_lut_ptr=lut, fc2_ptr=buffers["fc2"],
            output_ptr=buffers["output"], route_expert_ids_ptr=ids, expert_map_ptr=expert_map,
            svh_ptr=down_svh, down_svh_ptr=down_svh)
        scalars = dict(route_num_experts=experts, weight_num_experts=2 * experts)
        dummy = torch.zeros(16, device=device, dtype=torch.uint8)
        for tier, entry in enumerate(tiers):
            pointers.update({f"t{tier}_w13_ptr": entry["w13"], f"t{tier}_w2_ptr": entry["w2"],
                             f"t{tier}_w13_scales_ptr": dummy, f"t{tier}_w2_scales_ptr": dummy,
                             f"t{tier}_w13_global_ptr": entry["w13_srow"], f"t{tier}_w2_global_ptr": entry["w2_srow"]})
            scalars.update({f"tier{tier}_num_experts": experts, f"tier{tier}_fc2_experts": entry["slots"],
                            f"tier{tier}_gate_experts": entry["slots"], f"tier{tier}_up_experts": entry["slots"]})

        from cutlass.cute.export.aot_config import get_libdir
        ct.CDLL(str(Path(get_libdir()) / "libcute_dsl_runtime.so"), mode=ct.RTLD_GLOBAL)
        lib = ct.CDLL(str(root / "libcuteafd_exl3.so"))
        self.assertEqual(hasattr(lib, "cuteafd_exl3_sum"), not fused)
        info = (ct.c_uint32 * 16)()
        self.assertEqual(lib.cuteafd_exl3_info(info, 16), 0)
        self.assertEqual(list(info)[9:11] == [0, 0], fused)
        lib.cuteafd_exl3_create.argtypes = [ct.POINTER(ct.c_void_p)]
        lib.cuteafd_exl3_destroy.argtypes = [ct.c_void_p]
        for label in labels:
            fn = getattr(lib, "cuteafd_exl3_" + label.rsplit("_", 1)[1])
            fn.argtypes = [ct.c_void_p, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_int32), ct.c_void_p]
            fn.restype = ct.c_int
        routes = root / meta["route_preparation"]["manifest"]
        route_lib = ct.CDLL(str(routes.parent / "libv41_exl3_routes.so"))
        route_lib.cuteafd_exl3_routes_create.argtypes = [ct.POINTER(ct.c_void_p)]
        route_lib.cuteafd_exl3_routes_destroy.argtypes = [ct.c_void_p]
        route_lib.cuteafd_exl3_routes_launch.argtypes = [
            ct.c_void_p, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_uint64), ct.c_int32, ct.c_void_p]
        route_tensors = [ids, expert_map] + [buffers[name] for name in (
            "packed_route_indices", "block_expert_ids", "packed_route_count", "expert_offsets", "expert_counts")]
        route_p = (ct.c_void_p * 7)(*[t.data_ptr() for t in route_tensors])
        route_bytes = (ct.c_uint64 * 7)(*[t.numel() * t.element_size() for t in route_tensors])

        context, route_context, graph = ct.c_void_p(), ct.c_void_p(), None
        self.assertEqual(lib.cuteafd_exl3_create(ct.byref(context)), 0)
        self.assertEqual(route_lib.cuteafd_exl3_routes_create(ct.byref(route_context)), 0)

        def poison():
            for name in ("rotation_gate", "rotation_up", "fc1", "activated", "fc2", "output", "fc1_scratch", "fc2_scratch"):
                if name in buffers:
                    buffers[name].fill_(float("nan"))

        def launch(rows):
            scalars.update(active_m=rows, grid_x=props.multi_processor_count * int(meta["blocks_per_sm"]))
            stream = ct.c_void_p(torch.cuda.current_stream().cuda_stream)
            route_bytes[0] = rows * topk * ids.element_size()
            self.assertEqual(route_lib.cuteafd_exl3_routes_launch(route_context, route_p, route_bytes, rows, stream), 0)
            for entry in meta["objects"]:
                p = (ct.c_void_p * len(entry["pointer_slots"]))(*[pointers[n].data_ptr() for n in entry["pointer_slots"]])
                s = (ct.c_int32 * len(entry["scalar_slots"]))(*[scalars[n] for n in entry["scalar_slots"]])
                self.assertEqual(getattr(lib, "cuteafd_exl3_" + entry["label"].rsplit("_", 1)[1])(context, p, s, stream), 0)

        outputs = {}
        try:
            for row in rows:
                poison()
                launch(row)
                torch.cuda.synchronize()
                actual = buffers["output"][:row].clone()
                expected = oracle.reference_fitq_routed_moe(
                    x[:row], ids[:row], weights[:row], f["gate"], f["up"], f["down"], rot,
                    activation="silu", swiglu_limit=meta["swiglu_limit"], output_dtype=out_dtype, tile_k=tile[0])
                torch.cuda.synchronize()
                self.assertTrue(bool(torch.isfinite(actual.float()).all()) and bool(actual.float().abs().sum() > 0))
                mismatches = int((actual.view(raw_view) != expected.view(raw_view)).sum().item())
                self.assertEqual(mismatches, 0, f"{root} m={row}: {mismatches}/{actual.numel()} differ from the oracle, "
                                 f"max |diff| {float((actual.float() - expected.float()).abs().max()):.3e}")
                outputs[row] = actual
            # Re-armed counters: a narrower launch between two widest ones changes nothing.
            row = rows[-1]
            for again in (rows[1], row):
                poison()
                launch(again)
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(buffers["output"][:row].view(raw_view), outputs[row].view(raw_view)))
            poison()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                launch(row)
            for _ in range(2):
                poison()
                graph.replay()
                torch.cuda.synchronize()
                self.assertTrue(torch.equal(buffers["output"][:row].view(raw_view), outputs[row].view(raw_view)))
        finally:
            torch.cuda.synchronize()
            del graph
            route_lib.cuteafd_exl3_routes_destroy(route_context)
            lib.cuteafd_exl3_destroy(context)
        print(json.dumps({"variant": str(root), "capacity": meta["capacity"], "fused_sum": fused, "objects": labels,
                          "tile": meta["tile"], "rows": rows, "bitwise_oracle": True, "graph_replay": True,
                          "library_sha256": hashlib.sha256((root / "libcuteafd_exl3.so").read_bytes()).hexdigest()}),
              flush=True)
        return {row: value.view(raw_view) for row, value in outputs.items()}


if __name__ == "__main__":
    unittest.main()
