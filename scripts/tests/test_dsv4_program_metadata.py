"""CPU-only union gate. Set V10_PROGRAMS_JSON to the shipped coordinator manifest."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from test_glmf_wide_decode_export import EXPORTER, exporter  # noqa: F401


def test_metadata_options(exporter):  # noqa: F811
    args = ["--output-dir", "."]
    assert not exporter.parse_args(args).metadata_only
    with pytest.raises(SystemExit):
        exporter.parse_args([*args, "--compare-programs", "PROGRAMS.json"])
    with pytest.raises(SystemExit):
        exporter.parse_args([*args, "--metadata-only", "--ergo-bms-only"])


def test_v10_program_metadata(exporter, tmp_path):  # noqa: F811
    path = os.environ.get("V10_PROGRAMS_JSON")
    if not path:
        pytest.skip("requires shipped v10.0.0-rc1 PROGRAMS.json and the exporter environment")

    # Original coordinator invocation, independent of the current CMake defaults.
    args = """
    --capability 120
    --geometry flash,pro,flash2,pro2,nemochonk_nano,nemochonk_nano2,nemochonk_flash,nemochonk_flash2,glm,glm2,mimo,mimo2,mimof,mimof2,mimop,mimop2,glmf,glmf2,qwen4,qwen42,qwen35,qwen38,step5,step52,hy4f,hy4f2,hy4,hy42,kimik3,kimik31,dense_trellis_k6,kimi_split,muse,muse2,expert_partial,ml4,glm_stage,glm2_stage,glm54,glm54_tp2,glmf_stage,glmf2_stage,minimax,inkling2,inkling2_mini,lfm3,ling33,ernie55f,native_experts,ergo_attention,ergo_mxfp4,ergo_exl3,ergo_tp,qwen4moe,qwen4moe_fp8,fitq2_fq6_vision,nvfp4_w4a16,glimmer,glimmer2,expert_reply
    --decode-rows 64
    --prefill-rows 4096
    --glmf-wide-decode-rows 128
    --max-context 1048576
    --context-split on
    --p3c-k3-kv
    --live-rows glmf,minimax,dsv4,glm,glm54,ml4,step5,mimo,qwen4,qwen4moe,kimik3,ernie55f,lfm3,hy4,hy4f,muse,ergo,inkling2,glimmer,ling33
    --dense-trellis-families muse,kimik3,glm,glm54,ml4,glmf,step5,inkling2,hy4f,hy4,ling33,ernie55f,ergo,qwen4moe,v41,v41_fitq,nemochonk,glimmer
    --fitq-a8-decode
    --fitq-a8-decode-families qwen4moe,glimmer,glmf,hy4f,glm54,ling33,v41_fitq,nemochonk
    --fitq-dense-codes fq0p5,fq0p75,fq1,fq1p25,fq1p5,fq1p75,fq2,fq2p5,fq3,fq3p5,fq4,fq4p5,fq5,fq5p5
    """.split()
    output = tmp_path / "prediction"
    subprocess.run(
        [sys.executable, str(EXPORTER), "--metadata-only", "--output-dir", str(output),
         "--compare-programs", path, *args],
        check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", CUTEAFD_BUILD_KIND="release"),
    )
    metadata = output / "dsv4_programs.metadata.json"
    assert list(output.iterdir()) == [metadata]
    prediction = json.loads(metadata.read_bytes())
    programs = prediction["programs"]
    assert len(programs) == 18770
    cards = [p for p in programs if "card_plans" in p]
    assert len(cards) == 380
    assert all([c["sm_count"] for c in p["card_plans"]] == [170, 188] for p in cards)
    assert len([p for p in programs if p["op"] == "routed_w8a8"]) == 52

    # Drift inside one card must fail even when the aggregate maximum is untouched.
    compiled = json.loads(Path(path).read_bytes())
    card = cards[0]
    index = programs.index(card)
    card["card_plans"][0]["scratch_bytes_at_capacity"]["scratch"] += 1
    with pytest.raises(ValueError, match=card["name"]):
        exporter.verify_program_metadata(
            {"programs": [card]}, {"programs": [compiled["programs"][index]]},
        )
