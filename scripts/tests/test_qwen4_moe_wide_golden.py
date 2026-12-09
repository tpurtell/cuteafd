"""Scoped parity guard for the Qwen4 MoE private exact-eager golden flags."""
from pathlib import Path
import re
import runpy

import pytest

ROOT = Path(__file__).resolve().parents[2]


def test_qwen4_moe_wide_hidden_flags_match_golden_cli():
    source = (ROOT / "rust/crates/cuteafd-daemon/src/families/qwen4/mod.rs").read_text()
    golden = source.split("struct GoldenArgs {", 1)[1].split("\n}", 1)[0]
    fields = dict(re.findall(
        r"#\[arg\(long, hide = true[^\n]*\)\]\s+pub (moe_wide_eager_\w+): ([^,]+),",
        golden,
    ))
    assert fields == {"moe_wide_eager_rows": "Vec<usize>", "moe_wide_eager_independent": "bool"}
    runner = runpy.run_path(str(ROOT / "scripts/bench/golden-run.py"))
    for field, typ in fields.items():
        flag = "--" + field.replace("_", "-")
        group = "HIDDEN_FLAGS" if typ == "bool" else "HIDDEN_OPTIONS"
        other = "HIDDEN_OPTIONS" if typ == "bool" else "HIDDEN_FLAGS"
        assert flag in runner[group] and flag not in runner[other]

    parser, _ = runner["cli_from_help"]("      --decode-rows <ROWS>\n")
    for cap in ("64", "128"):
        args = parser.parse_args(["--decode-rows", cap, "--moe-wide-eager-rows", "1,64",
                                  "--moe-wide-eager-independent"])
        assert args.moe_wide_eager_rows == "1,64" and args.moe_wide_eager_independent
    with pytest.raises(ValueError, match="unrecognized arguments"):
        parser.parse_args(["--decode-rows", "64", "--moe-wide-eager-rows", "1",
                           "--moe-wide-eager-independent", "false"])
