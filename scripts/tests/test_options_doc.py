"""docs/options.md must match the launcher's real per-family key acceptance.

The family x key table is parsed from the doc and compared, for every family
and every key, against the launcher's own validation function
(`release_reject_unused_keys`, the function `run-family.sh` calls before a
launch): accepted keys must exit 0, and refused keys must die with
`unused configuration key: KEY` and status 2. No source-text grepping.
"""

from __future__ import annotations

import re
import subprocess
from fnmatch import fnmatch
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "options.md"

# Document column label -> family id the launcher uses.
FAMILIES = {
    "V4.1": "deepseek_v41",
    "V4": "deepseek_v4",
    "GLM 5.3 / ML4": "glm5",
    "GLM Flash": "glm5_flash",
    "MiMo": "mimo_v2",
    "Qwen4": "qwen4",
    "Qwen dense": "qwen3_5",
    "Kimi K3": "kimi_k3",
    "Step-5": "step5",
    "Muse": "muse_spark",
    "Inkling": "inkling2",
    "Inkling Mini": "inkling2_mini",
    "Hy4-flash": "hy4_flash",
    "Hy4": "hy4",
    "MiniMax": "minimax_m3",
    "ERNIE": "ernie55_flash",
    "Ergo": "ergo",
    "LFM3": "lfm3",
    "Ling-3.3": "ling33",
}
COLUMNS = list(FAMILIES)

BASH_PRELUDE = """
set -euo pipefail
source scripts/lib/release-common.sh
source scripts/lib/family-keys.sh
source scripts/lib/attention-placement.sh
allowed_keys() {
  if [[ "$1" == deepseek_v41 ]]; then _v41_allowed_keys; else _family_allowed_keys "$1"; fi
}
"""


def run_bash(script: str, stdin: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", "-c", BASH_PRELUDE + script],
        cwd=ROOT,
        input=stdin,
        capture_output=True,
        text=True,
    )


def family_keys(family: str) -> set[str]:
    """The keys the family's launch path passes to release_reject_unused_keys."""
    result = subprocess.run(
        ["bash", "-c", BASH_PRELUDE + 'allowed_keys "$1"', "_", family],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    # release_reject_unused_keys always allows the shared site/build keys.
    return set(result.stdout.split()) | {"WIP_BUILD_SEED"}


def tables(lines: list[str]):
    """Yield (section, header_cells, body_rows) for each markdown table."""
    index = 0
    section = ""
    while index < len(lines):
        if lines[index].startswith("## "):
            section = lines[index][3:].strip()
        if not lines[index].startswith("|"):
            index += 1
            continue
        block = []
        while index < len(lines) and lines[index].startswith("|"):
            block.append(lines[index])
            index += 1
        rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in block]
        yield section, rows[0], rows[2:]


def parse_doc() -> tuple[dict[str, dict[str, bool]], set[str]]:
    """Return the documented matrix and every key named in the area tables."""
    lines = DOC.read_text().splitlines()
    matrix: dict[str, dict[str, bool]] = {}
    documented_keys: set[str] = set()
    found_matrix = False
    for section, header, rows in tables(lines):
        is_matrix = section == "Family support: launch keys" and header == ["Key", *COLUMNS]
        if is_matrix:
            found_matrix = True
            for row in rows:
                assert len(row) == len(header), f"short matrix row: {row}"
                key = row[0].strip("`")
                if key.startswith("**"):
                    continue
                cells = row[1:]
                assert all(re.fullmatch(r"[✓✗](?: \(.+\))?", cell) for cell in cells), row
                assert key not in matrix, f"duplicate matrix row: {key}"
                matrix[key] = {column: cell.startswith("✓") for column, cell in zip(COLUMNS, cells)}
            continue
        if header and header[0] == "Key":
            for row in rows:
                key_cell = row[0]
                if key_cell.startswith("**"):
                    continue
                # Grouped rows name several keys: `A`, `B (alias `C`)`.
                documented_keys.update(re.findall(r"`([^`]+)`", key_cell))
    assert found_matrix, "docs/options.md has no family x key table with the documented columns"
    return matrix, documented_keys


def expand(key: str) -> list[str]:
    match = re.fullmatch(r"SPARK_<rank>_(\w+)", key)
    if match:
        return [f"SPARK_{rank}_{match.group(1)}" for rank in range(8)]
    return [key]


MATRIX, DOCUMENTED = parse_doc()
UNION = set().union(*(family_keys(family) for family in FAMILIES.values()))

ATTENTION_VALUES = {"auto", "heads", "context", "layers"}


def label(cell: str) -> str:
    """`auto` (default) -> auto."""
    match = re.search(r"`([^`]+)`", cell)
    return match.group(1) if match else cell


def parse_attention() -> dict[str, dict[str, str]]:
    """The value table whose rows are the ATTENTION_PLACEMENT values."""
    for section, header, rows in tables(DOC.read_text().splitlines()):
        if section != "Family support: option values" or header[1:] != COLUMNS:
            continue
        if {label(row[0]) for row in rows} != ATTENTION_VALUES:
            continue
        table: dict[str, dict[str, str]] = {}
        for row in rows:
            cells = row[1:]
            assert len(cells) == len(COLUMNS), f"short attention row: {row}"
            assert all(cell[:1] in {"✓", "✗"} for cell in cells), row
            table[label(row[0])] = {
                column: cell[:1] for column, cell in zip(COLUMNS, cells)
            }
        return table
    raise AssertionError("docs/options.md has no ATTENTION_PLACEMENT value table")


ATTENTION = parse_attention()

LEVERS_SECTION = "Optional performance levers"
LEVER_COLUMNS = ["Lever", "Families", "Enable", "Effect", "Cost"]


def parse_levers() -> list[dict[str, object]]:
    """The optional, default-off performance-lever rows."""
    for section, header, rows in tables(DOC.read_text().splitlines()):
        if section != LEVERS_SECTION:
            continue
        assert header == LEVER_COLUMNS, f"{LEVERS_SECTION} header is {header}"
        levers: list[dict[str, object]] = []
        for row in rows:
            assert len(row) == len(LEVER_COLUMNS), f"short lever row: {row}"
            keys = re.findall(r"`([A-Z_0-9]+)`", row[0])
            assert keys, f"lever row names no key: {row}"
            families = [family.strip() for family in row[1].split(",") if family.strip()]
            assert families, f"lever row {keys} names no family"
            assert all(cell for cell in row[2:]), f"lever row {keys} has an empty cell"
            levers.append({"keys": keys, "families": families, "enable": row[2]})
        assert levers, f"{LEVERS_SECTION} lists no levers"
        return levers
    raise AssertionError(f"docs/options.md has no {LEVERS_SECTION} section")


def parse_defaults() -> dict[str, str]:
    """Every key's documented default from the Key | Default area tables."""
    defaults: dict[str, str] = {}
    for _, header, rows in tables(DOC.read_text().splitlines()):
        if header[:2] != ["Key", "Default"]:
            continue
        for row in rows:
            for key in re.findall(r"`([A-Z_0-9]+)`", row[0]):
                value = "unset" if row[1].startswith("unset") else label(row[1])
                assert defaults.setdefault(key, value) == value, \
                    f"{key} has two documented defaults"
    return defaults


LEVERS = parse_levers()
DEFAULTS = parse_defaults()


def test_unset_defaults_preserve_resolved_value_annotations(monkeypatch, tmp_path):
    doc = tmp_path / "options.md"
    doc.write_text(
        "## Test\n| Key | Default |\n| --- | --- |\n"
        "| `CORE_VIEW` | unset (= `original`) |\n"
        "| `FP8_PREFILL` | unset (= `auto`) |\n"
        "| `GLM5_FLASH_KDA_FP8` | unset (`auto` = `off`) |\n"
        "| `EXPERT_USAGE` | `on` |\n")
    monkeypatch.setitem(globals(), "DOC", doc)
    assert parse_defaults() == {
        "CORE_VIEW": "unset", "FP8_PREFILL": "unset",
        "GLM5_FLASH_KDA_FP8": "unset", "EXPERT_USAGE": "on",
    }


def test_tp2_dflash_default_table_matches_supported_families():
    header, rows = next((header, rows) for section, header, rows in tables(DOC.read_text().splitlines())
                        if section == "Family support: option values" and header[0] == "Layout")
    assert header[1:] == [family for family in COLUMNS if MATRIX["TP2_DFLASH"][family]]
    assert rows == [
        ["Two RTX with DFlash2 / DFly2 / dSpark", "`on`", "`on`", "`on`", "checkpoint geometry", "`on`", "`on`", "`on`", "`on`"],
        ["One RTX or no compatible drafter", "`off`", "`off`", "`off`", "`off`", "`off`", "`off`", "`off`", "`off`"],
    ]
    assert DEFAULTS["TP2_DFLASH"] == "on"


def test_graph_reserve_keys_are_separate_and_bounded_cache_families_only():
    # Families on the bounded graph cache (#1627) take the reserve keys.
    bounded = {"mimo_v2", "kimi_k3", "glm5", "glm5_flash", "qwen4", "deepseek_v4", "deepseek_v41", "qwen3_5", "muse_spark", "step5", "inkling2", "inkling2_mini", "hy4_flash", "hy4", "minimax_m3", "ernie55_flash", "ergo", "lfm3", "ling33"}
    for family in FAMILIES.values():
        keys = family_keys(family)
        assert "GRAPH_RESERVE" not in keys
        for key in ("GPU_GRAPH_RESERVE", "GPU_GRAPH_RESERVE_EXTRA", "GPU_GRAPH_RESERVE_EXTRA_CAP",
                    "GRAPH_TRACE"):
            # ERNIE uses the measured working-set total, never extra/cap keys.
            expected = family in bounded and not (family == "ernie55_flash"
                and key in ("GPU_GRAPH_RESERVE_EXTRA", "GPU_GRAPH_RESERVE_EXTRA_CAP"))
            assert (key in keys) == expected, (family, key)
        # Accepted worker keys do not imply an active worker graph owner.
        assert ("SPARK_GRAPH_RESERVE" in keys) == (family in {"mimo_v2", "glm5", "glm5_flash", "qwen4", "deepseek_v41"}), family
    assert "GRAPH_RESERVE" not in MATRIX


def test_area_tables_cover_every_matrix_key():
    for key in MATRIX:
        # A grouped area row may abbreviate a family of keys with a trailing *.
        covered = any(
            fnmatch(expanded, pattern)
            for documented in DOCUMENTED
            for pattern in expand(documented)
            for expanded in expand(key)
        )
        assert covered, f"{key} is in the family table but no option section documents it"
    for documented in DOCUMENTED:
        if "*" in documented:
            continue
        assert documented in MATRIX, f"option section documents undocumented key {documented}"


@pytest.mark.parametrize("column", COLUMNS)
def test_family_table_matches_launcher(column: str):
    family = FAMILIES[column]
    accepted = family_keys(family)
    documented = set()
    for key, cells in MATRIX.items():
        if not cells[column]:
            continue
        documented.update(expand(key))
    assert documented == accepted, (
        f"{column}: docs say {sorted(documented - accepted)} are accepted but the launcher "
        f"refuses them; launcher accepts {sorted(accepted - documented)} the docs mark refused"
    )


@pytest.mark.parametrize("column", COLUMNS)
def test_reject_matches_doc_for_every_key(column: str):
    """Drive release_reject_unused_keys with each key and compare with the doc."""
    family = FAMILIES[column]
    expected = {
        key: cells[column]
        for row, cells in MATRIX.items()
        for key in expand(row)
    }
    keys = "\n".join(sorted(expected)) + "\n"
    script = r"""
family="$1"
allow=$(allowed_keys "$family")
declare -A cfg_file=()
while IFS= read -r key; do
  [[ -n "$key" ]] || continue
  cfg_file=([$key]=dummy)
  if output=$( ( release_reject_unused_keys "$family" $allow ) 2>&1 ); then
    printf 'accept %s\n' "$key"
  else
    status=$?
    printf 'refuse %s %s %s\n' "$key" "$status" "$output"
  fi
done
"""
    result = subprocess.run(
        ["bash", "-c", BASH_PRELUDE + script, "_", family],
        cwd=ROOT,
        input=keys,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    seen = set()
    for line in result.stdout.splitlines():
        words = line.split(" ", 3)
        verdict, key = words[0], words[1]
        seen.add(key)
        want = expected[key]
        if want:
            assert verdict == "accept", f"{family} {key}: doc says accepted, launcher refused: {line}"
        else:
            assert verdict == "refuse", f"{family} {key}: doc says refused, launcher accepted"
            status, message = words[2], words[3]
            assert status == "2", line
            assert f"unused configuration key: {key}" in message, line
    assert seen == set(expected), f"{family}: {sorted(set(expected) - seen)} not exercised"


@pytest.mark.parametrize("column", COLUMNS)
def test_attention_value_table_matches_launcher(column: str):
    """Drive the launcher's ATTENTION_PLACEMENT validation for every cell."""
    family = FAMILIES[column]
    expected = {value: cells[column] for value, cells in ATTENTION.items()}
    script = r"""
family="$1"
shift
for placement in "$@"; do
  if output=$( ( release_check_attention_placement "$placement" "$family" ) 2>&1 ); then
    printf 'accept %s\n' "$placement"
  else
    status=$?
    printf 'refuse %s %s %s\n' "$placement" "$status" "$output"
  fi
done
"""
    result = subprocess.run(
        ["bash", "-c", BASH_PRELUDE + script, "_", family, *sorted(expected)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    seen = set()
    for line in result.stdout.splitlines():
        words = line.split(" ", 3)
        verdict, value = words[0], words[1]
        seen.add(value)
        if expected[value] == "✓":
            assert verdict == "accept", f"{family} {value}: doc says accepted, launcher refused: {line}"
        else:
            assert verdict == "refuse", f"{family} {value}: doc says refused, launcher accepted"
            assert words[2] == "2", line
            assert "attention" in words[3].lower(), line
    assert seen == set(expected), f"{family}: {sorted(set(expected) - seen)} not exercised"


@pytest.mark.parametrize("placement", sorted(ATTENTION_VALUES))
def test_kimi_accepts_explicit_mla_placements(placement: str):
    result = run_bash(f"release_check_attention_placement {placement} kimi_k3")
    assert result.returncode == 0, result.stderr
    assert ATTENTION[placement]["Kimi K3"] == "✓"


def test_doc_is_linked():
    readme = (ROOT / "README.md").read_text()
    examples = (ROOT / "examples" / "configs" / "README.md").read_text()
    assert "docs/options.md" in readme
    assert "docs/options.md" in examples


def test_every_key_is_a_known_config_key():
    keys = "\n".join(sorted(UNION)) + "\n"
    script = r"""
while IFS= read -r key; do
  [[ -n "$key" ]] || continue
  release_known_key "$key" || { echo "unknown $key"; exit 1; }
done
"""
    result = run_bash(script, keys)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("path", sorted((ROOT / "examples/configs").glob("*.config")), ids=lambda p: p.name)
def test_example_media_values_pass_the_release_config_validator(path: Path, tmp_path: Path):
    # Exercise release_load_config itself, without checkpoint or image lookups:
    # stop mode still validates values but needs no serving/model inventory.
    media = [line for line in path.read_text().splitlines()
             if line.startswith(("VISION=", "AUDIO="))]
    config = tmp_path / "media.config"
    config.write_text("\n".join(media) + "\n")
    result = run_bash(f'release_load_config "{config}" stop')
    assert result.returncode == 0, f"{path.name}: {result.stderr}"


def test_optional_levers_are_default_off_and_documented():
    """Every lever is a real launch key, off by default and accepted where listed."""
    seen = set()
    for lever in LEVERS:
        for key in lever["keys"]:
            for family in lever["families"]:
                assert (key, family) not in seen, f"duplicate lever row for {key} on {family}"
                seen.add((key, family))
            assert key in MATRIX, f"lever {key} is absent from the family support table"
            assert key in DEFAULTS, f"lever {key} has no documented default"
            default = DEFAULTS[key]
            if key == "GRAPH_PREWARM":
                assert lever["families"] == COLUMNS
                assert default == "on"
                assert "`GRAPH_PREWARM=off`" in DOC.read_text()
                assert 'case "$(get GRAPH_PREWARM on)"' in (ROOT / "scripts/launch/run-family.sh").read_text()
            elif key == "GRAPH_DONOR_ALWAYS":
                assert default == "off"
                assert lever["families"] == COLUMNS
            elif key == "GRAPH_DONOR_COLD_LAG":
                assert default == "0"
                assert lever["families"] == COLUMNS
                assert '`GRAPH_DONOR_ALWAYS=on GRAPH_DONOR_COLD_LAG=16`' in DOC.read_text()
                assert 'graph_donor_cold_lag="$(get GRAPH_DONOR_COLD_LAG 0)"' in (ROOT / "scripts/launch/run-family.sh").read_text()
            elif key == "ATTENTION_PLACEMENT":
                assert default == "auto"
                # ERNIE's context split and Flash Next's head split (#863), each its own row.
                value = {("ERNIE",): "context", ("Qwen4",): "heads"}[tuple(lever["families"])]
                assert f"`ATTENTION_PLACEMENT={value}`" in lever["enable"]
                assert ATTENTION[value][lever["families"][0]] == "✓"
            elif key == "DECODE_LANES":
                # V4.1 defaults by coordinator RTX count (1 on 1× RTX, 2 on 2× RTX); explicit 1/2 overrides.
                assert lever["families"] == ["V4.1"]
                assert default == "unset"
                assert "`DECODE_LANES=1`" in lever["enable"] and "`DECODE_LANES=2`" in lever["enable"]
            elif key == "DRAFT_POLICY":
                # The lever is the opt-in `clamped` policy; `history` stays the default.
                assert default == "history"
                assert lever["families"] == COLUMNS
                assert "`DRAFT_POLICY=clamped`" in lever["enable"]
                assert "clamped) draft_policy_args=(--draft-policy clamped) ;;" in (ROOT / "scripts/launch/run-family.sh").read_text()
            elif key == "DRAFT_CONTEXT_WINDOW":
                assert default == "0"
                assert lever["families"] == ["Kimi K3"]
                assert 'draft_context_window="$(get DRAFT_CONTEXT_WINDOW 0)"' in (ROOT / "scripts/launch/run-family.sh").read_text()
            elif key in ("GQA_KV_CACHE", "SWA_KV_CACHE") and lever["families"] == ["Muse"]:
                # Muse defaults to i8/i8; FP8 stores full and sliding layers alike: both keys name it.
                assert default == "family default"
                assert "`GQA_KV_CACHE=fp8` with `SWA_KV_CACHE=fp8`" in lever["enable"]
                assert kv_caches("muse_spark")[key][:3] == ["i8", "bf16", "fp8"]
            elif key in ("GQA_KV_CACHE", "SWA_KV_CACHE") and lever["families"] == ["Ergo"]:
                # Ergo defaults to i8/i8 (#521); FP8 remains selectable on full and sliding layers.
                assert default == "family default"
                assert "`GQA_KV_CACHE=fp8` with `SWA_KV_CACHE=fp8`" in lever["enable"]
                assert kv_caches("ergo")[key] == ["i8", "bf16", "fp8"]
            elif key == "GQA_KV_CACHE" and lever["families"] == ["Qwen dense"]:
                # Dense Qwen defaults to i8; Wave 1 unlocks opt-in rotated i4mr on 1× RTX Qwen3.8-27B and Qwen3.5-9B only.
                assert default == "family default"
                assert "`GQA_KV_CACHE=i4mr`" in lever["enable"]
                assert "default `i8` unchanged" in lever["enable"]
                assert kv_caches("qwen3_5")[key] == ["i8", "bf16", "fp8", "i8:i4", "i4", "i4m", "i8:i4m", "i4mr"]
            elif key == "GQA_KV_CACHE" and lever["families"] == ["Qwen4 MoE"]:
                # Qwen4 MoE defaults to fp8; #493 unlocks opt-in rotated i4mr on 1× RTX 0-Spark only.
                assert default == "family default"
                assert "`GQA_KV_CACHE=i4mr`" in lever["enable"]
                assert "default `fp8` unchanged" in lever["enable"]
                assert key in family_keys("qwen4_moe")
                assert kv_caches("qwen4_moe")[key] == ["fp8", "bf16", "i8", "i8:i4", "i4", "i4m", "i8:i4m", "i4mr"]
                assert MATRIX[key]["Qwen4"]
                continue
            elif key == "GQA_KV_CACHE" and lever["families"] == ["MiniMax"]:
                # MiniMax defaults to fp8; Wave 2 unlocks opt-in rotated i4mr (DECODE_ROWS <= 64).
                assert default == "family default"
                assert "`GQA_KV_CACHE=i4mr`" in lever["enable"]
                assert "default `fp8` unchanged" in lever["enable"]
                assert kv_caches("minimax_m3")[key] == ["fp8", "bf16", "i8", "i8:i4", "i4", "i4m", "i8:i4m", "i4mr"]
            elif key == "GQA_KV_CACHE" and lever["families"] == ["MiMo"]:
                # MiMo defaults to i8; Wave 2 unlocks opt-in V-only rotated i8:i4mr on full layers (Flash & Pro).
                assert default == "family default"
                assert "`GQA_KV_CACHE=i8:i4mr`" in lever["enable"]
                assert "default `i8` unchanged" in lever["enable"]
                assert kv_caches("mimo_v2")[key] == ["i8", "bf16", "fp8", "i8:i4", "i4", "i4m", "i8:i4m", "i8:i4mr"]
            elif key == "GQA_KV_CACHE" and lever["families"] == ["LFM3"]:
                # LFM3 defaults to fp8/fp8; #413 unlocks opt-in unrotated BMS i8:i4m and i4m on full layers.
                assert default == "family default"
                assert "`GQA_KV_CACHE=i8:i4m` or `i4m`" in lever["enable"]
                assert "default `fp8` unchanged" in lever["enable"]
                assert kv_caches("lfm3")[key] == ["fp8", "bf16", "i8", "i8:i4", "i4", "i4m", "i8:i4m"]
            elif key in ("MLA_KV_CACHE", "SWA_KV_CACHE") and lever["families"] == ["Hy4-flash"]:
                # Hy4-flash defaults to i8/i8; opt-in integer MLA records pair with SWA i8.
                assert default == "family default"
                assert ("`MLA_KV_CACHE=i8:i8`, `i4`, `i4:i8`, `i4m` or `i4m:i8` (BMS pages: one RTX, or two with ContextSplit) with "
                        "`SWA_KV_CACHE=i8`") in lever["enable"]
                assert kv_caches("hy4_flash")["MLA_KV_CACHE"] == ["i8", "bf16", "fp8", "i8:i8", "i4", "i4:i8", "i4m", "i4m:i8"]
                assert kv_caches("hy4_flash")["SWA_KV_CACHE"] == ["i8", "bf16", "fp8"]
            elif key == "MLA_KV_CACHE" and lever["families"] == ["GLM 5.3 / ML4"]:
                assert default == "family default"
                assert "`MLA_KV_CACHE=bf16`, `i8`, `i8:i8`, `i4` or `i4:i8`, or the opt-in BMS pages `i4m`, `i4m:i8`" \
                    in lever["enable"]
                assert kv_caches("glm5")[key] == ["fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8", "i4m", "i4m:i8"]
            elif key == "MLA_KV_CACHE":
                # GLM Flash, Kimi K3, and Hy4 serve opt-in MLA records today.
                assert lever["families"] == ["GLM Flash", "Kimi K3", "Hy4"]
                assert default == "family default"
                assert "`MLA_KV_CACHE=bf16`, `i8` or `i4`" in lever["enable"]
                assert "`MLA_KV_CACHE=bf16`, `i8`, `i8:i8`, `i4` or `i4:i8`" in lever["enable"]
                assert "or the opt-in BMS pages `i4m`" in lever["enable"]
                assert kv_caches("glm5_flash")[key] == ["fp8", "bf16", "i8", "i4", "i4m"]
                assert kv_caches("kimi_k3")[key] == ["fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8"]
                assert kv_caches("hy4")[key] == ["fp8", "bf16", "i8", "i8:i8", "i4", "i4:i8", "i4m", "i4m:i8"]
            elif key == "DRAFT_KV_CACHE" and lever["families"] == ["GLM 5.3 / ML4"]:
                assert default == "family default"
                assert "Mistral Large 4 only: `DRAFT_KV_CACHE=bf16` or `i8`" in lever["enable"]
                assert kv_caches("glm5", "mistral_large4")[key] == ["fp8", "bf16", "i8"]
            elif key == "SWA_KV_CACHE" and lever["families"] == ["Inkling", "Inkling Mini"]:
                assert default == "family default"
                assert "`SWA_KV_CACHE=fp8` (default `i8`)" in lever["enable"]
                for family in ("inkling2", "inkling2_mini"):
                    assert kv_caches(family)[key] == ["i8", "bf16", "fp8"]
            elif key == "DRAFT_KV_CACHE" and lever["families"] == ["Inkling", "Inkling Mini"]:
                assert default == "family default"
                assert "`DRAFT_KV_CACHE=i8`" in lever["enable"]
                for family in ("inkling2", "inkling2_mini"):
                    assert kv_caches(family)[key] == ["fp8", "bf16", "i8"]
            elif key == "DRAFT_KV_CACHE":
                assert lever["families"] == ["Kimi K3"]
                assert default == "family default"
                assert "`DRAFT_KV_CACHE=bf16` or `i8`" in lever["enable"]
                assert kv_caches("kimi_k3")[key] == ["fp8", "bf16", "i8"]
            elif key == "ATTENTION_PRECISION":
                assert default == "bf16"
                assert "`ATTENTION_PRECISION=fp8`" in lever["enable"]
            elif key == "SPECULATOR_FP8":
                assert lever["families"] == ["Kimi K3"]
                assert default == "auto"
                source = (ROOT / "rust/crates/cuteafd-core/src/launch_settings.rs").read_text()
                assert 'selected(explicit, None, dflash,' in source
                assert 'kimi_draft_fp8(args.draft_fp8, args.speculator == "dflash2")' in (
                    ROOT / "rust/crates/cuteafd-daemon/src/commands/plan.rs").read_text()
            elif key == "DECODE_ROWS":
                assert lever["families"] == [
                    "V4.1", "V4", "GLM 5.3 / ML4", "GLM Flash", "MiniMax", "Inkling",
                    "Inkling Mini", "Kimi K3", "Qwen4", "Muse", "Hy4-flash", "Hy4", "ERNIE", "Ergo", "LFM3",
                ]
                assert default == "auto"
                assert "`DECODE_ROWS=128`" in lever["enable"]
            else:
                assert default.startswith(("off", "unset")), \
                    f"lever {key} default is {default!r}, not off/unset"
            for family in lever["families"]:
                if family == "GLM-5.4":
                    # GLM-5.4 has no column in the support table yet.
                    assert key in family_keys("glm54")
                    continue
                if family == "NemoChonk Nano MXFP4":
                    # No NemoChonk column yet. Verify both phase keys against the launcher directly.
                    assert key in {"SPARK_PREFILL_REPLY_FORMAT", "SPARK_DECODE_REPLY_FORMAT"}
                    assert key in family_keys("nemochonk")
                    continue
                assert family in COLUMNS, f"lever {key} names unknown family column {family}"
                assert MATRIX[key][family], f"lever {key} is not accepted by {family}"
    assert seen


def test_glmf_documents_lazy_exact_rows_and_working_set_reserve():
    text = DOC.read_text()
    assert "GLM Flash uses exact live-row keys" in text
    assert "`max(1.2 × W1, W1 + 100 MB, W1 + 2 × step)`" in text
    assert "twice the largest measured single-capture growth" in text


def launcher_list(name: str) -> list[str]:
    """A family list array of scripts/lib/family-keys.sh, in order."""
    result = run_bash(f'printf "%s\\n" "${{{name}[@]}}"')
    assert result.returncode == 0, result.stderr
    return result.stdout.split()


def matrix_cells(key: str) -> dict[str, str]:
    """The family x key table's raw cells for one key, by column."""
    for section, header, rows in tables(DOC.read_text().splitlines()):
        if section == "Family support: launch keys" and header == ["Key", *COLUMNS]:
            row = next(row for row in rows if row[0] == f"`{key}`")
            return dict(zip(COLUMNS, row[1:]))
    raise AssertionError("no family x key table")


def test_decode_graph_buckets_defaults_to_auto_and_gates_qualification():
    assert all("DECODE_GRAPH_BUCKETS" not in lever["keys"] for lever in LEVERS)
    assert DEFAULTS["DECODE_GRAPH_BUCKETS"] == "auto"
    assert MATRIX["DECODE_GRAPH_BUCKETS"] == {column: True for column in COLUMNS}
    for family in FAMILIES.values():
        assert "DECODE_GRAPH_BUCKETS" in family_keys(family), family
    assert "`DECODE_GRAPH_BUCKETS=off`" in DOC.read_text()

    # The launcher's lists are the source: qualified families resolve unset/auto to
    # buckets in serve, wired ones capture them on explicit `on`, the rest stay exact-row.
    qualified_families = launcher_list("DECODE_GRAPH_BUCKET_QUALIFIED_FAMILIES")
    wired_families = launcher_list("DECODE_GRAPH_BUCKET_WIRED_FAMILIES")
    assert qualified_families and wired_families and not set(qualified_families) & set(wired_families)
    # GLM-5.4 and Ling-3.3 record their graphs per row bucket and have no exact-row graphs to switch to.
    only_families = launcher_list("DECODE_GRAPH_BUCKET_ONLY_FAMILIES")
    assert only_families == ["glm54", "ling33"]
    known = (set(FAMILIES.values()) | {"qwen4_moe", "muse_glimmer"}) - set(only_families)
    assert set(qualified_families) | set(wired_families) <= known
    unqualified_families = sorted(known - set(qualified_families) - set(wired_families))
    assert unqualified_families
    for family in only_families:
        assert run_bash(f"family_wires_decode_graph_buckets {family}").returncode != 0, family
        for value in ("", "auto", "on"):
            ok = run_bash(f'release_check_decode_graph_buckets {family} on "{value}"')
            assert ok.returncode == 0, (family, value, ok.stderr)
        refused = run_bash(f"release_check_decode_graph_buckets {family} on off")
        assert refused.returncode == 2 and f"{family} records its decode graphs per row bucket" in refused.stderr
        assert run_bash(f"release_check_decode_graph_buckets {family} off off").returncode == 0
        assert run_bash(f"release_check_decode_graph_buckets {family} off on").returncode == 2
    assert "GLM-5.4 and Ling-3.3 have nothing to choose" in DOC.read_text()

    # The matrix row shows each column family's status (legend above the table).
    status = ({family: "✓" for family in qualified_families} | {family: "✓ (wired)" for family in wired_families}
              | {family: "✓ (buckets only)" for family in only_families})
    assert matrix_cells("DECODE_GRAPH_BUCKETS") == {
        column: status.get(family, "✓ (exact rows)") for column, family in FAMILIES.items()}
    text = DOC.read_text()
    for legend in ("a plain `✓` marks a family qualified", "`✓ (wired)`", "`✓ (exact rows)`", "`✓ (buckets only)`"):
        assert legend in " ".join(text.split()), legend

    for qualified_family in qualified_families:
        qualified = run_bash(f"family_supports_decode_graph_buckets {qualified_family}")
        assert qualified.returncode == 0, (qualified_family, qualified.stderr)
        assert run_bash(f"family_wires_decode_graph_buckets {qualified_family}").returncode == 0
        for value in ("", "auto", "off", "on"):
            ok = run_bash(f'release_check_decode_graph_buckets {qualified_family} on "{value}"')
            assert ok.returncode == 0, (qualified_family, value, ok.stderr)
        assert run_bash(f"release_check_decode_graph_buckets {qualified_family} off on").returncode == 2
    # Wired families (LFM3, Hy4-Flash #648, Inkling 2 Mini #650) let the Rust planner and daemon resolve the launch profile.
    for wired_family in wired_families:
        assert run_bash(f"family_supports_decode_graph_buckets {wired_family}").returncode != 0
        assert run_bash(f"family_wires_decode_graph_buckets {wired_family}").returncode == 0
        for value in ("", "auto", "off", "on"):
            wired = run_bash(f'release_check_decode_graph_buckets {wired_family} on "{value}"')
            assert wired.returncode == 0, (wired_family, value, wired.stderr)
        assert run_bash(f"release_check_decode_graph_buckets {wired_family} off on").returncode == 2
    for family in unqualified_families:
        unqualified = run_bash(f"family_supports_decode_graph_buckets {family}")
        assert unqualified.returncode != 0, family
        assert run_bash(f"family_wires_decode_graph_buckets {family}").returncode != 0, family
        for ok_value in ("", "auto", "off"):
            ok = run_bash(f'release_check_decode_graph_buckets {family} on "{ok_value}"')
            assert ok.returncode == 0, (family, ok_value, ok.stderr)
        fail_unqual = run_bash(f'release_check_decode_graph_buckets {family} on on')
        assert fail_unqual.returncode == 2
        assert f"DECODE_GRAPH_BUCKETS=on is not yet qualified for {family}" in fail_unqual.stderr
        assert f"(qualified: {', '.join(qualified_families)}; wired: {', '.join(wired_families)})" in fail_unqual.stderr
        fail_graphs = run_bash(f'release_check_decode_graph_buckets {family} off on')
        assert fail_graphs.returncode == 2
        assert "DECODE_GRAPH_BUCKETS=on requires DECODE_GRAPHS=on" in fail_graphs.stderr
        fail_bad = run_bash(f'release_check_decode_graph_buckets {family} on bogus')
        assert fail_bad.returncode == 2
        assert "DECODE_GRAPH_BUCKETS must be auto, on, or off" in fail_bad.stderr


def test_kimi_speculator_table_defaults_k3_to_dflash2_and_k31_to_dspark():
    rows = {m.group(1): m.group(0).split(" | ") for m in re.finditer(
        r"^\| `(off|dflash2|dspark)` \|.*$", DOC.read_text(), re.M)}
    header = next(line for line in DOC.read_text().splitlines()
                  if line.startswith("| Value |") and "Kimi K3" in line and "MiniMax" in line)
    column = [c.strip() for c in header.strip("|").split("|")].index("Kimi K3")
    assert "default" not in rows["off"][column]
    assert "default" in rows["dflash2"][column] and "K3" in rows["dflash2"][column]
    assert "K3.1 only; default" in rows["dspark"][column]
    text = DOC.read_text()
    assert "lightseekorg/kimi-k3-dflash2" in text and "e77935fb4804e17eb55085bffd045eae1d779769" in text


def test_minimax_bundled_dspark_is_a_family_default_not_an_optional_lever():
    assert all("MiniMax" not in lever["families"] for lever in LEVERS if "SPECULATOR" in lever["keys"])
    assert "SPECULATOR" in family_keys("minimax_m3")
    text = DOC.read_text()
    assert "`SPECULATOR=dspark` is the default" in text
    assert "`SPECULATOR=off`" in text and "`--dspark=false`" in text
    launcher = (ROOT / "scripts/launch/run-family.sh").read_text()
    selection = launcher.split('speculator="$(get SPECULATOR)"', 1)[1].split(
        'case "$family:$speculator" in', 1)[0]
    for value in ("", "auto", "off", "dspark"):
        script = 'speculator="$1"; family=minimax_m3; ' + selection
        result = subprocess.run(["bash", "-c", script + '\nprintf "%s" "$speculator"', "_", value],
            capture_output=True, text=True)
        assert result.returncode == 0, result.stderr
        assert result.stdout == ("off" if value == "off" else "dspark")


def test_optional_levers_section_is_near_the_top_and_linked():
    text = DOC.read_text()
    assert text.index(f"## {LEVERS_SECTION}") < text.index("## How options are set")
    assert "[Optional performance levers](#optional-performance-levers)" in text
    agents = (ROOT / "AGENTS.md").read_text()
    assert "docs/options.md#optional-performance-levers" in agents


def test_embedding_value_support_and_expert_usage_adapters():
    text = DOC.read_text()
    section = text.split("Token embedding placement (`EMBEDDING`", 1)[1].split("Speculator", 1)[0]
    host = next(line for line in section.splitlines() if line.startswith("| `host` |"))
    cells = [cell.strip() for cell in host.split("|")[2:-1]]
    assert len(cells) == len(COLUMNS)
    assert {family for family, cell in zip(COLUMNS, cells) if cell == "✓"} == {
        "V4.1", "V4", "GLM 5.3 / ML4", "GLM Flash", "MiMo", "Qwen4", "Qwen dense", "Ergo"}
    assert cells[COLUMNS.index("ERNIE")] == "✗"
    assert {family for family in COLUMNS if MATRIX["EXPERT_USAGE"][family]} == {
        "V4.1", "V4", "GLM 5.3 / ML4", "MiMo", "Kimi K3", "Hy4-flash", "Hy4", "MiniMax", "Ling-3.3"}


def test_qwen_pool_first_onboarding_documents_whole_and_hybrid_tp2():
    text = DOC.read_text()
    assert "`RTX_EXPERT_LAYERS=auto` is pool-first on one or two RTX devices" in text
    assert "Spark-backed layouts: whole routed layers on one RTX, TP2 halves on two" in text
    assert "`--rtx-expert-layers` does not require `--split-device`" in text


KV_KEYS = ("MLA_KV_CACHE", "GQA_KV_CACHE", "SWA_KV_CACHE", "DRAFT_KV_CACHE")


def parse_kv_caches() -> dict[str, dict[str, str]]:
    """The KV cache keys table: key -> family column -> cell."""
    for section, header, rows in tables(DOC.read_text().splitlines()):
        if section == "Family support: option values" and header == ["Key", *COLUMNS] \
                and {label(row[0]) for row in rows} == set(KV_KEYS):
            return {label(row[0]): dict(zip(COLUMNS, row[1:])) for row in rows}
    raise AssertionError("docs/options.md has no KV cache keys table")


KV_CACHES = parse_kv_caches()


def kv_caches(family: str, checkpoint_family: str = "") -> dict[str, list[str]]:
    """The launcher's registry: key -> [default, *other values]."""
    result = subprocess.run(
        ["bash", "-c", BASH_PRELUDE + 'family_kv_caches "$1" "${2:-$1}"', "_", family, checkpoint_family],
        cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return {line.split()[0]: line.split()[1:] for line in result.stdout.splitlines()}


def test_ernie_qualification_selects_only_its_six_mla_layers():
    caches = kv_caches("ernie55_flash")
    assert caches == {"MLA_KV_CACHE": ["i8", "bf16", "fp8", "i8:i8", "i4", "i4:i8", "i4m", "i4m:i8"], "DRAFT_KV_CACHE": ["fp8"]}
    assert "six MLA-DSA layers accept" in DOC.read_text()


def test_ergo_kv_caches_and_attention_placement_are_documented():
    caches = kv_caches("ergo")
    assert caches == {"GQA_KV_CACHE": ["i8", "bf16", "fp8"], "SWA_KV_CACHE": ["i8", "bf16", "fp8"],
                      "DRAFT_KV_CACHE": ["fp8", "bf16", "i8"]}
    assert ATTENTION["auto"]["Ergo"] == "✓"
    assert ATTENTION["heads"]["Ergo"] == "✓"
    assert ATTENTION["context"]["Ergo"] == "✗"
    assert ATTENTION["layers"]["Ergo"] == "✗"


def test_ergo_documents_exact_prefill_packing_as_singletons():
    section = DOC.read_text().split("### Amazon Ergo", 1)[1].split("\n### ", 1)[0]
    prose = " ".join(section.split())
    assert "`PREFILL_PACKING=unrestricted|exact` defaults to `unrestricted`" in prose
    assert "each request prefills alone" in prose and "multi-wave depth-three units" in prose
    assert "strict `C1 == C4`" in prose
    assert "`PREFILL_PACKING` requires `unrestricted`" not in prose
    assert MATRIX["PREFILL_PACKING"]["Ergo"]
    launcher = (ROOT / "scripts/launch/run-family.sh").read_text()
    assert "Ergo requires unrestricted prefill packing" not in launcher


def test_ernie_api_surface_documents_tools_gateway_and_constrained_limits():
    section = DOC.read_text().split("Serving listens on `ADDR=0.0.0.0:8000`", 1)[1].split("KV caches.", 1)[0]
    for phrase in ["API_KEY_FILE", "ADDR=127.0.0.1:8000", "tool calling", "structured", "/v1/realtime", "image and audio input are not",
                   "`[\"string\",\"null\"]`", "patternProperties", "#/$defs/"]:
        assert phrase in section, phrase
    assert "GATEWAY=off" not in section and "not qualified" not in section


@pytest.mark.parametrize("column", COLUMNS)
def test_kv_cache_key_table_matches_the_launcher_registry(column: str):
    family = FAMILIES[column]
    registry = kv_caches(family)
    for key in KV_KEYS:
        cell = KV_CACHES[key][column]
        # GLM 5.3 / ML4 and Qwen4 / Qwen4 MoE share columns; secondary variant notes follow `; <label>: `.
        main, _, note = cell.partition("; ML4: ")
        note_target = (family, "mistral_large4") if note else None
        if not note:
            main, _, note = cell.partition("; Qwen4 MoE: ")
            note_target = ("qwen4_moe", "qwen4_moe") if note else None
        assert (main == "✗") == (key not in registry), (column, key, cell)
        assert MATRIX[key][column] == (key in registry), (column, key)
        if key not in registry:
            continue
        assert not re.match(r"= `([A-Z_]+)`: ", main), cell
        values = [value for value in re.findall(r"`([^`]+)`", main) if not value.isupper()]
        assert values == registry[key], (column, key, values, registry[key])
        assert ("(fixed" in main) == (len(values) == 1), cell
        if note and note_target:
            assert [value for value in re.findall(r"`([^`]+)`", note)] == kv_caches(*note_target)[key]


@pytest.mark.parametrize("column", [column for column in COLUMNS if FAMILIES[column] != "deepseek_v41"])
def test_kv_cache_values_match_launcher_acceptance(column: str):
    """Drive the launcher's value check with every precision spelling for every key."""
    family = FAMILIES[column]
    registry = kv_caches(family)
    script = r"""
family="$1"; checkpoint_family="$1"
declare -A cfg=()
get() { printf '%s' "${cfg[$1]:-${2:-}}"; }
while read -r key value; do
  cfg=([$key]="$value")
  if output=$( ( release_kv_cache selected "$key"; printf '%s' "$selected" ) 2>&1 ); then
    printf 'accept %s %s %s\n' "$key" "$value" "$output"
  else
    printf 'refuse %s %s\n' "$key" "$value"
  fi
done
"""
    spellings = ["bf16", "fp8", "i8", "i4", "int8", "bf16:bf16", "fp8:fp8", "i8:i8", "fp8:bf16", "i8:i4", "fp8:i8",
                 "i8:bf16", "i4:bf16", "i4:i8"]
    cases = "".join(f"{key} {value}\n" for key in registry for value in spellings)
    result = subprocess.run(["bash", "-c", BASH_PRELUDE + script, "_", family], cwd=ROOT,
                            input=cases, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    for line in result.stdout.splitlines():
        verdict, key, value, *canonical = line.split()
        first, _, second = value.partition(":")
        if key == "MLA_KV_CACHE":
            # A bare MLA value keeps the BF16 RoPE key; `content:bf16` is the same choice. Any
            # other RoPE component is its own registry value (`i8:i8`), or refused.
            expected = first if second in ("", "bf16") else value
        elif key == "GQA_KV_CACHE":
            # A bare GQA value names both halves; `x:x` is the same choice.
            expected = first if second in ("", first) else value
        else:
            expected = None if second else first
        accepted = expected in registry[key]
        assert verdict == ("accept" if accepted else "refuse"), (family, line)
        if accepted:
            assert canonical == [expected], (family, line)


def test_kv_lookup_drains_registry_under_pipefail():
    # A registry producer that writes separate rows may still be running after
    # the first matching row. The lookup must consume it rather than exit early.
    script = r"""
set -o pipefail
family=step5
checkpoint_family=step5
family_kv_caches() {
  printf '%s\n' 'GQA_KV_CACHE fp8 bf16'
  sleep 0.1
  printf '%s\n' 'SWA_KV_CACHE fp8 bf16'
}
get() { printf '%s' "${2:-}"; }
release_kv_cache selected GQA_KV_CACHE
printf '%s' "$selected"
"""
    result = subprocess.run(["bash", "-c", BASH_PRELUDE + script], cwd=ROOT,
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "fp8"


@pytest.mark.parametrize("family,key", [("glm5", "GQA_KV_CACHE"), ("qwen4", "MLA_KV_CACHE"),
    ("hy4", "SWA_KV_CACHE"), ("step5", "DRAFT_KV_CACHE"), ("deepseek_v4", "MLA_KV_CACHE")])
def test_a_kv_cache_key_for_a_kind_the_family_lacks_names_its_keys(family: str, key: str):
    keys = ", ".join(kv_caches(family)) or "none"
    result = run_bash(f"declare -A cfg_file=([{key}]=1); release_reject_kv_kinds {family}")
    assert result.returncode == 2
    assert f"{key} does not apply to {family}" in result.stderr
    assert f"(its KV cache keys: {keys})" in result.stderr


@pytest.mark.parametrize("key,value", [("GQA_KV_CACHE", "fp8 bf16"), ("GQA_KV_CACHE", "bf16 fp8"),
    ("GQA_KV_CACHE", " fp8"), ("MLA_KV_CACHE", "fp8 bf16"), ("SWA_KV_CACHE", "bf16 fp8"), ("DRAFT_KV_CACHE", "fp8 bf16")])
def test_kv_cache_values_match_one_allowed_token_exactly(key: str, value: str):
    """Several whitespace-separated tokens (or padding) are not a value, even when each is allowed."""
    family = {"GQA_KV_CACHE": "qwen4", "MLA_KV_CACHE": "kimi_k3", "SWA_KV_CACHE": "mimo_v2", "DRAFT_KV_CACHE": "glm5"}[key]
    script = (f'family={family}; checkpoint_family={family}; declare -A cfg=([{key}]="$1"); '
              'get() { printf %s "${cfg[$1]:-${2:-}}"; }; release_kv_cache selected ' + key + '; printf %s "$selected"')
    result = subprocess.run(["bash", "-c", BASH_PRELUDE + script, "_", value], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 2, (value, result.stdout, result.stderr)
    assert f"is not a {family} KV cache format" in result.stderr


def test_removed_kv_cache_spellings_are_unknown():
    for key in ("KV_CACHE", "MIMO_KV_CACHE"):
        assert run_bash(f"release_known_key {key}").returncode != 0, key
    assert "KV_CACHE" not in UNION and "int8" not in (ROOT / "scripts/lib/family-keys.sh").read_text()


def test_muse_target_kv_precision_is_opt_in_and_draft_is_independent():
    assert KV_CACHES["GQA_KV_CACHE"]["Muse"].startswith("`i8` (default), `bf16`, `fp8` (opt-in),")
    assert kv_caches("muse_spark") == {"GQA_KV_CACHE": ["i8", "bf16", "fp8", "i8:i4", "i4", "i4m", "i8:i4m"],
                                       "SWA_KV_CACHE": ["i8", "bf16", "fp8"],
                                       "DRAFT_KV_CACHE": ["fp8", "bf16", "i8"]}
    assert "distinct GQA/SWA" in KV_CACHES["SWA_KV_CACHE"]["Muse"]
    launcher = (ROOT / "scripts/launch/run-family.sh").read_text()
    assert 'family_args+=(--gqa-kv-cache "$muse_kv_cache" --swa-kv-cache "$muse_swa_kv")' in launcher
    assert 'plan_draft_args+=(--gqa-kv-cache "$muse_kv_cache")' in launcher
    assert '[[ -z "$(get SWA_KV_CACHE)" ]] || plan_draft_args+=(--swa-kv-cache "$muse_swa_kv")' in launcher


def test_mimo_and_minimax_bms_pages_are_opt_in_with_defaults_unchanged():
    """#416 & #493 Wave 2: MiMo accepts unrotated BMS (`i4m`, `i8:i4m`) plus opt-in V-only rotated
    `i8:i4mr` (refusing `i4mr`), and MiniMax accepts unrotated BMS (`i4m`, `i8:i4m`) plus opt-in
    rotated `i4mr` (refusing `i8:i4mr`); defaults (MiMo `i8`, MiniMax `fp8`), `SWA_KV_CACHE`, and
    `DRAFT_KV_CACHE` stay unchanged."""
    assert kv_caches("mimo_v2") == {
        "GQA_KV_CACHE": ["i8", "bf16", "fp8", "i8:i4", "i4", "i4m", "i8:i4m", "i8:i4mr"],
        "SWA_KV_CACHE": ["i8", "bf16", "fp8"],
        "DRAFT_KV_CACHE": ["i8", "bf16", "fp8"],
    }
    assert kv_caches("minimax_m3") == {
        "GQA_KV_CACHE": ["fp8", "bf16", "i8", "i8:i4", "i4", "i4m", "i8:i4m", "i4mr"],
        "DRAFT_KV_CACHE": ["bf16", "fp8"],
    }
    assert KV_CACHES["GQA_KV_CACHE"]["MiMo"].endswith("`i4m`, `i8:i4m` (opt-in BMS pages), `i8:i4mr` (opt-in V-only rotated BMS)")
    assert KV_CACHES["GQA_KV_CACHE"]["MiniMax"].endswith("`i4m`, `i8:i4m` (opt-in BMS pages), `i4mr` (opt-in rotated BMS)")
    # MiniMax accepts i4mr / i4mr:i4mr (canonicalizing to i4mr) and refuses i8:i4mr;
    # MiMo accepts i8:i4mr and refuses full K+V i4mr; unverified lfm3 still refuses both.
    for family, value, expected in (
        ("minimax_m3", "i4mr", "i4mr"),
        ("minimax_m3", "i4mr:i4mr", "i4mr"),
        ("mimo_v2", "i8:i4mr", "i8:i4mr"),
    ):
        script = (f'family={family}; checkpoint_family={family}; declare -A cfg=([GQA_KV_CACHE]="$1"); '
                  'get() { printf %s "${cfg[$1]:-${2:-}}"; }; release_kv_cache selected GQA_KV_CACHE; printf %s "$selected"')
        res = subprocess.run(["bash", "-c", BASH_PRELUDE + script, "_", value], cwd=ROOT, capture_output=True, text=True)
        assert res.returncode == 0 and res.stdout == expected, (family, value, res.stdout, res.stderr)
    for family, refused_values in (
        ("minimax_m3", ("i8:i4mr",)),
        ("mimo_v2", ("i4mr", "i4mr:i4mr")),
        ("lfm3", ("i4mr", "i8:i4mr")),
    ):
        for bad in refused_values:
            script = (f'family={family}; checkpoint_family={family}; declare -A cfg=([GQA_KV_CACHE]="$1"); '
                      'get() { printf %s "${cfg[$1]:-${2:-}}"; }; release_kv_cache selected GQA_KV_CACHE')
            res = subprocess.run(["bash", "-c", BASH_PRELUDE + script, "_", bad], cwd=ROOT, capture_output=True, text=True)
            assert res.returncode == 2, (family, bad, res.stdout, res.stderr)
    prose = " ".join(DOC.read_text().split())
    assert "except Muse, Inkling Mini, Step-5 and LFM3 (`GQA_KV_CACHE=i4m`, `i8:i4m`; see family constraints), MiMo (`GQA_KV_CACHE=i4m`, `i8:i4m`, plus V-only rotated `i8:i4mr`; `i4mr` stays refused for 192-dim keys), MiniMax (`GQA_KV_CACHE=i4m`, `i8:i4m`, plus rotated `i4mr`; `i8:i4mr` stays refused)" in prose
    assert "The MiMo launcher accepts `GQA_KV_CACHE=i4m`, `i8:i4m`, and opt-in V-only rotated `i8:i4mr`" in prose
    assert "and the MiniMax launcher accepts `GQA_KV_CACHE=i4m`, `i8:i4m`, and opt-in rotated `i4mr`" in prose
    assert "so `DECODE_GRAPH_BUCKETS=auto` keeps a BMS launch exact-row" in prose


def test_lfm3_bms_pages_are_opt_in_with_defaults_unchanged():
    """#413: LFM3 accepts opt-in unrotated BMS pages (`i4m`, `i8:i4m`) on full-attention layers;
    defaults (`fp8`/`fp8`), rotated values (`i4mr`, `i8:i4mr`), and `SWA_KV_CACHE` stay unchanged."""
    assert kv_caches("lfm3") == {
        "GQA_KV_CACHE": ["fp8", "bf16", "i8", "i8:i4", "i4", "i4m", "i8:i4m"],
        "SWA_KV_CACHE": ["fp8", "bf16", "i8"],
        # The rings of the DFlash2 drafter (#1531).
        "DRAFT_KV_CACHE": ["fp8", "bf16", "i8"],
    }
    assert KV_CACHES["GQA_KV_CACHE"]["LFM3"].endswith("`i4m`, `i8:i4m` (opt-in BMS pages)")
    for value, expected in (("i4m", "i4m"), ("i4m:i4m", "i4m"), ("i8:i4m", "i8:i4m")):
        script = ('family=lfm3; checkpoint_family=lfm3; declare -A cfg=([GQA_KV_CACHE]="$1"); '
                  'get() { printf %s "${cfg[$1]:-${2:-}}"; }; release_kv_cache selected GQA_KV_CACHE; printf %s "$selected"')
        res = subprocess.run(["bash", "-c", BASH_PRELUDE + script, "_", value], cwd=ROOT, capture_output=True, text=True)
        assert res.returncode == 0 and res.stdout == expected, (value, res.stdout, res.stderr)
    for key, bad in (("GQA_KV_CACHE", "i4mr"), ("GQA_KV_CACHE", "i8:i4mr"), ("SWA_KV_CACHE", "i4"), ("SWA_KV_CACHE", "i4m")):
        script = (f'family=lfm3; checkpoint_family=lfm3; declare -A cfg=([{key}]="$1"); '
                  'get() { printf %s "${cfg[$1]:-${2:-}}"; }; '
                  f'release_kv_cache selected {key}')
        res = subprocess.run(["bash", "-c", BASH_PRELUDE + script, "_", bad], cwd=ROOT, capture_output=True, text=True)
        assert res.returncode == 2, (key, bad, res.stdout, res.stderr)
    prose = " ".join(DOC.read_text().split())
    assert "LFM3 `GQA_KV_CACHE=i4m` and `i8:i4m` (opt-in; default `fp8` unchanged; rotated `i4mr`/`i8:i4mr` remain refused)" in prose


def test_qwen4_and_dense_qwen_bms_pages_are_opt_in_with_defaults_unchanged():
    """#412, #493 & #788: Qwen4, Qwen4-MoE and dense Qwen accept unrotated BMS pages (`i4m`, `i8:i4m`) as
    opt-in `GQA_KV_CACHE` values; dense Qwen and Qwen4-MoE additionally accept opt-in rotated `i4mr`
    (1× RTX Qwen3.8-27B / Qwen3.5-9B and 1–2× RTX / 0–8 Sparks Qwen4-MoE); defaults (`fp8`, `fp8`, `i8`),
    Qwen4 FlashNext rotated values (`i4mr`, `i8:i4mr`), `i8:i4mr` on Qwen4-MoE / dense Qwen, and
    `DRAFT_KV_CACHE` stay unchanged."""
    assert kv_caches("qwen4") == {"GQA_KV_CACHE": ["fp8", "bf16", "i8", "i8:i4", "i4", "i4m", "i8:i4m"]}
    assert kv_caches("qwen4_moe") == {"GQA_KV_CACHE": ["fp8", "bf16", "i8", "i8:i4", "i4", "i4m", "i8:i4m", "i4mr"],
                                      "DRAFT_KV_CACHE": ["fp8", "bf16", "i8"]}
    assert kv_caches("qwen3_5") == {
        "GQA_KV_CACHE": ["i8", "bf16", "fp8", "i8:i4", "i4", "i4m", "i8:i4m", "i4mr"],
        "DRAFT_KV_CACHE": ["i8", "bf16", "fp8"],
    }
    assert "`i4m`, `i8:i4m` (opt-in BMS pages); Qwen4 MoE: `fp8` (default), `bf16`, `i8`, `i8:i4`, `i4`, `i4m`, `i8:i4m`, `i4mr` (opt-in rotated BMS; 1–2× RTX, 0–8 Sparks)" in KV_CACHES["GQA_KV_CACHE"]["Qwen4"]
    assert "`i4m`, `i8:i4m` (opt-in BMS pages), `i4mr` (opt-in rotated BMS; 1× RTX Qwen3.8-27B and Qwen3.5-9B only)" in KV_CACHES["GQA_KV_CACHE"]["Qwen dense"]
    # Dense Qwen and Qwen4 MoE accept uniform i4mr / i4mr:i4mr (canonicalizing to i4mr) and keep i8:i4mr refused.
    for family in ("qwen3_5", "qwen4_moe"):
        for value in ("i4mr", "i4mr:i4mr"):
            script = (f'family={family}; checkpoint_family={family}; declare -A cfg=([GQA_KV_CACHE]="$1"); '
                      'get() { printf %s "${cfg[$1]:-${2:-}}"; }; release_kv_cache selected GQA_KV_CACHE; printf %s "$selected"')
            res = subprocess.run(["bash", "-c", BASH_PRELUDE + script, "_", value], cwd=ROOT, capture_output=True, text=True)
            assert res.returncode == 0 and res.stdout == "i4mr", (family, value, res.stdout, res.stderr)
    for family, rotated_list in (("qwen4", ("i4mr", "i8:i4mr")), ("qwen4_moe", ("i8:i4mr",)), ("qwen3_5", ("i8:i4mr",))):
        for rotated in rotated_list:
            script = (f'family={family}; checkpoint_family={family}; declare -A cfg=([GQA_KV_CACHE]="$1"); '
                      'get() { printf %s "${cfg[$1]:-${2:-}}"; }; release_kv_cache selected GQA_KV_CACHE')
            res = subprocess.run(["bash", "-c", BASH_PRELUDE + script, "_", rotated], cwd=ROOT, capture_output=True, text=True)
            assert res.returncode == 2, (family, rotated, res.stdout, res.stderr)
    prose = " ".join(DOC.read_text().split())
    assert "Qwen4 / Qwen4-MoE (`GQA_KV_CACHE=i4m`, `i8:i4m`, plus rotated `i4mr` on 1–2× RTX, 0–8 Sparks Qwen4-MoE; below) and dense Qwen (`GQA_KV_CACHE=i4m`, `i8:i4m`, plus rotated `i4mr` on 1× RTX Qwen3.8-27B and Qwen3.5-9B only; below)" in prose
    assert "the `qwen4_moe` launcher additionally accepts opt-in rotated BMS `GQA_KV_CACHE=i4mr` across `1..=2` RTX and `0..=8` Sparks (`DECODE_ROWS <= 64`, `SPECULATOR=auto` resolving `dflash2` on 0-Spark layouts and `off` with Sparks, or explicit `dflash2`/`off`, `DECODE_GRAPH_BUCKETS != on`)" in prose
    assert "BMS (`i4m`, `i8:i4m`, `i4mr`) launches resolve `SPECULATOR=auto` to `dflash2` on qualified `1..=2` RTX / `0`-Spark layouts (refusing a missing drafter checkpoint with its download command rather than serving without speculation, and never selecting native MTP), while BMS Spark-expert layouts (`1..=8` Sparks) resolve to `off`. Explicit `SPECULATOR=dflash2` is accepted on 1×/2× RTX with `0..=8` Sparks across non-BMS and BMS KV caches" in prose
    assert "and the dense Qwen launcher additionally accepts opt-in rotated BMS `GQA_KV_CACHE=i4mr` for `1× RTX` Qwen3.8-27B and Qwen3.5-9B" in prose
    assert "Qwen4 / Qwen4-MoE BMS entries have no `*_live` twins, so `DECODE_GRAPH_BUCKETS=auto` keeps a BMS launch exact-row." in prose
    assert "BmsEngineNotWired" not in prose


def test_step5_bms_pages_are_opt_in_with_defaults_unchanged():
    """#417: Step-5 accepts the unrotated BMS pages as opt-in CSA values; the default (`fp8`), the
    SWA ring values and the rotated values stay as they were."""
    assert kv_caches("step5") == {"GQA_KV_CACHE": ["fp8", "bf16", "i8", "i8:i4", "i4", "i4m", "i8:i4m"],
                                  "SWA_KV_CACHE": ["fp8", "bf16", "i8"]}
    assert KV_CACHES["GQA_KV_CACHE"]["Step-5"].endswith("`i4m`, `i8:i4m` (opt-in BMS pages)")
    prose = " ".join(DOC.read_text().split())
    assert "The Step-5 launcher accepts `GQA_KV_CACHE=i4m` and `i8:i4m`" in prose
    assert "| `i4mr` | ✗ (K dim 192) | ✗ (head dim 64) | ✓ | ✗ (head dim 192) |" in prose


def test_ernie_and_hy4_bms_pages_are_opt_in_with_defaults_unchanged():
    """#418, #421: ERNIE, Hy4 and Hy4-flash accept the BMS pages as opt-in MLA values (one GPU for
    Hy4 and Hy4-flash, whose ring pairs with SWA_KV_CACHE=i8); the defaults (ERNIE `i8`, Hy4
    `fp8`, Hy4-flash `i8`/`i8`) and every other key stay as they were, and the engines no longer
    refuse a BMS launch whose programs are exported."""
    for family, default in (("ernie55_flash", "i8"), ("hy4", "fp8"), ("hy4_flash", "i8")):
        values = kv_caches(family)["MLA_KV_CACHE"]
        assert values[0] == default and values[-2:] == ["i4m", "i4m:i8"], family
    assert kv_caches("hy4_flash")["SWA_KV_CACHE"] == ["i8", "bf16", "fp8"]
    for column in ("ERNIE", "Hy4", "Hy4-flash"):
        assert "`i4m`, `i4m:i8` (opt-in BMS pages" in KV_CACHES["MLA_KV_CACHE"][column]
    prose = " ".join(DOC.read_text().split())
    assert "ERNIE's sparse MLA-DSA reader `ernie55_mla_attention_<tag>`" in prose
    assert "ERNIE's and Hy4's do not run the BMS latent pre-pass" not in prose
    launcher = (ROOT / "scripts/launch/run-family.sh").read_text()
    assert 'case "$hy4_kv" in i8|i8:i8|i4|i4:i8|i4m|i4m:i8) hy4_kv_int=1 ;; esac' in launcher


def test_inkling_global_kv_precision_defaults_i8_and_accepts_bf16_and_fp8():
    for family in ("inkling2", "inkling2_mini"):
        assert kv_caches(family) == {"GQA_KV_CACHE": ["i8", "bf16", "fp8", "i8:i4", "i4"] + (["i4m", "i8:i4m"] if family == "inkling2_mini" else []),
                                     "SWA_KV_CACHE": ["i8", "bf16", "fp8"], "DRAFT_KV_CACHE": ["fp8", "bf16", "i8"]}
    launcher = (ROOT / "scripts/launch/run-family.sh").read_text()
    assert 'family_args+=(--gqa-kv-cache "$inkling_kv" --swa-kv-cache "$inkling_swa_kv")' in launcher
    assert 'plan_draft_args+=(--gqa-kv-cache "$inkling_kv")' in launcher
    assert 'plan_draft_args+=(--swa-kv-cache "$inkling_swa_kv")' in launcher


def test_mc_mtp_docs_distinguish_original_core_from_unchanged_experts():
    text = DOC.read_text()
    assert "projections stay K4 in every view" not in text
    assert "restore native BF16 MTP core matrices in `original`" in text
    assert "MTP routed experts are unchanged" in text
    assert "neither loaded nor charged" in text
    assert "not converted by `fp8-compact`" in text
    for family in ["glm5", "glm5_flash", "step5"]:
        doc = (ROOT / "docs" / "models" / f"{family}.md").read_text()
        core = doc.split("## Core views", 1)[1].split("\n## ", 1)[0]
        assert "MTP core" in core and "BF16" in core and "K4 MTP" in core


def test_mc_core_view_owns_glm_target_conversion_without_global_switch():
    text = DOC.read_text()
    assert "CUTEAFD_GLM_BF16" not in text
    assert "CUTEAFD_GLM_BF16" not in (ROOT / "scripts/lib/family-keys.sh").read_text()
    assert "CUTEAFD_GLM_BF16" not in (ROOT / "scripts/launch/run-family.sh").read_text()
    assert "`CORE_VIEW`" in text and "`fp8-compact`" in text


def test_mc_fp8_lever_reports_measured_glm_and_step_quality_costs():
    text = DOC.read_text()
    assert "49.04/180.68/3392 to 53.52/191.81/3122" in text
    assert "59.87/216.73/2740 to 68.98/266.95/2562" in text
    assert "0.04530/0.03880" in text and "0.01597/0.01429" in text
    assert "no paired non-inferiority claim" in text


def test_every_family_accepts_the_shared_draft_policy_key():
    launcher = (ROOT / "scripts/launch/run-family.sh").read_text()
    assert "DRAFT_POLICY must be history, clamped or off" in launcher
    assert "CUTEAFD_DRAFT_POLICY" not in launcher
    for removed in ("DRAFT_SURVIVAL_LENGTHS", "DRAFT_ROW_COST"):
        assert removed not in MATRIX and removed not in launcher
    assert all(MATRIX["DRAFT_POLICY"].values())
    for family in ("deepseek_v4", "glm5", "glm5_flash", "mimo_v2", "qwen4", "qwen3_5", "kimi_k3", "step5",
                   "muse_spark", "minimax_m3", "inkling2", "inkling2_mini", "hy4_flash", "hy4", "ernie55_flash", "ergo", "lfm3", "ling33"):
        assert "DRAFT_POLICY" in family_keys(family), family



def test_attention_precision_is_shared_and_has_no_legacy_alias():
    assert "ATTENTION_PRECISION" in MATRIX
    for family in FAMILIES.values():
        keys = family_keys(family)
        assert "ATTENTION_PRECISION" in keys
        assert "ATTENTION_PREFILL_PRECISION" not in keys
    rows = [row for _, header, rows in tables(DOC.read_text().splitlines())
            if header[:3] == ["Key", "Default", "Values"] for row in rows
            if row[0] == "`ATTENTION_PRECISION`"]
    assert len(rows) == 1
    assert rows[0][1:3] == ["`bf16`", "`bf16`, `fp8`"]


@pytest.mark.parametrize("checkpoint_family", ["glm5", "mistral_large4"])
def test_serve_glm_standard_option_contract(checkpoint_family):
    result = run_bash(f"_family_allowed_keys glm5 {checkpoint_family}")
    assert result.returncode == 0, result.stderr
    keys = set(result.stdout.split())
    assert {"FP8_PREFILL", "DECODE_GRAPHS", "HTTP_QUEUE_DEPTH", "HTTP_QUEUE_WAIT_MS", "MEDIA_CACHE_BYTES",
            "PREFILL_ROWS", "PREFILL_WAVES", "PREFILL_SPAN_ROWS", "TP2_DFLASH"} <= keys
    assert not {"CHAT_TEMPLATE_FROM", "EXPERT_INPUT", "RTX_EXPERT_PEER",
                "PREFILL_BATCH_TOKENS"} & keys



def test_v41_public_id_and_option_limits_are_documented():
    assert MATRIX["SERVED_MODEL_ID"]["V4.1"]
    assert MATRIX["AUDIO"]["V4.1"]
    assert MATRIX["ATTENTION_PRECISION"]["V4.1"]
    text = DOC.read_text()
    assert "| `AUDIO` | `off` (default; no tower) |" in text
    assert "| `ATTENTION_PRECISION` | ✓ (`fp8` resolves to `bf16`) |" in text


def test_retired_v41_keys_are_not_known_or_documented():
    for key in ("MODEL_VARIANT", "EXPERT_FORMAT", "SPARKINFER_EXL3", "SPARK_REDUCTION_MIN_ROWS", "KV_POOL_TOKENS"):
        assert key not in MATRIX and key not in DOCUMENTED and key not in UNION
        assert run_bash(f"release_known_key {key}").returncode != 0


def test_retired_mimo_scheduler_keys_are_not_known_or_documented():
    launcher = (ROOT / "scripts/launch/run-family.sh").read_text()
    for key in ("MIMO_SNAPSHOT_WAIT", "MIMO_PREFILL_CHUNK_S"):
        assert key not in MATRIX and key not in DOCUMENTED and key not in UNION
        assert key not in launcher
        assert run_bash(f"release_known_key {key}").returncode != 0
    for flag in ("--mimo-snapshot-wait", "--prefill-chunk-s"):
        assert flag not in launcher


def test_expert_swap_boundary_matches_rust_launcher_and_docs(tmp_path: Path):
    """#1670: EXPERT_SWAP_BOUNDARY family allowlist, default, value grammar, and docs stay in lockstep."""
    plan_mod = (ROOT / "rust/crates/cuteafd-loader-plan/src/plan/mod.rs").read_text()
    match = re.search(r"pub const EXPERT_SWAP_BOUNDARY_FAMILIES:\s*\[&str;\s*\d+\]\s*=\s*\[([^\]]+)\];", plan_mod)
    assert match, "EXPERT_SWAP_BOUNDARY_FAMILIES constant missing from cuteafd-loader-plan"
    rust_families = re.findall(r'"([^"]+)"', match.group(1))
    launcher_families = launcher_list("EXPERT_SWAP_BOUNDARY_FAMILIES")
    assert launcher_families == rust_families == [
        "glm5_flash", "glm54", "hy4_flash", "nemochonk", "ling33", "qwen4_moe", "deepseek_v41",
    ]
    assert DEFAULTS["EXPERT_SWAP_BOUNDARY"] == "off"
    # Every supported family (including non-column families glm54, nemochonk, qwen4_moe) accepts the key;
    # unsupported families (including qwen4 FlashNext and deepseek_v4) reject it.
    for family in launcher_families:
        assert "EXPERT_SWAP_BOUNDARY" in family_keys(family), family
    for family in (set(FAMILIES.values()) | {"muse_glimmer"}) - set(launcher_families):
        assert "EXPERT_SWAP_BOUNDARY" not in family_keys(family), family
    cells = matrix_cells("EXPERT_SWAP_BOUNDARY")
    assert cells["V4.1"].startswith("✓")
    assert cells["GLM Flash"].startswith("✓")
    assert cells["Hy4-flash"].startswith("✓")
    assert cells["Ling-3.3"].startswith("✓")
    assert cells["Qwen4"] == "✗ (MoE variant only)"
    for column, family in FAMILIES.items():
        if family not in launcher_families:
            assert cells[column].startswith("✗"), (column, cells[column])
    # Grammar validation accepts exact lowercase off/static/on and fails closed on everything else.
    for valid in ("off", "static", "on"):
        ok = run_bash(f'release_validate_expert_swap_boundary "{valid}"')
        assert ok.returncode == 0, (valid, ok.stderr)
        cfg = tmp_path / f"valid-{valid}.config"
        cfg.write_text(f"EXPERT_SWAP_BOUNDARY={valid}\n")
        stop_ok = run_bash(f'release_load_config "{cfg}" stop')
        assert stop_ok.returncode == 0, (valid, stop_ok.stderr)
    for bad in ("ON", "STATIC", "OFF", "auto", "true", "1", "cohort", "bogus", " on", "on static"):
        refused = run_bash(f'release_validate_expert_swap_boundary "{bad}"')
        assert refused.returncode == 2, (bad, refused.stdout, refused.stderr)
        assert "EXPERT_SWAP_BOUNDARY must be off, static, or on" in refused.stderr, (bad, refused.stderr)
        cfg = tmp_path / f"bad-{abs(hash(bad))}.config"
        # Quote values with leading spaces so release_load_config preserves the space rather than treating it as KEY = VALUE formatting.
        written = f'"{bad}"' if bad.startswith(" ") else bad
        cfg.write_text(f"EXPERT_SWAP_BOUNDARY={written}\n")
        stop_bad = run_bash(f'release_load_config "{cfg}" stop')
        assert stop_bad.returncode != 0, (bad, stop_bad.stdout, stop_bad.stderr)
    assert "not a `KEY=VALUE` launcher config key" not in DOC.read_text()


def test_expert_prefill_on_card_matches_rust_launcher_and_docs():
    """#1685: the test switch has the same families, default and values in Rust, the launcher and the docs."""
    plan_mod = (ROOT / "rust/crates/cuteafd-loader-plan/src/plan/mod.rs").read_text()
    match = re.search(r"EXPERT_PREFILL_ON_CARD_FAMILIES:\s*\[&str;\s*\d+\]\s*=\s*\[([^\]]+)\];", plan_mod)
    assert match, "EXPERT_PREFILL_ON_CARD_FAMILIES constant missing from cuteafd-loader-plan"
    families = launcher_list("EXPERT_PREFILL_ON_CARD_FAMILIES")
    assert families == re.findall(r'"([^"]+)"', match.group(1)) == ["nemochonk", "ling33", "glm54"]
    assert set(families) <= set(launcher_list("EXPERT_SWAP_BOUNDARY_FAMILIES"))
    assert DEFAULTS["EXPERT_PREFILL_ON_CARD"] == "none"
    for family in set(FAMILIES.values()) | set(launcher_list("EXPERT_SWAP_BOUNDARY_FAMILIES")):
        assert ("EXPERT_PREFILL_ON_CARD" in family_keys(family)) == (family in families), family
    for column, cell in matrix_cells("EXPERT_PREFILL_ON_CARD").items():
        assert cell.startswith("✓" if FAMILIES[column] in families else "✗"), (column, cell)
    for value in ("none", "all"):
        assert run_bash(f'release_validate_expert_prefill_on_card "{value}"').returncode == 0, value
    for value in ("ALL", "on", "some", "0", " all"):
        refused = run_bash(f'release_validate_expert_prefill_on_card "{value}"')
        assert refused.returncode == 2 and "EXPERT_PREFILL_ON_CARD must be none or all" in refused.stderr, (value, refused.stderr)
