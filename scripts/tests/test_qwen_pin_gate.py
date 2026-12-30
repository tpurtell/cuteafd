"""Exercise the pin gate's skip policy without compiling kernels."""

import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


@pytest.mark.parametrize("skip", [False, True])
def test_qwen_pin_gate_requires_both_architectures(tmp_path, skip):
    scripts = tmp_path / "scripts"
    (scripts / "dev").mkdir(parents=True)
    gate = scripts / "dev/qwen-pin-gate"
    shutil.copy2(Path(__file__).parents[1] / "dev/qwen-pin-gate", gate)
    (scripts / "build").mkdir()
    launcher = scripts / "build/cuteafd-dev.sh"
    launcher.write_text('#!/bin/bash\n[[ $1 == cpu && $2 == -- ]] || exit 2\nshift 2\nexec "$@"\n')
    launcher.chmod(0o755)

    source = tmp_path / "third_party/sparkinfer"
    tests = source / "tests/integration"
    tests.mkdir(parents=True)
    (tests / "test_qwen_live_rows_aot.py").write_text(f"""
import pytest
@pytest.mark.parametrize("arch", ["sm120", "sm121"])
def test_qwen_nonlive_byte_exact_and_warm_cache_determinism(arch):
    if {skip} and arch == "sm121":
        pytest.skip("baseline absent")
""")
    subprocess.run(["git", "init", "-q", str(source)], check=True)
    subprocess.run(["git", "-C", str(source), "-c", "user.name=test", "-c", "user.email=test@example.org",
                    "commit", "--allow-empty", "-qm", "pin"], check=True)
    pin = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    result = subprocess.run([gate, pin], capture_output=True, text=True,
                            env={"PATH": f"{Path(sys.executable).parent}:{os.environ['PATH']}",
                                 "HOME": str(tmp_path), "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"})
    if skip:
        assert result.returncode != 0
        assert "requires both SM120 and SM121" in result.stderr
    else:
        assert result.returncode == 0, result.stdout + result.stderr
