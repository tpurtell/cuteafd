"""The session-scoped isolation guards in conftest.py must themselves stay isolated."""
from __future__ import annotations

import conftest


def test_cache_root_guard_runs_no_shell_startup_file(no_live_cache, tmp_path, monkeypatch):
    """The guard runs bash during session setup, before no_shell_startup_files can drop
    an inherited BASH_ENV/ENV (NGC images set both, and their startup code probes GPUs)."""
    marker = tmp_path / "startup-file-ran"
    startup = tmp_path / "startup.sh"
    startup.write_text(f"touch '{marker}'\n")
    monkeypatch.setenv("BASH_ENV", str(startup))
    monkeypatch.setenv("ENV", str(startup))
    conftest._assert_private_cache_root(no_live_cache)
    assert not marker.exists()
