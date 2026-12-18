"""Quant tests run publishers as the publish units do: HTTP LFS, never Xet."""
from pathlib import Path

import pytest


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "dev: opt-in dev/diagnostic tier tests (excluded from standard/full gates; run via scripts/dev/cpu-gate --dev <target>)",
    )


def _explicitly_targeted(collection_path: Path, config) -> bool:
    target = collection_path.resolve()
    base = Path(config.invocation_params.dir)
    for raw in config.args:
        file_part = raw.split("::", 1)[0]
        if not file_part:
            continue
        candidate = Path(file_part)
        if not candidate.is_absolute():
            candidate = base / candidate
        try:
            if candidate.resolve() == target:
                return True
        except OSError:
            continue
    return False


def pytest_ignore_collect(collection_path, config):
    return collection_path.name.endswith("_dev.py") and not _explicitly_targeted(collection_path, config)


def pytest_collection_modifyitems(config, items):
    for item in items:
        if str(item.path).endswith("_dev.py") and not item.get_closest_marker("dev"):
            item.add_marker(pytest.mark.dev)


@pytest.fixture(autouse=True)
def http_lfs_publication(monkeypatch):
    from huggingface_hub import constants
    monkeypatch.setattr(constants, "HF_HUB_DISABLE_XET", True)
