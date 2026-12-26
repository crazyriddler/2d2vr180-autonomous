"""Engine tests: the neural code of the workers with random weights, on the CPU. They need PyTorch and the pinned
upstream packages (config/runtime-manifest.json), so they run in the CI job 'test-engines' and wherever those are
importable; elsewhere they are skipped. No model weights are used."""

import gzip
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "workers"))
collect_ignore_glob = [] if importlib.util.find_spec("torch") else ["test_*.py"]


def pytest_sessionfinish(session):
    """In the app's own environments (scripts/engine_tests.py) everything can run: a skipped test means that something is missing."""
    shown = session.config.pluginmanager.get_plugin("terminalreporter")
    if os.environ.get("TWOD2VR_ALL_ENGINE_TESTS") and shown and shown.stats.get("skipped"):
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


@pytest.fixture(scope="session")
def checkpoints():
    """Tensor names and shapes of the pinned checkpoints (read from their headers by scripts/resolve_models.py)."""
    with gzip.open(ROOT / "tests" / "data" / "checkpoints.json.gz") as f:
        return json.load(f)


@pytest.fixture(scope="session")
def same_weights():
    def check(module_state, checkpoint, ignore=()):
        mine = {k: list(v.shape) for k, v in module_state.items()}
        theirs = {k: v[1] for k, v in checkpoint.items()}
        for p in ignore:
            mine = {k: v for k, v in mine.items() if not k.startswith(p)}
            theirs = {k: v for k, v in theirs.items() if not k.startswith(p)}
        assert sorted(set(mine) - set(theirs)) == [], "weights the checkpoint does not have"
        assert sorted(set(theirs) - set(mine)) == [], "weights of the checkpoint that are not used"
        assert {k: (mine[k], theirs[k]) for k in mine if mine[k] != theirs[k]} == {}
    return check
