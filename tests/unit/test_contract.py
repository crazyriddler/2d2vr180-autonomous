"""The stand-ins for the workers (tests/fakes/engines.py) return what the real ones return, and nothing else, so that a job
that works with them finds the same things with the real ones. The requests are checked in tests/integration/test_jobs.py."""

import ast
from pathlib import Path

import pytest

from contract import WORKERS, results
from twod2vr.backends.engine import SCRIPTS

FAKES = Path(__file__).resolve().parents[1] / "fakes" / "engines.py"
STAND_IN = {"front": ("front_photo", "front_video"), "body": ("body",), "views": ("views",), "learn": ("learn",), "object": ("thing",),
            "fit": ("fit",), "sheet": ("draw",)}


def names(path):
    """Every text and keyword in a file: names of outputs are written one way or another."""
    tree = ast.parse(Path(path).read_text(encoding="utf-8"))
    return {x.value for x in ast.walk(tree) if isinstance(x, ast.Constant) and isinstance(x.value, str)} | \
        {x.arg for x in ast.walk(tree) if isinstance(x, ast.keyword) and x.arg}


def test_every_stage_has_its_worker():
    for script in SCRIPTS.values():
        assert (WORKERS / script).exists(), script


@pytest.mark.parametrize("stage", STAND_IN)
def test_stand_ins_return_what_the_workers_return(stage):
    real, fake = results(WORKERS / SCRIPTS[stage]), [(f, keys) for f, keys in results(FAKES) if f in STAND_IN[stage]]
    known, written = set().union(*(k for _, k in real)), names(WORKERS / SCRIPTS[stage])
    assert real and len(fake) >= len(STAND_IN[stage])
    for f, keys in fake:
        assert keys <= known | written, f"{f} returns {sorted(keys - known)}, which {SCRIPTS[stage]} does not"
    tree = ast.parse(FAKES.read_text(encoding="utf-8"))
    for f in (x for x in ast.walk(tree) if isinstance(x, ast.FunctionDef) and x.name in STAND_IN[stage]):
        for d in (x for x in ast.walk(f) if isinstance(x, ast.Assign) and getattr(x.targets[0], "id", "") in ("outputs", "report")):
            keys = {k.value for k in getattr(d.value, "keys", []) if isinstance(k, ast.Constant)}
            assert keys <= written, f"{f.name}: {sorted(keys - written)} is not in {SCRIPTS[stage]}"
