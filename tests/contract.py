"""What each real worker reads from its request and what it returns, taken from its source code. With this the tests check
that the app asks the real workers for the right things although stand-ins do the work."""

import ast
from functools import lru_cache
from pathlib import Path

WORKERS = Path(__file__).resolve().parents[1] / "workers"
ALSO = {"object_worker.py": ("front_worker.py",)}          # it measures the photo with that worker's code
EVERYWHERE = {"output_dir", "allow_cpu"}


@lru_cache
def tree(name):
    return ast.parse((WORKERS / name).read_text(encoding="utf-8"))


def reads(name):
    """→ (keys read as req["x"], keys read as req.get("x")) in a worker."""
    must, may = set(), set()
    for x in ast.walk(tree(name)):
        if isinstance(x, ast.Subscript) and isinstance(x.value, ast.Name) and x.value.id == "req" and isinstance(x.slice, ast.Constant):
            must.add(x.slice.value)
        if isinstance(x, ast.Call) and isinstance(x.func, ast.Attribute) and x.func.attr == "get" and isinstance(x.func.value, ast.Name) \
                and x.func.value.id == "req" and x.args and isinstance(x.args[0], ast.Constant):
            may.add(x.args[0].value)
    return must - may, may | must


def check_request(name, request):
    """Fails if the request lacks something the worker needs, or has something that it would not look at."""
    must, known = reads(name)
    for other in ALSO.get(name, ()):
        known |= reads(other)[1]
    if request.get("mode") == "photo" or "image" in request:
        must -= {"frames", "camera"}
    else:
        must -= {"image"}
    missing, unknown = must - set(request), set(request) - known - EVERYWHERE
    assert not missing, f"{name} needs {sorted(missing)}"
    assert not unknown, f"{name} does not know {sorted(unknown)}"


def results(path):
    """The keys of every emit("result", …) of a worker, and those of its outputs={…}, by the function that sends it."""
    out = []
    for x in ast.walk(ast.parse(Path(path).read_text(encoding="utf-8"))):
        if isinstance(x, ast.FunctionDef):
            for c in ast.walk(x):
                if isinstance(c, ast.Call) and getattr(c.func, "id", "") == "emit" and c.args and getattr(c.args[0], "value", "") == "result":
                    out.append((x.name, {k.arg for k in c.keywords if k.arg}))
    return out
