import json

from twod2vr import components
from twod2vr.components import COMPONENTS, component_status, for_targets, install_order, to_install
from twod2vr.settings import Settings


def test_settings_roundtrip_and_sanitize(tmp_path):
    p = tmp_path / "s.json"
    s = Settings(coverage="half", subject="person", background="scene", quality="maximum", video_fps=15.0)
    s.save(p)
    assert Settings.load(p) == s
    # settings of older versions load without errors, what they no longer mean is left out; nonsense is put right
    p.write_text(json.dumps({"mode": "quality", "ipd_mm": 5, "vr180": True, "allow_cpu": True, "coverage": "x", "video_seconds": "long",
                             "video_fps": 500, "output_dir": "D:/splats"}))
    r = Settings.load(p)
    assert (r.coverage, r.subject, r.background, r.quality) == ("front", "auto", "none", "standard")
    assert r.video_seconds == 0.0 and r.video_fps == 60.0 and r.output_dir == "D:/splats" and not hasattr(r, "mode")
    p.write_text("{broken")
    assert Settings.load(p) == Settings()
    o = Settings(coverage="full", video_seconds=12.0, video_start_s=3.0).job_options(quality="preview")
    assert o.coverage == "full" and o.quality == "preview" and o.video_seconds == 12.0 and o.video_start_s == 3.0


def test_component_catalogue(ctx):
    order = [c.id for c in install_order(["model-sapiens-pointmap"])]
    assert order == ["engine-photo", "model-sapiens-seg", "model-sapiens-pointmap"]
    for c in COMPONENTS:
        st = component_status(ctx, c)
        assert "installed" in st and st["license"] and (st["size_gb"] or 0) > 0
        assert set(c.optional_for) <= set(c.used_by)
    # every model and engine of the manifests can be installed, and nothing else
    from twod2vr.runtimes import load_runtime_manifest

    assert {c.target for c in COMPONENTS} == set(ctx.models.entries) | set(load_runtime_manifest())


def test_installing_a_component_is_enough_to_use_what_it_is_for(ctx, rtx4080):
    """What the engines say they need and what the catalogue installs agree."""
    from helpers import FakeRuntimes
    from twod2vr.backends import get_backend
    from twod2vr.backends.base import BackendContext

    class Nothing:
        def __init__(self, entries):
            self.entries, self.have = entries, set()

        def is_installed(self, mid):
            return mid in self.have

    for engine, choices in (("front", {}), ("person", {"coverage": "half"}), ("person", {"coverage": "full", "background": "scene"}),
                            ("object", {"coverage": "full"}), ("object", {"coverage": "full", "background": "scene"})):
        models, runtimes = Nothing(ctx.models.entries), FakeRuntimes()
        runtimes.missing = {"photo-cu128", "render-cu124"}
        some = BackendContext(models, runtimes, "personal_research")
        av = get_backend(engine).availability(some, rtx4080, choices)
        assert not av.ok and av.missing_models and av.missing_runtimes
        for c in install_order([c.id for c in for_targets(av.missing_models + av.missing_runtimes)]):
            models.have.add(c.target)
            runtimes.missing.discard(c.target)
        assert get_backend(engine).availability(some, rtx4080, choices).ok, (engine, choices)
        # what makes it better is said to be optional for it in the catalogue
        use = {"front": components.FRONT, "person": components.PEOPLE, "object": components.OBJECTS}[engine]
        for c in for_targets(get_backend(engine).availability(some, rtx4080, choices).better_with):
            assert use in c.optional_for, (engine, c.id)


def test_only_what_is_missing_is_installed(ctx):
    todo = to_install(ctx, [c.id for c in COMPONENTS])
    assert {c.target for c in todo} == {"moge-3-vitg", "sapiens2-pointmap-1b"}
    assert 11 < components.size_gb(ctx, todo) < 12


def test_models_of_older_versions_are_found_and_deleted(app_home):
    from twod2vr.models import ModelManager

    mm = ModelManager()
    old = mm.root / "vggt-1b"
    old.mkdir(parents=True)
    (old / "model.pt").write_bytes(b"x" * 1000)
    (mm.root / "infinisplat").mkdir()
    sharp = mm.root / "sharp"                                     # what 2.0 used
    sharp.mkdir()
    (sharp / "sharp.pt").write_bytes(b"x" * 500)
    assert mm.unused() == [("sharp", 500), ("vggt-1b", 1000)]
    assert mm.delete_unused() == 1500 and not old.exists() and not sharp.exists() and (mm.root / "infinisplat").exists()
