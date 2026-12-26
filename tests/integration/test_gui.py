import json
import os

import numpy as np
import pytest

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from helpers import make_scene  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(qapp, app_home, rtx4080, monkeypatch):
    """The window on a computer like the one it is made for, with nothing installed."""
    from twod2vr.settings import Settings

    monkeypatch.setattr("twod2vr.hardware.probe", lambda *a, **k: rtx4080)

    Settings(setup_completed=True).save(app_home / "settings.json")
    from twod2vr.gui.app import MainWindow, apply_theme

    apply_theme(qapp)
    w = MainWindow()
    w.show()
    _wait(qapp, 0.4)                                # it looks for the graphics card a moment after it opens
    assert w.hw is rtx4080
    yield w
    w.queue.cancel_all()
    w.close()


def _wait(qapp, seconds):
    import time

    t0 = time.time()
    while time.time() - t0 < seconds:
        qapp.processEvents()
        time.sleep(0.02)


def _choose(w, **choices):
    """Sets the options as a person would, with the buttons and lists of the Create page."""
    from twod2vr import plans

    for k, v in choices.items():
        if k == "coverage":
            w.create.coverage.button(plans.COVERAGES.index(v)).click()
        else:
            box = getattr(w.create, k)
            box.setCurrentIndex(box.findData(v))


def test_pages_build(window, qapp):
    w = window
    assert w.stack.count() == 6
    for name in w.PAGES:
        w.go(name)
        qapp.processEvents()
    assert len(w.components.cards) == 11
    assert "Engines, for the options chosen" in w.diagnostics.text.toHtml()


def test_the_banner_offers_what_the_choice_needs(window, monkeypatch):
    """A new installation has nothing: each choice names what it needs, and installs only that."""
    w, asked = window, []
    monkeypatch.setattr(w.components, "_accept_licences", lambda comps: True)
    monkeypatch.setattr(w.installer, "enqueue", lambda comps: asked.append([c.id for c in comps]))
    _choose(w, coverage="front")
    text = w.create.banner.text()
    assert not w.create.banner.isHidden() and "Front</b> needs: Main engine" in text and "InfiniSplat" in text and "4DAnyone" not in text
    assert "GB to download" in text and not w.create.ready
    w.create.banner_btn.click()
    assert asked == [["engine-photo", "model-moge3", "model-infinisplat"]] and w.stack.currentIndex() == list(w.PAGES).index("Components")
    _choose(w, coverage="half", subject="person")
    text = w.create.banner.text()
    assert "180°</b> needs" in text and "4DAnyone" in text and "SAM 3D Body" in text and "Idol" not in text and "InfiniSplat" not in text
    _choose(w, background="scene")
    assert "InfiniSplat" in w.create.banner.text()
    _choose(w, subject="object")
    assert "Idol" in w.create.banner.text() and "4DAnyone" not in w.create.banner.text()


def test_an_engine_of_an_earlier_version_asks_for_little(window, qapp):
    """Coming from 2.0 the main engine is there and PyTorch does not change: 0.1 GB, not 5.5."""
    import json
    import re

    w, rid = window, "photo-cu128"
    rm = w.ctx.runtimes
    _choose(w, coverage="front")
    asks = lambda: float(re.search(r"([\d.]+) GB to download", w.create.banner.text()).group(1))              # noqa: E731
    before = asks()
    rm.python(rid).parent.mkdir(parents=True)
    rm.python(rid).write_text("")
    (rm.env_dir(rid) / "requirements.lock.txt").write_text("\n".join(rm.lock_lines(rid)))
    (rm.env_dir(rid) / "installed.json").write_text(json.dumps({"spec_fingerprint": "of 2.0"}))
    w.create.update_banner()
    w.components.refresh()
    card = w.components.cards["engine-photo"]
    assert "Main engine (update)" in w.create.banner.text() and before - asks() > 5
    assert card.install.text() == "Update" and card.install.isEnabled() and card.remove.isEnabled() and "small update" in card.info.text()


def test_the_choices_explain_themselves_and_are_kept(window, app_home):
    from twod2vr import plans

    w = window
    c = w.create
    _choose(w, coverage="front")
    assert not c.subject.isEnabled() and not c.background.isEnabled() and c.video_fps.isEnabled()
    assert "head" in c.coverage_note.text() and "min" in c.quality.itemText(1)
    texts = {q: c.quality.itemText(i) for i, q in enumerate(plans.QUALITIES)}
    _choose(w, coverage="full", background="scene", quality="maximum")
    assert c.subject.isEnabled() and c.background.isEnabled() and not c.video_fps.isEnabled()
    assert "plausible, not real" in c.coverage_note.text() and "48 views" in c.what.text() and "whole object" in c.what.text()
    assert all(c.quality.itemText(i) != texts[q] for i, q in enumerate(plans.QUALITIES))
    c.video_len.setCurrentIndex(c.video_len.findData(10.0))
    c.video_fps.setCurrentIndex(c.video_fps.findData(15.0))
    saved = json.loads((app_home / "settings.json").read_text())
    assert (saved["coverage"], saved["background"], saved["quality"], saved["video_seconds"], saved["video_fps"]) == ("full", "scene", "maximum", 10.0, 15.0)
    assert not {"mode", "ipd_mm", "allow_cpu"} & set(saved)
    o = w.settings.job_options()
    assert (o.coverage, o.subject, o.background, o.quality) == ("full", "auto", "scene", "maximum")


def test_a_video_shows_where_it_starts(window, qapp, videos, monkeypatch):
    from PySide6.QtWidgets import QMessageBox

    w, said = window, []
    monkeypatch.setattr(QMessageBox, "information", lambda *a: said.append(a[-1]))
    w.create.add_files([str(videos["dynamic"])])
    _wait(qapp, 1.0)
    first = w.create.drop.pixmap().toImage()
    assert first.width() > 100 and "160×240" in w.create.selected.text() and "3.0 s" in w.create.selected.text()
    assert w.create.frames() == 45 and "about" in w.create.quality.itemText(1)
    w.create.video_start.setValue(2.0)
    _wait(qapp, 1.2)
    assert w.create.drop.pixmap().toImage() != first and w.create.frames() == 15
    # objects from all sides: photos only, and the page says so
    _choose(w, coverage="full", subject="object")
    assert "only people" in w.create.what.text() and "photos only" in w.create.quality.itemText(0)
    monkeypatch.setattr(type(w.create), "update_banner", lambda self: setattr(self, "ready", True))
    w.create.generate()
    assert said and "choose Front" in said[0] and not w.queue.jobs


def test_viewer_and_open_scene(window, qapp, tmp_path):
    w = window
    w.open_scene(make_scene(tmp_path / "s.ply"))
    assert w.stack.currentIndex() == 2
    frame = w.viewer_page.viewer.render_frame(160, 120)
    assert frame.shape == (120, 160, 3) and frame.std() > 5
    w.viewer_page.viewer.yaw = 20
    assert not np.array_equal(w.viewer_page.viewer.render_frame(160, 120), frame)


def test_queue_and_results(window, qapp, ctx, photo):
    """Everything in the window with the stand-ins for the workers: queue → job → Results page."""
    import time

    w = window
    w.ctx = ctx
    w.queue.ctx = ctx
    w.create.add_files([str(photo)])
    w.create.generate()
    t0 = time.time()
    while w.queue.pending() and time.time() - t0 < 60:
        qapp.processEvents()
        time.sleep(0.05)
    for _ in range(20):
        qapp.processEvents()
    job = w.queue.jobs[-1]
    assert job.state == "succeeded", job.report.get("error")
    w.results.refresh()
    assert w.results.list.count() >= 1
    w.results.list.setCurrentRow(0)
    assert "Front, Standard" in w.results.list.item(0).text()
    assert w.results.btn["explore"].isEnabled() and w.results.btn["vr"].isEnabled()
    text = w.results.details.toPlainText()
    assert "photo.jpg" in text and "Front, Standard quality" in text and "24.0 → 29.5 dB" in text and "19,200 splats" in text
    # the pictures of the result can be swapped
    from PySide6.QtCore import QUrl

    before = w.results.preview.pixmap().toImage()
    w.results._link(QUrl("show:relief"))
    assert "The measured relief" in text and w.results.preview.pixmap().toImage() != before


def test_gpu_view_falls_back_to_cpu_when_opengl_is_unavailable(window, qapp, tmp_path):
    """Offscreen Qt has no OpenGL: the viewer must switch to the CPU preview, not stay black."""
    import time

    w = window
    w.open_scene(make_scene(tmp_path / "s.ply"))
    t0 = time.time()
    while time.time() - t0 < 1.0:
        qapp.processEvents()
        time.sleep(0.02)
    v = w.viewer_page.viewer
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        assert not v.using_gl and "CPU" in v.info.text()
    assert w.viewer_page.xr_btn.isEnabled()


@pytest.mark.skipif(os.environ.get("QT_QPA_PLATFORM") == "offscreen" or not os.environ.get("DISPLAY"),
                    reason="needs a display with OpenGL (e.g. xvfb-run)")
def test_gpu_view_renders_with_real_opengl(qapp, tmp_path):
    import time

    from twod2vr.gui.viewer import SceneViewer
    from twod2vr.scene import load_scene

    v = SceneViewer()
    v.resize(400, 300)
    v.show()
    v.set_scene(load_scene(make_scene(tmp_path / "s.ply")))
    t0 = time.time()
    while time.time() - t0 < 1.0:
        qapp.processEvents()
        time.sleep(0.02)
    assert v.using_gl and v.gl.ok
    img = v.gl.grabFramebuffer()
    bg = (24, 24, 28)
    px = [img.pixelColor(x, y) for x in range(0, 400, 10) for y in range(0, 300, 10)]
    drawn = sum(abs(c.red() - bg[0]) + abs(c.green() - bg[1]) + abs(c.blue() - bg[2]) > 30 for c in px)
    assert drawn > 0.3 * len(px)  # the scene fills a large part of the view
    v.close()


def test_viewer_plays_a_splat_video(window, qapp, tmp_path):
    from helpers import FPS, FRAMES, make_video

    w = window
    video = make_video(tmp_path / "export" / "scene.splv")
    w.open_scene(video)
    v = w.viewer_page.viewer
    _wait(qapp, 0.6)                               # offscreen: the GPU view gives way to the CPU preview
    assert v.video is not None and v.video.reader.frames == FRAMES and v.timeline.isVisibleTo(w)
    assert "12 frames" in v.info.text() and w.viewer_page.xr_btn.isEnabled()
    v.set_playing(False)
    v.seek(0.5 / FPS)
    _wait(qapp, 0.5)
    assert v.frame == 0
    def red_x():                                   # the red square in the frame shown
        d = v.frame_data
        return d[d[:, 4] < 0.3, 0].mean()

    x0 = red_x()
    f0 = v.render_frame(160, 120)
    v.seek((FRAMES - 0.5) / FPS)
    _wait(qapp, 0.8)
    assert v.frame == FRAMES - 1
    assert red_x() - x0 > 1.5                      # moved 2 m right
    if not v.using_gl:                             # the CPU preview follows the video too
        assert not np.array_equal(v.render_frame(160, 120), f0)
    # plays at the video's speed (12 frames at 6 fps = 2 s) and loops
    v.seek(0.0)
    v.set_playing(True)
    _wait(qapp, 1.0)
    assert 3 <= v.frame <= 9
    # it reaches the end and loops (a slow machine waits for frames instead of skipping: allow time)
    import time

    seen_end, looped, t0 = False, False, time.time()
    while time.time() - t0 < 10 and not looped:
        _wait(qapp, 0.05)
        seen_end |= v.frame >= FRAMES - 2
        looped = seen_end and v.frame < 6
    assert seen_end and looped
    w.open_scene(make_scene(tmp_path / "s.ply"))             # a still scene stops the video and hides the timeline
    assert v.video is None and not v.timeline.isVisibleTo(w)
