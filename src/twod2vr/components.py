"""What can be installed: the two engines and the AI models, what each is for, and one call to install it."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .backends.base import BackendContext

FRONT, PEOPLE, OBJECTS = "Front", "180° and 360° of people", "360° of objects and animals"


@dataclass(frozen=True)
class Component:
    id: str
    name: str
    kind: str                 # "runtime" | "model"
    target: str               # runtime id or model id
    used_by: tuple[str, ...]  # FRONT, PEOPLE, OBJECTS
    feature: str
    requires: tuple[str, ...] = ()
    optional_for: tuple[str, ...] = ()      # these work without it, only not as well


COMPONENTS: list[Component] = [
    Component("engine-photo", "Main engine", "runtime", "photo-cu128", (FRONT, PEOPLE, OBJECTS),
              "PyTorch and CUDA, installed privately for 2D2VR: everything runs on it."),
    Component("engine-render", "Splat trainer", "runtime", "render-cu124", (FRONT, PEOPLE, OBJECTS),
              "gsplat, ready-built for CUDA. It learns the splats of a person from the views around them; for the rest, it corrects "
              "the splats until they match the photo.", optional_for=(FRONT, OBJECTS)),
    Component("model-moge3", "MoGe-3 Large — how far everything is", "model", "moge-3-vitl", (FRONT, PEOPLE, OBJECTS),
              "Measures photos and videos in metres, with the lens they were taken with (Microsoft).", ("engine-photo",)),
    Component("model-moge3-giant", "MoGe-3 Giant — the same, more accurate, for photos", "model", "moge-3-vitg", (FRONT, PEOPLE, OBJECTS),
              "A network four times bigger, used for photos in Standard and Maximum quality.", ("engine-photo",),
              optional_for=(FRONT, PEOPLE, OBJECTS)),
    Component("model-infinisplat", "InfiniSplat — relief, edges and splats at any density", "model", "infinisplat", (FRONT, PEOPLE, OBJECTS),
              "Turns what the camera saw into splats (Zhejiang University). Front needs it; the other two only to keep the scene around "
              "the subject.", ("engine-photo", "model-moge3"), optional_for=(PEOPLE, OBJECTS)),
    Component("model-sapiens-seg", "Sapiens2 body parts — where the people are", "model", "sapiens2-seg-0.4b", (FRONT, PEOPLE),
              "Finds the people, so that what is made for people is used only on them (Meta).", ("engine-photo",), optional_for=(FRONT,)),
    Component("model-sapiens-pointmap", "Sapiens2 3D shape — faces, folds and hands with their own relief", "model", "sapiens2-pointmap-1b",
              (FRONT, PEOPLE), "The shape of people from a network trained only on them (Meta). Without it they come out flatter.",
              ("engine-photo", "model-sapiens-seg"), optional_for=(FRONT, PEOPLE)),
    Component("model-birefnet", "BiRefNet — cuts out people, animals and things", "model", "birefnet", (PEOPLE, OBJECTS),
              "Fine outlines, hair included, of what was filmed and of every view that is drawn.", ("engine-photo",)),
    Component("model-body", "SAM 3D Body — skeleton and skin of the person", "model", "sam-3d-body", (PEOPLE,),
              "Measures the person's body in every frame: it is what the views and the splats are placed on (Meta).", ("engine-photo",)),
    Component("model-views", "4DAnyone — the person seen from all around at the same time", "model", "4danyone", (PEOPLE,),
              "Draws what cameras around the person would have seen, all together and from known places, so that they agree with each "
              "other (Ant Research).", ("engine-photo", "engine-render", "model-moge3", "model-sapiens-seg", "model-birefnet", "model-body")),
    Component("model-object", "Idol — a whole object or animal from one photo", "model", "idol", (OBJECTS,),
              "Imagines all the sides of the main thing in a photo (SperidLabs).", ("engine-photo", "model-moge3", "model-birefnet")),
]


def get_component(cid: str) -> Component:
    for c in COMPONENTS:
        if c.id == cid:
            return c
    raise KeyError(cid)


def for_targets(targets: list[str]) -> list[Component]:
    """The components that install these runtimes and models."""
    return [c for c in COMPONENTS if c.target in targets]


def component_status(ctx: BackendContext, c: Component) -> dict:
    if c.kind == "runtime":
        st = ctx.runtimes.status(c.target)
        return {"installed": st["installed"], "update": st.get("update", False), "size_gb": st.get("approx_size_gb"), "license": "various (see notices)",
                "license_url": "", "commercial_use": None, "detail": st.get("manifest_status", "")}
    st = ctx.models.status(c.target)
    size = st["size_bytes"] / 1e9 if st["size_bytes"] else None
    return {"installed": st["installed"], "update": False, "size_gb": size, "license": st["license"], "license_url": st["license_url"],
            "commercial_use": st["commercial_use"], "detail": st.get("notes", "")}


def to_install(ctx: BackendContext, selected: list[str]) -> list[Component]:
    """What is not installed yet of these components and of what they require, in the order to install it."""
    return [c for c in install_order(selected) if not component_status(ctx, c)["installed"]]


def size_gb(ctx: BackendContext, components: list[Component]) -> float:
    return sum(component_status(ctx, c)["size_gb"] or 0 for c in components)


def install_order(selected: list[str]) -> list[Component]:
    """Dependencies first, each component once."""
    out: list[Component] = []

    def add(cid: str) -> None:
        c = get_component(cid)
        for d in c.requires:
            add(d)
        if c not in out:
            out.append(c)

    for cid in selected:
        add(cid)
    return out


def install_component(ctx: BackendContext, c: Component, progress: Callable[[float | None, str], None],
                      cancel: Callable[[], bool], hf_token: str | None = None) -> None:
    """Install one component. Model licences must already be accepted by the caller (UI)."""
    if c.kind == "runtime":
        ctx.runtimes.install(c.target, lambda line: progress(None, line), cancel)
        return

    def prog(done: int, total: int | None) -> None:
        progress(done / total if total else None, f"{done / 1e9:.2f} GB" + (f" of {total / 1e9:.2f} GB" if total else ""))

    ctx.models.download(c.target, progress=prog, cancel=cancel, hf_token=hf_token or None)


def remove_component(ctx: BackendContext, c: Component) -> None:
    if c.kind == "runtime":
        ctx.runtimes.remove(c.target)
    else:
        ctx.models.delete(c.target)
