"""Which engine makes a job: what the user asked for (plans.engines), what the machine has and what is installed.

Every engine that cannot be used is returned with its reasons, so that the window and run_report.json can explain them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from . import plans
from .backends import all_backends
from .backends.base import Backend, BackendContext, JobInput
from .hardware import HardwareReport


@dataclass
class Selection:
    backend: Backend | None
    input_kind: str
    choices: dict
    others: list[Backend] = field(default_factory=list)      # tried if the first one finds nobody in the photo
    rejected: list[dict] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)           # what the user should know about the choice

    def to_dict(self) -> dict:
        return {"backend": self.backend.id if self.backend else None, "others": [b.id for b in self.others],
                "input_kind": self.input_kind, "choices": self.choices, "rejected": self.rejected, "notes": self.notes}


def select(inp: JobInput, hw: HardwareReport | None, ctx: BackendContext, options: dict | None = None) -> Selection:
    choices = plans.clean(options or {})
    sel, ready = Selection(None, inp.kind, choices), []
    backends, wanted = {b.id: b for b in all_backends()}, plans.engines(inp.kind, choices["coverage"], choices["subject"])
    for b in (backends[i] for i in wanted):
        ok, reasons = b.can_run(inp, hw, ctx, choices)
        if ok:
            ready.append(b)
        else:
            sel.rejected.append({"backend": b.id, "name": b.display_name, "reasons": reasons})
    if ready:
        sel.backend, sel.others = ready[0], ready[1:]
        if ready[0].id != wanted[0]:
            sel.notes.append(f"The engine for people is not ready ({'; '.join(sel.rejected[0]['reasons'])}), so the photo is made with the "
                             "engine for objects, which knows little about people.")
    return sel
