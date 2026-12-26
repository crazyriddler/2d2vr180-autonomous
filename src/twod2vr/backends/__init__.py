"""The engines of 2D2VR 3.0: front (anything), person (180° and 360°), object (360°, photos)."""

from __future__ import annotations

from .base import Backend
from .front import FrontBackend
from .object import ObjectBackend
from .person import PersonBackend


def all_backends() -> list[Backend]:
    return [FrontBackend(), PersonBackend(), ObjectBackend()]


def get_backend(backend_id: str) -> Backend:
    for b in all_backends():
        if b.id == backend_id:
            return b
    raise KeyError(f"unknown backend '{backend_id}'")
