"""Rendering and recording frame sinks."""

from mpm.rendering.base import FrameSink
from mpm.rendering.null import NullSink
from mpm.rendering.rerun import RerunSink

__all__ = [
    "FrameSink",
    "NullSink",
    "RerunSink",
]
