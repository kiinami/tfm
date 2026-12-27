"""Rich progress bar display and frame-render cadence tracking."""

from __future__ import annotations

from typing import TYPE_CHECKING, Self

from rich.progress import (
    BarColumn,
    Progress,
    ProgressColumn,
    Task,
    TaskID,
    TextColumn,
    TimeRemainingColumn,
)
from rich.text import Text

if TYPE_CHECKING:
    from types import TracebackType


class SimTimeColumn(ProgressColumn):
    """Display simulated time completed out of total simulation duration."""

    def render(self, task: Task) -> Text:
        """Render the simulated time progress text for a Rich task."""
        total = task.total or 0.0
        return Text(
            f"{task.completed:.3f}s / {total:.3f}s",
            style="progress.download",
        )


def _format_duration(seconds: float) -> str:
    if seconds < 60.0:
        return f"{seconds:.2f} s"
    if seconds < 3600.0:
        return f"{seconds / 60.0:.2f} min"
    return f"{seconds / 3600.0:.2f} h"


class RealtimeSpeedColumn(ProgressColumn):
    """Display wall-clock compute time per simulated second."""

    def render(self, task: Task) -> Text:
        """Render the compute-to-simulated-time ratio for a Rich task."""
        elapsed = task.elapsed
        sim_time = task.completed
        if not elapsed or sim_time <= 0.0:
            return Text("-- compute/s sim", style="progress.data.speed")
        return Text(
            f"{_format_duration(elapsed / sim_time)} compute/s sim",
            style="progress.data.speed",
        )


class MPMProgress:
    """Context manager tracking simulation progress and frame render cadence."""

    def __init__(
        self,
        duration: float,
        fps: int = 120,
        *,
        render_steps: bool = False,
        description: str = "Simulating...",
    ) -> None:
        """Initialize the simulation progress tracker."""
        self.duration = duration
        self.fps = fps
        self.render_steps = render_steps
        self.description = description
        self.should_render = False

        self._frame_duration = 1.0 / fps
        self._next_frame_time = 0.0

        self._progress = Progress(
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            SimTimeColumn(),
            "•",
            RealtimeSpeedColumn(),
            "•",
            TimeRemainingColumn(),
        )
        self._task: TaskID | None = None

    def __enter__(self) -> Self:
        """Enter the Rich progress bar context and register the task."""
        self._progress.__enter__()
        self._task = self._progress.add_task(
            description=self.description,
            total=self.duration,
        )
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool | None:
        """Exit the Rich progress bar context."""
        return self._progress.__exit__(exc_type, exc_val, exc_tb)

    def set_t(self, t: float) -> None:
        """Advance simulated time to ``t`` and update ``should_render``."""
        if self.render_steps or t >= self._next_frame_time:
            self.should_render = True
            self._next_frame_time += self._frame_duration
        else:
            self.should_render = False
        if self._task is not None:
            self._progress.update(self._task, completed=t)
