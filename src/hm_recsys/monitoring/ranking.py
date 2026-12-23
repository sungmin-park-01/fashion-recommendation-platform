import os
import resource
import signal
import sys
from threading import Event, Thread
from time import monotonic
from types import FrameType, TracebackType

import psutil  # type: ignore[import-untyped]


class ResourceMonitor:
    """Measure process RSS and system swap while native operations run."""

    def __init__(self, hard_limit_gb: float = 12) -> None:
        self.stop_bytes = int((hard_limit_gb - 0.5) * 1_000_000_000)
        self.process = psutil.Process()
        self.started = monotonic()
        self.before = self.after = int(psutil.swap_memory().used)
        self.max_growth = self.peak = 0
        self.high_since: float | None = None
        self.stop = Event()
        self.failure = ""
        self.thread = Thread(target=self._watch, daemon=True)

    def _sample(self) -> None:
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.after = int(psutil.swap_memory().used)
        growth = self.after - self.before
        self.max_growth = max(self.max_growth, growth)
        if growth < 2_000_000_000:
            self.high_since = None
        elif self.high_since is None:
            self.high_since = monotonic()
        if self.peak >= self.stop_bytes:
            raise MemoryError(f"Process RSS reached the {self.stop_bytes}-byte stop threshold.")
        if self.high_since is not None and monotonic() - self.high_since >= 5:
            raise MemoryError("System swap grew by at least 2 GB for five seconds.")

    def _watch(self) -> None:
        while not self.stop.wait(0.25):
            try:
                self._sample()
            except Exception as exc:
                self.failure = str(exc) or type(exc).__name__
                os.kill(os.getpid(), signal.SIGUSR1)
                return

    def _interrupt(self, signum: int, frame: FrameType | None) -> None:
        raise RuntimeError(self.failure)

    def __enter__(self) -> "ResourceMonitor":
        self._sample()
        self.previous = signal.signal(signal.SIGUSR1, self._interrupt)
        self.thread.start()
        return self

    def __exit__(
        self, kind: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        self.stop.set()
        self.thread.join()
        signal.signal(signal.SIGUSR1, self.previous)
        self._sample()

    def stats(self) -> dict[str, float]:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return dict(
            peak_rss_bytes=max(self.peak, peak if sys.platform == "darwin" else peak * 1024),
            system_swap_before_bytes=self.before,
            system_swap_after_bytes=self.after,
            system_swap_change_bytes=self.after - self.before,
            max_system_swap_increase_bytes=self.max_growth,
            elapsed_seconds=monotonic() - self.started,
        )
