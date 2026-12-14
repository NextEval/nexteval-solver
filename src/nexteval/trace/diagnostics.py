"""Non-evidential diagnostic logging, strictly separate from the trace.

There are two different things a run can write, and conflating them is a
scientific hazard rather than a style question:

**Evidence** — ``manifest.json``, ``events.jsonl``, ``summary.json``, written
by :mod:`nexteval.trace.writer` under a :class:`~nexteval.trace.config.
TraceConfig` tier. These files are hashed, pinned, and compared across configurations.
Changing what they contain changes the experiment.

**Diagnostics** — human-readable lines about what the process is doing, for
someone debugging a run. Useful, and irrelevant to any result.

Before this module the only knob was the trace tier, so turning up
diagnostics also changed the recorded evidence. That is the wrong coupling
for a campaign whose artifacts are compared by hash: an engineer wanting more
visibility had to alter the very files a gate calculator reads.

``log_level`` is therefore a separate axis with a hard guarantee, asserted in
``tests/test_log_level.py``: **two runs differing only in ``log_level``
produce byte-identical ``events.jsonl`` and ``summary.json``.** Nothing here
can add, remove, reorder or edit a trace event, because nothing here is given
the writer -- the sink is a plain text stream, defaulting to stderr.

Levels are ordered: ``off`` < ``error`` < ``info`` < ``debug``. ``off`` is the
default and writes nothing at all.
"""
from __future__ import annotations

import sys
from typing import Any, Callable, TextIO

#: Ordered by increasing verbosity. A message is emitted when its own level is
#: at or below the configured level.
LOG_LEVELS: tuple[str, ...] = ("off", "error", "info", "debug")

_RANK = {name: index for index, name in enumerate(LOG_LEVELS)}


def coerce_level(value: Any) -> str:
    """Validate a level name, raising with the known set on anything else."""

    if not isinstance(value, str) or value not in _RANK:
        raise ValueError(f"Unknown log_level {value!r}; known: {LOG_LEVELS}")
    return value


class DiagnosticLog:
    """A leveled stderr writer. Holds no kernel state and no writer.

    Deliberately not the standard ``logging`` module: a solver imported as a
    library must not reconfigure a host application's logging, and a global
    logger would make "which run emitted this" ambiguous when several
    episodes share a process. This object is per-episode and explicit.
    """

    __slots__ = ("_rank", "_stream", "_prefix")

    def __init__(
        self,
        level: str = "off",
        *,
        stream: TextIO | None = None,
        prefix: str = "nexteval",
    ) -> None:
        self._rank = _RANK[coerce_level(level)]
        self._stream = stream
        self._prefix = prefix

    @property
    def level(self) -> str:
        return LOG_LEVELS[self._rank]

    @property
    def enabled(self) -> bool:
        return self._rank > 0

    def _emit(self, rank: int, message: str, **fields: Any) -> None:
        if rank > self._rank:
            return
        stream = self._stream if self._stream is not None else sys.stderr
        detail = " ".join(f"{key}={value!r}" for key, value in fields.items())
        line = f"[{self._prefix}:{LOG_LEVELS[rank]}] {message}"
        if detail:
            line = f"{line} {detail}"
        print(line, file=stream, flush=True)

    def error(self, message: str, **fields: Any) -> None:
        self._emit(1, message, **fields)

    def info(self, message: str, **fields: Any) -> None:
        self._emit(2, message, **fields)

    def debug(self, message: str, **fields: Any) -> None:
        self._emit(3, message, **fields)

    def lazy_debug(self, build: Callable[[], tuple[str, dict[str, Any]]]) -> None:
        """Build an expensive debug message only when it would be emitted.

        A diagnostic must never cost anything when switched off -- otherwise
        ``log_level`` has a performance signature, which is a subtler form of
        the coupling this module exists to remove.
        """

        if self._rank < 3:
            return
        message, fields = build()
        self._emit(3, message, **fields)


#: Shared no-op instance for call sites that have no configured log.
NULL_LOG = DiagnosticLog("off")
