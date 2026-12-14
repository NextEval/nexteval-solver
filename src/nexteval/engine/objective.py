"""The sole holder of the user objective.

:class:`ObjectiveInvoker` owns ``fun`` and does nothing else: it performs one
raw call per :meth:`call`. Budget accounting, ledger appends, caching, and
trace emission live in :class:`~nexteval.engine.transaction.
EvaluationTransaction`, which is the only caller of this class.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np


class ObjectiveInvoker:
    """Holds ``fun`` privately; never handed to tools, policies, or models."""

    def __init__(self, fun: Callable[..., float], args: tuple[Any, ...], dimension: int) -> None:
        self._fun = fun
        self._args = args
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    def call(self, x: np.ndarray) -> Any:
        """Perform exactly one raw objective call. No accounting here."""

        return self._fun(x.copy(), *self._args)
