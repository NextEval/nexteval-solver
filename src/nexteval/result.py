from __future__ import annotations

from typing import Any


class DFOResult(dict[str, Any]):
    """Dict-like optimization result with attribute access.

    The standard fields follow ``scipy.optimize.OptimizeResult`` without making
    SciPy a core dependency.
    """

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def __delattr__(self, name: str) -> None:
        try:
            del self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc
