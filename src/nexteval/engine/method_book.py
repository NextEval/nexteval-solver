"""Kernel-owned continuation state of the method families.

A campaign (``engine/methods``) runs for a bounded number of evaluations and
then returns control to the agent. What it learned about the scale of the
problem -- its trust-region radius and resolution, the curvature it
accumulated, the per-coordinate step sizes a coordinate search earned --
would otherwise be lost between campaigns. The book keeps that state, per
family, so a later campaign can *resume* it, and it is exposed read-only to
the agent through the ``situation`` observation so the choice to resume or
reset is an informed one.

Ownership: written only by kernel method code at campaign boundaries; never
by a tool annotation, never by an agent argument.

Beside each public entry the book can hold one PRIVATE continuation per
family (``put_private``/``get_private``): the numerical state and random
stream an exact pause/resume needs. It is kernel-internal, typed by the
method that wrote it, and never part of ``get`` or ``view``. It carries no objective
identity: radii, an eval-id list, a Hessian estimate and step sizes are all
derived from the ledger the agent already sees.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from nexteval.serialization import jsonable_copy

FAMILIES: tuple[str, ...] = ("trust_region", "line_search", "poll", "coordinate", "newton",
                             "global_surrogate", "analysis")


class MethodBook:
    def __init__(self) -> None:
        self._entries: dict[str, dict[str, Any]] = {}
        self._private: dict[str, Any] = {}
        self._campaigns = 0

    def get(self, family: str) -> dict[str, Any] | None:
        entry = self._entries.get(family)
        return None if entry is None else dict(entry)

    def forget(self, family: str) -> None:
        """Drop a family's saved state; a no-op when there is none.

        Used when the environment has invalidated what that state
        describes — a resolution restart abandons the radius, resolution
        and interpolation set the entry was written from, and resuming
        them would put the next campaign back where the restart left.
        """

        if family not in FAMILIES:
            raise ValueError(f"unknown method family {family!r}; known: {FAMILIES}")
        self._entries.pop(family, None)
        self._private.pop(family, None)

    def put(self, family: str, entry: dict[str, Any]) -> None:
        if family not in FAMILIES:
            raise ValueError(f"unknown method family {family!r}; known: {FAMILIES}")
        self._entries[family] = dict(entry)
        # A private continuation describes the campaign that wrote the
        # previous entry; the writer saves a new one after this call.
        self._private.pop(family, None)

    def get_private(self, family: str) -> Any:
        """The family's private continuation, or None. Kernel-internal."""

        return self._private.get(family)

    def put_private(self, family: str, state: Any) -> None:
        """Save (or, with None, drop) the family's private continuation.

        Never shown to the agent: ``get`` and ``view`` do not include it.
        """

        if family not in FAMILIES:
            raise ValueError(f"unknown method family {family!r}; known: {FAMILIES}")
        if state is None:
            self._private.pop(family, None)
        else:
            self._private[family] = state

    def next_campaign_id(self) -> int:
        self._campaigns += 1
        return self._campaigns

    @property
    def campaigns(self) -> int:
        return self._campaigns

    def view(self, *, payload_vector_limit: int = 12) -> dict[str, Any]:
        """JSON-safe, bounded, read-only picture for snapshots and the agent."""

        out: dict[str, Any] = {}
        for family, entry in self._entries.items():
            item: dict[str, Any] = {}
            for key, value in entry.items():
                if isinstance(value, np.ndarray):
                    if value.ndim == 2:
                        # A Hessian is reported by its spectrum, never dumped.
                        if value.shape[0] == value.shape[1] and value.size:
                            try:
                                eigenvalues = np.linalg.eigvalsh(0.5 * value + 0.5 * value.T)
                                if not np.all(np.isfinite(eigenvalues)):
                                    raise np.linalg.LinAlgError("nonfinite method spectrum")
                                item[key + "_eigenvalues"] = {
                                    "min": float(eigenvalues[0]), "max": float(eigenvalues[-1]),
                                }
                            except np.linalg.LinAlgError:
                                item[key + "_eigenvalues"] = {
                                    "available": False, "reason": "spectrum is numerically unavailable",
                                }
                        continue
                    if value.size <= payload_vector_limit:
                        item[key] = [float(v) for v in value]
                    continue
                item[key] = jsonable_copy(value)
            out[family] = item
        return out
