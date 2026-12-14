"""JSON-safe conversion at trusted output boundaries.

Everything the environment hands to an agent or writes to a trace must be
plain JSON: nested ``MappingProxyType``/``Mapping`` become dicts, tuples
and numpy arrays become lists, numpy scalars become Python scalars, and
non-finite floats become the explicit strings ``"NaN"``/``"Infinity"``/
``"-Infinity"`` (never a bare ``nan`` that json.dumps would emit as
invalid JSON). In ``strict`` mode any other object raises ``TypeError`` —
an unserializable object at a trusted boundary is a bug to surface as a
structured error, never something to paper over: silent reprs from
``json.dumps(default=str)`` forced the agent to parse Python text (the
observed ``mappingproxy({...})`` strings in diagnostic payloads) and are
banned at these boundaries.
"""
from __future__ import annotations

from typing import Any, Mapping

import numpy as np

_PLAIN = (str, int, bool, type(None))


def jsonable_copy(value: Any) -> Any:
    """Deep JSON-shaped copy: arrays/tuples become lists, mappings become
    dicts, numpy scalars become Python scalars, non-finite floats become
    None. (Kernel/agent-contract convention; the agent-facing gateway and
    the trace use :func:`jsonable`, whose non-finite convention is the
    explicit string form.)"""

    if isinstance(value, np.ndarray):
        return [jsonable_copy(item) for item in value.tolist()]
    if isinstance(value, Mapping):
        return {str(key): jsonable_copy(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable_copy(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        item = float(value)
        return item if np.isfinite(item) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def jsonable(value: Any, *, strict: bool = False) -> Any:
    if isinstance(value, np.ndarray):
        return [jsonable(item, strict=strict) for item in value.tolist()]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, (np.floating, float)):
        item = float(value)
        if np.isfinite(item):
            return item
        if np.isnan(item):
            return "NaN"
        return "Infinity" if item > 0 else "-Infinity"
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, _PLAIN):
        return value
    if isinstance(value, Mapping):
        return {
            str(key): jsonable(item, strict=strict)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        return [jsonable(item, strict=strict) for item in value]
    if strict:
        raise TypeError(
            f"unserializable {type(value).__name__} at a trusted JSON boundary"
        )
    return value
