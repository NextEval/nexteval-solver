"""Which tool preconditions currently hold, derived from kernel diagnostics.

Owned by the engine and imported by both surfaces. It lives here rather than
in ``episode.py`` because ``episode`` already imports solver internals, so
``solver`` importing back from it would be a runtime cycle.

The distinction this module exists to preserve
----------------------------------------------
``local_model`` reports two different things and they are easy to confuse:

``supported_classes``
    a SAMPLE-COUNT gate -- enough points exist in principle to fit this class.
per-class ``usable``
    the class can actually be fitted NOW: full rank, acceptable conditioning.

They diverge exactly when it matters. On a collinear sample of nine points:

    supported_classes  ['linear', 'diagonal_quadratic', 'quadratic']
    linear             usable=False rank=2
    diagonal_quadratic usable=False rank=3
    quadratic          usable=False rank=3

and ``direction_step(reference='model_descent')`` is refused with "No usable
local model". A readiness signal built on ``supported_classes`` would report
``model_ready: true`` there -- a false positive that tells the agent to
attempt an action the kernel will reject.

``model_ready`` therefore follows the per-class ``usable`` flags, which is what
``model_step`` and ``model_descent`` actually check. The sample-count gate is
kept under its own name so the two can never be conflated again.
"""
from __future__ import annotations

from typing import Any, Mapping

from nexteval.numerics.model import MODEL_CLASSES
from nexteval.tools.catalog_tools.direct import last_successful_step

__all__ = ["READINESS_FIELDS", "readiness_of"]

READINESS_FIELDS = (
    "model_ready",
    "usable_model_classes",
    "supported_model_classes",
    "points_available",
    "improving_step_seen",
)

#: The canonical list, imported rather than restated: a readiness surface
#: that froze its own copy would silently ignore a model class added later,
#: which is the drift this module exists to prevent.
_MODEL_CLASSES = MODEL_CLASSES


def _usable_classes(local_model: Mapping[str, Any]) -> list[str]:
    """Classes the kernel would actually fit right now."""

    usable = []
    for name in _MODEL_CLASSES:
        report = local_model.get(name)
        if isinstance(report, Mapping) and report.get("usable") is True:
            usable.append(name)
    return usable


def readiness_of(snapshot) -> dict[str, Any]:
    """Harness state only: no objective identity, formula, optimum or value.

    ``get_state`` already returns ``x_best`` and ``f_best``, so counts and
    booleans about solver state are strictly less revealing than what it
    exposes today.

    Deliberately absent is a ``usable_references`` list. Mapping each
    ``reference`` value to its precondition here would be a second
    implementation of the tools' own checks, free to drift from them; the
    fields below are the terms those preconditions are written in.
    """

    local_model = dict(snapshot.diagnostics.get("local_model") or {})
    usable = _usable_classes(local_model)
    supported = [str(name) for name in (local_model.get("supported_classes") or ())]

    # No defensive wrapper: last_successful_step reads the ledger and
    # allocates. A failure there is a real bug and must surface, not be
    # rendered as "no improving step seen" -- which would be a false negative
    # of exactly the kind this module was fixed to remove.
    last_step = last_successful_step(snapshot)

    return {
        # From the per-class `usable` flags, NOT the sample-count gate.
        "model_ready": bool(usable),
        "usable_model_classes": usable,
        # The sample-count gate, named as such. A class can be supported and
        # still unusable on a rank-deficient sample.
        "supported_model_classes": supported,
        "points_available": int(local_model.get("sample_count") or 0),
        "improving_step_seen": last_step is not None,
    }
