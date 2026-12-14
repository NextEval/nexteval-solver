"""Coercion must behave identically on both action surfaces, and stay lossless.

Two gaps this closes.

The gateway coercion tests exercised the GENERIC surface only
(`execute_action(tool=..., parameters={...})`). The `per_tool` surface lifts
the parameters to the top level of `act_<tool>` and reconstructs the same call,
so the repair path is shared by construction -- but "by construction" is what a
test is for, and a future change to either dispatch branch could silently diverge.

And the lossless boundary was tested case by case rather than as a boundary. A
repair that smuggled an out-of-range value, a NaN, a rounded float or an
unknown field past validation would be worse than no repair at all, because the
call would execute and the run would look clean.

Both surfaces converge on `DFOTaskEnvironment._execute_action`; the parity
tests assert that observationally rather than by reading the dispatch.
"""
from __future__ import annotations

import glob
from pathlib import Path
import json
import tempfile
import unittest

import numpy as np

from nexteval import NativeToolRunner, minimize
from nexteval.agent.contracts import ModelResponse, ModelToolCall, TokenUsage

SURFACES = ("generic", "per_tool")

#: (label, poll_set parameters, should the call be ACCEPTED after repair)
CASES = (
    ("numeric strings", {"basis": "coordinate", "count": "3", "length": "1.0"}, True),
    ("integral float to integer", {"basis": "coordinate", "count": 3.0,
                                   "length": 1.0}, True),
    ("out of range after coercion", {"basis": "coordinate", "count": "99",
                                     "length": "1.0"}, False),
    ("NaN string", {"basis": "coordinate", "count": "3", "length": "nan"}, False),
    ("Inf string", {"basis": "coordinate", "count": "3", "length": "inf"}, False),
    ("non-integral float", {"basis": "coordinate", "count": 2.5, "length": 1.0}, False),
    ("unknown field", {"basis": "coordinate", "count": "3", "bogus": 1}, False),
    ("ambiguous two-key wrapper", {"basis": "coordinate",
                                   "count": {"a": 1, "b": 2}}, False),
)


class _Replay:
    """Emits one fixed action, shaped for whichever surface is under test."""

    def __init__(self, parameters, surface):
        self._parameters = parameters
        self._surface = surface
        self._n = 0

    def complete(self, request):
        self._n += 1
        if self._surface == "per_tool":
            name, arguments = "act_poll_set", dict(self._parameters)
        else:
            name, arguments = "execute_action", {
                "tool": "poll_set", "parameters": dict(self._parameters)}
        return ModelResponse(
            text="",
            tool_calls=(ModelToolCall(id=f"c{self._n}", name=name,
                                      arguments=arguments),),
            truncated=False, usage=TokenUsage(prompt=5, completion=5),
            provider_meta={"stop_reason": "tool_use"})

    def describe(self):
        return {"provider": "replay", "model": "m", "temperature": 0.0}


def _episode(parameters, surface, coercion, maxfev=6):
    with tempfile.TemporaryDirectory() as directory:
        result = minimize(
            lambda x: float(np.asarray(x) @ np.asarray(x)),
            np.array([1.0, -2.0]),
            runner=NativeToolRunner(max_tokens=256),
            model=_Replay(parameters, surface), toolset="nexteval.toolset/1",
            options={"maxfev": maxfev, "seed": 1, "model_call_limit": 8,
                     "param_coercion": coercion,
                     "task_action_surface": surface,
                     "trace": "debug", "run_dir": directory})
        summary = json.loads(
            Path(glob.glob(directory + "/**/summary.json",
                          recursive=True)[0]).read_text())
    return result, summary


class SurfaceParityTests(unittest.TestCase):
    """The same argument shape must get the same verdict on either surface."""

    def test_every_case_agrees_across_surfaces(self):
        for label, parameters, _accept in CASES:
            with self.subTest(case=label):
                generic, _ = _episode(parameters, "generic", "lossless")
                per_tool, _ = _episode(parameters, "per_tool", "lossless")
                self.assertEqual(
                    generic.invalid_action_count == 0,
                    per_tool.invalid_action_count == 0,
                    f"{label}: surfaces disagreed")

    def test_repairs_are_counted_on_both_surfaces(self):
        for surface in SURFACES:
            with self.subTest(surface=surface):
                _result, summary = _episode(
                    {"basis": "coordinate", "count": "3", "length": "1.0"},
                    surface, "lossless")
                self.assertGreater(summary["raw_schema_issue_count"], 0)

    def test_strict_rejects_on_both_surfaces(self):
        for surface in SURFACES:
            with self.subTest(surface=surface):
                result, _ = _episode(
                    {"basis": "coordinate", "count": "3", "length": "1.0"},
                    surface, "strict")
                self.assertGreater(result.invalid_action_count, 0)
                self.assertEqual(result.nfev, 1)

    def test_the_surface_is_recorded_so_a_run_is_attributable(self):
        for surface in SURFACES:
            with self.subTest(surface=surface):
                _result, summary = _episode(
                    {"basis": "coordinate", "count": 3, "length": 1.0},
                    surface, "lossless")
                self.assertEqual(summary["action_surface"], surface)
                self.assertEqual(summary["param_coercion"], "lossless")


class LosslessBoundaryTests(unittest.TestCase):
    """Repair may fix PACKAGING. It may never change meaning."""

    def test_repairable_shapes_execute(self):
        for label, parameters, accept in CASES:
            if not accept:
                continue
            for surface in SURFACES:
                with self.subTest(case=label, surface=surface):
                    result, _ = _episode(parameters, surface, "lossless")
                    self.assertEqual(result.invalid_action_count, 0)
                    self.assertGreater(result.nfev, 1)

    def test_unsafe_shapes_are_still_rejected_under_lossless(self):
        """Out-of-range, NaN/Inf, rounding, unknown fields, ambiguity."""

        for label, parameters, accept in CASES:
            if accept:
                continue
            for surface in SURFACES:
                with self.subTest(case=label, surface=surface):
                    result, _ = _episode(parameters, surface, "lossless")
                    self.assertGreater(
                        result.invalid_action_count, 0,
                        f"{label} was accepted; repair changed meaning")

    def test_a_rejected_repair_costs_no_evaluations(self):
        result, _ = _episode(
            {"basis": "coordinate", "count": "99", "length": "1.0"},
            "generic", "lossless")
        self.assertEqual(result.nfev, 1, "an invalid action spent budget")

    def test_range_validation_still_runs_after_a_type_repair(self):
        """The repair fixes the TYPE; the schema still owns the range.

        `count="99"` coerces cleanly to the integer 99 and must then fail the
        maximum. A coercion that returned early on success would smuggle it
        through.
        """

        result, summary = _episode(
            {"basis": "coordinate", "count": "99", "length": "1.0"},
            "generic", "lossless")
        self.assertGreater(result.invalid_action_count, 0)
        self.assertGreater(summary["raw_schema_issue_count"], 0)


# --------------------------------------------------------------- ingress
NUMERIC_STRING_TEXT = (
    '{"tool": "poll_set", "parameters": '
    '{"basis": "coordinate", "count": "3", "length": "1.0"}}')
NUMERIC_STRING_SESSION = (
    '{"action": {"tool": "poll_set", "parameters": '
    '{"basis": "coordinate", "count": "3", "length": "1.0"}}}')


class _TextModel:
    """A model that always returns the same reply, with usable accounting.

    `usage` must be a real TokenUsage: a stub passing None raises
    AttributeError deep in the policy, which looks exactly like a schema
    rejection in the counters, so the stub is written to fail loudly instead.
    """

    def __init__(self, text):
        self._text = text

    def complete(self, request):
        return ModelResponse(text=self._text, tool_calls=[], truncated=False,
                             usage=TokenUsage(prompt=50, completion=20))

    def describe(self):
        return {"provider": "text", "model": "m", "temperature": 0.0}


NATIVE_BAD = {"tool": "poll_set",
              "parameters": {"basis": "coordinate", "count": "3",
                             "length": "1.0"}}
NATIVE_GOOD = {"tool": "poll_set",
               "parameters": {"basis": "coordinate", "count": 3, "length": 1.0}}


def _native_model(sequence):
    class Native:
        def __init__(self):
            self.n = 0

        def complete(self, request):
            args = sequence[min(self.n, len(sequence) - 1)]
            self.n += 1
            return ModelResponse(
                text="",
                tool_calls=(ModelToolCall(id=f"c{self.n}", name="submit_action",
                                          arguments=dict(args)),),
                truncated=False, usage=TokenUsage(prompt=50, completion=20))

        def describe(self):
            return {"provider": "native", "model": "m", "temperature": 0.0}

    return Native()


#: Round 1 of every corrective test. An UNKNOWN FIELD is unrepairable by
#: design -- coercion is lossless and never drops what it cannot explain -- so
#: the first attempt genuinely fails schema validation and `repair_once` runs.
#: A numeric string would be repaired by the FIRST parser, so the corrective
#: turn would never be reached and the notes it produces would go unchecked.
UNREPAIRABLE = {"basis": "coordinate", "bogus": 1}

#: Already valid. Round 3 onward, so the clearing assertion below sees a
#: decision that genuinely produced no notes rather than one that alternated
#: back into a repair.
CLEAN = {"basis": "coordinate", "count": 3, "length": 1.0}

#: The repair reply. Valid ONLY after coercion, so a passing assertion proves
#: the corrective turn both repaired and RECORDED; a reply that were already
#: valid would pass whether or not the notes survived.
REPAIRABLE = {"basis": "coordinate", "count": "3", "length": "1.0"}

_LLM = '{{"tool": "poll_set", "parameters": {0}}}'
_SESSION = '{{"action": {{"tool": "poll_set", "parameters": {0}}}}}'


if __name__ == "__main__":
    unittest.main()
