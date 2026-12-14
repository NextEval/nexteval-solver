"""Schema usability of the task-agent action surface.

Typical provider failures on this surface are schema-type failures (6 array: single-key object
wrappers like ``{"direction": {"item": ["1", "0"]}}``; 6 integer and 6
number: scalars emitted as JSON strings like ``{"h": "1.0", "index": "0"}``)
and preconditions invisible at decision time; errors without repair
information make a model loop. These tests pin:

- explicit, RECORDED normalization of unambiguous provider emissions before
  validation (``param_coercion="lossless"`` by default, with ``"strict"``
  available to disable repairs; either way every raw contract failure is
  counted in ``raw_schema_issue_count``, which the reliability gate is scored on);
- structured rejections carrying the exact schema, a valid example, and the
  tool's preconditions;
- the ``per_tool`` action surface: one provider-native tool per proposal
  strategy whose input schema IS the generated catalog schema
  (``task_action_surface``), executing through the identical validation and
  transaction path;
- non-finite numeric arguments (including string "nan"/"inf") can never
  pass validation or slip through bounds checks;
- at most one state-changing sampling action per declared model turn.
"""
from __future__ import annotations

import json
import pathlib
import unittest

import numpy as np

from nexteval import minimize
from nexteval.agent.action_schema import normalize_parameters, validate_parameters
from nexteval.agent.task_tools import (
    EXECUTE_ACTION,
    action_tool_name,
    action_tool_specs,
    proposal_id_for,
)
from nexteval.options import SolverOptions
from nexteval.tools import resolve_toolset


def _events(result) -> list[dict]:
    path = pathlib.Path(result.trace_path) / "events.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class _RecordingRunner:
    def __init__(self, calls) -> None:
        self._calls = list(calls)
        self.results: list[dict] = []
        self.task: dict = {}

    def describe(self) -> dict:
        return {"harness_id": "recording", "harness_version": "1"}

    def run(self, task, gateway) -> dict:
        self.task = dict(task)
        for name, arguments in self._calls:
            self.results.append(gateway.call(name, arguments))
        return {"calls_made": len(self.results)}


def _minimize(runner, maxfev=10, **options):
    def fun(x):
        return float(np.asarray(x) @ np.asarray(x))

    return minimize(
        fun,
        np.array([1.0, -2.0]),
        runner=runner,
        toolset="nexteval.toolset/1",
        options={"maxfev": maxfev, "seed": 5, "trace": "debug", **options},
    )


class NormalizeParametersTests(unittest.TestCase):
    """Provider emissions of the kinds seen in practice."""

    def setUp(self) -> None:
        self.schemas = resolve_toolset("nexteval.toolset/1").parameter_schemas()

    def test_numeric_strings_coerce_and_validate(self) -> None:
        raw = {"h": "1.0", "index": "0", "reference": "coordinate", "stencil": "forward"}
        normalized, notes = normalize_parameters(raw, self.schemas["directional_probe"])
        self.assertEqual(normalized["h"], 1.0)
        self.assertEqual(normalized["index"], 0)
        self.assertIsInstance(normalized["index"], int)
        self.assertEqual(len(notes), 2)
        self.assertIsNone(
            validate_parameters(normalized, self.schemas["directional_probe"])
        )

    def test_single_key_object_array_unwraps(self) -> None:
        raw = {"direction": {"item": ["1", "0"]}, "reference": "custom", "stencil": "central"}
        normalized, notes = normalize_parameters(raw, self.schemas["directional_probe"])
        self.assertEqual(normalized["direction"], [1.0, 0.0])
        self.assertTrue(notes)
        self.assertIsNone(
            validate_parameters(normalized, self.schemas["directional_probe"])
        )

    def test_json_string_array_parses(self) -> None:
        raw = {"direction": "[1, 0]", "reference": "custom"}
        normalized, _ = normalize_parameters(raw, self.schemas["directional_probe"])
        self.assertEqual(normalized["direction"], [1.0, 0.0])

    def test_ambiguous_values_are_left_for_the_validator(self) -> None:
        raw = {"h": "big", "index": "1.5"}
        normalized, notes = normalize_parameters(raw, self.schemas["directional_probe"])
        self.assertEqual(normalized["h"], "big")
        self.assertEqual(normalized["index"], "1.5")
        self.assertEqual(notes, ())
        self.assertIsNotNone(
            validate_parameters(normalized, self.schemas["directional_probe"])
        )

    def test_boolean_strings_coerce(self) -> None:
        schema = {
            "type": "object",
            "properties": {"flag": {"type": "boolean"}},
            "additionalProperties": False,
        }
        normalized, notes = normalize_parameters({"flag": "true"}, schema)
        self.assertIs(normalized["flag"], True)
        self.assertTrue(notes)

    def test_untouched_parameters_round_trip(self) -> None:
        raw = {"basis": "coordinate", "count": 2, "length": 0.5}
        normalized, notes = normalize_parameters(raw, self.schemas["poll_set"])
        self.assertEqual(normalized, raw)
        self.assertEqual(notes, ())


class FinitenessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.schemas = resolve_toolset("nexteval.toolset/1").parameter_schemas()

    def test_nan_and_inf_strings_are_never_coerced(self) -> None:
        for bad in ("nan", "inf", "-inf", "Infinity"):
            normalized, notes = normalize_parameters(
                {"h": bad}, self.schemas["directional_probe"]
            )
            self.assertEqual(normalized["h"], bad)
            self.assertEqual(notes, ())

    def test_raw_nonfinite_numbers_fail_validation_before_bounds(self) -> None:
        # NaN compares False against every bound; the finiteness rejection
        # must fire even though minimum/maximum checks would pass.
        for bad in (float("nan"), float("inf"), float("-inf")):
            error = validate_parameters(
                {"h": bad}, self.schemas["directional_probe"]
            )
            self.assertIsNotNone(error)
            self.assertIn("finite", error)

    def test_nonfinite_array_items_fail_validation(self) -> None:
        error = validate_parameters(
            {"direction": [1.0, float("nan")], "reference": "custom"},
            self.schemas["directional_probe"],
        )
        self.assertIsNotNone(error)
        self.assertIn("finite", error)


class LosslessCoercionEpisodeTests(unittest.TestCase):
    def test_default_is_lossless(self) -> None:
        """The agent-facing default repairs packaging; strict validates raw arguments.

        A provider that types JSON scalars as strings can otherwise spend most
        of its model calls on invalid actions. Under strict such a
        run measures provider typing fidelity, not optimization decisions.
        """

        self.assertEqual(SolverOptions().param_coercion, "lossless")

    def test_strict_remains_available_as_the_raw_ablation(self) -> None:
        self.assertEqual(
            SolverOptions(param_coercion="strict").param_coercion,
            "strict")
        self.assertEqual(SolverOptions().task_action_surface, "generic")

    def test_stringly_typed_action_executes_and_records_coercions(self) -> None:
        runner = _RecordingRunner(
            [
                (
                    "execute_action",
                    {
                        "tool": "poll_set",
                        "parameters": {
                            "basis": "maximal_positive",
                            "count": "2",
                            "length": "0.5",
                        },
                        "purpose": "explore",
                        "rationale": "stringly typed on purpose",
                    },
                ),
            ]
        )
        result = _minimize(runner, param_coercion="lossless")
        payload = runner.results[0]
        self.assertTrue(payload["ok"], payload)
        self.assertEqual(len(payload["evaluations"]), 2)
        self.assertIn("coercions_applied", payload)
        self.assertEqual(len(payload["coercions_applied"]), 2)
        self.assertEqual(result.invalid_action_count, 0)
        # Executable after repair — but still a raw contract failure, and
        # the reliability gate counts it as one.
        self.assertEqual(result.raw_schema_issue_count, 1)
        decisions = [e for e in _events(result) if e.get("type") == "decision"]
        self.assertTrue(decisions and decisions[-1]["payload"]["coercions"])

    def test_strict_mode_rejects_the_same_call(self) -> None:
        runner = _RecordingRunner(
            [
                (
                    "execute_action",
                    {
                        "tool": "poll_set",
                        "parameters": {"count": "2"},
                    },
                ),
            ]
        )
        result = _minimize(runner, param_coercion="strict")
        payload = runner.results[0]
        self.assertFalse(payload["ok"])
        self.assertIn("must have type integer", payload["error"])
        self.assertEqual(result.invalid_action_count, 1)
        self.assertEqual(result.raw_schema_issue_count, 1)

    def test_rejection_carries_schema_example_and_preconditions(self) -> None:
        runner = _RecordingRunner(
            [
                (
                    "execute_action",
                    {"tool": "poll_set", "parameters": {"count": "many"}},
                ),
            ]
        )
        _minimize(runner)
        payload = runner.results[0]
        self.assertFalse(payload["ok"])
        self.assertEqual(payload["schema"]["properties"]["count"]["type"], "integer")
        self.assertIn("valid_example", payload)

    def test_unknown_tool_lists_known_tools(self) -> None:
        runner = _RecordingRunner(
            [("execute_action", {"tool": "model_stepp", "parameters": {}})]
        )
        _minimize(runner)
        payload = runner.results[0]
        self.assertFalse(payload["ok"])
        self.assertIn("poll_set", payload["known_tools"])

    def test_precondition_failure_is_explained(self) -> None:
        # Only x0 is evaluated: no model class can be fit yet, so the
        # proposal itself raises. The rejection must explain what to fix.
        runner = _RecordingRunner(
            [
                (
                    "execute_action",
                    {
                        "tool": "model_step",
                        "parameters": {"model": "auto", "step": "trust_region"},
                    },
                ),
            ]
        )
        result = _minimize(runner)
        payload = runner.results[0]
        self.assertFalse(payload["ok"])
        self.assertIn("schema", payload)
        self.assertIn("preconditions", payload)
        self.assertEqual(result.nfev, 1)  # nothing was spent on the failure
        # A precondition failure is a planning error, not a schema one.
        self.assertEqual(result.raw_schema_issue_count, 0)


class PerToolSurfaceTests(unittest.TestCase):
    def test_specs_are_generated_from_the_catalog_schemas(self) -> None:
        registry = resolve_toolset("nexteval.toolset/1")
        specs = {spec.name: spec for spec in action_tool_specs(registry)}
        self.assertEqual(
            set(specs), {action_tool_name(n) for n in registry.proposal_names}
        )
        schemas = registry.parameter_schemas()
        for name in registry.proposal_names:
            spec = specs[action_tool_name(name)]
            properties = spec.input_schema["properties"]
            for param, prop in schemas[name]["properties"].items():
                self.assertEqual(properties[param], prop)
            self.assertIn("purpose", properties)
            self.assertIn("rationale", properties)
            self.assertFalse(spec.input_schema["additionalProperties"])
            self.assertTrue(spec.description)

    def test_descriptions_state_cost_at_decision_time(self) -> None:
        registry = resolve_toolset("nexteval.toolset/1")
        for spec in action_tool_specs(registry):
            self.assertIn("Evaluation cost", spec.description)

    def test_task_description_swaps_the_surface(self) -> None:
        runner = _RecordingRunner([])
        _minimize(runner, task_action_surface="per_tool")
        tool_names = {tool["name"] for tool in runner.task["tools"]}
        self.assertNotIn(EXECUTE_ACTION.tool_id, tool_names)
        self.assertIn("act_poll_set", tool_names)
        self.assertEqual(runner.task["action_surface"], "per_tool")
        entry = runner.task["action_tools"]["poll_set"]
        self.assertEqual(entry["native_tool"], "act_poll_set")
        self.assertNotIn("schema", entry)  # schema travels on the native tool

    def test_generic_surface_is_unchanged(self) -> None:
        runner = _RecordingRunner([])
        _minimize(runner)
        tool_names = {tool["name"] for tool in runner.task["tools"]}
        self.assertIn(EXECUTE_ACTION.tool_id, tool_names)
        self.assertFalse(any(name.startswith("act_") for name in tool_names))
        self.assertIn("schema", runner.task["action_tools"]["poll_set"])

    def test_native_action_executes_through_the_same_path(self) -> None:
        runner = _RecordingRunner(
            [
                (
                    "act_poll_set",
                    {
                        "basis": "maximal_positive",
                        "count": "2",  # coercion applies on this surface too
                        "purpose": "explore",
                        "rationale": "native surface",
                    },
                ),
            ]
        )
        result = _minimize(
            runner, task_action_surface="per_tool", param_coercion="lossless"
        )
        payload = runner.results[0]
        self.assertTrue(payload["ok"], payload)
        self.assertEqual(len(payload["evaluations"]), 2)
        self.assertIn("coercions_applied", payload)
        self.assertEqual(result.nfev, 3)  # x0 + the two poll points
        decisions = [e for e in _events(result) if e.get("type") == "decision"]
        self.assertEqual(decisions[-1]["payload"]["action"]["tool"], "poll_set")
        self.assertEqual(decisions[-1]["payload"]["decided_by"], "task-agent")

    def test_native_names_do_not_exist_on_the_generic_surface(self) -> None:
        runner = _RecordingRunner(
            [("act_poll_set", {"basis": "coordinate"})]
        )
        result = _minimize(runner)  # generic surface
        payload = runner.results[0]
        self.assertFalse(payload.get("ok"))
        self.assertEqual(result.nfev, 1)

    def test_surface_and_coercion_are_fingerprinted(self) -> None:
        runner = _RecordingRunner([])
        result = _minimize(runner, task_action_surface="per_tool")
        manifest = json.loads(
            (pathlib.Path(result.trace_path) / "manifest.json").read_text()
        )
        self.assertEqual(manifest["options"]["task_action_surface"], "per_tool")
        # Canonical manifests record the effective mode.
        self.assertEqual(manifest["options"]["option_schema"], "nexteval.options/2")
        self.assertEqual(manifest["options"]["param_coercion"], "lossless")
        self.assertNotIn("task_param_coercion", manifest["options"])

    def test_proposal_id_resolution(self) -> None:
        names = ("poll_set", "model_step")
        self.assertEqual(proposal_id_for("act_poll_set", names), "poll_set")
        self.assertIsNone(proposal_id_for("act_free_point", names))
        self.assertIsNone(proposal_id_for("poll_set", names))


class _TurnRunner:
    """Scripted runner that declares model-turn boundaries like
    NativeToolRunner does: each inner list is one model reply."""

    def __init__(self, turns) -> None:
        self._turns = [list(turn) for turn in turns]
        self.results: list[dict] = []

    def describe(self) -> dict:
        return {"harness_id": "turn-recording", "harness_version": "1"}

    def run(self, task, gateway) -> dict:
        for turn in self._turns:
            gateway.begin_turn()
            for name, arguments in turn:
                self.results.append(gateway.call(name, arguments))
        return {}


class OneActionPerTurnTests(unittest.TestCase):
    def test_second_sampling_action_in_a_turn_is_deferred_unspent(self) -> None:
        poll = {"tool": "poll_set", "parameters": {"basis": "coordinate", "count": 1}}
        runner = _TurnRunner(
            [
                [
                    ("execute_action", dict(poll)),
                    ("get_state", {}),  # reads stay unrestricted mid-turn
                    ("execute_action", dict(poll)),
                ],
                [("execute_action", dict(poll))],  # new turn: allowed again
            ]
        )
        result = _minimize(runner)
        first, read, second, third = runner.results
        self.assertTrue(first["ok"])
        self.assertTrue(read["ok"])
        self.assertFalse(second["ok"])
        self.assertTrue(second["deferred"])
        self.assertTrue(third["ok"])
        self.assertEqual(result.nfev, 3)  # x0 + one poll per turn
        self.assertEqual(result.deferred_action_count, 1)
        # A deferral is neither a schema issue nor an invalid action.
        self.assertEqual(result.invalid_action_count, 0)
        self.assertEqual(result.raw_schema_issue_count, 0)

    def test_invalid_action_does_not_consume_the_turn_slot(self) -> None:
        runner = _TurnRunner(
            [
                [
                    ("execute_action", {"tool": "poll_set", "parameters": {"count": "x"}}),
                    (
                        "execute_action",
                        {"tool": "poll_set", "parameters": {"basis": "coordinate", "count": 1}},
                    ),
                ],
            ]
        )
        result = _minimize(runner)
        invalid, valid = runner.results
        self.assertFalse(invalid["ok"])
        self.assertNotIn("deferred", invalid)
        # The invalid call changed nothing, so the valid one still runs.
        self.assertTrue(valid["ok"])
        self.assertEqual(result.deferred_action_count, 0)

    def test_native_surface_defers_identically(self) -> None:
        runner = _TurnRunner(
            [
                [
                    ("act_poll_set", {"basis": "coordinate", "count": 1}),
                    ("act_poll_set", {"basis": "coordinate", "count": 1}),
                ],
            ]
        )
        result = _minimize(runner, task_action_surface="per_tool")
        first, second = runner.results
        self.assertTrue(first["ok"])
        self.assertFalse(second["ok"])
        self.assertTrue(second["deferred"])
        self.assertEqual(result.deferred_action_count, 1)

    def test_runner_without_turn_boundaries_keeps_legacy_semantics(self) -> None:
        poll = {"tool": "poll_set", "parameters": {"basis": "coordinate", "count": 1}}
        runner = _RecordingRunner(
            [("execute_action", dict(poll)), ("execute_action", dict(poll))]
        )
        result = _minimize(runner)
        self.assertTrue(all(r["ok"] for r in runner.results))
        self.assertEqual(result.deferred_action_count, 0)


class ObservationSerializationTests(unittest.TestCase):
    """Diagnostic payloads are structured JSON all the way down — no
    mappingproxy/tuple reprs smuggled in as strings for the model to parse."""

    def _no_repr_strings(self, value, path="$"):
        if isinstance(value, dict):
            for key, item in value.items():
                self._no_repr_strings(item, f"{path}.{key}")
        elif isinstance(value, list):
            for index, item in enumerate(value):
                self._no_repr_strings(item, f"{path}[{index}]")
        elif isinstance(value, str):
            for marker in ("mappingproxy(", "array(", "np.float", "{'"):
                self.assertNotIn(
                    marker, value, f"Python repr leaked at {path}: {value[:120]}"
                )

    def test_jsonable_strict_converts_and_raises_on_opaque(self) -> None:
        import numpy as np

        from nexteval.serialization import jsonable
        from types import MappingProxyType

        payload = {
            "proxy": MappingProxyType({"inner": MappingProxyType({"a": (1, 2)})}),
            "arr": np.array([1.5, 2.5]),
            "np_int": np.int64(3),
            "np_nan": np.float64("nan"),
        }
        out = jsonable(payload, strict=True)
        self.assertEqual(out["proxy"], {"inner": {"a": [1, 2]}})
        self.assertEqual(out["arr"], [1.5, 2.5])
        self.assertEqual(out["np_int"], 3)
        self.assertEqual(out["np_nan"], "NaN")
        json.dumps(out)  # round-trips without default=str
        # An unserializable object at a trusted boundary is a BUG: raise,
        # never substitute a marker that could hide it.
        with self.assertRaises(TypeError):
            jsonable({"opaque": object()}, strict=True)

    def test_unserializable_read_payload_becomes_structured_error(self) -> None:
        from nexteval.agent.session import DecisionSession, SessionBudget

        session = DecisionSession(
            observe=lambda name: {"bad": object()},
            observation_tools=("weird",),
            manuals=None,
            knowledge=None,
            history_view=None,
            budget=SessionBudget(max_reads=4, max_chars=10_000),
            source="test",
        )
        session.begin_turn(1)
        session.begin_decision(1)
        served = session.serve(
            {"kind": "diagnostic", "name": "weird", "params": {}}
        )
        self.assertFalse(served["ok"])
        self.assertIn("unserializable", served["error"])

    def test_diagnostic_payloads_are_structured_json(self) -> None:
        runner = _RecordingRunner(
            [
                (
                    "execute_action",
                    {
                        "tool": "design_batch",
                        "parameters": {"design": "lhs", "count": 3},
                    },
                ),
                ("read_diagnostic", {"name": "local_model"}),
                ("read_diagnostic", {"name": "geometry"}),
                ("get_state", {}),
            ]
        )
        _minimize(runner)
        for payload in runner.results:
            text = json.dumps(payload)  # must not need default=str
            roundtrip = json.loads(text)
            self.assertEqual(roundtrip, payload)
            self._no_repr_strings(payload)
        local_model = runner.results[1]
        self.assertTrue(local_model.get("ok"), local_model)
        data = local_model["data"]
        # Exact nested paths stay structured objects all the way down.
        self.assertIsInstance(data["linear"], dict)
        self.assertIsInstance(data["diagonal_quadratic"], dict)
        self.assertIsInstance(data["quadratic"], dict)
        self.assertIsInstance(data["linear"]["gradient"], list)
        self.assertIsInstance(data["fit_sample"], dict)
        self.assertIsInstance(data["fit_sample"]["linear"], dict)
        self.assertIsInstance(data["fit_sample"]["linear"]["rank"], int)
        geometry = runner.results[2]
        self.assertTrue(geometry.get("ok"), geometry)
        scales = geometry["data"]["scales"]
        self.assertIsInstance(scales, dict)
        for key, entry in scales.items():
            self.assertIsInstance(entry, dict, f"scales[{key}] is {type(entry)}")
        self.assertIsInstance(scales["1x"]["poisedness_proxy"], float)


class MachineCheckableOutcomeTests(unittest.TestCase):
    def test_result_exposes_runner_error_and_report(self) -> None:
        class _Raising:
            def describe(self):
                return {"harness_id": "raising", "harness_version": "1"}

            def run(self, task, gateway):
                raise RuntimeError("synthetic harness crash")

        result = _minimize(_Raising())
        self.assertEqual(result.status, 9)
        self.assertIn("synthetic harness crash", result.runner_error)
        self.assertIsNone(result.runner_report)

        clean = _RecordingRunner([])
        ok = _minimize(clean)
        self.assertIsNone(ok.runner_error)
        self.assertEqual(ok.runner_report, {"calls_made": 0})

    def test_instructions_version_reaches_prompt_and_manifest(self) -> None:
        import hashlib

        import numpy as np

        from nexteval import minimize
        from nexteval.agent.task_runner import NativeToolRunner
        from nexteval.agent.task_tools import (
            TASK_INSTRUCTIONS,
            TASK_INSTRUCTIONS_VERSION,
            task_instructions_version,
        )
        from nexteval.models.fake import FakeTextModel

        model = FakeTextModel(["thinking", "still thinking"])  # idle x2 ends run
        runner = NativeToolRunner(retry={"max_attempts": 1, "backoff_s": 0.0})
        result = minimize(
            lambda x: float(np.asarray(x) @ np.asarray(x)),
            np.array([1.0, -2.0]),
            runner=runner,
            model=model,
            toolset="nexteval.toolset/1",
            options={"maxfev": 5, "seed": 5, "trace": "debug"},
        )
        pinned_task = model.requests[0].messages[1]["content"]
        self.assertIn("instructions_version", pinned_task)
        self.assertIn(TASK_INSTRUCTIONS_VERSION, pinned_task)
        manifest = json.loads(
            (pathlib.Path(result.trace_path) / "manifest.json").read_text()
        )
        self.assertEqual(
            manifest["task_instructions_version"], task_instructions_version()
        )
        self.assertEqual(
            manifest["task_instructions_sha256"],
            hashlib.sha256(TASK_INSTRUCTIONS.encode()).hexdigest(),
        )


class RetryPolicyTests(unittest.TestCase):
    """Bounded, fingerprinted retry of transient provider failures only.

    Every attempt goes through the metered handle (separately metered and
    traced); schema/auth/config failures and budget exhaustion never
    retry; exhausted retries surface as the usual runner error (status 9)
    with the completed trace preserved."""

    def _run_with_model(self, model, retry=None):
        from nexteval.agent.task_runner import NativeToolRunner

        runner = NativeToolRunner(retry=retry)
        runner.bind_model(model)

        class _Gateway:
            def __init__(self):
                self.calls = []
                self.done = False

            def begin_turn(self):
                pass

            def call(self, name, arguments):
                self.calls.append((name, arguments))
                if name == "finalize":
                    self.done = True
                return {"ok": True}

        gateway = _Gateway()
        task = {"tools": [], "budgets": {"max_tool_calls": 8}}
        return runner, runner.run(task, gateway), gateway

    def test_transient_transport_error_is_retried(self) -> None:
        from nexteval.models.anthropic_compat import ProviderRequestError
        from nexteval.models.fake import FakeTextModel

        model = FakeTextModel(
            [
                ProviderRequestError(
                    "Transport error for https://x: timed out", category="transport",
                ),
                ProviderRequestError(
                    "HTTP 503 from https://x: overloaded", category="server", status_code=503,
                ),
                "done thinking",  # a text reply; second idle ends the episode
            ]
        )
        runner, report, gateway = self._run_with_model(
            model, retry={"max_attempts": 3, "backoff_s": 0.0}
        )
        self.assertEqual(report["provider_retries"], 2)
        self.assertEqual(len(model.requests), 4)
        self.assertEqual(report["model_calls"], 4)
        self.assertIs(model.requests[0], model.requests[1])
        self.assertIs(model.requests[1], model.requests[2])
        self.assertEqual(report["stopped"], "model stopped calling tools")

    def test_nonretryable_http_400_raises_immediately(self) -> None:
        from nexteval.models.anthropic_compat import ProviderRequestError
        from nexteval.models.fake import FakeTextModel

        model = FakeTextModel(
            [ProviderRequestError(
                "HTTP 400 from https://x: bad request", category="bad_request", status_code=400,
            ), "ok"]
        )
        with self.assertRaises(ProviderRequestError):
            self._run_with_model(model, retry={"max_attempts": 3, "backoff_s": 0.0})
        self.assertEqual(len(model.requests), 1)

    def test_budget_exhaustion_is_never_retried(self) -> None:
        from nexteval.agent.contracts import ModelBudgetExhausted
        from nexteval.models.fake import FakeTextModel

        model = FakeTextModel([ModelBudgetExhausted("model call budget"), "ok"])
        runner, report, gateway = self._run_with_model(
            model, retry={"max_attempts": 3, "backoff_s": 0.0}
        )
        self.assertEqual(report["provider_retries"], 0)
        self.assertEqual(report["stop"], "model-budget-exhausted")
        self.assertEqual(report["stopped"], "model budget exhausted")
        self.assertEqual(report["model_calls"], 0)
        self.assertEqual(report["turns"], 0)
        self.assertEqual(report["tool_calls_made"], 0)
        self.assertEqual(report["malformed_tool_calls"], 0)
        self.assertEqual(report["compactions"], 0)
        self.assertEqual(report["truncation_retries"], 0)
        self.assertEqual(report["contract"], runner.describe()["contract"])
        self.assertEqual(len(model.requests), 1)
        self.assertEqual(gateway.calls, [])
        self.assertFalse(gateway.done)

    def test_exhausted_retries_reraise_transient_error(self) -> None:
        from nexteval.models.anthropic_compat import ProviderRequestError
        from nexteval.models.fake import FakeTextModel

        model = FakeTextModel(
            [ProviderRequestError(
                "Transport error for https://x: timed out", category="transport",
            )]
        )
        with self.assertRaises(ProviderRequestError):
            self._run_with_model(model, retry={"max_attempts": 2, "backoff_s": 0.0})
        self.assertEqual(len(model.requests), 2)
        self.assertIs(model.requests[0], model.requests[1])

    def test_minimize_level_retry_accounting_agrees(self) -> None:
        """The meter counts every attempt (calls and errors) and the runner
        report counts the recoveries; the two views must agree."""

        import numpy as np

        from nexteval import minimize
        from nexteval.agent.contracts import ModelToolCall
        from nexteval.agent.task_runner import NativeToolRunner
        from nexteval.models.anthropic_compat import ProviderRequestError
        from nexteval.models.fake import FakeTextModel, tool_call_reply

        # One reply carrying an action AND the finalize, so the recovered
        # attempt is followed by an episode that actually settled a decision.
        # A finalize-only episode is status 12 by design (see
        # tests/test_finalize_classification.py::EmptyEpisodeTests) and would
        # turn this into a test of that rule instead of retry accounting;
        # putting both calls in ONE reply leaves every count below unchanged.
        model = FakeTextModel(
            [
                ProviderRequestError(
                    "Transport error for https://x: timed out", category="transport",
                ),
                tool_call_reply(
                    ModelToolCall(
                        id="a1", name="execute_action",
                        arguments={"tool": "poll_set",
                                   "parameters": {"count": 1},
                                   "rationale": "sample"},
                    ),
                    ModelToolCall(
                        id="f1", name="finalize", arguments={"reason": "done"}
                    ),
                ),
            ]
        )
        runner = NativeToolRunner(retry={"max_attempts": 2, "backoff_s": 0.0})
        result = minimize(
            lambda x: float(np.asarray(x) @ np.asarray(x)),
            np.array([1.0, -2.0]),
            runner=runner,
            model=model,
            toolset="nexteval.toolset/1",
            options={"maxfev": 5, "seed": 5},
        )
        # Status 7 and success True: maxfev is an upper bound, so finalizing
        # early is a legitimate stop. What it is NOT is comparable with a run
        # that spent the budget, and that is said in its own field.
        self.assertEqual(result.status, 7)
        self.assertTrue(result.success)
        self.assertEqual(result.completion_quality, "early_stop")
        self.assertFalse(result.comparable_under_budget)
        self.assertIsNone(result.runner_error)
        self.assertEqual(result.runner_report["provider_retries"], 1)
        self.assertEqual(result.model["errors"], 1)
        self.assertEqual(result.model["calls"], 2)  # failed attempt + success
        self.assertEqual(len(model.requests), 2)
        self.assertIs(model.requests[0], model.requests[1])
        self.assertEqual(result.nfev, 2)
        self.assertEqual(result.nfev, result.ledger_length)
        self.assertEqual(result.fallback_count, 0)

    def test_retry_policy_is_fingerprinted(self) -> None:
        from nexteval.agent.task_runner import NativeToolRunner

        described = NativeToolRunner(
            retry={"max_attempts": 4, "backoff_s": 1.5}
        ).describe()
        self.assertEqual(
            described["retry"], {"max_attempts": 4, "backoff_s": 1.5}
        )


class OptionValidationTests(unittest.TestCase):
    def test_unknown_surface_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SolverOptions.from_mapping({"task_action_surface": "both"})

    def test_unknown_coercion_rejected(self) -> None:
        with self.assertRaises(ValueError):
            SolverOptions.from_mapping({"param_coercion": "auto"})


if __name__ == "__main__":
    unittest.main()
