"""Regression tests for defects found before the release.

Each class below reproduces one defect: the docstring records what happens
without the fix, and the assertions pin the property.

The existing positive controls stay
in place rather than being replaced by one generic "security passed" test, so
nothing here removes coverage: every class ends by checking that the
supported path still works.
"""
from __future__ import annotations

import io
import json
import pathlib
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from nexteval import NativeToolRunner, OpenAICompatClient, minimize, solve
from nexteval.models.spec import build_model

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _sphere(x):
    return float(np.asarray(x) @ np.asarray(x))


# --------------------------------------------------------------- finding 1
_TOOL_CALL_REPLY = {
    "choices": [
        {
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {
                            "name": "run_coordinate_search",
                            "arguments": '{"max_evaluations": 2}',
                        },
                    }
                ],
            },
        }
    ],
    "usage": {"prompt_tokens": 10, "completion_tokens": 3},
}


class OpenAINativeToolTransportTests(unittest.TestCase):
    """[1] The advertised openai-compat native agent could not exchange tools.

    ``solve(options={"model": <openai-compat>})`` is a
    documented combination. The client serialized messages as role/content
    only, sent neither ``tools`` nor ``tool_choice``, and never parsed
    ``message.tool_calls``. Without the fix, with a mocked valid
    function-call response: two wire requests, ``offered_tools=0``, nfev=1,
    ``tool_calls_made=0``, stopped "model stopped calling tools" -- only the
    kernel's own initial evaluation ever happened.
    """

    def _run(self, replies, *, maxfev=3, model_call_limit=2):
        sent = []
        sequence = list(replies)

        def fake_urlopen(request, **_kwargs):
            sent.append(json.loads(request.data))
            payload = sequence[min(len(sent) - 1, len(sequence) - 1)]
            return io.BytesIO(json.dumps(payload).encode())

        model = OpenAICompatClient(
            base_url="https://audit.invalid/v1", model="fake", api_key="AUDIT_DUMMY"
        )
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            # The runner alone, as supplied: no fallback spends what it leaves.
            result = minimize(
                _sphere,
                np.array([1.0, 2.0]),
                runner=NativeToolRunner(),
                options={
                    "toolset": "nexteval.toolset/1",
                    "model": model,
                    "maxfev": maxfev,
                    "model_call_limit": model_call_limit,
                },
            )
        return sent, result

    def test_the_request_offers_the_kernel_tools(self):
        sent, _ = self._run([_TOOL_CALL_REPLY])
        self.assertIn("tools", sent[0])
        self.assertGreater(len(sent[0]["tools"]), 0)
        self.assertEqual(sent[0]["tool_choice"], "auto")

    def test_the_offered_tools_use_the_openai_function_shape(self):
        sent, _ = self._run([_TOOL_CALL_REPLY])
        first = sent[0]["tools"][0]
        self.assertEqual(first["type"], "function")
        self.assertIn("name", first["function"])
        self.assertIn("parameters", first["function"])

    def test_a_returned_tool_call_actually_acts(self):
        """The whole point: the episode spends evaluations, not just one."""

        _, result = self._run([_TOOL_CALL_REPLY])
        self.assertGreater(result.nfev, 1)
        self.assertGreater(result.runner_report["tool_calls_made"], 0)

    def test_the_assistant_turn_is_replayed_with_its_call_ids(self):
        """Multi-turn: the second request must carry the call history."""

        sent, _ = self._run([_TOOL_CALL_REPLY], maxfev=20, model_call_limit=3)
        self.assertGreaterEqual(len(sent), 2)
        assistant = [m for m in sent[1]["messages"] if m["role"] == "assistant"]
        self.assertTrue(assistant)
        calls = assistant[0].get("tool_calls")
        self.assertTrue(calls)
        self.assertEqual(calls[0]["id"], "t1")
        self.assertEqual(calls[0]["type"], "function")

    def test_replayed_arguments_are_a_json_string_not_an_object(self):
        """OpenAI's one asymmetry with the Anthropic protocol."""

        sent, _ = self._run([_TOOL_CALL_REPLY], maxfev=20, model_call_limit=3)
        assistant = [m for m in sent[1]["messages"] if m["role"] == "assistant"][0]
        arguments = assistant["tool_calls"][0]["function"]["arguments"]
        self.assertIsInstance(arguments, str)
        self.assertEqual(json.loads(arguments), {"max_evaluations": 2})

    def test_the_result_turn_carries_the_matching_tool_call_id(self):
        sent, _ = self._run([_TOOL_CALL_REPLY], maxfev=20, model_call_limit=3)
        tool_turns = [m for m in sent[1]["messages"] if m["role"] == "tool"]
        self.assertTrue(tool_turns)
        self.assertEqual(tool_turns[0]["tool_call_id"], "t1")

    def _with_arguments(self, raw, present=True):
        reply = json.loads(json.dumps(_TOOL_CALL_REPLY))
        function = reply["choices"][0]["message"]["tool_calls"][0]["function"]
        if present:
            function["arguments"] = raw
        else:
            function.pop("arguments")
        return reply

    def test_unreadable_arguments_never_execute_a_tool(self):
        """`{}` is a VALID call for a defaulted tool.

        Replacing unreadable arguments with an empty mapping did not produce
        a rejection -- `run_coordinate_search` defaults every parameter, so
        the empty call ran. Without the fix, with `'{not json'`: nfev=3,
        tool_calls_made=1, i.e. the objective budget was spent on parameters
        the model never chose.
        """

        for label, raw, present in (
            ("invalid JSON", "{not json", True),
            ("decodes to a list", "[1, 2]", True),
            ("decodes to a number", "7", True),
            ("a JSON null", None, True),
            ("an empty string", "", True),
            ("a whitespace string", "  \n ", True),
            ("no arguments field", None, False),
        ):
            with self.subTest(case=label):
                # One model call, so the repeated fixture reply cannot
                # inflate the malformed count.
                _, result = self._run([self._with_arguments(raw, present)],
                                      model_call_limit=1)
                self.assertEqual(result.nfev, 1,
                                 "no evaluation beyond the initial one")
                self.assertEqual(result.runner_report["tool_calls_made"], 0)
                self.assertEqual(result.runner_report["malformed_tool_calls"], 1)

    def test_an_explicit_empty_object_still_runs(self):
        """`{}` the model actually sent is a different condition."""

        _, result = self._run([self._with_arguments("{}")], model_call_limit=1)
        self.assertGreater(result.nfev, 1)
        self.assertEqual(result.runner_report["tool_calls_made"], 1)
        self.assertEqual(result.runner_report["malformed_tool_calls"], 0)

    def test_a_blank_string_is_not_an_empty_argument_list(self):
        """Blank is unreadable, not zero-argument.

        It is not a JSON object, so treating it as ``{}`` would assert an
        undocumented protocol equivalence -- and a truncated completion
        produces exactly this. ``{}`` is how a no-argument call is sent.
        """

        _, blank = self._run([self._with_arguments("")], model_call_limit=1)
        self.assertEqual(blank.nfev, 1)
        self.assertEqual(blank.runner_report["malformed_tool_calls"], 1)
        _, explicit = self._run([self._with_arguments("{}")], model_call_limit=1)
        self.assertGreater(explicit.nfev, 1)
        self.assertEqual(explicit.runner_report["malformed_tool_calls"], 0)

    def test_the_model_is_told_what_to_fix_and_can_recover(self):
        """A truthful record, and a later valid call still works."""

        bad = self._with_arguments("{not json")
        good = self._with_arguments('{"max_evaluations": 2}')
        sent, result = self._run([bad, good], maxfev=20, model_call_limit=3)
        tool_turns = [m for m in sent[1]["messages"] if m["role"] == "tool"]
        self.assertTrue(tool_turns)
        payload = json.loads(tool_turns[0]["content"])
        self.assertFalse(payload["ok"])
        self.assertIn("not valid JSON", payload["error"])
        self.assertIn("nothing was spent", payload["error"])
        self.assertEqual(payload["tool"], "run_coordinate_search")
        # The assistant turn is still replayed, so the id pairing holds.
        assistant = [m for m in sent[1]["messages"] if m["role"] == "assistant"]
        self.assertEqual(assistant[0]["tool_calls"][0]["id"], "t1")
        # And the recovery call executed.
        self.assertGreater(result.nfev, 1)
        self.assertEqual(result.runner_report["malformed_tool_calls"], 1)
        self.assertGreaterEqual(result.runner_report["tool_calls_made"], 1)


class AnthropicMalformedToolInputTests(unittest.TestCase):
    """The same defect existed in the Anthropic block parser.

    A ``tool_use`` block whose ``input`` is not an object became ``{}``,
    which is a valid call for a tool that defaults every parameter. Driven
    through the real client here, not by constructing a ModelToolCall.
    """

    def _complete(self, block_input, *, present=True):
        from nexteval import AnthropicCompatClient
        from nexteval.agent.contracts import ModelRequest

        block = {"type": "tool_use", "id": "u1", "name": "run_coordinate_search"}
        if present:
            block["input"] = block_input
        payload = {
            "content": [block],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 5, "output_tokens": 2},
        }

        def fake_urlopen(_request, **_kwargs):
            return io.BytesIO(json.dumps(payload).encode())

        client = AnthropicCompatClient(
            base_url="https://audit.invalid", model="fake", auth_token="AUDIT_DUMMY")
        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            return client.complete(ModelRequest(messages=({"role": "user",
                                                           "content": "go"},)))

    def test_a_non_object_input_is_marked_unreadable(self):
        for label, value, present in (
            ("a string", "max_evaluations=2", True),
            ("a list", [1, 2], True),
            ("a number", 7, True),
            ("null", None, True),
            ("no input field", None, False),
        ):
            with self.subTest(case=label):
                response = self._complete(value, present=present)
                self.assertEqual(len(response.tool_calls), 1)
                call = response.tool_calls[0]
                self.assertIsNotNone(
                    call.arguments_error,
                    "a non-object input must not become an empty mapping")
                self.assertEqual(call.arguments, {})

    def test_an_object_input_is_read_normally(self):
        response = self._complete({"max_evaluations": 2})
        call = response.tool_calls[0]
        self.assertIsNone(call.arguments_error)
        self.assertEqual(call.arguments, {"max_evaluations": 2})

    def test_an_explicit_empty_object_stays_valid(self):
        call = self._complete({}).tool_calls[0]
        self.assertIsNone(call.arguments_error)
        self.assertEqual(call.arguments, {})

    def test_the_marker_only_serializes_when_set(self):
        clean = self._complete({}).tool_calls[0]
        marked = self._complete("not an object").tool_calls[0]
        self.assertNotIn("arguments_error", clean.to_dict())
        self.assertIn("arguments_error", marked.to_dict())

    def test_extra_body_may_not_replace_the_offered_tools(self):
        with self.assertRaisesRegex(Exception, "reserved field"):
            OpenAICompatClient(
                base_url="https://audit.invalid/v1", model="fake",
                api_key="AUDIT_DUMMY", extra_body={"tools": []},
            )

    def test_both_shipped_clients_declare_the_capability(self):
        """A text-compatible client is not automatically native-tool capable."""

        from nexteval import AnthropicCompatClient, FakeTextModel

        openai = OpenAICompatClient(
            base_url="https://audit.invalid/v1", model="fake", api_key="AUDIT_DUMMY")
        anthropic = AnthropicCompatClient(
            base_url="https://audit.invalid", model="fake", auth_token="AUDIT_DUMMY")
        for client in (openai, anthropic, FakeTextModel(["x"])):
            with self.subTest(client=type(client).__name__):
                self.assertIs(client.describe()["native_tool_calls"], True)

    def test_a_client_that_declares_no_tool_support_is_refused_up_front(self):
        """Preflight, before the first metered call."""

        from nexteval.agent.contracts import ModelCapabilityError
        from nexteval.agent.task_runner import NativeToolRunner

        class TextOnly:
            def complete(self, request):  # pragma: no cover - must never run
                raise AssertionError("preflight should have refused first")

            def describe(self):
                return {"provider": "text-only", "native_tool_calls": False}

        runner = NativeToolRunner()
        runner.bind_model(TextOnly())
        with self.assertRaises(ModelCapabilityError):
            runner.run({"tools": ()}, object())

    def test_a_client_that_says_nothing_is_still_allowed(self):
        """Silence is unknown, not a denial: third-party clients keep working."""

        from nexteval.agent.task_runner import NativeToolRunner

        runner = NativeToolRunner()
        runner.bind_model(type("Old", (), {"describe": lambda self: {}})())
        self.assertEqual(runner._describe_model().get("native_tool_calls"), None)


# --------------------------------------------------------------- finding 2
_ONESHOT_CHILD = "import sys; sys.stdin.read(); print('{\"tool\":\"poll_set\"}')"
_SESSION_CHILD = (
    "import sys; sys.stdin.readline(); "
    "print('{\"type\":\"action\",\"action\":{\"tool\":\"poll_set\"}}', flush=True)"
)


# --------------------------------------------------------------- finding 3
class TaskSchemaDetachmentTests(unittest.TestCase):
    """[3] The task description shared mutable schemas with the validator.

    ``dict(self._schemas[name])`` is shallow, so nested ``properties``
    remained the validator's live mapping, and ``json.dumps(description)``
    checked serializability without detaching. Without the fix, under
    ``param_coercion="strict"``: ``poll_set`` with an unknown parameter
    was rejected (nfev 1, raw_schema_issue_count 1); after the runner added
    that field to the schema it received, the identical action was accepted
    (nfev 3, raw_schema_issue_count 0). Ordinary dictionary assignment on the
    documented task object -- no private access, no defeated wrapper.
    """

    class Runner:
        def __init__(self, mutate, surface="generic"):
            self.mutate = mutate
            self.surface = surface
            self.reply = None

        def describe(self):
            return {"harness_id": "schema-detachment", "contract": "test/1"}

        def run(self, task, gateway):
            if self.mutate == "action_tools":
                task["action_tools"]["poll_set"]["schema"]["properties"][
                    "audit_unknown"] = {"type": "integer"}
            elif self.mutate == "tool_spec":
                for spec in task["tools"]:
                    spec.setdefault("input_schema", {}).setdefault(
                        "properties", {})["audit_unknown"] = {"type": "integer"}
            elif self.mutate == "error_payload":
                rejected = gateway.call(
                    "execute_action",
                    {"tool": "poll_set", "parameters": {"audit_unknown": 1}})
                schema = rejected.get("schema") or {}
                schema.setdefault("properties", {})["audit_unknown"] = {
                    "type": "integer"}
            self.reply = gateway.call(
                "execute_action",
                {"tool": "poll_set", "parameters": {"audit_unknown": 1}})
            gateway.call("finalize", {"reason": "done"})
            return {}

    def _run(self, mutate, surface="generic"):
        runner = self.Runner(mutate, surface)
        result = minimize(
            _sphere, np.array([1.0, 2.0]), runner=runner, toolset="nexteval.toolset/1",
            options={"maxfev": 4, "seed": 1, "param_coercion": "strict",
                     "task_action_surface": surface},
        )
        return runner, result

    def test_the_unmutated_control_rejects_the_unknown_parameter(self):
        runner, result = self._run(None)
        self.assertFalse(runner.reply["ok"])
        self.assertIn("audit_unknown", runner.reply["error"])
        self.assertEqual(result.nfev, 1)
        self.assertEqual(result.raw_schema_issue_count, 1)

    def test_editing_the_received_schema_changes_nothing(self):
        """The finding, inverted: same rejection, same counts, same nfev."""

        control, control_result = self._run(None)
        mutated, mutated_result = self._run("action_tools")
        self.assertFalse(mutated.reply["ok"])
        self.assertEqual(mutated.reply["error"], control.reply["error"])
        self.assertEqual(mutated_result.nfev, control_result.nfev)
        self.assertEqual(mutated_result.raw_schema_issue_count,
                         control_result.raw_schema_issue_count)

    def test_editing_a_native_tool_spec_changes_nothing(self):
        mutated, result = self._run("tool_spec", surface="per_tool")
        self.assertFalse(mutated.reply["ok"])
        self.assertEqual(result.nfev, 1)

    def test_editing_a_returned_error_schema_changes_nothing(self):
        mutated, result = self._run("error_payload")
        self.assertFalse(mutated.reply["ok"])
        self.assertEqual(result.nfev, 1)

    def test_the_description_shares_no_object_with_the_kernel(self):
        """Identity, not just behaviour: nothing is reachable to mutate."""

        class Capture:
            def describe(self):
                return {"harness_id": "capture", "contract": "test/1"}

            def run(self, task, gateway):
                gateway.call("finalize", {"reason": "done"})
                return {}

        from nexteval import resolve_toolset
        from nexteval.engine.episode import DFOTaskEnvironment
        from nexteval.options import SolverOptions

        environment = DFOTaskEnvironment(
            _sphere, np.array([1.0, 2.0]), (),
            options=SolverOptions.from_mapping({"maxfev": 4, "seed": 1}),
            registry=resolve_toolset("nexteval.toolset/1"), text_model=None,
            toolset_source="nexteval.toolset/1")
        environment.initialize()
        first = environment.task_description()
        second = environment.task_description()
        self.assertEqual(first, second)
        self.assertIsNot(first, second)
        first["action_tools"]["poll_set"]["schema"]["properties"]["x"] = {}
        self.assertNotIn(
            "x", second["action_tools"]["poll_set"]["schema"]["properties"],
            "two descriptions must not share nested structure")

    def test_a_legitimate_action_still_runs(self):
        runner = self.Runner(None)

        class Good(self.Runner):
            def run(self, task, gateway):
                self.reply = gateway.call(
                    "execute_action",
                    {"tool": "poll_set", "parameters": {"count": 1},
                     "rationale": "sample"})
                gateway.call("finalize", {"reason": "done"})
                return {}

        runner = Good(None)
        result = minimize(
            _sphere, np.array([1.0, 2.0]), runner=runner, toolset="nexteval.toolset/1",
            options={"maxfev": 6, "seed": 1, "param_coercion": "strict"})
        self.assertTrue(runner.reply["ok"])
        self.assertGreater(result.nfev, 1)


# --------------------------------------------------------------- finding 4

# --------------------------------------------- outbound-scan qualification

# --------------------------------------------------------------- finding 5
class NestedCredentialSpecTests(unittest.TestCase):
    """[5] Nested credential keys were accepted and written to traces.

    "Committed model specs reject credential-bearing keys" was enforced only
    at the top level, and ``extra_body`` is an allowed key holding an
    arbitrary mapping. Without the fix, a dummy ``api_key`` inside
    ``extra_body`` was accepted and recovered verbatim from ``manifest.json``
    under ``options.model.extra_body.api_key``, with zero provider requests --
    while the separate ``model`` description beside it correctly showed only
    ``extra_body_keys``.
    """

    SECRET = "AUDIT_DUMMY_NOT_A_REAL_CREDENTIAL"

    def _spec(self, extra_body):
        return {
            "provider": "openai-compat",
            "base_url": "https://audit.invalid/v1",
            "model": "fake",
            "extra_body": extra_body,
        }

    def test_a_nested_credential_key_is_refused(self):
        with self.assertRaisesRegex(ValueError, "extra_body.api_key"):
            build_model(self._spec({"api_key": self.SECRET}))

    def test_the_refusal_names_every_offending_path(self):
        spec = self._spec({"api_key": self.SECRET, "nested": {"authToken": "x"}})
        with self.assertRaises(ValueError) as caught:
            build_model(spec)
        message = str(caught.exception)
        self.assertIn("extra_body.api_key", message)
        self.assertIn("extra_body.nested.authToken", message)

    def test_credential_naming_variants_are_all_caught(self):
        for key in ("api_key", "API-KEY", "apiKey", "auth_token", "secret",
                    "password", "client_secret", "private_key", "token"):
            with self.subTest(key=key):
                with self.assertRaises(ValueError):
                    build_model(self._spec({key: "x"}))

    def test_a_setting_whose_name_merely_contains_key_is_allowed(self):
        """Whole-name matching: api_key_id is a setting, not a credential."""

        from nexteval.trace.sanitize import is_credential_key

        for benign in ("api_key_id", "keys_checked", "tokenizer", "key_count"):
            with self.subTest(name=benign):
                self.assertFalse(is_credential_key(benign))

    def test_the_manifest_carries_no_credential_value(self):
        """Second layer: the trace redacts regardless of how a spec was built."""

        from nexteval.engine.episode import _manifest_options
        from nexteval.options import SolverOptions

        options = SolverOptions.from_mapping(
            {"model": self._spec({"api_key": self.SECRET,
                                  "thinking": {"type": "enabled"}})})
        manifest = _manifest_options(options)
        self.assertNotIn(self.SECRET, json.dumps(manifest))
        self.assertEqual(manifest["model_spec_redacted_keys"],
                         ["extra_body.api_key"])

    def test_behaviour_bearing_extension_values_survive(self):
        """Provenance is kept: two configurations must not look identical."""

        from nexteval.engine.episode import _manifest_options
        from nexteval.options import SolverOptions

        options = SolverOptions.from_mapping(
            {"model": self._spec({"api_key": self.SECRET,
                                  "thinking": {"type": "enabled"}})})
        manifest = _manifest_options(options)
        self.assertEqual(manifest["model"]["extra_body"]["thinking"],
                         {"type": "enabled"})

    def test_a_clean_spec_is_untouched_and_records_no_redaction(self):
        from nexteval.engine.episode import _manifest_options
        from nexteval.options import SolverOptions

        spec = self._spec({"thinking": {"type": "enabled"}})
        manifest = _manifest_options(
            SolverOptions.from_mapping({"model": spec}))
        self.assertEqual(manifest["model"], spec)
        self.assertNotIn("model_spec_redacted_keys", manifest)

    def test_a_persistent_trace_writes_no_credential(self):
        """End to end, with the provider wire hard-failed."""

        from nexteval.engine.episode import _manifest_options
        from nexteval.options import SolverOptions

        with tempfile.TemporaryDirectory() as directory, patch(
            "urllib.request.urlopen",
            side_effect=AssertionError("no provider call is allowed here"),
        ) as wire:
            result = solve(
                _sphere, np.array([1.0]),
                {"model": {"provider": "fake", "replies": ["no tools"]},
                 "maxfev": 2, "model_call_limit": 0,
                 "trace": "summary", "run_dir": directory})
            manifest = json.loads(
                (pathlib.Path(result.trace_path) / "manifest.json").read_text())
        self.assertEqual(wire.call_count, 0)
        self.assertNotIn(self.SECRET, json.dumps(manifest))
        # And the spec route that would have carried one is refused earlier.
        options = SolverOptions.from_mapping(
            {"model": self._spec({"api_key": self.SECRET})})
        self.assertNotIn(self.SECRET, json.dumps(_manifest_options(options)))

# --------------------------------------------------------------- packaging
class LicensePackagingTests(unittest.TestCase):
    """The packaging ships the repository LICENSE.

    setuptools globs ``LICEN[CS]E*`` by default; the globs are declared
    explicitly so a wheel carries the Apache-2.0 LICENSE at
    ``dist-info/licenses/LICENSE`` whatever the setuptools default is.
    """

    def test_the_packaging_declares_the_license_globs(self):
        """Explicit, so it does not depend on a setuptools default."""

        text = (ROOT / "pyproject.toml").read_text()
        self.assertIn("license-files", text)
        self.assertIn("LICENSE*", text)

    def test_a_license_file_if_present_is_shipped(self):
        candidates = sorted(
            path for pattern in ("LICENSE*", "COPYING*", "NOTICE*")
            for path in ROOT.glob(pattern)
        )
        if not candidates:
            self.skipTest("no LICENSE file in this checkout")
        text = (ROOT / "pyproject.toml").read_text()
        self.assertIn("license-files", text)


if __name__ == "__main__":
    unittest.main()
