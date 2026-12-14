"""Public task inputs survive harness transport without weakening validation."""
import copy
import json
import unittest
from unittest.mock import patch


from nexteval import FakeTextModel, ModelResponse, ModelToolCall, minimize


class CaptureRunner:
    def describe(self):
        return {"harness_id": "test-capture", "harness_version": "1"}

    def run(self, task, gateway):
        self.task = task
        gateway.call("finalize", {"reason": "inspection"})
        return {"stop": "completed"}


def custom_tool(properties, **schema_extra):
    return {"name": "custom", "description": "custom tool",
            "input_schema": {"type": "object", "properties": properties, **schema_extra}}


class TaskInterfaceTests(unittest.TestCase):
    def capture(self, **options):
        runner = CaptureRunner()
        minimize(lambda x: float(x @ x), [1., 2.], runner=runner,
                 options={"maxfev": 4, **options})
        return runner.task

    def test_task_tools_are_portable_and_keep_constraints(self):
        task = self.capture()
        line = next(t for t in task["tools"] if t["name"] == "run_line_search")
        self.assertNotIn("allOf", line["input_schema"])
        self.assertIn("direction_vector", line["description"])
        self.assertIn('"minimum": 1',
                      line["input_schema"]["properties"]["max_evaluations"]["description"])
        self.assertEqual(task["tool_schema_version"], "nexteval.portable-tools/1")

    def test_guidance_reaches_task_and_builtin_without_replacing_system(self):
        guidance = "Prefer short campaigns; these evaluations are expensive."
        task = self.capture(user_instructions=guidance)
        self.assertEqual(task["user_instructions"], guidance)
        model = FakeTextModel([ModelResponse(text="", tool_calls=(
            ModelToolCall("stop", "finalize", {"reason": "inspection"}),))])
        minimize(lambda x: float(x @ x), [1., 2.], model=model,
                 options={"maxfev": 4, "user_instructions": guidance})
        self.assertNotIn(guidance, model.requests[0].messages[0]["content"])
        self.assertIn(guidance, model.requests[0].messages[1]["content"])

    def test_invalid_guidance_fails_before_objective(self):
        calls = []
        for value in (1, {}, [], True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                minimize(lambda x: calls.append(x), [1.], runner=CaptureRunner(),
                         options={"user_instructions": value})
        self.assertEqual(calls, [])

    def test_portable_view_is_detached_idempotent_and_fail_closed(self):
        from nexteval import portable_tool_specs
        task = self.capture()
        before = copy.deepcopy(task["tools"])
        view = [t.to_dict() for t in portable_tool_specs(before)]
        self.assertEqual(view, before)
        view[0]["input_schema"]["description"] = "changed"
        self.assertNotEqual(view, before)
        bad = {"name": "bad", "description": "bad", "input_schema": {
            "type": "object", "oneOf": [{}, {}]}}
        with self.assertRaises(ValueError):
            portable_tool_specs([bad])

    def test_shared_messages_match_builtin_and_empty_guidance_is_absent(self):
        from nexteval import build_task_messages
        task = self.capture()
        self.assertNotIn("user_instructions", task)
        messages = build_task_messages(task)
        self.assertEqual(messages[0]["role"], "system")
        payload = json.loads(messages[1]["content"].split("\n", 1)[1])
        self.assertNotIn("tools", payload)
        self.assertNotIn("user_instructions", payload)

    def test_canonical_gateway_still_rejects_conditional_and_bounds(self):
        class Validate(CaptureRunner):
            def run(self, task, gateway):
                for args in ({"direction": "custom", "max_evaluations": 2},
                             {"direction": "coordinate", "max_evaluations": 0}):
                    reply = gateway.call("run_line_search", args)
                    assert reply["ok"] is False, reply
                gateway.call("finalize", {"reason": "inspection"})
                return {"stop": "completed"}
        result = minimize(lambda x: float(x @ x), [1., 2.], runner=Validate(),
                          options={"maxfev": 4})
        self.assertIsNone(result.runner_error)
        self.assertEqual(result.nfev, 1)

    # ------------------------------------------------------- portable schema
    def test_portable_traversal_preserves_reserved_property_names(self):
        from nexteval import portable_tool_specs
        properties = {
            "default": {"type": "integer", "description": "a parameter named default"},
            "minimum": {"type": "number"},
            "description": {"type": "string"},
            "properties": {"type": "object", "properties": {"maximum": {"type": "integer"}}},
            "items": {"type": "array", "items": {"type": "number"}},
        }
        tool = custom_tool(copy.deepcopy(properties))
        view = portable_tool_specs([tool])[0].to_dict()
        self.assertEqual(view["input_schema"]["properties"], properties)
        self.assertNotIn("description", view["input_schema"])
        self.assertEqual(tool, custom_tool(properties))  # the input is untouched

    def test_portable_traversal_annotates_nested_schema_positions_only(self):
        from nexteval import portable_tool_specs
        tool = custom_tool({
            "steps": {"type": "array", "items": {"type": "integer", "minimum": 1}},
            "pair": {"type": "array", "prefixItems": [{"type": "number", "maximum": 2.0}]},
            "mode": {"anyOf": [{"type": "integer", "minimum": 0}, {"type": "string"}]},
            "extra": {"type": "object", "additionalProperties": {"type": "number", "default": 0.5}},
            "cond": {"if": {"properties": {"kind": {"const": "a"}}},
                     "then": {"properties": {"size": {"type": "integer", "minimum": 3}}}},
            "preset": {"type": "object", "default": {"minimum": 4, "description": "data"}},
            "choice": {"enum": [{"minimum": 9}, "x"]},
        })
        view = portable_tool_specs([tool])[0].to_dict()
        props = view["input_schema"]["properties"]
        marker = "Gateway-validated parameter metadata"
        self.assertIn('"minimum": 1', props["steps"]["items"]["description"])
        self.assertIn('"maximum": 2.0', props["pair"]["prefixItems"][0]["description"])
        self.assertIn(marker, props["mode"]["anyOf"][0]["description"])
        self.assertNotIn("description", props["mode"]["anyOf"][1])
        self.assertIn('"default": 0.5', props["extra"]["additionalProperties"]["description"])
        self.assertIn('"minimum": 3', props["cond"]["then"]["properties"]["size"]["description"])
        # Data positions are never annotated: a default VALUE, enum members.
        self.assertEqual(props["preset"]["default"], {"minimum": 4, "description": "data"})
        self.assertEqual(props["choice"]["enum"], [{"minimum": 9}, "x"])
        self.assertIn(marker, props["preset"]["description"])
        again = portable_tool_specs([view])[0].to_dict()
        self.assertEqual(again, view)  # idempotent
        again["input_schema"]["properties"]["steps"]["items"]["description"] = "changed"
        self.assertNotEqual(again, view)  # detached

    def test_fingerprint_helper_is_exported_and_matches_the_task(self):
        from nexteval import portable_tool_specs, tool_schema_fingerprint
        task = self.capture()
        self.assertEqual(tool_schema_fingerprint(task["tools"]), task["tool_schema_sha256"])
        rebuilt = [spec.to_dict() for spec in portable_tool_specs(task["tools"])]
        self.assertEqual(tool_schema_fingerprint(rebuilt), task["tool_schema_sha256"])

    def test_registration_check_is_exact_and_names_runtime_versions(self):
        from nexteval import check_tool_registration
        receipt = check_tool_registration(["a", "b"], ["b", "a"], runtime={"cli_version": "9.9"})
        self.assertTrue(receipt["matched"])
        self.assertEqual(receipt["runtime"], {"cli_version": "9.9"})
        with self.assertRaises(ValueError) as caught:
            check_tool_registration(["a", "b"], ["a", "c"], runtime={"sdk_version": "0.2"})
        self.assertIn("sdk_version=0.2", str(caught.exception))
        self.assertIn("missing=['b'], unexpected=['c']", str(caught.exception))

    # ------------------------------------------------------- guidance copies
    # ------------------------------------------------------- preflight
    def test_runner_preflight_runs_before_the_objective_and_sees_settings(self):
        seen = {}

        class Checked(CaptureRunner):
            def preflight(self, settings):
                seen.update(settings)
                with self.assertRaises_(TypeError):
                    settings["maxfev"] = 1

            def assertRaises_(self, error):
                return unittest.TestCase().assertRaises(error)

        calls = []

        def fun(x):
            calls.append(x)
            return float(x @ x)

        runner = Checked()
        minimize(fun, [1., 2.], runner=runner,
                 options={"maxfev": 4, "user_instructions": "hint", "wall_time_limit_s": 30})
        self.assertEqual(seen, {"dimension": 2, "maxfev": 4,
                                "wall_time_limit_s": 30, "user_instructions": "hint"})
        self.assertEqual(len(calls), 1)

        class Refusing(CaptureRunner):
            def preflight(self, settings):
                raise ValueError("refused by preflight")

        calls.clear()
        with self.assertRaises(ValueError) as caught:
            minimize(fun, [1., 2.], runner=Refusing(), options={"maxfev": 4})
        self.assertIn("refused by preflight", str(caught.exception))
        self.assertEqual(calls, [])

    # ------------------------------------------------------- global deadline
    def test_task_budget_carries_the_remaining_wall_time(self):
        task = self.capture(wall_time_limit_s=30)
        self.assertLessEqual(task["budgets"]["wall_time_remaining_s"], 30)
        self.assertGreater(task["budgets"]["wall_time_remaining_s"], 0)
        self.assertIsNone(self.capture()["budgets"]["wall_time_remaining_s"])

    def test_initial_evaluation_consumes_the_one_global_wall_budget(self):
        for elapsed, expect_runner in ((7.0, True), (12.0, False)):
            with self.subTest(elapsed=elapsed):
                now = [100.0]

                def slow(x, now=now, elapsed=elapsed):
                    now[0] += elapsed
                    return float(x @ x)

                runner = CaptureRunner()
                with patch("nexteval.engine.episode.time.monotonic",
                           side_effect=lambda now=now: now[0]):
                    result = minimize(slow, [1., 2.], runner=runner,
                                      options={"maxfev": 4, "wall_time_limit_s": 10.0})
                self.assertEqual(result.nfev, 1)
                if expect_runner:
                    self.assertEqual(runner.task["budgets"]["wall_time_remaining_s"], 3.0)
                    self.assertIsNone(result.runner_error)
                    self.assertEqual(result.runner_report["stop"], "completed")
                else:
                    self.assertFalse(hasattr(runner, "task"))
                    self.assertEqual(result.status, 8)
                    self.assertFalse(result.success)
                    self.assertEqual(result.fun, 5.0)

if __name__ == "__main__":
    unittest.main()
