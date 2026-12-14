"""The built-in task harness must obey the same replay contract as CLI runners."""
import unittest

from nexteval import ModelToolCall, ToolCallingTaskRunner, minimize
from nexteval.models.fake import FakeTextModel, tool_call_reply


def reply(call_id, name="run_line_search", **arguments):
    return tool_call_reply(ModelToolCall(id=call_id, name=name, arguments=arguments))


class TaskReplayTests(unittest.TestCase):
    def solve(self, second):
        model = FakeTextModel([
            reply("action", direction="coordinate", max_evaluations=2),
            second,
            reply("finish", "finalize", reason="done"),
        ])
        return minimize(lambda x: float(x @ x), [1., 2.], model=model,
                        runner=ToolCallingTaskRunner(), options={"maxfev": 10})

    def test_repeated_call_id_never_spends_evaluations_twice(self):
        result = self.solve(reply("action", direction="coordinate", max_evaluations=2))
        self.assertEqual(result.nfev, 3)
        self.assertEqual(result.runner_report["replays_served"], 1)

    def test_same_id_with_changed_arguments_is_a_protocol_error(self):
        result = self.solve(reply("action", direction="coordinate", max_evaluations=3))
        self.assertEqual(result.nfev, 3)
        self.assertEqual(result.status, 9)

    def test_equal_parameters_under_a_new_id_are_a_new_action(self):
        result = self.solve(reply("new-action", direction="coordinate", max_evaluations=2))
        self.assertEqual(result.nfev, 5)
        self.assertEqual(result.status, 7)

    def test_missing_ids_do_not_replay_observations_or_sampling_calls(self):
        for call_id in ("", None):
            for name, arguments, expected_nfev, expected_status in (
                ("get_state", {}, 1, 12),
                ("run_line_search", {"direction": "coordinate", "max_evaluations": 2}, 5, 7),
            ):
                with self.subTest(call_id=call_id, name=name):
                    model = FakeTextModel([
                        reply(call_id, name, **arguments),
                        reply(call_id, name, **arguments),
                        reply(call_id, "finalize", reason="done"),
                    ])
                    result = minimize(lambda x: float(x @ x), [1., 2.], model=model,
                                      runner=ToolCallingTaskRunner(), options={"maxfev": 10})
                    self.assertEqual(result.status, expected_status)
                    self.assertEqual(result.nfev, expected_nfev)
                    self.assertEqual(result.runner_report["tool_calls_made"], 3)
                    self.assertEqual(result.runner_report["replays_served"], 0)

    def test_nonfinite_arguments_are_rejected_without_aborting_the_session(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                model = FakeTextModel([
                    reply("invalid", direction="coordinate", max_evaluations=value),
                    reply("valid", direction="coordinate", max_evaluations=2),
                    reply("finish", "finalize", reason="done"),
                ])
                result = minimize(lambda x: float(x @ x), [1., 2.], model=model,
                                  runner=ToolCallingTaskRunner(), options={"maxfev": 10})
                self.assertEqual(result.status, 7)
                self.assertEqual(result.nfev, 3)
                self.assertEqual(result.runner_report["tool_calls_made"], 3)
                self.assertEqual(result.runner_report["replays_served"], 0)
