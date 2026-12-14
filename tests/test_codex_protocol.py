"""Vendor event normalization, including fail-closed attribution boundaries."""
import unittest

from nexteval.interop.codex_protocol import CodexToolProtocol


class CodexProtocolTests(unittest.TestCase):
    def setUp(self):
        self.protocol = CodexToolProtocol()

    def window(self, name="exec", response="response-1"):
        self.protocol.raw_item({"type": "custom_tool_call" if name == "exec" else "function_call",
                                "name": name, "call_id": "outer-" + response})
        self.protocol.completed_response(response)

    def child(self, call_id="exec-child", name="get_state", arguments=None):
        arguments = {} if arguments is None else arguments
        self.protocol.started_item({"type": "dynamicToolCall", "id": call_id,
                                    "tool": name, "arguments": arguments}, {name})
        return {"callId": call_id, "tool": name, "arguments": arguments}

    def test_direct_call_has_exact_attribution(self):
        self.protocol.raw_item({"type": "function_call", "call_id": "direct",
                                "name": "get_state", "arguments": "{}"})
        self.protocol.completed_response("response-1")
        self.assertEqual(self.protocol.resolve(self.child("direct")), "response-1")
        self.assertEqual(self.protocol.receipt()["observed_tool_mode"], "direct")

    def test_nested_start_and_completed_window_are_both_required(self):
        callback = self.child()
        self.assertIsNone(self.protocol.resolve(callback))
        self.window()
        self.assertIsNone(self.protocol.resolve({**callback, "callId": "no-start"}))
        self.assertEqual(self.protocol.resolve(callback), "response-1")
        self.assertEqual(self.protocol.receipt()["nested_calls"], 1)
        self.assertFalse(self.protocol.receipt()["nested_parent_response_verified"])

    def test_all_children_share_window_and_replay_keeps_original_allowance(self):
        self.window()
        first, second = self.child("first"), self.child("second")
        self.assertEqual(self.protocol.resolve(first), self.protocol.resolve(second))
        self.window("wait", "response-2")
        self.assertEqual(self.protocol.resolve(first), "response-1")
        self.assertEqual(self.protocol.resolve(self.child("third")), "response-2")
        self.assertEqual(self.protocol.receipt()["nested_calls"], 3)

    def test_text_response_or_new_turn_closes_unresolved_window(self):
        for boundary in (lambda: self.protocol.completed_response("text"),
                         self.protocol.start_turn):
            with self.subTest(boundary=boundary):
                self.window()
                boundary()
                self.assertIsNone(self.protocol.resolve(self.child()))

    def test_changed_start_or_callback_is_rejected(self):
        callback = self.child()
        with self.assertRaisesRegex(ValueError, "start receipt"):
            self.child(arguments={"different": True})
        with self.assertRaisesRegex(ValueError, "differs"):
            self.protocol.resolve({**callback, "arguments": {"different": True}})

    def test_direct_payload_and_carrier_id_cannot_be_forged(self):
        self.window()
        with self.assertRaisesRegex(ValueError, "carrier"):
            self.protocol.resolve(self.child("outer-response-1"))
        self.protocol.raw_item({"type": "function_call", "call_id": "direct",
                                "name": "get_state", "arguments": "{}"})
        self.protocol.completed_response("response-2")
        with self.assertRaisesRegex(ValueError, "upstream call"):
            self.protocol.resolve(self.child("direct", name="finalize"))

    def test_repeated_raw_event_does_not_create_new_allowance(self):
        item = {"type": "custom_tool_call", "name": "exec", "call_id": "outer"}
        self.protocol.raw_item(item)
        self.protocol.completed_response("response-1")
        self.protocol.raw_item(item)
        self.assertFalse(self.protocol.pending)
        with self.assertRaisesRegex(ValueError, "changed"):
            self.protocol.raw_item({**item, "input": "changed"})

    def test_wrong_namespace_or_tool_is_rejected(self):
        for extra in ({"namespace": "foreign"}, {"tool": "shell"}, {"id": 1}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.protocol.started_item({"type": "dynamicToolCall", "id": "id",
                                            "tool": "get_state", "arguments": {}, **extra},
                                           {"get_state"})

