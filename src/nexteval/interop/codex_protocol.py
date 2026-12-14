"""Normalize direct and Code Mode callbacks without parsing JavaScript.

Codex 0.154/0.156 dynamic callbacks expose thread/turn/call IDs but no parent
response ID for nested tools. Direct calls have exact response attribution.
Nested calls are admitted only in a completed exec/wait response window and
after a matching dynamicToolCall start receipt. The window is a conservative
sampling allowance, NOT a claim about the original parent of a yielded cell.
All nested calls dispatched in that window share one allowance.
"""
from __future__ import annotations

import json

from nexteval.agent.task_session import ExecutedCalls

CODEX_TOOL_PROTOCOL = "nexteval.codex-tool-events/2"


class CodexToolProtocol:
    def __init__(self):
        self.calls = {}
        self.pending = []
        self.responses = {}
        self.started = {}
        self.window = None
        self.nested_calls = 0

    def start_turn(self):
        self.window = None
        self.started.clear()

    def raw_item(self, item):
        kind = item.get("type")
        if kind not in {"function_call", "custom_tool_call"}:
            return
        call_id = item.get("call_id")
        if not isinstance(call_id, str) or not call_id:
            raise ValueError("Missing upstream tool call id")
        name = item.get("name")
        carrier = ((kind == "custom_tool_call" and name == "exec")
                   or (kind == "function_call" and name in {"exec", "wait"}))
        if kind == "custom_tool_call" and not carrier:
            raise ValueError("Unexpected upstream custom tool")
        signature = (kind, name, item.get("input"), item.get("arguments"))
        if call_id in self.calls:
            if self.calls[call_id][0] != signature:
                raise ValueError("An upstream tool id changed its payload")
            return
        self.calls[call_id] = (signature, carrier)
        self.pending.append(call_id)

    def completed_response(self, response_id):
        carrier = False
        for call_id in self.pending:
            previous = self.responses.get(call_id)
            if previous is not None and previous != response_id:
                raise ValueError("A tool call was attributed to two responses")
            self.responses[call_id] = response_id
            carrier |= self.calls[call_id][1]
        self.pending.clear()
        self.window = response_id if carrier else None

    @staticmethod
    def payload(name, arguments):
        if isinstance(arguments, str):
            arguments = json.loads(arguments)
        return ExecutedCalls.payload_key(name, arguments)

    def started_item(self, item, allowed):
        if item.get("type") != "dynamicToolCall":
            return
        call_id, name = item.get("id"), item.get("tool")
        if (not isinstance(call_id, str) or not call_id or name not in allowed
                or item.get("namespace")):
            raise ValueError("Unexpected dynamic-tool start receipt")
        payload = self.payload(name, item.get("arguments"))
        if call_id in self.started and self.started[call_id] != payload:
            raise ValueError("A dynamic-tool start receipt changed its payload")
        self.started[call_id] = payload

    def resolve(self, params):
        call_id = params["callId"]
        payload = self.payload(params["tool"], params["arguments"])
        if call_id in self.started and self.started[call_id] != payload:
            raise ValueError("Dynamic-tool callback differs from its start receipt")
        if call_id in self.responses:
            if call_id in self.calls:
                signature, carrier = self.calls[call_id]
                if carrier:
                    raise ValueError("A Code Mode carrier cannot identify a dynamic-tool callback")
                _, name, _, arguments = signature
                if name is not None and (name != params["tool"] or (
                        arguments is not None and self.payload(name, arguments) != payload)):
                    raise ValueError("Dynamic-tool callback differs from its upstream call")
            return self.responses[call_id]
        if self.window is not None and self.started.get(call_id) == payload:
            self.responses[call_id] = self.window
            self.nested_calls += 1
            return self.window
        return None

    def receipt(self):
        direct = any(not carrier for _, carrier in self.calls.values())
        code = any(carrier for _, carrier in self.calls.values())
        return {
            "protocol": CODEX_TOOL_PROTOCOL,
            "observed_tool_mode": "mixed" if direct and code else (
                "code_mode" if code else "direct" if direct else "unknown"),
            "nested_calls": self.nested_calls,
            "direct_attribution": "exact-call-id",
            "nested_attribution": "completed-response-window+dynamic-start",
            "nested_parent_response_verified": False,
        }
