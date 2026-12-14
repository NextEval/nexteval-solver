"""Regression tests for exploits found by an adversarial review.

Each test here corresponds to a working exploit, not a hypothetical. The theme
of every fix is the same: read-only wrappers are bug containment, not a
sandbox, so the kernel must never read back a value it handed across the
boundary. Control-flow inputs are recomputed from kernel-owned state.
"""
import unittest


from nexteval.engine.metering import MeteredTextModel, PolicyModelHandle


_EMPTY_SCHEMA = {
    "type": "object",
    "properties": {},
    "required": [],
    "additionalProperties": False,
}


class OnePolicy:
    def __init__(self, action):
        self._action = action

    def decide(self, observation, context):
        return self._action

    def describe(self):
        return {"class": "OnePolicy"}


class ModelHandleTests(unittest.TestCase):

    def test_the_meter_still_counts_through_the_handle(self) -> None:
        from nexteval import FakeTextModel, ModelRequest

        meter = MeteredTextModel(FakeTextModel(["ok"], cycle=True), max_calls=2, max_tokens=None)
        handle = PolicyModelHandle(meter)
        request = ModelRequest(messages=({"role": "user", "content": "hi"},))
        handle.complete(request)
        handle.complete(request)
        self.assertEqual(meter.accounting.calls, 2)
        with self.assertRaises(Exception):
            handle.complete(request)


if __name__ == "__main__":
    unittest.main()
