"""Behavioral tests for model-call metering (required test 9)."""
import unittest


from nexteval.agent import ModelRequest
from nexteval.engine.metering import MeteredTextModel, ModelBudgetExhausted
from nexteval.models import FakeTextModel


class MeteredTextModelTests(unittest.TestCase):
    def test_every_complete_is_counted_including_errors(self) -> None:
        events = []
        model = FakeTextModel(["ok-1", RuntimeError("provider down"), "ok-2"])
        meter = MeteredTextModel(model, max_calls=None, max_tokens=None,
                                 on_event=lambda kind, payload: events.append(payload))
        request = ModelRequest(messages=({"role": "user", "content": "hi"},))
        meter.complete(request)
        with self.assertRaises(RuntimeError):
            meter.complete(request)
        meter.complete(request)
        self.assertEqual(meter.accounting.calls, 3)
        self.assertEqual(meter.accounting.errors, 1)
        self.assertEqual(len(events), 3)
        self.assertFalse(events[1]["ok"])
        self.assertIn("provider down", events[1]["error"])

    def test_call_budget_is_consume_before_call(self) -> None:
        model = FakeTextModel(["a", "b"])
        meter = MeteredTextModel(model, max_calls=2, max_tokens=None)
        request = ModelRequest(messages=({"role": "user", "content": "hi"},))
        meter.complete(request)
        meter.complete(request)
        with self.assertRaises(ModelBudgetExhausted):
            meter.complete(request)
        self.assertEqual(meter.accounting.calls, 2)
        self.assertEqual(len(model.requests), 2)

    def test_token_budget_is_trailing(self) -> None:
        model = FakeTextModel(["a" * 400])
        meter = MeteredTextModel(model, max_calls=None, max_tokens=10)
        request = ModelRequest(messages=({"role": "user", "content": "hi"},))
        meter.complete(request)  # Crosses the ceiling; allowed.
        self.assertGreater(meter.accounting.total_tokens, 10)
        with self.assertRaises(ModelBudgetExhausted):
            meter.complete(request)  # The next call is refused.
        self.assertEqual(meter.accounting.calls, 1)


if __name__ == "__main__":
    unittest.main()
