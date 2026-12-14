"""The recovery policy is pure and must not infer provider categories from prose."""
import unittest

from nexteval.agent.contracts import ModelBudgetExhausted, ModelConfigurationError
from nexteval.agent.recovery import is_transient_provider_error, recovery_policy


class TypedFailure(RuntimeError):
    def __init__(self, category, *, retryable=True):
        super().__init__("arbitrary provider message")
        self.category = category
        self.retryable = retryable


class RecoveryPolicyTests(unittest.TestCase):
    def test_hard_limits_never_authorize_fallback_or_retry(self):
        for event in ("wall_time_limit", "model_budget_exhausted", "external_budget_exhausted"):
            decision = recovery_policy(event)
            self.assertEqual(decision.kind, event)
            self.assertFalse(decision.allow_fallback)
            self.assertFalse(decision.retryable)

    def test_only_typed_transient_categories_authorize_retry(self):
        for category in ("auth", "quota", "rate_limit", "transport", "server",
                         "bad_request", "unknown", "bogus"):
            with self.subTest(category=category):
                error = TypedFailure(category)
                decision = recovery_policy("provider_error", error)
                self.assertFalse(decision.allow_fallback)
                self.assertEqual(decision.retryable, category in {"rate_limit", "transport", "server"})
                self.assertEqual(is_transient_provider_error(error), decision.retryable)
                self.assertFalse(recovery_policy(
                    "provider_error", TypedFailure(category, retryable=False)).retryable)

    def test_error_text_and_http_status_never_authorize_retry(self):
        for message in ("Transport error", "HTTP 503 unavailable", "HTTP 429 rate_limit",
                        "HTTP 429 weekly quota exhausted", "Non-JSON response"):
            error = RuntimeError(message)
            error.status_code = 429
            decision = recovery_policy("provider_error", error)
            self.assertEqual(decision.kind, "provider_unknown")
            self.assertFalse(decision.allow_fallback)
            self.assertFalse(decision.retryable)

    def test_only_local_failures_allow_fallback(self):
        for event, error in (("invalid_action", ValueError("bad parameter")),
                             ("policy_error", RuntimeError("local policy bug"))):
            decision = recovery_policy(event, error)
            self.assertTrue(decision.allow_fallback)
            self.assertFalse(decision.retryable)

    def test_budget_configuration_and_wrapped_provider_errors_are_fatal(self):
        for error, kind in (
            (ModelBudgetExhausted("limit"), "model_budget_exhausted"),
            (ModelConfigurationError("config"), "model_configuration_error"),
            (TypedFailure("quota"), "provider_quota"),
        ):
            wrapper = ValueError("policy wrapper")
            wrapper.__cause__ = error
            decision = recovery_policy("invalid_action", wrapper)
            self.assertEqual(decision.kind, kind)
            self.assertFalse(decision.allow_fallback)
            self.assertFalse(decision.retryable)

    def test_exception_cycle_is_bounded(self):
        error = RuntimeError("local")
        error.__cause__ = error
        self.assertTrue(recovery_policy("policy_error", error).allow_fallback)

    def test_unknown_event_fails_closed(self):
        with self.assertRaises(ValueError):
            recovery_policy("typo")


if __name__ == "__main__":
    unittest.main()
