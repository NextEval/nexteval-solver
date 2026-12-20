"""Comprehensive verification suite for NextEval Solver 2.0."""
from __future__ import annotations

import importlib.util
import math
import os
import sys
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path

import numpy as np

from nexteval import (
    CodexWorkspaceRunner,
    ResolvedAutonomy,
    RunnerCapabilities,
    SolverOptions,
    minimize,
    resolve_autonomy,
)
from nexteval.autonomy import LEGACY_GUIDED_CAPABILITIES
from nexteval.bridge.protocol import (
    OP_EVAL,
    RC_REPLAY_CONFLICT,
    RESPONSE_BIT,
    EvalReply,
    recv_frame,
    send_frame,
)
from nexteval.bridge.server import BridgeServer
from nexteval.engine.budget import BudgetLedger
from nexteval.engine.evaluation_service import EvaluationService
from nexteval.engine.history import OptimizationHistory
from nexteval.engine.objective import ObjectiveInvoker
from nexteval.engine.state import OptimizationState
from nexteval.engine.transaction import EvaluationTransaction
from nexteval.runtime import BridgeClient, BudgetExhausted, Ledger, Monitor, primitives
from nexteval.runtime.bundle import write_workspace_runtime
from nexteval.runtime.campaigns import Campaigns


class _InProcessWorkspaceRunner:
    """Deterministic test runner executing a callback directly against the AF_UNIX bridge."""

    uses_external_model = True
    capabilities = RunnerCapabilities(
        supports_guided=True,
        supports_hybrid=True,
        supports_full=True,
        supports_shell=True,
    )

    def __init__(self, fn, *, model="gpt-6.3-astra"):
        self._fn = fn
        self.model = model

    def describe(self):
        return {"class": "_InProcessWorkspaceRunner", "model_requested": self.model}

    def run_workspace(self, spec, socket_path):
        return self._fn(spec, socket_path)


class AutonomyResolutionTests(unittest.TestCase):
    def test_calibrated_tiers_and_overrides(self):
        ws = RunnerCapabilities(True, True, True, True)
        self.assertEqual(resolve_autonomy("auto", capabilities=ws, model_id="openai/gpt-6.3-astra").effective, "full")
        self.assertEqual(resolve_autonomy("auto", capabilities=ws, model_id="gpt-6.1-sol").effective, "hybrid")
        self.assertEqual(resolve_autonomy("auto", capabilities=ws, model_id="gpt-5.6-luna").effective, "guided")
        self.assertEqual(resolve_autonomy("auto", capabilities=ws, model_id="unknown-model-xyz").effective, "guided")
        self.assertEqual(resolve_autonomy("full", capabilities=ws, model_id="gpt-5.6-luna").effective, "full")
        self.assertEqual(resolve_autonomy("auto", capabilities=LEGACY_GUIDED_CAPABILITIES, model_id="gpt-6.3-astra").effective, "guided")

    def test_unsupported_autonomy_refused_before_f_x0(self):
        called = False

        def obj(x):
            nonlocal called
            called = True
            return float(x @ x)

        class LegacyRunner:
            def run(self, task, gw):
                return {"stop": "completed"}
            def describe(self):
                return {"class": "LegacyRunner"}

        with self.assertRaises(ValueError):
            minimize(obj, np.ones(2), runner=LegacyRunner(), autonomy="full", options={"maxfev": 5})
        self.assertFalse(called)

    def test_conflicting_autonomy_arg_and_option_refused_before_f_x0(self):
        called = False

        def obj(x):
            nonlocal called
            called = True
            return float(x @ x)

        runner = _InProcessWorkspaceRunner(lambda s, p: {"stop": "completed"})
        with self.assertRaises(ValueError):
            minimize(obj, np.ones(2), runner=runner, autonomy="full", options={"maxfev": 5, "autonomy": "hybrid"})
        self.assertFalse(called)


class WorkspaceAccountingAndBridgeTests(unittest.TestCase):
    def test_thousands_of_raw_calls_no_200_cap_and_no_step_clamp(self):
        def body(spec, sock):
            c = BridgeClient(sock)
            try:
                # Huge jump (> 1000x initial_radius) must be allowed for raw workspace evals!
                v_far = c.evaluate_point(np.array([1e4, -1e4]))
                self.assertTrue(math.isfinite(v_far))
                # Exceed 200 raw calls cleanly (proving no 200-tool-call cap!)
                for k in range(350):
                    t = (k + 1) / 360.0
                    c.evaluate_point(np.array([1.0 - t, 1.0 - t]))
            finally:
                c.close()
            return {"stop": "completed"}

        res = minimize(
            lambda x: float(np.sum(x ** 2)),
            np.array([1.0, 1.0]),
            runner=_InProcessWorkspaceRunner(body),
            autonomy="full",
            options={"maxfev": 400, "return_evaluation_history": True},
        )
        self.assertEqual(res.nfev, 352)  # x0 + far + 350
        self.assertEqual(len(res.evaluation_history), 352)
        self.assertEqual(res.status, 7)

    def test_exact_budget_ceiling_and_nan_accounting(self):
        def body(spec, sock):
            c = BridgeClient(sock)
            try:
                v1 = c.evaluate_point(np.array([5.0, 5.0]))  # NaN -> consumes 1 FE, returns nan
                self.assertTrue(math.isnan(v1))
                v2 = c.evaluate_point(np.array([0.1, 0.1]))  # consumes 3rd FE (maxfev=3)
                self.assertAlmostEqual(v2, 0.02, places=10)
                with self.assertRaises(BudgetExhausted):
                    c.evaluate_point(np.array([0.0, 0.0]))  # 4th FE refused!
            finally:
                c.close()
            return {"stop": "completed"}

        res = minimize(
            lambda x: float("nan") if x[0] > 4.0 else float(np.sum(x ** 2)),
            np.array([1.0, 1.0]),
            runner=_InProcessWorkspaceRunner(body),
            autonomy="full",
            options={"maxfev": 3, "invalid_eval_limit": 3},
        )
        self.assertIsNone(res.runner_error)
        self.assertEqual(res.nfev, 3)
        self.assertEqual(res.status, 1)
        self.assertAlmostEqual(res.fun, 0.02, places=10)

    def test_bridge_idempotent_replay_conflict_and_concurrency(self):
        calls = 0

        def obj(x):
            nonlocal calls
            calls += 1
            return float(np.sum(x ** 2))

        def body(spec, sock_path):
            import socket
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.connect(sock_path)
            rid = uuid.uuid4().bytes
            p1 = np.array([0.5, -0.5], dtype="<f8").tobytes()
            send_frame(s, OP_EVAL, rid, p1)
            r1 = EvalReply.unpack(recv_frame(s).payload)
            # Exact same request_id + payload -> idempotent replay (0 extra calls!)
            send_frame(s, OP_EVAL, rid, p1)
            r2 = EvalReply.unpack(recv_frame(s).payload)
            self.assertEqual(r1.eval_id, r2.eval_id)
            self.assertAlmostEqual(r1.value, r2.value)
            # Same request_id + different payload -> conflict rejected!
            p2 = np.array([0.2, 0.2], dtype="<f8").tobytes()
            send_frame(s, OP_EVAL, rid, p2)
            r3 = EvalReply.unpack(recv_frame(s).payload)
            self.assertEqual(r3.result_code, RC_REPLAY_CONFLICT)
            s.close()

            # Concurrent multi-client calls serialize cleanly without lost/corrupted records
            errs = []

            def worker(tid):
                try:
                    cli = BridgeClient(sock_path)
                    for j in range(10):
                        cli.evaluate_point(np.array([0.01 * tid, 0.01 * j]))
                    cli.close()
                except Exception as exc:
                    errs.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errs, [])
            return {"stop": "completed"}

        res = minimize(
            obj,
            np.array([1.0, 1.0]),
            runner=_InProcessWorkspaceRunner(body),
            autonomy="full",
            options={"maxfev": 60, "return_evaluation_history": True},
        )
        # x0(1) + p1(1, replayed once) + 4*10(40) = 42 real objective calls
        self.assertEqual(calls, 42)
        self.assertEqual(res.nfev, 42)
        self.assertEqual(len(res.evaluation_history), 42)

    def test_hybrid_campaign_raw_interleaving_and_shared_ledger(self):
        def body(spec, sock):
            c = BridgeClient(sock)
            led = Ledger(c)
            camp = Campaigns(c)
            try:
                r1 = camp.trust_region(max_evaluations=5)
                self.assertTrue(r1["ok"], r1)
                n1 = led.snapshot().n_used
                self.assertGreater(n1, 1)
                # Raw evaluation interleaves on exact same ledger
                c.evaluate_point(np.array([0.02, -0.01]))
                n2 = led.snapshot().n_used
                self.assertEqual(n2, n1 + 1)
                # Subsequent campaign rebuilds cleanly from combined history
                r2 = camp.trust_region(max_evaluations=5)
                self.assertTrue(r2["ok"], r2)
                self.assertGreater(led.snapshot().n_used, n2)
            finally:
                c.close()
            return {"stop": "completed"}

        res = minimize(
            lambda x: float((x[0] - 0.1) ** 2 + 2.0 * (x[1] + 0.2) ** 2),
            np.array([1.5, -1.2]),
            runner=_InProcessWorkspaceRunner(body, model="gpt-6.1-sol"),
            autonomy="hybrid",
            options={"maxfev": 30},
        )
        self.assertLess(res.fun, 0.05)
        self.assertEqual(res.autonomy["effective"], "hybrid")

    def test_workspace_fallback_opt_in_and_default_off(self):
        # Default off: runner exits after 1 eval -> status 7, budget NOT spent by fallback
        def one_step(spec, sock):
            c = BridgeClient(sock)
            c.evaluate_point(np.array([0.5, 0.5]))
            c.close()
            return {"stop": "wall-timeout"}

        res_off = minimize(
            lambda x: float(x @ x),
            np.array([1.0, 1.0]),
            runner=_InProcessWorkspaceRunner(one_step),
            autonomy="full",
            options={"maxfev": 15, "workspace_fallback": False},
        )
        self.assertEqual(res_off.nfev, 2)
        self.assertEqual(res_off.status, 8)

        # Opt-in fallback: spends remaining budget on the same ledger without double spend
        res_on = minimize(
            lambda x: float(x @ x),
            np.array([1.0, 1.0]),
            runner=_InProcessWorkspaceRunner(one_step),
            autonomy="full",
            options={"maxfev": 15, "workspace_fallback": True},
        )
        self.assertEqual(res_on.nfev, 15)
        self.assertLess(res_on.fun, res_off.fun)


class MonitorAndPrimitivesTests(unittest.TestCase):
    def test_monitor_identifiability_counterexample_and_purity(self):
        """Codex's exact cross-term counterexample: f_pm(x) = x1+x2 + 0.5 x^T [[1, ±0.99],[±0.99, 1]] x."""
        pts = [
            np.array([0.0, 0.0]),
            np.array([1.0, 0.0]),
            np.array([0.0, 1.0]),
            np.array([-1.0, 0.0]),
            np.array([0.0, -1.0]),
        ]

        def f_plus(x):
            H = np.array([[1.0, 0.99], [0.99, 1.0]])
            return float(x[0] + x[1] + 0.5 * x @ H @ x)

        captured = {}

        def body(spec, sock):
            old_ep = os.environ.get("NEXTEVAL_SOCKET")
            os.environ["NEXTEVAL_SOCKET"] = sock
            telemetry._COUNTS.clear()
            c = BridgeClient(sock)
            led = Ledger(c)
            mon = Monitor(led)
            try:
                for p in pts[1:]:
                    c.evaluate_point(p)
                n_before = led.n_used
                rep = mon.report()
                n_after = led.n_used
                # Purity: zero extra FE
                self.assertEqual(n_before, n_after)
                captured["text"] = rep.text
                captured["data"] = rep.data
                # Honest identifiability: cross_terms MUST be unresolved!
                self.assertFalse(rep.data["geometry"]["cross_terms_identified"])
                self.assertEqual(rep.data["geometry"]["cross_rank"], 0)
                self.assertEqual(rep.data["opportunity"]["evidence_label"], "curvature-uncertain")
                # Honest noise: zero repeats -> pooled_sigma is None, NEVER 0.0!
                self.assertIsNone(rep.data["noise"]["pooled_sigma"])
                self.assertEqual(rep.data["noise"]["degrees_of_freedom"], 0)
                self.assertIn("?(df=0)", rep.text)
                # Compact 60-100 tokens check (< 500 chars)
                self.assertLess(len(rep.text), 420)

                # Now ask geometry() for 1 point -> MUST resolve cross term!
                g_pts = primitives.geometry(led.snapshot(), count=1, seed=0)
                self.assertEqual(len(g_pts), 1)
                c.evaluate_point(g_pts[0])
                rep2 = mon.report()
                self.assertTrue(rep2.data["geometry"]["cross_terms_identified"])
                self.assertEqual(rep2.data["opportunity"]["evidence_label"], "curvature-supported")
            finally:
                c.close()
            return {"stop": "completed"}

        minimize(
            f_plus,
            pts[0],
            runner=_InProcessWorkspaceRunner(body),
            autonomy="full",
            options={"maxfev": 20},
        )

    def test_primitives_rotational_equivariance_and_trust_region_ask_tell(self):
        rng = np.random.default_rng(42)
        A = rng.normal(size=(3, 3))
        Q, _ = np.linalg.qr(A)
        H_true = np.diag([1.0, 10.0, 50.0])
        g_true = np.array([1.2, -0.7, 0.4])

        def f_base(x):
            return float(g_true @ x + 0.5 * x @ H_true @ x)

        def f_rot(z):
            return f_base(Q.T @ z)

        # Sample identical rotated point sets
        X_base = np.vstack([np.zeros((1, 3)), rng.normal(size=(15, 3))])
        F_base = np.array([f_base(x) for x in X_base])
        X_rot = X_base @ Q.T
        F_rot = np.array([f_rot(z) for z in X_rot])

        from nexteval.runtime.ledger import LedgerSnapshot

        def make_snap(X, F):
            return LedgerSnapshot(
                X=X, F=F, valid=np.ones(len(F), bool), eval_ids=np.arange(1, len(F) + 1),
                sources=("t",) * len(F), x0=X[0], maxfun=50, n_used=len(F), remaining=50 - len(F),
                ledger_version=len(F), observation_policy={"objective_noise": "none", "cache_evaluations": False},
            )

        m_base = primitives.fit(make_snap(X_base, F_base), center=np.zeros(3), radius=1.0, kind="quadratic")
        m_rot = primitives.fit(make_snap(X_rot, F_rot), center=np.zeros(3), radius=1.0, kind="quadratic")
        np.testing.assert_allclose(Q @ m_base.g, m_rot.g, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(Q @ m_base.H @ Q.T, m_rot.H, rtol=1e-6, atol=1e-6)
        np.testing.assert_allclose(Q @ m_base.step(1.0), m_rot.step(1.0), rtol=1e-6, atol=1e-6)

        # TrustRegion ask/tell + state_dict/from_state round-trip
        snap0 = make_snap(np.array([[2.0, -1.5, 1.0]]), np.array([f_base(np.array([2.0, -1.5, 1.0]))]))
        tr = primitives.TrustRegion(snap0, radius=1.0, seed=0)
        for step_i in range(18):
            prop = tr.ask()
            val = f_base(prop.x)
            tr.tell(prop, val)
            if step_i == 6:
                sd = tr.state_dict()
                tr = primitives.TrustRegion.from_state(sd, tr._current_snapshot())
        xb, fb = tr._current_snapshot().best()
        self.assertLess(fb, f_base(np.array([2.0, -1.5, 1.0])) - 0.5)

    def test_true_ablation_enforcement_in_workspace_runtime_bundle(self):
        with tempfile.TemporaryDirectory() as td:
            p_led = write_workspace_runtime(Path(td) / "led", assistance="ledger", allow_campaigns=False)
            src_led = p_led.read_text(encoding="utf-8")
            self.assertNotIn("monitor", src_led)
            self.assertNotIn("primitives", src_led)
            self.assertNotIn("campaigns", src_led)

            p_mon = write_workspace_runtime(Path(td) / "mon", assistance="monitor", allow_campaigns=False)
            src_mon = p_mon.read_text(encoding="utf-8")
            self.assertIn("monitor", src_mon)
            self.assertNotIn("primitives", src_mon)
            self.assertNotIn("campaigns", src_mon)

            p_hyb = write_workspace_runtime(Path(td) / "hyb", assistance="primitives", allow_campaigns=True)
            src_hyb = p_hyb.read_text(encoding="utf-8")
            self.assertIn("monitor", src_hyb)
            self.assertIn("primitives", src_hyb)
            self.assertIn("campaigns", src_hyb)




class RC2RobustnessTests(unittest.TestCase):
    def test_relative_noise_and_extreme_scale_monitor(self):
        from nexteval.runtime.ledger import LedgerSnapshot

        # Multiplicative noise 1e-3 at f=1e6 and f=10 -> sigma_rel ~ 1e-3 (NOT 1e3!)
        X = np.array([
            [0.0, 0.0], [0.0, 0.0], [0.0, 0.0],
            [1.0, 0.0], [1.0, 0.0],
            [0.0, 1.0],
        ], dtype=float)
        F = np.array([1e6, 1e6 * 1.001, 1e6 * 0.999, 10.0, 10.01, -0.04], dtype=float)
        snap = LedgerSnapshot(
            X=X, F=F, valid=np.ones(len(F), bool), eval_ids=np.arange(1, len(F) + 1),
            sources=("t",) * len(F), x0=X[0], maxfun=100, n_used=len(F), remaining=94,
            ledger_version=len(F), observation_policy={"objective_noise": "unknown", "cache_evaluations": False},
        )
        mon = Monitor(None)  # type: ignore[arg-type]
        rep = mon.report(snapshot=snap)
        # Default text MUST be a single compact line without TR_df or cross_terms spam
        self.assertEqual(len(rep.text.splitlines()), 1)
        self.assertNotIn("TR_df", rep.text)
        self.assertNotIn("cross ", rep.text)
        self.assertIn("sigma_rel", rep.text)
        self.assertIn("extreme_scale", rep.text)
        # Relative sigma is ~1e-3, NOT poisoned to ~1e3!
        sr = rep.data["noise"]["sigma_rel"]
        self.assertIsNotNone(sr)
        self.assertLess(sr, 5e-3)
        self.assertGreater(sr, 1e-4)
        # Extreme scale skips misleading raw OOS / TR_df
        self.assertTrue(rep.data["scale"]["extreme_scale"])
        self.assertIsNone(rep.data["opportunity"]["predicted_reduction"])
        # details=True includes geometry & identifiability
        rep_d = mon.report(snapshot=snap, details=True)
        self.assertGreaterEqual(len(rep_d.text.splitlines()), 3)

    def test_asinh_huber_fit_on_extreme_signed_scale_and_outlier(self):
        from nexteval.runtime.ledger import LedgerSnapshot

        rng = np.random.default_rng(7)
        # Signed objective spanning -0.04 to 1e9 with one massive outlier
        X = np.vstack([np.zeros((1, 2)), rng.normal(scale=0.5, size=(12, 2))])
        F = np.array([float(np.exp(12.0 * np.sum(x ** 2)) - 1.04) for x in X])
        F[3] = 1e10  # extreme spike
        snap = LedgerSnapshot(
            X=X, F=F, valid=np.ones(len(F), bool), eval_ids=np.arange(1, len(F) + 1),
            sources=("t",) * len(F), x0=X[0], maxfun=100, n_used=len(F), remaining=87,
            ledger_version=len(F), observation_policy={"objective_noise": "unknown", "cache_evaluations": False},
        )
        m = primitives.fit(snap, center=np.zeros(2), radius=1.0, kind="auto")
        self.assertEqual(m.response_transform, "asinh")
        self.assertTrue(np.all(np.isfinite(m.g)))
        self.assertTrue(np.all(np.isfinite(m.H)))
        step = m.step(1.0)
        self.assertTrue(np.all(np.isfinite(step)))
        self.assertLessEqual(float(np.linalg.norm(step)), 1.0 + 1e-9)

    def test_trust_region_never_halves_radius_on_strict_improvement(self):
        from nexteval.runtime.ledger import LedgerSnapshot
        from nexteval.runtime.primitives import Proposal

        snap = LedgerSnapshot(
            X=np.array([[1.0, 1.0]]), F=np.array([10.0]), valid=np.array([True]),
            eval_ids=np.array([1]), sources=("t",), x0=np.array([1.0, 1.0]),
            maxfun=50, n_used=1, remaining=49, ledger_version=1,
            observation_policy={"objective_noise": "unknown", "cache_evaluations": False},
        )
        tr = primitives.TrustRegion(snap, radius=1.0)
        # Huge model overprediction (predicted_reduction=1000), tiny actual strict improvement (10.0 -> 9.99)
        prop = Proposal(
            x=np.array([0.9, 0.9]), kind="model_step", radius=1.0,
            predicted_reduction=1000.0, step_norm=0.14, model_credible=False,
        )
        out = tr.tell(prop, 9.99)
        self.assertTrue(out["improved"])
        self.assertEqual(tr.radius, 1.0)  # MUST NOT halve!




class RC4AuditFixTests(unittest.TestCase):
    def test_finalize_does_not_deadlock(self):
        def body(spec, sock):
            c = BridgeClient(sock)
            try:
                c.evaluate_point(np.array([0.2, 0.2]))
                st = c.finalize("done")
                self.assertEqual(st["status"], 7)
            finally:
                c.close()
            return {"stop": "completed"}

        res = minimize(
            lambda x: float(x @ x),
            np.ones(2),
            runner=_InProcessWorkspaceRunner(body),
            autonomy="full",
            options={"maxfev": 10},
        )
        self.assertIsNone(res.runner_error)
        self.assertEqual(res.status, 7)

    def test_primitives_dir_is_clean_and_true_telemetry_counts_real_calls(self):
        self.assertEqual(dir(primitives), ["TrustRegion", "fit", "geometry", "replicates"])
        from nexteval.runtime import telemetry

        # Nested monitor.report() calls fit/replicates internally but MUST NOT inflate primitives.* counts!
        def body(spec, sock):
            old_ep = os.environ.get("NEXTEVAL_SOCKET")
            os.environ["NEXTEVAL_SOCKET"] = sock
            telemetry._COUNTS.clear()
            c = BridgeClient(sock)
            led = Ledger(c)
            mon = Monitor(led)
            try:
                c.evaluate_point(np.array([0.5, 0.0]))
                c.evaluate_point(np.array([0.0, 0.5]))
                mon.report()
                # Explicitly call primitives.fit once
                primitives.fit(led.snapshot())
                telemetry.flush()
            finally:
                c.close()
                if old_ep is None: os.environ.pop("NEXTEVAL_SOCKET", None)
                else: os.environ["NEXTEVAL_SOCKET"] = old_ep
            return {"stop": "completed"}

        res = minimize(
            lambda x: float(x @ x),
            np.ones(2),
            runner=_InProcessWorkspaceRunner(body),
            autonomy="full",
            options={"maxfev": 10},
        )
        self.assertIsNone(res.runner_error)
        self.assertGreaterEqual(res.telemetry.get("monitor.report", 0), 1)
        self.assertGreaterEqual(res.telemetry.get("primitives.fit", 0), 1)
        self.assertEqual(res.telemetry.get("primitives.TrustRegion", 0), 0)

    def test_fifo_rejects_symlink_and_regular_file_and_survives_dead_reader(self):
        from nexteval.bridge.fifo import FifoBridgeServer

        td = Path(tempfile.mkdtemp(prefix="nx-fifo-sec-"))
        opts = SolverOptions(maxfev=10)
        h = OptimizationHistory()
        b = BudgetLedger(10)
        tx = EvaluationTransaction(ObjectiveInvoker(lambda x: float(x @ x), (), 2), b, h, lambda *a: None, cache_evaluations=False)
        st = OptimizationState(run_id="sec", dimension=2, budget=b, history=h, radius=1.0, initial_radius=1.0)
        svc = EvaluationService(state=st, transaction=tx, options=opts, x0=np.ones(2), started_monotonic=time.monotonic(), observation_policy={}, capabilities={})
        ipc = td / "ipc"
        srv = FifoBridgeServer(ipc, svc)
        srv.start()
        try:
            # Create a regular file and symlink pretending to be resp.* -> server MUST refuse them!
            (ipc / "resp.fakefile").write_text("x")
            os.symlink("/etc/hosts", ipc / "resp.symlink")
            with self.assertRaises(Exception):
                srv._validate_and_open_resp_fd("resp.fakefile")
            with self.assertRaises(Exception):
                srv._validate_and_open_resp_fd("resp.symlink")
            with self.assertRaises(Exception):
                srv._validate_and_open_resp_fd("../escape")

            # Normal client still succeeds cleanly over FIFO
            cli = BridgeClient(srv.endpoint)
            val = cli.evaluate_point(np.array([0.5, 0.5]))
            self.assertAlmostEqual(val, 0.5)
            cli.close()
        finally:
            srv.stop()
            import shutil
            shutil.rmtree(td, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
