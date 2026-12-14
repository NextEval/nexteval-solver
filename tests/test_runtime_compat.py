"""Exact runtime pins fail before evaluation; profiles survive packaging."""
import os
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from nexteval import ClaudeCodeTaskRunner, CodexTaskRunner, minimize
from nexteval.interop.runtime_compat import (
    claude_runtime,
    runtime_profiles,
    runtime_receipt,
    validate_runtime_pins,
)


class RuntimeCompatibilityTests(unittest.TestCase):
    @unittest.skipIf(os.name == "nt", "POSIX executable wrapper")
    def test_claude_probe_inherits_environment_and_applies_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "nexteval-test-python").symlink_to(sys.executable)
            cli = root / "claude"
            cli.write_text(
                "#!/usr/bin/env nexteval-test-python\n"
                "import os\n"
                "assert os.environ['HOME'] == os.environ['EXPECTED_HOME']\n"
                "assert os.environ['PROBE_OVERRIDE'] == 'mapped'\n"
                "print('2.1.280 (Claude Code)')\n"
            )
            cli.chmod(0o755)
            runner = ClaudeCodeTaskRunner(
                cli_path=str(cli), env_from={"PROBE_OVERRIDE": "PROBE_SOURCE"},
                runtime_versions={"sdk": "0.2.158", "cli": "2.1.280"})
            with patch.dict(os.environ, {
                "PATH": directory, "HOME": directory, "EXPECTED_HOME": directory,
                "PROBE_OVERRIDE": "parent", "PROBE_SOURCE": "mapped",
            }), patch("nexteval.interop.claude_task._import_sdk",
                      return_value=types.SimpleNamespace()), patch(
                      "nexteval.interop.claude_task._sdk_version", return_value="0.2.158"):
                runner.preflight()
            self.assertEqual(runner._runtime_compatibility["matched_profiles"], ["recommended"])

    def test_installation_extras_match_manifest(self):
        try:
            import tomllib
        except ImportError:
            import tomli as tomllib
        metadata = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
        extras = metadata["project"]["optional-dependencies"]
        for profile, extra in (("recommended", "claude-code"), ("legacy", "claude-code-legacy")):
            version = runtime_profiles()[profile]["claude-code"]["sdk"]
            self.assertEqual(extras[extra], [f"claude-agent-sdk=={version}"])

    def test_profiles_match_exactly_and_unknown_versions_are_not_certified(self):
        profiles = runtime_profiles()
        for name in ("recommended", "legacy"):
            for harness, versions in profiles[name].items():
                receipt = runtime_receipt(harness, versions, versions)
                self.assertEqual(receipt["matched_profiles"], [name])
                self.assertFalse(receipt["live_provider_verified"])
        self.assertFalse(runtime_receipt("codex", {"cli": "9.9.9"}, {})[
            "version_profile_matched"])

    def test_pins_are_exact_and_component_specific(self):
        for value in ("0.156.1", {"cli": ">=0.154"}, {"cli": None}, {"sdk": "0.2.158"}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_runtime_pins(value, components=("cli",))
        for runner in (ClaudeCodeTaskRunner, CodexTaskRunner):
            with self.assertRaises(ValueError):
                runner(model="test", runtime_versions={"unknown": "1.0.0"})

    def test_codex_pin_mismatch_precedes_objective(self):
        calls = []
        runner = CodexTaskRunner(model="test", runtime_versions={"cli": "0.156.1"})
        with patch.object(runner, "_binary", return_value="/fake/codex"), patch(
                "nexteval.interop.codex_task.subprocess.run",
                return_value=subprocess.CompletedProcess([], 0, "codex-cli 0.154.0\n", "")):
            with self.assertRaisesRegex(ValueError, "version mismatch"):
                minimize(lambda x: calls.append(x) or 1., [1.], runner=runner)
        self.assertFalse(calls)

    def test_prerelease_does_not_satisfy_stable_pin(self):
        runner = CodexTaskRunner(model="test", runtime_versions={"cli": "0.156.1"})
        with patch.object(runner, "_binary", return_value="/fake/codex"), patch(
                "nexteval.interop.codex_task.subprocess.run",
                return_value=subprocess.CompletedProcess([], 0, "codex-cli 0.156.1-beta.1\n", "")):
            with self.assertRaisesRegex(ValueError, "version mismatch"):
                runner.preflight()

    def test_claude_selects_bundled_cli_and_exact_pair(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory)
            binary = package / "_bundled" / "claude"
            binary.parent.mkdir()
            binary.touch()
            sdk = types.SimpleNamespace(__file__=str(package / "__init__.py"))
            with patch("nexteval.interop.runtime_compat.subprocess.run", return_value=
                       subprocess.CompletedProcess([], 0, "2.1.280 (Claude Code)\n", "")) as run:
                path, receipt = claude_runtime(sdk, None, {}, "0.2.158", {"cli": "2.1.280"})
            self.assertEqual(Path(path), binary.resolve())
            self.assertEqual(run.call_args.args[0], [str(binary), "--version"])
            self.assertEqual(receipt["matched_profiles"], ["recommended"])

    def test_claude_pin_mismatch_precedes_objective(self):
        calls = []
        sdk = types.SimpleNamespace()
        runner = ClaudeCodeTaskRunner(runtime_versions={"cli": "2.1.280"})
        with patch("nexteval.interop.claude_task._import_sdk", return_value=sdk), patch(
                "nexteval.interop.runtime_compat.shutil.which", return_value="/fake/claude"), patch(
                "nexteval.interop.runtime_compat.subprocess.run", return_value=
                subprocess.CompletedProcess([], 0, "2.1.259 (Claude Code)\n", "")):
            with self.assertRaisesRegex(ValueError, "version mismatch"):
                minimize(lambda x: calls.append(x) or 1., [1.], runner=runner)
        self.assertFalse(calls)
