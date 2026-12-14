"""Check a pinned local runtime installation, without login or model calls."""
import argparse
import json

from nexteval import ClaudeCodeTaskRunner, CodexTaskRunner
from nexteval.interop.runtime_compat import runtime_profiles


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=("recommended", "legacy"))
    parser.add_argument("harness", choices=("codex", "claude-code"))
    parser.add_argument("--cli-path")
    args = parser.parse_args()
    pins = runtime_profiles()[args.profile][args.harness]
    options = {"runtime_versions": pins}
    if args.cli_path:
        options["cli_path"] = args.cli_path
    runner = (CodexTaskRunner(model="version-check-only", **options) if args.harness == "codex"
              else ClaudeCodeTaskRunner(**options))
    runner.preflight()
    print(json.dumps(runner.describe()["runtime_compatibility"], indent=2))


if __name__ == "__main__":
    main()
