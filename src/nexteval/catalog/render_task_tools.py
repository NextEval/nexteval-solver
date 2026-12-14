"""Regenerate the committed task-tool manual, method tools included.

    python -m nexteval.catalog.render_task_tools > docs/task-tools.md

Lives in the catalog package because it needs the nexteval.toolset/1 registry; the agent
package stays leaf-level.
"""
from __future__ import annotations

import sys

from nexteval.agent.task_tools import campaign_tool_specs, render_markdown
from nexteval.tools.registry import toolset_registry


def render() -> str:
    return render_markdown(campaign_tool_specs(toolset_registry()))


def main() -> int:
    sys.stdout.write(render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
