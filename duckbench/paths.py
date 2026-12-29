"""Where things live. The robot's own repos are expected next to this one, or in $DUCKBENCH_DEPS."""

import os
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUNS = REPO / "runs"
DOCS = REPO / "docs"

DEPS = Path(os.environ.get("DUCKBENCH_DEPS", REPO.parent))
MICRODUCK_RL = DEPS / "microduck_rl"
MICRODUCK_MCP = DEPS / "microduck-mcp"
POLICIES = DEPS / "policies"
