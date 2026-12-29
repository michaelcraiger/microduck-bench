"""Which way of building a robot controller needs the least practice?"""

import sys

from duckbench.paths import MICRODUCK_MCP, MICRODUCK_RL

sys.path += [str(MICRODUCK_MCP / "src"), str(MICRODUCK_RL / "scripts")]  # neither is an installable package here
