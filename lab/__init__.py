"""The lab: an open environment that measures and grades changes to the engine."""

import os
from pathlib import Path

# the lab's ledger is this checkout's, wherever `lab` is run from
os.environ.setdefault("WHETSTONE_LEDGER", str(Path(__file__).resolve().parents[1] / "local" / "ledger"))
