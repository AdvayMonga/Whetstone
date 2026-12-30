"""whetstone <command> [args]: the platform's commands, from any repo."""
from __future__ import annotations

import runpy
import sys

COMMANDS = {"gpu": "whetstone.gpu.gpu_job", "records": "whetstone.records.ledger", "jail": "whetstone.sandbox.container"}


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in COMMANDS:
        print(f"usage: whetstone {{{','.join(COMMANDS)}}} ...   (whetstone <command> -h: its arguments)", file=sys.stderr)
        return 0 if argv[:1] in (["-h"], ["--help"]) else 2
    sys.argv = [f"whetstone {argv[0]}", *argv[1:]]
    runpy.run_module(COMMANDS[argv[0]], run_name="__main__")
    return 0
