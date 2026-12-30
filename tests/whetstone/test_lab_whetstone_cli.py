"""whetstone.cli: the platform's own command."""
from __future__ import annotations

import importlib.util

import pytest

from whetstone import cli


def test_every_command_is_a_module_and_an_unknown_one_is_refused(capsys):
    assert all(importlib.util.find_spec(m) for m in cli.COMMANDS.values())
    assert cli.main(["nope"]) == 2 and cli.main(["-h"]) == 0
    with pytest.raises(SystemExit) as e:
        cli.main(["gpu", "-h"])
    assert e.value.code == 0 and "usage: whetstone gpu" in capsys.readouterr().out
