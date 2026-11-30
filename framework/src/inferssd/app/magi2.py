# SPDX-License-Identifier: Apache-2.0
"""Locate the installed Preview driver and run the native engine frontend."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

from inferssd.configuration.settings import host_platform
from inferssd.launch.resources import executable, installed_resources, read_resources


def launch(arguments: Sequence[str]) -> int:
    descriptor = installed_resources()
    deployment = read_resources(descriptor)
    folder = Path(deployment.binary).parent
    runner = folder / "run-magi2-preview.py"
    native = folder / executable(host_platform(), "inferssd-magi2-preview")
    if not runner.is_file() or not native.is_file():
        raise FileNotFoundError("this InferSSD build does not include MAGI-2 Preview")
    result = subprocess.run(
        [sys.executable, str(runner), *arguments, "--native", str(native)], check=False
    )
    return result.returncode
