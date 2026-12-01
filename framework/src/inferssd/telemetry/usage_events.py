"""The inferssd command's own records in the usage events (docs/usage-events.md).

The server writes the usage events. The command that launches it adds two records of its own:
launch_started, with the run's directory, once that directory holds the launch; and server_failed,
with the message the command prints, when it fails before or around the server. A host that reads
the events then finds the run and learns why a launch failed without reading the command's output.
"""

from __future__ import annotations

import datetime
import json
import os
import secrets
import string
from collections.abc import Mapping
from pathlib import Path
from typing import Any

USAGE_FILE = "usage-events.jsonl"
# The server's limit on an error's length.
ERROR_CHARACTERS = 300

# The command's records are one run of their own, numbered in the order it writes them.
_RUN = "".join(secrets.choice(string.ascii_letters + string.digits) for _ in range(16))
_written = 0


def _append(kind: str, fields: dict[str, Any], environment: Mapping[str, str] = os.environ) -> None:
    """Append a KIND record with FIELDS to the usage events INFERSSD_USAGE_DIR names; nothing when
    it is unset. A record that cannot be written is left out: it never stops the command."""
    global _written
    directory = environment.get("INFERSSD_USAGE_DIR")
    if not directory:
        return
    _written += 1
    record = {
        "event_id": f"{_RUN}:{_written}",
        "type": kind,
        "occurred_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        **fields,
    }
    line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
    try:
        Path(directory).mkdir(parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0)
        descriptor = os.open(Path(directory) / USAGE_FILE, flags, 0o600)
        try:
            os.write(descriptor, line)
        finally:
            os.close(descriptor)
    except OSError:
        pass


def launch_started(run_directory: Path, environment: Mapping[str, str] = os.environ) -> None:
    """The launch's run directory holds its runtime.json; the server starts next."""
    _append("launch_started", {"run_directory": str(run_directory)}, environment)


def server_failed(error: str, environment: Mapping[str, str] = os.environ) -> None:
    """The command failed with ERROR, before or around the server."""
    _append("server_failed", {"error": error[:ERROR_CHARACTERS]}, environment)
