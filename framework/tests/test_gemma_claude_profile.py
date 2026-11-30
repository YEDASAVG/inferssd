# SPDX-License-Identifier: Apache-2.0

import json
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "select-gemma-claude-profile.py"
selector = runpy.run_path(str(SCRIPT))
AGENTS = selector["AGENTS"]
SKILLS = selector["SKILLS"]
select = selector["select_context"]


def entry(name, length):
    return ("- " + name + ": ").ljust(length, "x")


def test_complete_independent_skills_and_utf8_limits():
    small = entry("small", 63)
    lower = entry("lower", 64)
    upper = entry("upper", 1020) + "\néx"
    assert len(upper.encode()) == 1024
    rows = [
        AGENTS,
        SKILLS,
        small,
        lower,
        *upper.splitlines(),
        *upper.replace("upper", "other").splitlines(),
        "z",
    ]
    assert select(rows) == [lower, upper]


def test_agent_batches_keep_order_and_never_join_an_intervening_block():
    a, b, c = entry("a", 1023), entry("b", 1024), entry("c", 70)
    note = "A separate stock paragraph. " * 3
    first, second = entry("alpha", 80), entry("beta", 100)
    rows = [AGENTS, a, b, c, note, SKILLS, first, second]
    assert select(rows) == [a + "\n" + b, c, note, first, second]


@pytest.mark.parametrize(
    "rows", [[AGENTS], [SKILLS, AGENTS], [AGENTS, SKILLS, SKILLS], [AGENTS, SKILLS, "orphan"]]
)
def test_unrecognized_catalog_structure(rows):
    with pytest.raises(ValueError):
        select(rows)


def test_prepare_from_reviewed_companion_only(tmp_path):
    source = tmp_path / "reviewed.json"
    output = tmp_path / "selected.json"
    paragraph = "Reviewed system paragraph. " * 3
    context = [AGENTS, SKILLS, entry("document", 128), entry("export", 1025)]
    profile = {"version": 1, "app": "claude-code", "base": [paragraph], "context": context}
    source.write_text(json.dumps(profile), encoding="utf-8")
    argv = [sys.executable, str(SCRIPT), str(source), str(output)]
    subprocess.run(argv, check=True)
    expected = output.read_bytes()
    assert expected.splitlines(keepends=True) == [line + b"\r\n" for line in expected.splitlines()]
    assert json.loads(expected) == {
        **profile,
        "context": [context[2]],
        "canonical_tool_order": True,
        "compact_tool_schemas": True,
    }
    assert json.loads(source.read_bytes()) == profile
    subprocess.run(argv, check=True)
    assert output.read_bytes() == expected
    for invalid in (
        {"messages": [], "tools": []},
        {**profile, "app": "codex"},
        {**profile, "context": [*context, r"C:\Users\Private\local-skill-configuration"]},
    ):
        source.write_text(json.dumps(invalid), encoding="utf-8")
        assert subprocess.run(argv, capture_output=True).returncode != 0
        assert output.read_bytes() == expected


def test_preserve_reviewed_input_with_hard_linked_output(tmp_path):
    source = tmp_path / "reviewed.json"
    output = tmp_path / "selected.json"
    profile = {
        "version": 1,
        "app": "claude-code",
        "base": ["Reviewed system paragraph. " * 3],
        "context": [AGENTS, SKILLS],
    }
    source.write_text(json.dumps(profile), encoding="utf-8")
    reviewed = source.read_bytes()
    os.link(source, output)
    result = subprocess.run([sys.executable, str(SCRIPT), source, output], capture_output=True)
    assert result.returncode != 0
    assert source.read_bytes() == reviewed


def test_reject_oversized_selected_companion_before_replacing_output(tmp_path):
    source = tmp_path / "reviewed.json"
    output = tmp_path / "selected.json"
    profile = {
        "version": 1,
        "app": "claude-code",
        "base": [letter * 65536 for letter in "abcdefg"] + ["h" * 65340],
        "context": [AGENTS, SKILLS],
    }
    # The compact input fits. The selected, indented Windows file exceeds 512 KiB.
    source.write_text(json.dumps(profile, separators=(",", ":")), encoding="utf-8")
    assert source.stat().st_size <= 512 * 1024
    output.write_bytes(b"previous companion")
    result = subprocess.run([sys.executable, str(SCRIPT), source, output], capture_output=True)
    assert result.returncode != 0
    assert b"512 KiB" in result.stderr
    assert output.read_bytes() == b"previous companion"
