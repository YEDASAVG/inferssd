# SPDX-License-Identifier: Apache-2.0
"""Prepare a Windows Gemma Claude Code companion from the publisher's reviewed glossary."""

import argparse
import json
import re
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

AGENTS = "Available agent types for the Agent tool:"
SKILLS = "The following skills are available for use with the Skill tool:"
ENTRY = re.compile(r"^- [^:\n]+:")


def select_context(context: list[str]) -> list[str]:
    """Keep byte-for-byte phrases in stock order. The live request still carries unmatched text."""
    if context.count(AGENTS) != 1 or context.count(SKILLS) != 1:
        raise ValueError("Expected the reviewed Claude Code agent and skill catalog headings")
    agents, skills = context.index(AGENTS), context.index(SKILLS)
    if agents >= skills:
        raise ValueError("Unexpected Claude Code catalog order")

    # The stock agent descriptions form a contiguous list. Share one reference for
    # adjacent descriptions where possible. A changed list fails the exact match.
    before_skills = context[: agents + 1]
    end = agents + 1
    chunk = ""
    while end < skills and ENTRY.match(context[end]):
        line = context[end]
        joined = chunk + "\n" + line if chunk else line
        if chunk and len(joined.encode()) > 2048:
            before_skills.append(chunk)
            chunk = line
        else:
            chunk = joined
        end += 1
    if chunk:
        before_skills.append(chunk)
    before_skills.extend(context[end : skills + 1])
    selected = [line for line in before_skills if len(line.encode()) >= 64]

    # Installation changes may independently add, delete, or reorder skills. Group
    # only a skill's own continuation lines. An oversized entry stays in the
    # caller's context and occupies no space in the public glossary.
    entries: list[list[str]] = []
    for line in context[skills + 1 :]:
        if ENTRY.match(line):
            entries.append([])
        if not entries:
            raise ValueError("Expected a skill entry after the catalog heading")
        entries[-1].append(line)
    for lines in entries:
        phrase = "\n".join(lines)
        if 64 <= len(phrase.encode()) <= 1024:
            selected.append(phrase)
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reviewed_profile", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists() and output.samefile(args.reviewed_profile):
        parser.error("Use a separate output path for the selected companion")
    publisher = runpy.run_path(str(Path(__file__).with_name("publish-prefix-caches.py")))
    item = {"os": "windows", "app": "claude-code"}
    profile = publisher["agent_profile"](args.reviewed_profile, item)
    profile["context"] = select_context(profile["context"])
    profile.update(canonical_tool_order=True, compact_tool_schemas=True)
    # Match the staged Windows companions byte-for-byte even when prepared on Linux.
    with TemporaryDirectory(dir=output.parent) as staging:
        candidate = Path(staging) / output.name
        with candidate.open("w", encoding="utf-8", newline="\r\n") as stream:
            print(json.dumps(profile, ensure_ascii=False, indent=2), file=stream)
        publisher["agent_profile"](candidate, item)
        candidate.replace(output)


if __name__ == "__main__":
    main()
