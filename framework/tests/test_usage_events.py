import json

import pytest

import inferssd.cli
from inferssd.telemetry import usage_events


def records(directory):
    text = (directory / "usage-events.jsonl").read_text("utf-8")
    return [json.loads(line) for line in text.splitlines()]


def test_a_failed_command_says_why_in_the_usage_events(monkeypatch, tmp_path):
    def fail(args):
        raise RuntimeError("host available-memory estimate is below reserve")

    monkeypatch.setenv("INFERSSD_USAGE_DIR", str(tmp_path / "usage"))
    monkeypatch.setattr(inferssd.cli, "run_app", fail)
    with pytest.raises(SystemExit) as ended:
        inferssd.cli.main(["serve", "-m", str(tmp_path / "model.gguf")])
    assert ended.value.code == 2
    (record,) = records(tmp_path / "usage")
    assert record["type"] == "server_failed"
    assert record["error"] == "host available-memory estimate is below reserve"
    run, seq = record["event_id"].split(":")
    assert len(run) == 16 and int(seq) >= 1
    assert record["occurred_at"].endswith("Z")


def test_nothing_is_written_without_a_usage_directory(monkeypatch, tmp_path):
    monkeypatch.delenv("INFERSSD_USAGE_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    usage_events.server_failed("anything")
    assert list(tmp_path.iterdir()) == []


def test_a_record_is_appended_after_the_servers_own(tmp_path):
    loading = '{"event_id":"a:1","type":"server_loading"}\n'
    (tmp_path / "usage-events.jsonl").write_text(loading, "utf-8")
    usage_events.server_failed("x" * 500 + " ünïcode", {"INFERSSD_USAGE_DIR": str(tmp_path)})
    first, second = records(tmp_path)
    assert first["type"] == "server_loading"
    assert second["error"] == "x" * 300


def test_an_unwritable_directory_never_hides_the_error(tmp_path):
    blocked = tmp_path / "file"
    blocked.write_text("")
    usage_events.server_failed("the error", {"INFERSSD_USAGE_DIR": str(blocked / "usage")})


def test_the_launch_names_its_run_directory_and_numbers_the_commands_records(tmp_path):
    environment = {"INFERSSD_USAGE_DIR": str(tmp_path)}
    run_directory = tmp_path / "runs" / "0123abcd"
    usage_events.launch_started(run_directory, environment)
    usage_events.server_failed("owned native execution failed", environment)
    started, failed = records(tmp_path)
    assert started["type"] == "launch_started"
    assert started["run_directory"] == str(run_directory)
    run, seq = started["event_id"].split(":")
    assert failed["event_id"] == f"{run}:{int(seq) + 1}"
