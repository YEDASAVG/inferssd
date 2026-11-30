import json
import os
import shutil
import subprocess
import time
import pytest
from openai import OpenAI
from utils import *

server: ServerProcess

@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.tinyllama2()

def test_responses_with_openai_library():
    global server
    server.start()
    client = OpenAI(api_key="dummy", base_url=f"http://{server.server_host}:{server.server_port}/v1")
    res = client.responses.create(
        model="gpt-4.1",
        input=[
            {"role": "system", "content": "Book"},
            {"role": "user", "content": "What is the best book"},
        ],
        max_output_tokens=8,
        temperature=0.8,
    )
    assert res.id.startswith("resp_")
    assert res.output[0].id is not None
    assert res.output[0].id.startswith("msg_")
    assert match_regex("(Suddenly)+", res.output_text)

def test_responses_stream_with_openai_library():
    global server
    server.start()
    client = OpenAI(api_key="dummy", base_url=f"http://{server.server_host}:{server.server_port}/v1")
    stream = client.responses.create(
        model="gpt-4.1",
        input=[
            {"role": "system", "content": "Book"},
            {"role": "user", "content": "What is the best book"},
        ],
        max_output_tokens=8,
        temperature=0.8,
        stream=True,
    )

    gathered_text = ''
    resp_id = ''
    msg_id = ''
    for r in stream:
        if r.type == "response.created":
            assert r.response.id.startswith("resp_")
            resp_id = r.response.id
        if r.type == "response.in_progress":
            assert r.response.id == resp_id
        if r.type == "response.output_item.added":
            assert r.item.id is not None
            assert r.item.id.startswith("msg_")
            msg_id = r.item.id
        if (r.type == "response.content_part.added" or
            r.type == "response.output_text.delta" or
            r.type == "response.output_text.done" or
            r.type == "response.content_part.done"):
            assert r.item_id == msg_id
        if r.type == "response.output_item.done":
            assert r.item.id == msg_id

        if r.type == "response.output_text.delta":
            gathered_text += r.delta
        if r.type == "response.completed":
            assert r.response.id.startswith("resp_")
            assert r.response.output[0].id is not None
            assert r.response.output[0].id.startswith("msg_")
            assert gathered_text == r.response.output_text
            assert match_regex("(Suddenly)+", r.response.output_text)

@pytest.mark.parametrize("app", ["chatgpt-desktop", "codex"])
def test_windows_desktop_checkpoint_after_wake(tmp_path, monkeypatch, app):
    monkeypatch.setenv("LLAMA_CACHE", os.environ.get("LLAMA_CACHE", "tmp"))
    monkeypatch.setenv("INFERSSD_IDENTIFIERS_OS", "windows")
    monkeypatch.setenv("LLAMA_ARG_PREFIX_CACHE", str(tmp_path))
    base = "Use these shared Windows Desktop instructions for this test."
    request = {"instructions": base, "input": [
        {"role": "developer", "content": "<app-context>\\n# Codex desktop context\\n</app-context>"},
        {"role": "user", "content": "hi"}], "temperature": 0}
    if app == "codex":
        base = "You are a coding agent running in the Codex CLI. Use the shared instructions."
        request = {"instructions": base, "input": [{"role": "user", "content": "hi"}], "temperature": 0}
        server.jinja = True
        server.chat_template = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"
    server.n_ctx = 512
    server.n_slots = 1
    server.n_predict = -1
    server.sleep_idle_seconds = 1

    def usage(**overrides):
        result = server.make_request("POST", "/v1/responses", data={**request, **overrides})
        assert result.status_code == 200, result.body
        return result.body["usage"]

    server.start()
    ordinary = usage()
    args = server.process.args
    profile = tmp_path / "windows-desktop-profile.json"
    passages = [{"field": "instructions", "text": base}]
    profile.write_text(json.dumps({"version": 1, "passages": passages}))
    if app == "codex":
        profile = tmp_path / "windows-codex-prefix.json"
        profile.write_text(json.dumps({"version": 1, "app": app, "base": [base], "context": []}))
    assert usage(max_output_tokens=1)["input_tokens"] == ordinary["input_tokens"]  # no pack
    server.stop()

    fixture = tmp_path / "public.json"
    fixture.write_text(json.dumps(request))
    staging = tmp_path / "producer"
    producer = subprocess.run([*args, "--build-desktop-prefix", str(fixture), "--cache-disk", str(staging)],
                              capture_output=True, text=True, errors="replace", timeout=120)
    assert producer.returncode == 0, producer.stderr
    checkpoints = list(staging.glob("*.prompt"))
    assert checkpoints
    for checkpoint in checkpoints:
        shutil.copy(checkpoint, tmp_path)
    server.start()
    # Pinned slots bypass disk lookup. The next automatic request should keep this
    # ordinary warm slot instead of discarding it in favour of an indexed checkpoint.
    pinned = usage(max_output_tokens=1, id_slot=0)
    assert pinned["input_tokens"] == ordinary["input_tokens"]
    warm = usage(max_output_tokens=1)
    assert warm["input_tokens"] == ordinary["input_tokens"]
    assert warm["input_tokens_details"]["cached_tokens"] >= warm["input_tokens"] - 1

    # On a fresh slot the installed checkpoint really is the cheaper choice.
    server.stop()
    server.start()
    for after_wake in (False, True):
        if after_wake:
            deadline = time.monotonic() + 15
            while not server.make_request("GET", "/props").body["is_sleeping"]:
                assert time.monotonic() < deadline, "server did not enter sleep"
                time.sleep(0.2)
        matched = usage(max_output_tokens=1)
        expanded = matched["input_tokens"]
        assert ordinary["input_tokens"] < expanded < server.n_ctx
        assert matched["input_tokens_details"]["cached_tokens"] > 0

    # The same admitted checkpoint must not consume space required by the ordinary answer.
    assert usage(max_output_tokens=server.n_ctx - expanded + 1)["input_tokens"] == ordinary["input_tokens"]
    uncapped = usage()
    assert uncapped["input_tokens"] == ordinary["input_tokens"]
    assert uncapped["output_tokens"] == ordinary["output_tokens"]

    server.stop()
    monkeypatch.setenv("LLAMA_ARG_CACHE_TYPE_K", "f32")
    server.start()
    incompatible = usage(max_output_tokens=1)
    assert incompatible["input_tokens"] == ordinary["input_tokens"]
    assert incompatible["input_tokens_details"]["cached_tokens"] == 0

    passages.extend({"field": "skills_instructions", "text": f"- skill-{i}: " + "Inspect the example data. " * 8}
                    for i in range(64))
    if app == "codex":
        profile.write_text(json.dumps({"version": 1, "app": app, "base": [base], "context": [passages[-1]["text"]] * 64}))
    else:
        profile.write_text(json.dumps({"version": 1, "passages": passages}))
    assert usage(max_output_tokens=1)["input_tokens"] == ordinary["input_tokens"]


def test_verified_native_prefix(tmp_path, monkeypatch):
    monkeypatch.setenv("LLAMA_CACHE", os.environ.get("LLAMA_CACHE", "tmp"))
    monkeypatch.setenv("LLAMA_ARG_PREFIX_CACHE", str(tmp_path))
    server.n_ctx = 512
    server.n_slots = 1
    server.start()
    args = server.process.args
    server.stop()

    a = {"instructions": "Read each entry in order. " * 22, "input": "private-first-question"}
    b = {**a, "input": "different-private-verification-question"}
    first, second = tmp_path / "first.json", tmp_path / "second.json"
    first.write_text(json.dumps(a))
    second.write_text(json.dumps(b))
    staging = tmp_path / "staging"

    def build(*options):
        return subprocess.run([*args, "--build-native-prefix", str(first), "--cache-disk", str(staging), *options],
                              capture_output=True, text=True, errors="replace", timeout=120)

    assert build().returncode != 0
    assert build("--verify-prefix-with", str(first)).returncode != 0
    assert not list(staging.glob("*.prompt"))
    # A failed producer can have created its cache lock file. Give the successful producer its own empty directory.
    staging = tmp_path / "verified"
    producer = build("--verify-prefix-with", str(second))
    assert producer.returncode == 0, producer.stderr
    checkpoints = list(staging.glob("*.prompt"))
    assert checkpoints
    for checkpoint in checkpoints:
        shutil.copy(checkpoint, tmp_path)
    server.start()
    # Only the shared system span is needed to resume a third request.
    result = server.make_request("POST", "/v1/responses", data={**a, "input": "third", "max_output_tokens": 1})
    assert result.status_code == 200, result.body
    assert result.body["usage"]["input_tokens_details"]["cached_tokens"] >= 64
