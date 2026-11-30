import json
from concurrent.futures import ThreadPoolExecutor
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


def test_windows_desktop_live_layout(tmp_path, monkeypatch):
    prefix = tmp_path / "installed"
    prefix.mkdir()
    ordinary_cache = tmp_path / "ordinary"
    monkeypatch.setenv("LLAMA_CACHE", os.environ.get("LLAMA_CACHE", "tmp"))
    monkeypatch.setenv("INFERSSD_IDENTIFIERS_OS", "windows")
    monkeypatch.setenv("LLAMA_ARG_PREFIX_CACHE", str(prefix))
    monkeypatch.setenv("LLAMA_ARG_CACHE_DISK", str(ordinary_cache))
    base = ("Use the shared desktop guidelines for this exercise. " * 20).strip()
    description = "- doc: Read the instructions for working with documents."
    path = "doc/2.4.1/skills/doc/SKILL.md"
    skills = ("<skills_instructions>\n### Skill roots\n- `r3` = `D:/Apps/plugins/cache/team`\n"
              f"### Available skills\n{description} (file: r3/{path})\n</skills_instructions>")
    request = {"instructions": base, "input": [
        {"role": "developer", "content": "<app-context>\n# Codex desktop context\n</app-context>"},
        {"role": "developer", "content": skills},
        {"role": "user", "content": "hi"}], "temperature": 0, "max_output_tokens": 1}
    server.n_slots = 1
    server.kv_unified = True
    server.n_ctx = 2048
    server.n_predict = 900
    server.n_batch = 256
    server.n_ubatch = 256
    server.chat_template = "chatml"

    def reply(**overrides):
        result = server.make_request("POST", "/v1/responses", data={**request, **overrides})
        assert result.status_code == 200, result.body
        return result.body

    server.sleep_idle_seconds = 1
    server.start()
    native = reply(id_slot=0)["usage"]["input_tokens"]
    # Retain a native conversation whose last user turn differs. Its disk state is
    # stronger than the public turn, but weaker than an identical live prompt.
    near_input = [*request["input"][:-1], {"role": "user", "content": "hello there"}]
    reply(id_slot=0, input=near_input)
    deadline = time.monotonic() + 15
    while not server.make_request("GET", "/props").body["is_sleeping"]:
        assert time.monotonic() < deadline, "ordinary checkpoint was not saved"
        time.sleep(0.2)
    ordinary_states = list(ordinary_cache.glob("*.prompt"))
    assert ordinary_states
    args = server.process.args
    server.stop()
    monkeypatch.delenv("LLAMA_ARG_CACHE_DISK")
    server.sleep_idle_seconds = -1
    (prefix / "windows-desktop-profile.json").write_text(json.dumps({"version": 1, "passages": [
        {"field": "instructions", "text": base},
        {"field": "skills_instructions", "text": description, "skill_path": path}]}))
    fixture = tmp_path / "public.json"
    fixture.write_text(json.dumps(request))
    staging = tmp_path / "profiled"
    producer = subprocess.run([*args, "--build-desktop-prefix", str(fixture), "--cache-disk", str(staging)],
                              capture_output=True, text=True, errors="replace", timeout=120)
    assert producer.returncode == 0, producer.stderr
    profiled_states = list(staging.glob("*.prompt"))
    assert profiled_states
    for state in profiled_states:
        shutil.copy(state, prefix)

    server.start()
    fresh = reply()["usage"]
    expanded = fresh["input_tokens"]
    assert expanded > native
    assert fresh["input_tokens_details"]["cached_tokens"] > 0
    # Install an ordinary checkpoint while the expanded layout is still resident.
    for state in ordinary_states:
        shutil.copy(state, prefix / ("native-" + state.name))
    warm = reply()["usage"]
    assert warm["input_tokens"] == expanded
    assert warm["input_tokens_details"]["cached_tokens"] >= expanded - 1

    # Submit the repeat after the only slot has started its long answer. When it
    # becomes idle, its expanded state should beat the ordinary disk checkpoint.
    with ThreadPoolExecutor(max_workers=1) as pool:
        stream = server.make_stream_request("POST", "/v1/responses", data={
            **request, "stream": True, "max_output_tokens": 850, "ignore_eos": True})
        assert next(stream)["type"] == "response.created"
        repeat = pool.submit(reply)
        last = list(stream)[-1]
        assert last["response"]["usage"]["output_tokens"] == 850
        deferred = repeat.result(timeout=30)["usage"]
    assert deferred["input_tokens"] == expanded
    assert deferred["input_tokens_details"]["cached_tokens"] >= expanded - 1

    server.stop()
    server.n_slots = 2
    server.n_ctx = 4096
    server.start()
    constrained = {"max_output_tokens": 32, "grammar": 'root ::= "r3/doc/0.0.0/skills"'}
    expected = "r3/doc/2.4.1/skills"
    def output(response):
        return response["output"][0]["content"][0]["text"]
    assert output(reply(id_slot=0, **constrained)) == expected
    ordinary = reply(**constrained)
    assert ordinary["usage"]["input_tokens"] == native
    assert output(ordinary) == expected
    events = list(server.make_stream_request("POST", "/v1/responses", data={**request, **constrained, "stream": True}))
    assert [e["text"] for e in events if e["type"] == "response.output_text.done"] == [expected]
    assert output(events[-1]["response"]) == expected
    for settings in ({"n": 2}, {"n": 1, "n_cmpl": 2}):
        answers = reply(**settings)
        assert [r["usage"]["input_tokens"] for r in answers] == [native, native]
