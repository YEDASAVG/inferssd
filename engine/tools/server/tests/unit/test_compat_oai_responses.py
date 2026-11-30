import json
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

@pytest.mark.parametrize("build_profile", [False, True])
def test_windows_desktop_glossary_respects_slot_context(tmp_path, monkeypatch, build_profile):
    monkeypatch.setenv("INFERSSD_IDENTIFIERS_OS", "windows")
    monkeypatch.setenv("INFERSSD_BUILD_PREFIX_PROFILE", "1" if build_profile else "0")
    monkeypatch.setenv("LLAMA_ARG_PREFIX_CACHE", str(tmp_path))
    base = "Use these shared Windows Desktop instructions for this test."
    request = {"instructions": base, "input": [
        {"role": "developer", "content": "<app-context>\n# Codex desktop context\n</app-context>"},
        {"role": "user", "content": "hi"}], "max_output_tokens": 1}
    server.n_ctx = 512
    server.n_slots = 1
    server.start()

    def input_tokens():
        result = server.make_request("POST", "/v1/responses", data=request)
        assert result.status_code == 200, result.body
        return result.body["usage"]["input_tokens"]

    original = input_tokens()
    profile = tmp_path / "windows-desktop-profile.json"
    passages = [{"field": "instructions", "text": base}]
    profile.write_text(json.dumps({"version": 1, "passages": passages}))
    expanded = input_tokens()
    if build_profile:
        assert original < expanded < server.n_ctx
        # The expanded input fits, but only the original leaves the full reply budget.
        request["max_output_tokens"] = server.n_ctx - expanded + 1
        assert input_tokens() == original
        request["max_output_tokens"] = 1
    else:
        assert expanded == original  # no matching native checkpoint is installed
    passages.extend({"field": "skills_instructions", "text": f"- skill-{i}: " + "Inspect the example data. " * 8}
                    for i in range(64))
    profile.write_text(json.dumps({"version": 1, "passages": passages}))
    assert input_tokens() == original
