# SPDX-License-Identifier: Apache-2.0

import hashlib
import importlib.util
import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def publisher():
    script = Path(__file__).resolve().parents[2] / "scripts" / "publish-prefix-caches.py"
    spec = importlib.util.spec_from_file_location("prefix_cache_publisher", script)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(tmp_path, monkeypatch, suffix, head="prefix-cache 1|"):
    fingerprint = (head + "this model|old-build" + suffix).encode()
    prompt = (
        struct.pack("<III", 0x4643504C, 1, len(fingerprint)) + fingerprint + struct.pack("<I", 96)
    )
    (tmp_path / "prefix.prompt").write_bytes(prompt)
    entries = tmp_path / "entries.json"
    entries.write_text(
        json.dumps(
            [
                {
                    "file": "prefix.prompt",
                    "engines": ["a" * 40],
                    "os": "windows",
                    "model": "model.gguf",
                    "app": "claude-code",
                    "app_version": "2.1.328",
                }
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["publish-prefix-caches.py", str(entries), "--dry-run"])
    return prompt


def test_rejects_adapted_file_before_contacting_service(publisher, tmp_path, monkeypatch):
    prepare(tmp_path, monkeypatch, "|adapter-cache=1|lora=0123456789abcdef")
    monkeypatch.setattr(
        publisher, "call", lambda *_args: pytest.fail("unexpected release service request")
    )
    with pytest.raises(SystemExit, match="computed with LoRA adapters"):
        publisher.main()


PROVENANCE = "|settings-cache=1|adapter-cache=1"


def test_rejects_file_computed_with_other_settings(publisher, tmp_path, monkeypatch):
    head = "prefix-cache 1|settings=0123456789abcdef|"
    prepare(tmp_path, monkeypatch, PROVENANCE, head=head)
    monkeypatch.setattr(
        publisher, "call", lambda *_args: pytest.fail("unexpected release service request")
    )
    with pytest.raises(SystemExit, match="computed with settings"):
        publisher.main()


def published_entry(prompt):
    digest = hashlib.sha256(prompt).hexdigest()
    return {
        "engines": ["b" * 40],
        "os": "windows",
        "model": "model.gguf",
        "app": "claude-code",
        "app_version": "2.1.328",
        "tokens": 96,
        "size": len(prompt),
        "sha256": digest,
        "url": f"https://cdn.wici.ai/apps/inferssd/prefix-cache-{digest}.prompt",
    }


def set_legacy_inventory(publisher, monkeypatch, entry):
    def inventory(engine):
        assert engine == "a" * 40
        return frozenset({(entry["size"], entry["sha256"])})

    monkeypatch.setattr(publisher, "legacy_prefixes", inventory)


@pytest.mark.parametrize("mismatch", ["sha256", "size", "os", "app_version"])
def test_rejects_unproven_file_missing_exact_published_match(
    publisher, tmp_path, monkeypatch, mismatch
):
    entry = published_entry(prepare(tmp_path, monkeypatch, ""))
    entry[mismatch] = {
        "sha256": "0" * 64,
        "size": entry["size"] + 1,
        "os": "macos",
        "app_version": "2.1.327",
    }[mismatch]
    listing_url = f"{publisher.SERVICE}/config/{publisher.LIST}"
    calls = []

    def call(method, url, *_args):
        calls.append((method, url))
        return 200, json.dumps({"schema": publisher.SCHEMA, "files": [entry]}).encode()

    monkeypatch.setattr(publisher, "call", call)
    with pytest.raises(SystemExit, match="lacks provenance"):
        publisher.main()
    assert calls == [("GET", listing_url)]


def test_provenance_allows_new_publication(publisher, tmp_path, monkeypatch, capsys):
    prompt = prepare(tmp_path, monkeypatch, PROVENANCE)
    monkeypatch.setattr(publisher, "call", lambda *_args: (404, b""))
    publisher.main()
    name = f"prefix-cache-{hashlib.sha256(prompt).hexdigest()}.prompt"
    assert f"would upload {name} ({len(prompt)} bytes, 96 tokens)" in capsys.readouterr().out


@pytest.mark.parametrize("listed", [False, True])
def test_rejects_new_file_without_settings_provenance(publisher, tmp_path, monkeypatch, listed):
    # A file of an engine before the settings provenance may have been computed with other settings.
    entry = published_entry(prepare(tmp_path, monkeypatch, "|adapter-cache=1"))
    entry["sha256"] = "0" * 64
    calls = []

    def call(method, url, *_args):
        calls.append((method, url))
        if not listed:
            return 404, b""
        return 200, json.dumps({"schema": publisher.SCHEMA, "files": [entry]}).encode()

    monkeypatch.setattr(publisher, "call", call)
    with pytest.raises(SystemExit, match="lacks provenance"):
        publisher.main()
    assert calls == [("GET", f"{publisher.SERVICE}/config/{publisher.LIST}")]


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize(
    "other_identity",
    [None, {"os": "macos"}, {"app_version": "2.1.327"}, {"os": "macos", "app_version": "2.1.327"}],
)
@pytest.mark.parametrize("suffix", ["", "|adapter-cache=1"])
def test_adds_engine_to_verified_legacy_entry_without_uploading(
    publisher, tmp_path, monkeypatch, capsys, dry_run, other_identity, suffix
):
    # without the settings provenance, with or without the adapter provenance
    prompt = prepare(tmp_path, monkeypatch, suffix)
    entry = published_entry(prompt)
    set_legacy_inventory(publisher, monkeypatch, entry)
    other_rows = (
        [{**entry, **other_identity, "url": entry["url"] + "?alias=1"}]
        if other_identity is not None
        else []
    )
    expected = {
        "schema": publisher.SCHEMA,
        "files": [*other_rows, {**entry, "engines": ["a" * 40, "b" * 40]}],
    }
    listing_url = f"{publisher.SERVICE}/config/{publisher.LIST}"
    if not dry_run:
        monkeypatch.setattr(sys, "argv", sys.argv[:-1])
        monkeypatch.setenv("APP_VERSIONING_TOKEN", "token")

    calls = []

    def call(method, url, body=None, *_args):
        calls.append((method, url))
        if (method, url) == ("GET", listing_url):
            return 200, json.dumps(
                {"schema": publisher.SCHEMA, "files": [*other_rows, entry]}
            ).encode()
        if (method, url) == ("GET", entry["url"]):
            return 200, prompt
        if (method, url) == ("PUT", listing_url):
            assert json.loads(body) == expected
            return 200, json.dumps({"url": listing_url}).encode()
        pytest.fail(f"unexpected release service request: {method} {url}")

    monkeypatch.setattr(publisher, "call", call)
    publisher.main()
    if dry_run:
        output = capsys.readouterr().out
        assert "would upload" not in output
        assert json.loads(output.split(f"would write {listing_url}:\n", 1)[1]) == expected
        assert calls == [("GET", listing_url)]
    else:
        assert calls == [("GET", listing_url), ("GET", entry["url"]), ("PUT", listing_url)]


@pytest.mark.parametrize("change", [b"x", b"xy"])
def test_does_not_update_legacy_entry_when_cdn_bytes_differ(
    publisher, tmp_path, monkeypatch, change
):
    prompt = prepare(tmp_path, monkeypatch, "")
    entry = published_entry(prompt)
    set_legacy_inventory(publisher, monkeypatch, entry)
    listing_url = f"{publisher.SERVICE}/config/{publisher.LIST}"
    monkeypatch.setattr(sys, "argv", sys.argv[:-1])
    monkeypatch.setenv("APP_VERSIONING_TOKEN", "token")

    def call(method, url, *_args):
        if (method, url) == ("GET", listing_url):
            return 200, json.dumps({"schema": publisher.SCHEMA, "files": [entry]}).encode()
        if (method, url) == ("GET", entry["url"]):
            return 200, prompt[:-1] + change
        pytest.fail(f"unexpected release service request: {method} {url}")

    monkeypatch.setattr(publisher, "call", call)
    with pytest.raises(SystemExit, match="does not serve prefix-cache-"):
        publisher.main()


def test_legacy_import_inventory_is_read_at_the_advertised_engine(
    publisher, tmp_path, monkeypatch, capsys
):
    entry = published_entry(prepare(tmp_path, monkeypatch, ""))
    repository = tmp_path / "engine-source"
    registry = repository / publisher.LEGACY_REGISTRY
    registry.parent.mkdir(parents=True)
    monkeypatch.setattr(publisher, "__file__", str(repository / "scripts/publish-prefix-caches.py"))

    def git(*arguments):
        return subprocess.check_output(
            [
                "git",
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.com",
                "-c",
                "commit.gpgSign=false",
                *arguments,
            ],
            cwd=repository,
            text=True,
        ).strip()

    git("init", "-q")
    other_digest = "0" * 64
    registry.write_text(f'    {{{entry["size"]}, "{other_digest}"}},\n', encoding="utf-8")
    git("add", publisher.LEGACY_REGISTRY)
    git("commit", "-qm", "Name the original legacy asset")
    earlier = git("rev-parse", "HEAD")
    with registry.open("a", encoding="utf-8") as output:
        output.write(f'    {{{entry["size"]}, "{entry["sha256"]}"}},\n')
    git("add", publisher.LEGACY_REGISTRY)
    git("commit", "-qm", "Add the published legacy asset")
    later = git("rev-parse", "HEAD")

    listing_url = f"{publisher.SERVICE}/config/{publisher.LIST}"

    def call(method, url, *_args):
        assert (method, url) == ("GET", listing_url)
        return 200, json.dumps({"schema": publisher.SCHEMA, "files": [entry]}).encode()

    monkeypatch.setattr(publisher, "call", call)
    entries_path = tmp_path / "entries.json"
    entries = json.loads(entries_path.read_text(encoding="utf-8"))
    entries[0]["engines"] = [earlier]
    entries_path.write_text(json.dumps(entries), encoding="utf-8")
    with pytest.raises(
        SystemExit, match=f"not in the legacy import inventory for engine {earlier}"
    ):
        publisher.main()

    entries[0]["engines"] = [later]
    entries_path.write_text(json.dumps(entries), encoding="utf-8")
    publisher.main()
    output = capsys.readouterr().out
    listing = json.loads(output.split(f"would write {listing_url}:\n", 1)[1])
    assert listing["files"] == [{**entry, "engines": sorted([later, "b" * 40])}]


def test_public_desktop_glossary(tmp_path):
    import runpy

    api = runpy.run_path(
        str(Path(__file__).resolve().parents[2] / "scripts" / "publish-prefix-caches.py")
    )
    path = tmp_path / "profile.json"
    item = {"app": "chatgpt-desktop", "os": "windows"}
    profile = {
        "version": 1,
        "passages": [
            {
                "field": "instructions",
                "text": "The common Desktop instructions for this Windows model.",
            }
        ],
    }
    path.write_text(json.dumps(profile))
    assert api["desktop_profile"](path, item) == profile
    profile["passages"][0]["field"] = "permissions instructions"
    path.write_text(json.dumps(profile))
    with pytest.raises(SystemExit, match="invalid Desktop passage"):
        api["desktop_profile"](path, item)


def test_complete_desktop_stock_variants(publisher, tmp_path):
    path = tmp_path / "windows-desktop-profile.json"
    item = {"app": "chatgpt-desktop", "os": "windows"}
    profile = {
        "version": 1,
        "passages": [
            {
                "field": "instructions_stock",
                "text": "First stock version.\n\nUse the short report format.",
            },
            {
                "field": "instructions_stock",
                "text": "Second stock version.\r\n\r\nUse the long report format.",
            },
        ],
    }
    path.write_text(json.dumps(profile))
    assert publisher.desktop_profile(path, item) == profile
    for legacy in ("instructions", "instructions_alias"):
        mixed = {
            **profile,
            "passages": [
                *profile["passages"],
                {"field": legacy, "text": "A legacy Desktop instruction passage."},
            ],
        }
        path.write_text(json.dumps(mixed))
        with pytest.raises(SystemExit, match="cannot mix"):
            publisher.desktop_profile(path, item)


def test_coinstalled_desktop_profiles(publisher):
    first = dict(
        os="windows",
        model="test.gguf",
        app="chatgpt-desktop",
        app_version="1",
        sha256="a" * 64,
        engines=["1" * 40],
        desktop_profile={"version": 1, "passages": ["first"]},
    )
    other = dict(first, sha256="b" * 64, desktop_profile={"version": 1, "passages": ["second"]})
    for version in ("1", "2"):
        with pytest.raises(SystemExit, match="variants installed together"):
            publisher.merged([first], [dict(other, app_version=version)])
    assert len(publisher.merged([first], [dict(other, engines=["2" * 40])])) == 2


def test_agent_profile_conflicts_across_reasoning_variants(publisher, tmp_path):
    item = {
        "app": "claude-code",
        "os": "windows",
        "model": "test.gguf",
        "app_version": "1",
        "engines": ["c" * 40],
    }
    path = tmp_path / "profile.json"
    doc = {
        "version": 1,
        "app": item["app"],
        "base": ["This sample is a public system instruction."],
        "context": [],
    }
    path.write_text(json.dumps(doc))
    first = dict(item, sha256="a" * 64, agent_profile=publisher.agent_profile(path, item))
    second = dict(
        first,
        sha256="b" * 64,
        agent_profile={**doc, "base": ["A second instruction with different text."]},
    )
    with pytest.raises(SystemExit, match="variants installed together"):
        publisher.merged([first], [second])
    separate = dict(second, engines=["d" * 40])
    assert len(publisher.merged([first], [separate])) == 2
    plain = {key: value for key, value in second.items() if key != "agent_profile"}
    for a, b in ((first, plain), (plain, first)):
        with pytest.raises(SystemExit, match="variants installed together"):
            publisher.merged([a], [b])
        with pytest.raises(SystemExit, match="same prefix cache"):
            publisher.merged([a], [dict(b, sha256=a["sha256"])])
    assert len(publisher.merged([first], [dict(plain, engines=["d" * 40])])) == 2
    path.write_text(json.dumps({**doc, "version": True}))
    with pytest.raises(SystemExit, match="wrong agent prefix profile"):
        publisher.agent_profile(path, item)


def test_explicit_profile_on_legacy_cache(publisher, tmp_path, monkeypatch):
    prompt = prepare(tmp_path, monkeypatch, "")
    entry = dict(published_entry(prompt), app="chatgpt-desktop")
    profile = {
        "version": 1,
        "passages": [
            {"field": "instructions", "text": "The public Desktop instructions for this model."}
        ],
    }
    path = tmp_path / "entries.json"
    item = dict(
        json.loads(path.read_text())[0], app="chatgpt-desktop", desktop_profile="profile.json"
    )
    path.write_text(json.dumps([item]))
    (tmp_path / "profile.json").write_text(json.dumps(profile))

    def read_catalog(method, url, *_args):
        assert method == "GET" and url.endswith("config/prefix-cache.json")
        return 200, json.dumps({"schema": publisher.SCHEMA, "files": [entry]}).encode()

    monkeypatch.setattr(publisher, "call", read_catalog)
    with pytest.raises(SystemExit, match="previously published Desktop profile"):
        publisher.main()
    entry["desktop_profile"] = profile
    set_legacy_inventory(publisher, monkeypatch, entry)
    publisher.main()


@pytest.mark.parametrize("app", ["codex", "claude-code", "claude-desktop", "chatgpt-desktop"])
def test_tool_layout_options_in_multivariant_catalog(publisher, tmp_path, monkeypatch, capsys, app):
    first_prompt = prepare(tmp_path, monkeypatch, PROVENANCE)
    entries_path = tmp_path / "entries.json"
    item = dict(json.loads(entries_path.read_text())[0], app=app)
    passage = "This sample is a public system instruction."
    if app == "chatgpt-desktop":
        field = "desktop_profile"
        profile = {
            "version": 1,
            "passages": [
                {"field": "instructions_stock", "text": passage + "\nVersion A."},
                {"field": "instructions_stock", "text": passage + "\r\nVersion B."},
            ],
        }
    else:
        field = "agent_profile"
        profile = {"version": 1, "app": app, "base": [passage], "context": []}
    item[field] = "profile.json"
    second_prompt = first_prompt + b"another public tool variant"
    (tmp_path / "other.prompt").write_bytes(second_prompt)
    entries_path.write_text(json.dumps([item, dict(item, file="other.prompt")]))
    monkeypatch.setattr(publisher, "call", lambda *_args: (404, b""))
    profile_path = tmp_path / "profile.json"
    for options in (
        {},
        {"canonical_tool_order": False},
        {"canonical_tool_order": True, "compact_tool_schemas": False},
        {"canonical_tool_order": True, "compact_tool_schemas": True},
    ):
        if app == "claude-desktop" and options:
            options["portable_tool_paths"] = options["canonical_tool_order"]
        profile_path.write_text(json.dumps({**profile, **options, "unreviewed": "drop"}))
        publisher.main()
        catalog = json.loads(capsys.readouterr().out.split("prefix-cache.json:\n")[1])
        assert [row["sha256"] for row in catalog["files"]] == [
            hashlib.sha256(prompt).hexdigest() for prompt in (first_prompt, second_prompt)
        ]
        assert [row[field] for row in catalog["files"]] == [{**profile, **options}] * 2
    monkeypatch.setattr(publisher, "call", lambda *_args: pytest.fail("unexpected request"))
    invalid = [("canonical_tool_order", value) for value in (1, "false", None)]
    invalid.extend(("compact_tool_schemas", value) for value in (1, "true", None))
    invalid.append(("portable_tool_paths", 1 if app == "claude-desktop" else False))
    for field, value in invalid:
        profile_path.write_text(json.dumps({**profile, field: value}))
        with pytest.raises(SystemExit, match=field):
            publisher.main()


def test_upgrade_populated_catalog_with_omitted_disabled_options(
    publisher, tmp_path, monkeypatch, capsys
):
    first = prepare(tmp_path, monkeypatch, PROVENANCE)
    old_profile = {
        "version": 1,
        "app": "claude-desktop",
        "base": ["A reviewed public instruction for Desktop."],
        "context": [],
    }
    published = dict(published_entry(first), app="claude-desktop", agent_profile=old_profile)
    other = dict(published_entry(first), model="other.gguf")
    current = {"schema": publisher.SCHEMA, "files": [published, other]}
    listing_url = f"{publisher.SERVICE}/config/{publisher.LIST}"

    def read_only(method, url, *_args):
        assert (method, url) == ("GET", listing_url)
        return 200, json.dumps(current).encode()

    monkeypatch.setattr(publisher, "call", read_only)
    profile = {
        **old_profile,
        "canonical_tool_order": False,
        "portable_tool_paths": False,
        "compact_tool_schemas": False,
    }
    profile_file = tmp_path / "profile.json"
    profile_file.write_text(json.dumps(profile))
    entries = tmp_path / "entries.json"
    retry = dict(
        json.loads(entries.read_text())[0], app="claude-desktop", agent_profile="profile.json"
    )
    retry["engines"] = [*published["engines"], *retry["engines"]]
    second = first + b"public variant"
    (tmp_path / "other.prompt").write_bytes(second)
    variant = dict(retry, file="other.prompt")
    for items in ([retry], [variant], [retry, variant]):
        entries.write_text(json.dumps(items))
        publisher.main()
        rows = json.loads(capsys.readouterr().out.split(f"would write {listing_url}:\n")[1])[
            "files"
        ]
        assert other in rows
        installed = [row for row in rows if row["app"] == "claude-desktop"]
        assert all(row["agent_profile"] == profile for row in installed)
        assert [row["sha256"] for row in installed] == [
            published["sha256"],
            *([hashlib.sha256(second).hexdigest()] if variant in items else []),
        ]
        assert installed[0]["url"] == published["url"]
    # Both same-digest retries and distinct co-installed checkpoints still reject a changed layout.
    profile_file.write_text(json.dumps({**profile, "canonical_tool_order": True}))
    monkeypatch.setattr(sys, "argv", sys.argv[:-1])
    monkeypatch.setenv("APP_VERSIONING_TOKEN", "unused")
    for item, error in ((retry, "same prefix cache"), (variant, "variants installed together")):
        entries.write_text(json.dumps([item]))
        with pytest.raises(SystemExit, match=error):
            publisher.main()


@pytest.mark.parametrize("same_digest", [True, False])
@pytest.mark.parametrize("indent", [None, 2])
def test_shared_profile_fits_native_reader_limit(publisher, tmp_path, same_digest, indent):
    def encode(profile):
        return json.dumps(
            profile, indent=indent, separators=(",", ":") if indent is None else None
        ).encode()

    limit = 512 * 1024
    doc = {
        "version": 1,
        "app": "claude-desktop",
        "base": ["a" * 65536] * 7 + [""],
        "context": [],
        "canonical_tool_order": True,
    }
    doc["base"][-1] = "b" * (limit - len(encode({**doc, "compact_tool_schemas": False})))
    path = tmp_path / "profile.json"
    rows = []
    for flag, prompt in (
        ("compact_tool_schemas", b"first"),
        ("portable_tool_paths", b"first" if same_digest else b"second"),
    ):
        row = dict(published_entry(prompt), app=doc["app"])
        path.write_bytes(encode({**doc, flag: False}))
        row["agent_profile"] = publisher.agent_profile(path, row)
        rows.append(row)

    retained = publisher.merged(rows[:1], rows[1:])
    assert len(retained) == (1 if same_digest else 2)
    shared = retained[0]["agent_profile"]
    assert all(row["agent_profile"] == shared for row in retained)
    assert {k: shared[k] for k in doc} == doc
    assert not shared.get("compact_tool_schemas") and not shared.get("portable_tool_paths")
    assert len(encode(shared)) <= limit
