# Prefix caches

A coding agent starts every conversation with the same context: its system prompt and its tools, 10k to 50k tokens.
The server keeps the state after that shared prefix in its prompt cache, so only the first request on a machine
waits for it. A prefix cache is that state computed once, elsewhere, for a model, and downloaded with it: the first
request of Claude Code or Codex then starts after the prefix too.

## What makes a prefix cache usable

A prefix cache is a cached prompt file (`*.prompt`, the format of `--cache-disk`) whose tokens are the shared prefix
of an app's requests as the server renders them. The server uses one only when a request starts with exactly those
tokens, so a prefix cache made for another version of an app, another system or another chat template is never
restored; it is just not used.

The state in it is what the model computed for those tokens. Another backend, another machine or another build
computes the same values up to rounding, as a GPU and a CPU do, and the server takes those differences as it takes
them between its own prompt passes. A prefix cache is a file of a server's prompt cache on disk, whose fingerprint
is

    prefix-cache 1|<size>:<header hash>,...|<model description>|<build>|adapter-cache=1

with the size and an FNV-1a hash of the header (the metadata and the tensor list) of each file the model is loaded
from, the other files of a split model included, and the build that saved it. A server takes a file of its own prompt
cache only from its own build, and a prefix cache from any build: it compares the fingerprint up to the build. Where
the files are and when they were written are not in it. A
state saved with another layout (another KV type, or flash attention on where it was off) fails to restore; the
server then leaves that file and processes the prefix itself.

Writable prompt caches keep base-model and ordinary LoRA states separate. Reuse with active LoRA requires
matching adapter contents and exact scales. Active aLoRA states stay local to their slot, where activation
position governs reuse. Older writable files without adapter provenance are rebuilt on the first launch
with the new cache fingerprint. New published prefixes must carry the adapter-aware base fingerprint
(ending in `|adapter-cache=1`). Previously published base prefixes remain readable after verification
against their published sizes and SHA-256 digests.

Explicit slot saves also record the model, build, and effective adapter key. Restoring a compatible
save keeps its state available to automatic or pinned slot selection. A request with a different
adapter recomputes the prompt. The server rejects older explicit slot files without provenance.

## The server

`--prefix-cache DIR` names the directory of a model's prefix caches. The server reads the `*.prompt` files there
whose fingerprint is the model's, and looks for a state among them as among its own cached prompts. It never writes,
removes or evicts them, and they do not count against `--cache-disk-mib`. It reads the directory again when the
directory changes, so a file that arrives while the server runs serves the next request.

`inferssd serve` passes `<cache directory>/prefix-cache/<model>`, beside the prompt caches
(`<cache directory>/prompts/<model>`), `<model>` being the model's first file name without the shard suffix and
`.gguf`. The cache directory is `~/Library/Caches/inferssd` on macOS and `%LOCALAPPDATA%\inferssd` on Windows.

## The list

The published prefix caches are listed at `https://appapi.wici.ai/versioning/inferssd/config/prefix-cache.json`:

```json
{
  "schema": "inferssd-prefix-cache 1",
  "files": [
    {
      "engines": ["<40-hex engine commit>", "..."],
      "os": "windows",
      "model": "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf",
      "app": "claude-code",
      "app_version": "2.1.328",
      "tokens": 10592,
      "size": 283085613,
      "sha256": "<64-hex>",
      "url": "https://cdn.wici.ai/apps/inferssd/prefix-cache-<sha256>.prompt"
    }
  ]
}
```

- `engines` are the engine commits (`inferssd --version --json`, `revision`) the file is published for.
- `os` is the system the app ran on: an app's prompt names it, in its paths and its tools.
- `model` is the model's first GGUF file, the one `inferssd serve -m` takes.
- Files are named by their SHA-256 and never change.

The WiCi AI desktop app keeps each local model's prefix-cache directory to the files the list names for the installed engine and
the system: it downloads them right after the model, checks the list again every hour, and removes the files the list
no longer names and the directories of models that are gone. While the list names the installed engine nowhere, as
for an engine published within the last hour, it leaves the directory as it is. Offline it changes nothing.

## Making them

A prefix cache is made by running the app's request through a server of the published engine with an empty prompt
cache: the server saves the state after the shared prefix. The request is the one the app sends on that system with
the configuration the desktop app gives it, with the user's identifiers already replaced by the server's stand-ins
(`tools/server/inferssd/identifiers.h`), so the tokens are the ones every user's server renders.

The state carries checkpoints where the prompts of other users or setups are likely to part. A sliding-window model,
such as Gemma 4, keeps one at each group of tools and where the data in the user's context starts. Supported
Qwen3-Next and Qwen3.5/3.6 hybrid models can keep the point where that data starts during a single-sequence
text ubatch. A request of the same app and setup that parts there, in the app's other mode or with commands the
user approved, can resume from that checkpoint.

The stand-ins are those of the system the server runs on, so a server renders another system's requests as that
system's servers do only when told which system they come from. With `INFERSSD_IDENTIFIERS_OS` set to `macos`,
`windows` or `linux`, the server uses that system's stand-ins and spellings for the home directory in `HOME`
(`USERPROFILE` for `windows`) and, for `macos`, the temporary directory in `TMPDIR`, and that system's text where an
app version describes a tool differently on each system (`tools/server/inferssd/app-versions.h`): set them to the
folders the app ran with, and a faster machine of any system makes the prefix caches of all of them. Only the state's
numbers then differ, as between two backends.

For a new engine, each published prefix cache is made again. If the new state differs from the published one by no
more than two backends differ, the file is kept and the new engine is added to its `engines`; otherwise the new file
is published for it. A state computed twice on one GPU is not the same bytes either, so the comparison is by size of
difference, not equality.

The publisher updates the entry for the requested system, model, app, app version, and file SHA-256. It can add an
engine to an existing legacy entry when the size and SHA-256 match both that entry and the native import inventory
in the named engine commit. Fetch the engine commits before publishing so the publisher can inspect their source.
The publisher keeps the existing download and verifies the bytes it serves before writing the updated list.

## Windows coding clients

A Windows catalog entry for `codex`, `claude-code` or `claude-desktop` can include an `agent_profile`.
The publisher accepts a path to a reviewed JSON file in that field and embeds its contents in the catalog.
The desktop client installs the profile beside the native checkpoints as `windows-<app>-prefix.json`.
Variants installed together for one engine, model and app must use the same profile.

The profile has integer `version` 1, the catalog `app` name, an ordered `base` array of public system
passages and a `context` array of public context lines. Generate it from a clean installation. Exclude
paths, approval lists, private plugins, memory, and user-authored text. Generate separate native checkpoints
for thinking enabled and disabled. Decode the candidate checkpoint and inspect the entire public system
turn and every included tool description and schema before publication. For Claude Desktop capture the
Code tab through its third-party gateway. A built-in scheduled-task tool embeds the home directory in
its description, so generate the shared checkpoint without the scheduled-tasks namespace.

InferSSD applies the profile on the native Responses or Messages routes when the client signature matches
and at least three quarters of the profiled base text matches in order by byte count. The system turn
contains a reference dictionary. Only matching passages become references in the original roles.
Custom tools and their complete schemas follow the built-in groups. Changed permissions and skill
descriptions remain in the request. A longer custom suffix lowers the fraction of the whole request
that a public prefix can cover. Unknown versions with insufficient overlap use the regular conversion.

For Claude Code CLI's built-in `ToolSearch`, 2.1.332 made `max_results` optional with the existing
default of 5. Both client versions accept an explicit value. The local model sees the older required
field in both versions, allowing one pair of checkpoints to serve both schemas. MCP tools keep the
required fields supplied by their server.
