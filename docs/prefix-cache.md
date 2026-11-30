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

    prefix-cache 1|[settings=<hash>|]<size>:<header hash>,...|<model description>|<build>|settings-cache=1|adapter-cache=1

with the size and an FNV-1a hash of the header (the metadata and the tensor list) of each file the model is loaded
from, the other files of a split model included, and the build that saved it. A server takes a file of its own prompt
cache only from its own build, and a prefix cache from any build: it compares the fingerprint up to the build. Where
the files are and when they were written are not in it. A state saved with another layout (another KV type, or flash
attention on where it was off) fails to restore; the server then leaves that file and processes the prefix itself.

The `settings=<hash>|` field names what else a state's values depend on, so that its states serve only servers that
compute the same: GGUF metadata overrides, RoPE or YaRN settings, an attention type, control vectors, a quantized KV
cache stored without its rotation by `LLAMA_ATTN_ROT_DISABLE`, and for a model with long and short RoPE factors
(LongRoPE) the factors the server's context selects, the long ones when a sequence's context is past the model's
original one. A server that runs the model as its files describe it, without LongRoPE factors, has no field. The
publisher refuses a file with the field, and so takes no prefix cache of a LongRoPE model.

`settings-cache=1` says that the writer named those settings, and is in every file of a server that does. A file
without it, of a server before it, says nothing of the settings that computed it, which may have been others: it
serves as a prefix cache only when it is one of the published files, which are of the model's own settings: those
that `tools/server/inferssd/prompt-cache-legacy.inc` names by size and SHA-256, every file the published list named
before the marker. Reading the directory reads only the headers, where the size of a published file is enough; the
first request that would restore such a file hashes it, once for each version of it (about 2 seconds for a 1 GB file
on an Apple M5), and a file that is not a published one goes, the request processing the prefix itself. A writable
prompt cache takes only files of its own build, and so drops those of its model and settings that a server before it
wrote.

Writable prompt caches keep base-model and ordinary LoRA states separate. Reuse with active LoRA requires
matching adapter contents and exact scales. Active aLoRA states stay local to their slot, where activation
position governs reuse. Older writable files without adapter provenance are rebuilt on the first launch
with the new cache fingerprint. New published prefixes must carry the fingerprint of a server that records its
settings and adapters (ending in `|settings-cache=1|adapter-cache=1`). Previously published prefixes remain readable
after verification against their published sizes and SHA-256 digests.

Explicit slot saves also record the model, build, and effective adapter key. Restoring a compatible
save keeps its state available to automatic or pinned slot selection. A request with a different
adapter recomputes the prompt. The server rejects older explicit slot files without provenance.

## The server

`--prefix-cache DIR` names the directory of a model's prefix caches. The server reads the `*.prompt` files there
whose fingerprint is the model's, and looks for a state among them as among its own cached prompts. It never writes,
removes or evicts them, and they do not count against `--cache-disk-mib`. It reads the directory again when the
directory changes, so a file that arrives while the server runs serves the next request.

A server that wakes from sleep loads the model again from its active parameters, the adapter scales set through the
adapter API included, and derives its cache from that load, as a server that starts does: its fingerprint, its
settings, its attention mode and its checkpoints, and a prompt cache of that fingerprint. What an earlier load turned
off for its model or context (context checkpoints without causal attention, caching idle slots without a prompt cache
or a unified KV cache, a context shift or `--cache-reuse` that the memory cannot do) the load decides again from what
was asked.

Every restore reads the fingerprint and the layout of the file it opened, from that file: one that another server,
with this directory or another fingerprint, wrote or replaced since the server indexed it is a miss. A server writes
its states under names of its fingerprint, and each file under a name of its own until it renames it into place.

Servers with different model or settings fingerprints can share a `--cache-disk` directory. Each holds a lock
for its configuration until its background checkpoint writer has stopped. A second server with the same configuration,
or an older server that needs an exclusive lock on the whole directory, must use a separate directory to run concurrently.
On startup each server indexes its own files and cleans up its own unfinished writes. It removes obsolete builds of
its configuration and unreadable files. Files belonging to other configurations stay in place. Each server applies
`--cache-disk-mib` to its own files.

A server with full-size sliding windows (`--swa-full`) can restore a compact writer's cache with the same
fingerprint. It checks the rows needed by the first token it will evaluate, including a replay of the last prompt
token. For chunked attention, the first token in a new chunk can start without sliding-layer rows from the previous
chunk. If the restored window lacks required rows, the server searches its checkpoints for a usable prefix. It
reprocesses the prompt from the beginning when no checkpoint qualifies.

A server whose attention is not causal (`--attention non-causal`, or a model or metadata override that turns causal
attention off) takes no prefix cache and keeps no prompt cache or context checkpoints: each row of its state depends on
every token of the batch that computed it, the tokens after the row too, so the state serves no other request. Its
slots evaluate every prompt in full, in the ids it was sent in.

A context shift (`--context-shift`) moves the rows after the tokens it discards to their places, and those rows still
depend on the discarded tokens; so do the chunks `--cache-reuse` moves into place. The server saves no state with
moved rows, in its prompt cache or as a prefix, drops the slot's checkpoints at a shift, and a later prompt on the slot
reuses none of the moved rows, nor takes their ids for its text. An explicit slot save of such a state is restored
without reuse.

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

The publisher updates the entry for the requested system, model, app, app version, and file SHA-256. A new file's
fingerprint must end in `|settings-cache=1|adapter-cache=1`. For a file without that marker, the publisher can add an
engine to an existing entry when the size and SHA-256 match both that entry and the native import inventory in the
named engine commit. Fetch the engine commits before publishing so the publisher can inspect their source.
The publisher keeps the existing download and verifies the bytes it serves before writing the updated list.

## Windows Desktop glossary for local Responses requests

A Windows ChatGPT Desktop pack can include a reviewed glossary of public Desktop text. Give its cache entries a
`desktop_profile` path in the publisher input. The publisher embeds the JSON in the catalog and WiCi Infer installs
`windows-desktop-profile.json` beside that model's verified caches. Use the same glossary for both Gemma reasoning
variants. Each variant can carry a separate native checkpoint for Code Mode and for flat function tools. InferSSD reads it on a Responses request, including when WiCi installed the pack after the engine started.

The file has `version` 1 and an ordered `passages` array. Each passage has a `field` and its original `text`.
Supported fields are `instructions`, `app-context`, `skills_instructions`, `collaboration_mode`, `multi_agent_role`,
`multi_agent_mode`, `app_copy`, `deferred_tool`, `permission_help`, and `instructions_alias`. A skill passage can
include its public root-relative file as `skill_path`. Only the request supplies the active root. An alias is a complete, verified stock system text from another client
version. Only a whole-field match replaces it with the canonical instruction passages in order. Keep alias entries
last so adding one preserves the references of existing packs. Ordinary inputs need at least three quarters of the
canonical instruction bytes to match reviewed passages at line boundaries.

To preserve the original system text of several Desktop versions, use one
`instructions_stock` passage per complete, reviewed Responses `instructions`
string in a single companion. This format replaces all `instructions` and
`instructions_alias` passages. Keep the original whitespace, including line endings.
The producer and server select by exact whole-field equality. The selected text opens the public
system turn verbatim, followed by the glossary for the active developer context. A customized
stock string takes the native path. Generate a separate checkpoint for each stock and reasoning
variant, passing independent producer and verification requests with the same stock and tool layout.
Publish stock passages only for engine revisions verified with the complete-stock reader introduced
in [#464](https://github.com/wici-ai/inferssd/pull/464). Earlier readers return an empty glossary for
a stock-only profile. Their offline producer rejects the unmatched profile and serving falls back
to ordinary Responses conversion. Use the legacy passage format for those revisions.

Build the glossary and the producing request from public client defaults. Keep user skills, paths, permissions and
private tool declarations out of the producing request. Use the same glossary during generation and serving. On Windows, run the one-shot producer with the same model and template settings as serving:

    inferssd-server -m MODEL.gguf --prefix-cache GLOSSARY_DIR --cache-disk EMPTY_STAGING_DIR --build-desktop-prefix public-A.json --verify-prefix-with public-B.json

A Windows glossary generated for a new pack can set `"canonical_tool_order": true` to sort
tool names within each group and move optional app tools behind the mandatory group. Use the same
companion at production and serving. For a hybrid model, enable at least one context checkpoint
when producing the pack. The offline prefill stops at tool-group boundaries, and the partial
states travel inside the shared prefix file so that adding tools can restore an earlier boundary.
For the supported Qwen3.6 and Gemma 4 templates, the producer also checks where the prompt first
changes with a different first declaration or an empty tool list. A rebuilt pack can retain the
public tokens before each such change. The probes run only during production.

For recognized Windows Responses clients with a canonical companion, both layouts offer only the tools
declared by the request, including `additional_tools` and the actual exported functions of a code-mode exec.
These clients keep the same tool set when a new or customized instruction version uses the ordinary layout.
The Codex CLI layout also places new, unqualified function names after the known built-ins.
Their client-supplied names and parameter schemas remain available for calls.
Use the same `--prefix-cache GLOSSARY_DIR` when building their ordinary-layout packs.

For these companions the Qwen3.6 template renders the public glossary and its tool calling instructions
before the declarations. The Gemma 4 template already puts the glossary there. Both render complete
parameter schemas as compact JSON and retain their native tool call format. The active context follows
the declarations. Rebuild packs with the serving engine so the saved states match these rendered tokens.

A Gemma 4 companion with canonical tool order may also set `"compact_tool_schemas": true`.
The tool declarations then share a short JSON Schema legend for types, descriptions, object fields,
required names, and the 2020-12 dialect. Unrecognized schemas and constraints keep their original
JSON representation. The tool-call parser and grammar receive the original parameter schemas.
This display option helps keep a public layout within the ordinary prompt's token budget.

The fixture may be a Codex or Desktop Responses request or a Claude Messages request.

For the ordinary layout selected under a tight output budget, use the production template and a pair of
reviewed fixtures from different user environments, with only public tool definitions and stock instructions:

    inferssd-server -m MODEL.gguf --prefix-cache GLOSSARY_DIR --cache-disk EMPTY_STAGING_DIR --build-native-prefix public-A.json --verify-prefix-with public-B.json

With `--verify-prefix-with`, the producer renders and tokenizes both requests. It
keeps the last common system or tool-group boundary before their first difference and before either user turn.
Use distinct homes, permissions and plugin catalogs. Identical private content in both fixtures can pass this
comparison, so each fixture still requires publisher review.

The offline producer exits after prefilling the shared prefix, which can include public tool declarations. Inspect the staged checkpoint tokens before
publishing. Serving compares the remaining prefill for both layouts against the active cache. An explicit reply
budget must fit, and an uncapped reply keeps at least the ordinary layout's available space. Changing the rendered glossary requires new checkpoints.

The shared turn contains the glossary and common tool declarations. The following developer context selects the
passages that apply, in request order. Local directories, approval settings and additional tools remain request
specific. Skills with conventional paths can share a file path template. Each active skill keeps its
request-supplied description. Approved commands follow the reusable context checkpoint. Only a matched
Windows Desktop profile moves external MCP groups after the stock tools. The publisher checks every
retained version and reasoning variant for an engine and model before uploading their caches.

## Windows coding clients

A Windows catalog entry for `codex`, `claude-code` or `claude-desktop` can include an `agent_profile`.
The publisher accepts a path to a reviewed JSON file in that field and embeds its contents in the catalog.
The desktop client installs the profile beside the native checkpoints as `windows-<app>-prefix.json`.
Variants installed together for one engine, model and app must use the same profile.

All four Windows profiles accept the optional JSON booleans `canonical_tool_order` and
`compact_tool_schemas`. Gemma packs using canonical tool order can opt into compact tool schemas. Claude Desktop
also accepts `portable_tool_paths`. Set these fields to the values used by the engine that generated
the checkpoints. Older profiles can omit them. For different public tool sets, list each checkpoint
as a separate file with the same profile. Each installs under its own SHA-256 in the model directory.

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
The renderer checks that the system prefix actually contains the active instructions after the glossary.
Templates that skip the second system message, such as GPT-OSS, use the ordinary conversion. A glossary
that fills the context slot also uses the ordinary conversion, including for Messages token counts.

For Claude Code CLI's built-in `ToolSearch`, 2.1.332 made `max_results` optional with the existing
default of 5. Both client versions accept an explicit value. The local model sees the older required
field in both versions, allowing one pair of checkpoints to serve both schemas. MCP tools keep the
required fields supplied by their server.
