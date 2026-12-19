# Proper agentmemory (PAM)

Proper agentmemory (PAM) is a single-process persistent memory and lesson daemon for AI coding agents. One Node.js process stores curated memories, lessons, and embeddings in a single `node:sqlite` file in WAL mode, ranks results with hybrid BM25 and vector score fusion, serves 5 MCP tools directly over stateless HTTP at `POST /agentmemory/mcp`, and exposes 8 operational REST routes. It has zero runtime npm dependencies and makes zero generative LLM calls.

![Agent autonomously recalling prior research from PAM](assets/pam-recall-example.png)

## How PAM came to be

I've been using agentmemory by Rohit since it was released on GIT. PAM originally started from [rohitg00/agentmemory](https://github.com/rohitg00/agentmemory) `v0.9.28` in July 2026 after semantic search began timing out in production. After merging `v0.9.29` in September, we reworked almost every layer - storage, runtime, indexing, transport, and ranking - into a standalone project of its own.

### Why stock agentmemory is broken

Stock `memory_recall` ran BM25 keyword search only. Semantic search went through `memory_smart_search`, which loaded the entire knowledge graph (in my case roughly 59,000 records, 330 MB) on every entity query and ran Dijkstra's algorithm in memory. Once our store reached that size, entity queries hit the 180-second timeout and failed with HTTP 500.

Storage and RPC ran through `iii`, a separate WebSocket broker process even on a single host like my home lab implementation. Each write rewrote an entire key-value scope as one serialized blob, and running two processes duplicated state in memory. The broker enforced the 180-second call limit and periodically wedged its REST port after WebSocket reconnects, so we had to run a watchdog to kill and restart it.

Stock `agentmemory` also persisted all 47,000 vectors by serializing them into a single JSON string, splitting it across roughly 500,000 key-value shards, and joining the shards back into one string at boot. By September 2026 that string had reached 502 million characters, about two days of growth short of V8's 537-million-character string hard limit. Because the writer ignored save errors, crossing that limit would have dropped new vectors silently until the next restart failed to load the vector index. All that I see as critical architectural flaws - we had to take actions to fix all that. 

Existing ranking system buried saved notes too. Hybrid search fetched only `limit * 2` candidates from each index. On a 10-result query, a detailed note with strong BM25 keywords often missed the top 20 vector hits and dropped out of the results. Prefix matching summed every matching word variant without a cap, a lookup bug broke `expandIds`, and client hooks logged raw tool calls that crowded saved decisions out of the top 10.

### Fixing recall and ditching useless iii engine with vector SQLite

In July 2026 we switched off knowledge-graph reads so `memory_smart_search` ran on BM25 and local tiny model`voyage-4-nano` embeddings, and we fixed `expandIds`. In August we split long memories into chunks at section headings, removed superseded versions from both indexes, and stopped indexing previous search outputs so old queries would not echo back as top hits. We also raised the candidate fetch floor to 100 rows per index and capped prefix matching to the single best-scoring word variant. Conceptual top-10 recall rose from 5 of 10 to 9 of 10.

That September we retired `iii` and moved everything into a single Node.js process backed by built-in `node:sqlite` in WAL mode. Each vector now sits in its own `BLOB` row paired with a hash of its source text. Instead of persisting BM25 to disk, the daemon memoizes its stemmer and rebuilds the index from SQLite in a few seconds at boot, and backups run via `VACUUM INTO`. Disk usage fell from 1.5 GB to 702 MB, and both the broker process and its watchdog which we had to crutch in went away.

### Deleting automatic capture and the LLM pipeline

Later in September 2026 we stopped merging upstream releases and tested every subsystem against `probe75`, a blind-graded 75-query benchmark. Anything that failed to improve retrieval came out, starting with the knowledge graph, which had caused the July outage and added no lift over BM25 plus vectors. Next we deleted automatic tool-call capture and the generative LLM pipeline: observation compression, session summaries, query expansion, and background consolidation. Consolidation alone had been freezing the Node.js event loop for 100 seconds per run while rewriting 45,000 semantic rows.

Our database held 63,485 auto-captured tool logs that polluted search results. Before dropping them we tested a local LateOn reranker. It improved scores on raw tool observations, but on saved memories it found the same 74 of 105 answers in the top 10 as plain search. Removing capture, the reranker, and every LLM call shrank the SQLite file from 1.68 GB to 0.10 GB, cut daemon RSS from 1.85 GB to 384 MB, and brought recurring LLM costs to zero. Now, Agents itself during the session runs choose what to save as memories or lessons, and a weekly job prunes superseded versions and records untouched for 180 days. (configurable - I just set it to 180 days for myself)

Once the daemon served stateless HTTP MCP directly at `POST /agentmemory/mcp`, clients needed only a URL and a bearer token. We deleted the stdio bridges, client plugins and hooks, CLI, and web viewer, and retired nginx. Mesh sync, Obsidian export, entity relations, sessions, and the stored audit table went in the same pass. The codebase dropped from roughly 54,000 lines across 201 files (54 MCP tools and 131 REST routes) to under 8,000 lines in fewer than 50 files. Today it ships 5 MCP tools, 8 operational REST routes, and zero runtime npm dependencies.

### Cutting search latency from 7.8 seconds to 70 ms

For each latency pass, we loaded a production snapshot into a local replica, captured a V8 CPU profile over the Chrome DevTools Protocol, and fixed the top bottleneck. We then checked that `probe75` rankings held steady before measuring live latency.

Right after the SQLite cutover, `memory_smart_search` took 7.8 seconds at p50 because an LLM expanded every query before retrieval. We cached vector norms, scored up to four sub-queries in one vector scan, stored BM25 postings in `Map` instances, and turned off reasoning tokens on the expansion model. Median latency fell to about 3,000 ms with identical results. Blind grading then showed that query expansion did not beat plain search on keyword-dense agent queries (11 queries improved and 14 worsened). Turning it off dropped p50 to 400 ms.

Deleting the raw observations shrank the vector index to roughly 10,000 chunks and cut p50 to 141 ms. We then shared one in-flight query embedding across the memory and lesson searches and moved access-log writes after the HTTP response. Warm p50 dropped to about 80 ms.

In October 2026 we evaluated amazing Qdrant engine (as I use it for my other RAG project) and skipped it because for the agentmemory scanning roughly 10,600 vectors in memory took only 26 ms - it is very real-time like - we might return to it later when storage grows. CPU profiles exposed two avoidable costs instead. So as for the embedding we use local tiny model, Our local in-memory`nano-embed` server exited after 300 seconds idle (that's just to save VRAM on GPU) and cold-started 277 times a week (2.9 seconds cold versus 26 ms warm). At the same time, top-K selection spent 10 ms per query shifting object arrays in `Array.copyWithin`. We raised the idle timeout to 3,600 seconds and replaced `copyWithin` with a plain loop. That brought the vector scan down to its 16 ms dot-product floor and lowered warm `memory_smart_search` to 67 to 70 ms at p50.

### Moving from rank fusion to anchored score fusion

Until December 2026, hybrid search combined BM25 and vector rankings with Reciprocal Rank Fusion (RRF). That month we tested the main finding of Sebastian Bruch, Siyu Gai, and Amir Ingber's 2023 paper, [An Analysis of Fusion Functions for Hybrid Retrieval](https://doi.org/10.1145/3596512) ([arXiv](https://arxiv.org/abs/2210.11934)). They show that a Convex Combination (CC) of normalized scores beats RRF because RRF discards score magnitudes and keeps only rank order.

A paired test on a separate 95-query RAG pipeline clarified when that holds. Without a reranker, min-max CC beat weighted RRF by roughly 0.04 MRR@10, whereas adding a cross-encoder reranker over the top 50 candidates erased the gap. Because `agentmemory` runs no cross-encoder, the fusion step sets the final top-10 order directly.

We evaluated CC on a live snapshot of 5,751 memories and 12,414 vectors across `probe75` and 7 exact-literal queries for identifiers and error codes. Standard per-query min-max CC improved MRR@10 over guarded RRF (0.664 versus 0.637), but it failed one of the literal queries. When a query had no real semantic match, min-max scaling stretched flat 0.35 cosine noise up to 1.0 and buried an exact BM25 hit.

Anchored CC fixed that failure. It anchors BM25 at zero and normalizes cosine similarity against a fixed noise floor with a minimum score span. It also downweights weak vector hits that lack keyword support and promotes rare exact keyword matches when vector similarity stays low. Anchored CC is now the default (`AGENTMEMORY_FUSION_MODE=rrf` rolls back to RRF). On the benchmark snapshot it raised nDCG@10 from 0.799 to 0.815 and MRR@10 from 0.637 to 0.673, passed all 7 literal queries, and added no latency.

## How we run PAM: one unified store across agents and projects

Because PAM is a plain HTTP MCP endpoint with no client-side plugin or local state, every coding agent on our machines shares one running instance. In daily work we point OpenAI (Codex), Anthropic (Claude Code), Google (Gemini and Antigravity), and Hermes Agent at the same PAM daemon and the same SQLite database.

The original `agentmemory` design centered on separating data per project. We deliberately run one unified store across every repository and every model instead. When Codex debugs a build, network, or infrastructure problem in one repository and saves the fix, Claude, Gemini, and Hermes find that record automatically while working anywhere else.

Both scoping boundaries remain built in as optional switches when you want separation. Saves accept an optional `project` tag (which REST `smart-search` can filter on), and setting `AGENTMEMORY_AGENT_SCOPE=isolated` turns on cooperative per-agent scoping through `AGENT_ID` or per-call `agentId` (`"*"` opts out on search and delete).

## Setup: throw this repository at your coding agent

There is no installer wizard or CLI wrapper to learn. The fastest way to stand up PAM from scratch is to clone this repository, hand it to your AI coding agent of choice, and ask the agent to inspect the tree, build and test the daemon, configure a background service for your OS or Linux VM, wire your MCP clients, and verify a live save-and-search round trip.

Everything an agent needs is already in the repository: `src/` holds the daemon, `nano-embed/` holds the local CPU embedding server and its systemd units, `ops/` holds `agentmemory.service`, the backup and weekly prune timers, `restore-drill.mjs`, and `smoke.mjs`, and [.env.example](.env.example) lists every environment variable the daemon reads.

Give your coding agent a prompt like this:

```text
Set up Proper agentmemory (PAM) from this repository on <this machine | Linux host>:
1. Check Node.js >= 24.11, run npm ci && npm run build, and run node ops/smoke.mjs dist.
2. Set up nano-embed/ in a CPU-only Python venv so voyage-4-nano serves embeddings on 127.0.0.1:8901.
3. Generate AGENTMEMORY_SECRET, configure PAM as a background service from ops/agentmemory.service (or the OS equivalent) pointed at nano-embed, and wait for GET /agentmemory/readyz to return 200.
4. Register http://<host>:3111/agentmemory/mcp with Authorization: Bearer ${AGENTMEMORY_SECRET} in my coding agents' MCP configs and verify a memory_save + memory_smart_search + memory_delete round trip.
```

If you prefer to start it by hand, use Node.js 24.11 or newer:

```bash
npm ci && npm run build
AGENTMEMORY_SECRET="replace-with-a-random-secret" node dist/index.mjs
```

PAM creates `~/.agentmemory/agentmemory.sqlite` on first start (if you override `AGENTMEMORY_SQLITE_PATH`, create its parent directory first) and returns `200` on `GET http://127.0.0.1:3111/agentmemory/readyz` once SQLite is open, vectors are hydrated, and BM25 is rebuilt. Any streamable-HTTP MCP client connects with just the URL and bearer header (`http://<host>:3111/agentmemory/mcp` and `Authorization: Bearer <AGENTMEMORY_SECRET>`). For Claude Code:

```bash
claude mcp add-json --scope user agentmemory '{"type":"http","url":"http://127.0.0.1:3111/agentmemory/mcp","headers":{"Authorization":"Bearer ${AGENTMEMORY_SECRET}"},"alwaysLoad":true}'
```

Keep `AGENTMEMORY_SECRET` in your environment or client `env` block rather than hardcoding the secret in shared JSON files.

## Automating PAM in your agents' global prompts

Because PAM has no automatic transcript capture or background hooks, autonomous recall and saving come from two things: keeping the 5 MCP tools loaded on turn 1, and putting a standing memory protocol in each agent's global instruction file.

First, make sure your agent exposes PAM's tools eagerly rather than hiding them behind lazy tool discovery or competing built-in `MEMORY.md` files:

- Claude Code: put the prompt block below in `~/.claude/CLAUDE.md`, and keep `"alwaysLoad": true` on the `agentmemory` MCP server entry (as in the `claude mcp add-json` command above) so the 5 tools are present from the first turn without a `ToolSearch` step.
- OpenAI Codex: put the prompt block in `~/.codex/AGENTS.md`.
- Google Gemini CLI and Antigravity: put the prompt block in `~/.gemini/GEMINI.md` (or your global user rules).
- Hermes Agent: put the prompt block in `~/.hermes/SOUL.md`, and in `~/.hermes/config.yaml` set `tools.tool_search.enabled: false` (so `mcp__agentmemory__*` tools load eagerly) alongside `memory.memory_enabled: false` and `memory.user_profile_enabled: false` so built-in `MEMORY.md` guidance does not compete with PAM.

Drop this block into each agent's global instructions (this is the live rule set we run across all four agents, generalized for a unified cross-project store):

```markdown
## Memory System (PAM)

`agentmemory` is the single source of truth for cross-session knowledge. Nothing is injected automatically, so query memory on your own judgment. The store holds curated memories (`mem_*`) and reusable lessons (`lsn_*`) only. A weekly job deletes superseded memories and any record unused for 180 days, so save what matters. Never write cross-session notes or lessons to local `MEMORY.md` or text files, and if the `agentmemory` MCP server fails or is unreachable, stop and report the outage instead of falling back to local files.

- Recall before solving: before answering or solving any non-trivial technical task - code, debugging, infrastructure, configuration, automation, system design, network, monitoring, local OS or resource diagnostics, hardware, or questions about prior tests and decisions - search `agentmemory` first. Skip only for trivial one-step work or facts already verbatim in loaded rules or the current uncompacted turn stretch. Never skip after context compaction, on a resumed thread after an idle gap, or when the user asks about prior work. When prior work surfaces, mention it briefly ("we built X for this earlier - reusing that") rather than silently mirroring it.
- How to recall: `memory_smart_search` is the only search tool (hybrid BM25 + vector; literal error strings, filenames, and flags work too). A query call returns compact memory titles plus a `lessons` list whose bodies truncate at 600 chars (`...`). Always follow up with `memory_smart_search(expandIds="mem_...,lsn_...")` (comma-separated, up to 20 IDs in one call) to read full bodies of relevant memories and truncated lessons before acting.
- Save after solving: after validated non-trivial work (architecture decisions, root-cause bug fixes with symptom/cause/fix/verification, infrastructure changes, operational findings, or permanent user preferences), call `memory_save` with `content`, `type` (`pattern`, `preference`, `architecture`, `bug`, `workflow`, or `fact`), `concepts`, and `files` (the schema drops unknown fields). Omit `project` to keep records searchable as one unified store, and pass `supersedesId` when atomically replacing an existing living summary or state note.
- Save lessons on corrections: immediately after any user correction or reusable heuristic ("when X, prefer Y because Z"), call `memory_lesson_save` with `content`, `context`, `confidence`, and `tags` (saving matching content reinforces the existing lesson).
```

In day-to-day work this runs semi-automatically alongside direct prompts in chat. The standing rules handle routine recall and post-fix saves on their own, and we frequently steer the agent directly as well: "check agentmemory on that" when prior context needs to be retrieved, or "add all that to agentmemory" before ending a session when findings need to be saved.

## Running voyage-4-nano locally on a CPU-only VM

PAM starts in BM25 keyword-only mode if `OPENAI_EMBEDDING_API_KEY` is unset, so you can boot and test the daemon without an embedding service. To enable hybrid keyword and vector search on an ordinary CPU-only VM with no GPU, `nano-embed/server.py` wraps Voyage AI's open-weights [voyageai/voyage-4-nano](https://huggingface.co/voyageai/voyage-4-nano) model (2,048 dimensions, Apache-2.0) in a 190-line Python stdlib HTTP server speaking OpenAI's `POST /v1/embeddings` format on `127.0.0.1:8901`.

Create the Python virtual environment with CPU-only PyTorch wheels so no CUDA packages are downloaded, and pin Transformers below v5 (Voyage's bundled `modeling_qwen3_bidirectional.py` calls the Transformers 4.x `create_causal_mask` signature):

```bash
python3 -m venv nano-embed/venv
nano-embed/venv/bin/pip install --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple torch "sentence-transformers<6" "transformers<5" huggingface_hub
NANO_EMBED_DTYPE=bfloat16 nano-embed/venv/bin/python nano-embed/server.py --selftest
```

Running in `bfloat16` across vCPU threads uses roughly 520 to 950 MB of RAM while loaded. You can run `nano-embed/server.py` continuously (`NANO_EMBED_IDLE_EXIT=0`), or install `nano-embed/nano-embed.socket` and `nano-embed/nano-embed.service` under systemd on Linux. With socket activation, systemd listens on `127.0.0.1:8901`, wakes Python on the first embed request (`nano-embed/update.sh` verifies model and package updates offline with automatic venv rollback), and lets the process exit after `NANO_EMBED_IDLE_EXIT=3600` seconds of inactivity so an idle VM uses zero RAM for embeddings.

Point PAM at `nano-embed` (or at any other OpenAI-compatible `/v1/embeddings` server such as Ollama, llama.cpp, vLLM, OpenAI, or Voyage's hosted API) with five environment variables:

```bash
OPENAI_EMBEDDING_API_KEY=local
OPENAI_EMBEDDING_BASE_URL=http://127.0.0.1:8901/v1
OPENAI_EMBEDDING_MODEL=voyageai/voyage-4-nano
OPENAI_EMBEDDING_DIMENSIONS=2048
OPENAI_EMBEDDING_QUERY_INPUT_TYPE=query
```

If an interactive query embed takes longer than `AGENTMEMORY_EMBED_INTERACTIVE_TIMEOUT_MS` (default `10000` ms), PAM answers that search from BM25 rather than failing the call. If the embedding server reports a changed model `revision`, PAM re-embeds stored rows automatically on its hourly fill pass.

## MCP tools and operational REST routes

PAM serves 5 MCP tools directly at `POST /agentmemory/mcp` (plain JSON responses across both the stateless `2026-07-28` MCP protocol and the `2025-*` `initialize` revisions):

| Tool | Purpose |
|---|---|
| `memory_save` | Save a memory (`pattern`, `preference`, `architecture`, `bug`, `workflow`, or `fact`); supersedes a >0.7-Jaccard near-duplicate in the same scope or an explicit `supersedesId` |
| `memory_smart_search` | Hybrid BM25 + vector search over memories and lessons; pass `expandIds` without `query` to fetch full bodies for `mem_*` and truncated `lsn_*` hits |
| `memory_lesson_save` | Save a reusable lesson or heuristic; saving matching content strengthens confidence |
| `memory_delete` | Delete memories (`mem_...`) or soft-delete lessons (`lsn_...`) by comma-separated IDs, writing an `audit delete` journal line |
| `memory_diagnose` | Verify SQLite connectivity, supersession state, BM25 readiness, and vector fill state |

For local administration and systemd maintenance timers, PAM exposes 8 endpoints on port `3111` (`AGENTMEMORY_PORT`) under `/agentmemory/` (plus open `readyz` and authed `mcp`). When `AGENTMEMORY_HOST` binds beyond loopback (`AGENTMEMORY_SECRET` required), LAN peers can reach only `livez`, `readyz`, and `mcp`; the operational routes stay loopback-only:

| Endpoint | Purpose |
|---|---|
| `GET livez` | Process liveness check (open) |
| `GET health` | Version, SQLite probe, per-tool call counts, and index fill state; 503 when critical |
| `POST smart-search` | REST equivalent of `memory_smart_search` (`query` or `expandIds`, `limit`, `project`, `includeLessons`, `agentId`) |
| `POST auto-forget` | Prune superseded memories (`AGENTMEMORY_DELETE_REPLACED=on`) and records idle for `AGENTMEMORY_IDLE_DAYS` (`dryRun` supported; triggered via `ops/agentmemory-forget.timer`) |
| `GET export` | Export memories, lessons, and access logs as JSON (vectors excluded) |
| `POST import` | Import an export payload in batches of 100 (`strategy` is `merge` or `skip`; up to 64 MiB) |
| `POST backup` | Verified `VACUUM INTO` SQLite snapshot (`node ops/restore-drill.mjs <file>` verifies snapshots offline) |
| `POST diagnostics/heal` | Repair dangling `supersedes` references and superseded rows still marked latest (`categories`, `dryRun`) |

All settings come from process environment variables ([.env.example](.env.example), verified against `src/` by `npm test`). Run `npm test`, `npm run build`, and `node ops/smoke.mjs dist` to verify a local checkout end to end.

## Attributions, license, and links

Proper agentmemory (PAM) is dual-licensed under the [GNU Affero General Public License v3.0](LICENSE) (`AGPL-3.0-only`, with Section 7(b) attribution terms in [NOTICE](NOTICE)) or a separate commercial license with explicit written permission from the author. If you distribute PAM, embed it in a product, or offer a modified version over a network, you must either comply with AGPL-3.0 (preserving public source availability, copyright attribution, and a link back to `https://github.com/MarvinFS/proper-agentmemory`) or obtain explicit commercial permission first.

- Original project PAM grew out of: [rohitg00/agentmemory](https://github.com/rohitg00/agentmemory) by Rohit Ghumare (originally started from `v0.9.28` / `v0.9.29` before the runtime, storage, transport, and retrieval layers were reworked; upstream license preserved in [LICENSE-APACHE](LICENSE-APACHE))
- Local CPU embedding model: [voyageai/voyage-4-nano](https://huggingface.co/voyageai/voyage-4-nano) by Voyage AI (Apache-2.0), served on CPU via [PyTorch](https://pytorch.org/) and [Sentence Transformers](https://sbert.net/)
- Hybrid score fusion research: Sebastian Bruch, Siyu Gai, and Amir Ingber, [An Analysis of Fusion Functions for Hybrid Retrieval](https://doi.org/10.1145/3596512), ACM Transactions on Information Systems, Vol. 42, Issue 1, 2023 ([arXiv:2210.11934](https://arxiv.org/abs/2210.11934)) - thanks to Anton T. [@antontolk](https://github.com/antontolk) for the research data, initial idea, and guidance
- Protocol and runtime: [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) and Node.js built-in [node:sqlite](https://nodejs.org/api/sqlite.html)
- Coding agents sharing our unified PAM store: [OpenAI Codex](https://github.com/openai/codex), [Anthropic Claude Code](https://docs.anthropic.com/en/docs/claude-code), [Google Gemini CLI](https://github.com/google-gemini/gemini-cli), and [Hermes Agent](https://github.com/NousResearch/hermes-agent)
