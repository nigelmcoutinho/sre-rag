# SRE Knowledge Base RAG

Lightweight RAG over a GitHub-hosted SRE knowledge base (runbooks, postmortems, architecture docs).

- **LangChain** for orchestration
- **ChromaDB** stored on local disk (`./data/chroma`)
- **Local HuggingFace embeddings** (`BAAI/bge-small-en-v1.5`, runs on CPU)
- **Claude** for answers, with numbered citations that link to the exact GitHub file and commit

The only secret it needs is `ANTHROPIC_API_KEY`.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
make install                  # CPU-only torch + requirements
cp .env.example .env          # set ANTHROPIC_API_KEY and KB_REPO_URL
python ingest.py              # clone + index (first run downloads the ~130 MB embedding model)
python ask.py "How do I fail over Redis Sentinel?"
python ask.py                 # interactive mode
```

## How it works

```
GitHub repo ──git clone/pull──▶ .md/.yaml/.txt files
                                   │ heading-aware split (h1>h2>h3) → ~1000-char chunks
                                   │ each chunk prefixed with "File: … / Section: …"
                                   ▼
                     bge-small embeddings (local) ──▶ Chroma (persisted, cosine)
                                                          │
question ──▶ embed ──▶ MMR top-k retrieval ───────────────┘
                              │
                              ▼
          Claude (temp 0, grounded prompt) ──▶ answer with [n] citations + source links
```

**Incremental ingest.** Each file's SHA-256 is stored with its chunks. When you re-run `ingest.py`, it re-embeds only files that changed and removes chunks for deleted files, so it's cheap to run from cron or CI.

**SRE-specific prompt.** The model answers only from retrieved docs, copies commands exactly, flags destructive steps with ⚠️, and says plainly when the knowledge base doesn't cover the question.

## Commands

| Command | What it does |
|---|---|
| `python ingest.py` | Sync the repo and index changes |
| `python ingest.py --rebuild` | Wipe the store and re-index everything (do this after changing `EMBED_MODEL` or chunk settings) |
| `python ingest.py --local ./path` | Index a local folder without git |
| `python ask.py "…"` | Ask one question |
| `python ask.py --no-stream` | Print the whole answer at once instead of streaming |

## Configuration (env / `.env`)

| Var | Default |
|---|---|
| `ANTHROPIC_API_KEY` | **required** |
| `KB_REPO_URL` / `KB_REPO_BRANCH` | — / `main` |
| `CLAUDE_MODEL` | `claude-sonnet-5-5` |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` (use `BAAI/bge-base-en-v1.5` for better recall) |
| `TOP_K`, `CHUNK_SIZE`, `CHUNK_OVERLAP` | `5`, `1000`, `150` |
| `KB_EXTENSIONS` | `.md,.mdx,.txt,.rst,.yaml,.yml` |

**Private repos:** use an SSH URL with a deploy key, or `https://<read-only-token>@github.com/org/repo.git`. Tokens are redacted from logs and stripped from citation links.

## Docker (fully offline at runtime)

The image includes the embedding model, so at runtime the container needs only GitHub (for ingest) and the Anthropic API.

```bash
make docker-build
make docker-ingest
make docker-ask
```

To keep the index fresh, run `docker-ingest` on a schedule (cron, a K8s CronJob, or a GitHub Action on push).
