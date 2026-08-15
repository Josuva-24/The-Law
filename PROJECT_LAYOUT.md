# The Law project layout

This project is now organized so the root is not a cursed evidence locker.

## Run commands

```bash
cd the-law

# Main interactive assistant
.venv/bin/python the_law.py

# 4-in-1 Indian law advisor: Constitution + BNS + BNSS + BSA
.venv/bin/python the_law.py super status
.venv/bin/python the_law.py super search "murder punishment under BNS" --n 5
.venv/bin/python the_law.py super ask "Explain electronic evidence admissibility under BSA"

# Agentic RAG mode: plans subqueries, retrieves across law families, coverage-checks, then answers
.venv/bin/python the_law.py super agent "How do BNS, BNSS, and BSA connect in a murder case?" --show-audit
.venv/bin/python the_law.py super ask "How do BNS, BNSS, and BSA connect in a murder case?" --agentic --show-audit
```

## Root files

- `the_law.py` — main assistant CLI and dispatcher.
- `law_super_advisor.py` — connected 4-document Indian law RAG CLI.
- `ask_constitution.py` — Constitution/BNS retrieval + hybrid chat (NVIDIA NIM / local Ollama) helper used by `the_law.py`.
- `nvidia_nim.py` — shared hybrid LLM backend (NVIDIA NIM chat + streaming, local Ollama embeddings, `.env` loader, model routing).
- `constitution_rag_godtier.py` — build/query old Constitution hybrid RAG index.
- `constitution_kg.py`, `constitution_metadata.py`, `build_kg_view.py` — Constitution metadata/KG tooling.
- `THE_LAW_SYSTEM_PROMPT.md` — kept at root because `ask_constitution.py` loads it directly.
- `The Law`, `the-law` — shell wrappers for the main CLI.

## Data folders

- `data/pdfs/` — source PDFs:
  - Constitution of India
  - BNS
  - BNSS
  - BSA
- `data/indexes/` — Chroma persistent VectorDB directories.
- `data/sqlite/` — SQLite FTS/metadata/cache DBs.
- `data/exports/` — generated GraphML/HTML/JSON metadata exports.

## Docs and archive

- `docs/` — plans, README notes, persona/soul docs.
- `archive/backups/` — timestamped old file backups and pre-cleanup copies.
- `archive/manifests/` — pre-cleanup directory manifest.
- `archive/venvs/` — stale `.venv-vector` Python 3.14 env, preserved instead of deleted.
- `archive/cache/` — moved generated Python cache.

## Rule

Do not move `THE_LAW_SYSTEM_PROMPT.md` unless you also patch `ask_constitution.py`.
Do not hand-edit Chroma internals. Rebuild with the project scripts if an index gets weird.
