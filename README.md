# The Law

Local-first Indian law RAG CLI for study and research.

It builds a hybrid retrieval system over four local PDFs:

- Constitution of India
- Bharatiya Nyaya Sanhita, 2023 (BNS)
- Bharatiya Nagarik Suraksha Sanhita, 2023 (BNSS)
- Bharatiya Sakshya Adhiniyam, 2023 (BSA)

The goal is simple: answer legal-study questions from local sources with citations instead of hallucinating legal bollocks.

## Features

- Hybrid retrieval: Chroma vector search + SQLite FTS5 lexical search
- Agentic multi-step retrieval for cross-law questions
- Coverage audit across Constitution / BNS / BNSS / BSA
- Citation-heavy answers with document, Article/Section, and page references
- Interactive chat mode
- Case workflow mode
- Study/flashcard mode
- Local answer cache and prompt memory
- SQLite knowledge graph overlay with HTML visualization
- Hybrid intake: local Ollama embeddings + NVIDIA NIM cloud chat (optional local Ollama model via `--chat-model`)

## Legal disclaimer

This is a legal-study and research assistant, not legal advice and not a substitute for an advocate. For real disputes, consult a qualified lawyer.

## Quick start

```bash
git clone https://github.com/YOUR-USERNAME/the-law.git the-law
cd the-law
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Install and start Ollama, then pull the embedding model (embeddings stay local):

```bash
ollama pull nomic-embed-text
```

Chat generation uses NVIDIA NIM by default. Put your key in `.env` (it is git-ignored):

```bash
# .env
NVIDIA_NIM_API_KEY=your_key
NVIDIA_NIM_BASE_URL=https://integrate.api.nvidia.com/v1
# optional: NVIDIA_CHAT_MODEL=nvidia/llama-3.1-nemotron-nano-8b-v1
```

The default chat model is `nvidia/llama-3.1-nemotron-nano-8b-v1`. To use a local
Ollama model instead (hybrid routing), pass `--chat-model llama3.1:8b` — the CLI
auto-detects org-prefixed NVIDIA names vs local Ollama tags.

Place the PDFs here:

```text
data/pdfs/the_constitution_of_india.pdf
data/pdfs/BNS.pdf
data/pdfs/Bharatiya_Nagarik_Suraksha_Sanhita_2023.pdf
data/pdfs/BSA.pdf
```

Check readiness:

```bash
python law_super_advisor.py doctor
```

Build the index:

```bash
python law_super_advisor.py build --rebuild
```

Run chat:

```bash
python law_super_advisor.py chat
```

Ask directly:

```bash
python law_super_advisor.py agent "How do BNS, BNSS, and BSA connect in a murder case?"
python law_super_advisor.py ask "What is electronic evidence under BSA?" --agentic --show-audit
python law_super_advisor.py search "anticipatory bail under BNSS" --n 5
```

If you use the wrapper:

```bash
python the_law.py
python the_law.py super status
python the_law.py super agent "How does FIR work under BNSS?"
```

## Commands

```text
build         Build/rebuild the local Chroma + SQLite FTS corpus
status        Show corpus and index status
doctor        Check PDFs, DBs, FTS, Ollama embeddings, and NVIDIA NIM readiness
search        Hybrid search without generation
ask           Ask with citations; supports --agentic and --show-audit
agent         Agentic RAG mode with coverage verification
chat          Interactive terminal chat
case          Case workflow across offence/procedure/evidence/rights
study         Study guide + flashcards
eval          Run retrieval coverage checks from tests/legal_queries.jsonl
kg-build      Build SQLite knowledge graph overlay
kg-view       Render visual HTML graph
learn-status  Show local answer cache and prompt memory status
```

## Open-source repo policy

The repository should include code, tests, docs, and lightweight config.

Do not commit:

- `.venv/`
- Chroma DB directories
- generated SQLite databases
- generated HTML exports
- bulky PDFs unless you have checked redistribution rights
- personal chat/cache data

The `.gitignore` is already set up for that.

## Testing

```bash
python -m pytest -q
python -m py_compile law_super_advisor.py the_law.py
python law_super_advisor.py --version
python law_super_advisor.py doctor
```

## Project layout

```text
law_super_advisor.py       Main 4-in-1 Indian law RAG CLI
the_law.py                Legacy/main wrapper and Constitution-era helper CLI
THE_LAW_SYSTEM_PROMPT.md   Legal-answer behavior contract
PROJECT_LAYOUT.md          Local layout notes
tests/                    Unit tests and retrieval eval queries
data/pdfs/                User-provided source PDFs, ignored by git
data/indexes/             Generated Chroma DBs, ignored by git
data/sqlite/              Generated SQLite DBs/cache, ignored by git
docs/                     Generated visuals and docs
```

## Roadmap before a proper v1.0

- Split the large `law_super_advisor.py` into package modules
- Add automated PDF download/source instructions if legally clean
- Add CI for pytest and py_compile
- Add more eval queries for constitutional rights, FIR, bail, murder, electronic evidence, confession, and comparisons
- Add richer JSON output for integrations
