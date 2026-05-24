# Constitution RAG God-Tier Setup

This directory now has two RAG pipelines:

1. Basic working Chroma DB
   - DB: ./data/indexes/constitution_chroma_db
   - Scripts:
     - ./ingest_pdf_to_chroma.py
     - ./query_constitution_db.py

2. God-tier hybrid RAG pipeline
   - Script: ./constitution_rag_godtier.py
   - Chroma DB target: ./data/indexes/constitution_godtier_ollama_chroma_db
   - SQLite FTS target: ./data/sqlite/constitution_godtier_ollama_fts.sqlite3
   - Embeddings: Ollama `nomic-embed-text`

## What makes the god-tier version better

- Parent-child chunking:
  - parent chunks preserve Article/page-level legal context
  - child passage chunks improve retrieval precision

- Hybrid retrieval:
  - Chroma vector search catches semantic matches
  - SQLite FTS5 catches exact legal wording, Article numbers, terms, and headings
  - reranker merges both so exact law text does not get buried by embedding vibes

- Metadata:
  - source PDF
  - page range
  - part
  - schedule
  - article number/title when detectable
  - parent_id for expanding passage hits into full context

- Local-first:
  - no cloud API needed
  - telemetry disabled
  - can use Ollama embeddings if available

## Build the current Ollama-backed index

```bash
cd the-law

.venv/bin/python constitution_rag_godtier.py build ./data/pdfs/the_constitution_of_india.pdf --rebuild
```

## Query

```bash
.venv/bin/python constitution_rag_godtier.py query "Article 14 equality before law" --n 5
```

Show expanded parent/article context:

```bash
.venv/bin/python constitution_rag_godtier.py query "Article 21 personal liberty" --n 5 --show-parent
```

## Rebuild explicitly with Ollama settings

If Ollama is installed and running:

```bash
ollama pull nomic-embed-text

.venv/bin/python constitution_rag_godtier.py build ./data/pdfs/the_constitution_of_india.pdf \
  --db ./data/indexes/constitution_godtier_ollama_chroma_db \
  --fts ./data/sqlite/constitution_godtier_ollama_fts.sqlite3 \
  --embedding ollama \
  --ollama-model nomic-embed-text \
  --rebuild
```

Query the Ollama-backed index with the same embedding settings:

```bash
.venv/bin/python constitution_rag_godtier.py query "fundamental duties" \
  --db ./data/indexes/constitution_godtier_ollama_chroma_db \
  --fts ./data/sqlite/constitution_godtier_ollama_fts.sqlite3 \
  --embedding ollama \
  --ollama-model nomic-embed-text \
  --n 5
```

## Best next upgrade

For serious law-study QA, bolt an answer generator on top:

1. retrieve top 8 hybrid chunks
2. pass chunks to a local LLM
3. force citations: Article + page
4. make it say "not found in retrieved text" instead of hallucinating like a drunk parrot

Do not skip citations. Legal RAG without citations is just a confidently dressed crime scene.
