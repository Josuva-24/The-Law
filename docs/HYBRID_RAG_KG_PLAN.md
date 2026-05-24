# Constitution Hybrid RAG + Knowledge Graph Plan

Goal: Build a local legal RAG system over `the_constitution_of_india.pdf` that combines vector search, lexical search, a knowledge graph, reranking, and local LLM answer generation with citations.

Architecture:
- Chroma: semantic passage retrieval
- SQLite FTS5: exact keyword/article/legal phrase retrieval
- SQLite graph tables: Article/Part/Schedule/legal concept relationships
- NetworkX export: optional graph algorithms/visualization
- Local LLM: final answer generation using retrieved evidence only

Why not pure vector DB:
- Legal text needs exact Article numbers and wording.
- Embeddings are useful but fuzzy; fuzziness in law is how goblins manufacture hallucinations.
- Graph edges help answer relationship questions like “Which Articles support equality?” or “How does Article 21 connect to life and liberty?”

## Phase 1: Graph Schema

Create these SQLite tables:

- `kg_nodes`
  - `id TEXT PRIMARY KEY`
  - `type TEXT` -- article, part, schedule, concept, page
  - `label TEXT`
  - `metadata_json TEXT`

- `kg_edges`
  - `src TEXT`
  - `dst TEXT`
  - `type TEXT` -- belongs_to, mentions, related_to, contains, cites
  - `weight REAL`
  - `evidence TEXT`
  - `metadata_json TEXT`

Core node types:
- Article nodes: `article:14`, `article:21`
- Part nodes: `part:III`
- Schedule nodes: `schedule:FIRST`
- Concept nodes: `concept:equality`, `concept:personal_liberty`, `concept:citizenship`
- Passage nodes: existing child chunk IDs

Core edge types:
- `article -> part` as `belongs_to`
- `passage -> article` as `belongs_to`
- `article -> concept` as `mentions`
- `passage -> concept` as `mentions`
- `article -> article` as `related_to` when shared concepts overlap

## Phase 2: Concept Extraction

Start deterministic. Do not summon a neural demon before regex can do the job.

Seed legal concepts:
- equality
- discrimination
- freedom_of_speech
- life_and_personal_liberty
- religion
- education
- property
- citizenship
- emergency
- amendment
- parliament
- president
- governor
- judiciary
- supreme_court
- high_court
- directive_principles
- fundamental_duties
- elections
- schedules

Each concept has aliases, e.g.

- equality: equality before law, equal protection, equal opportunity
- life_and_personal_liberty: life, personal liberty, procedure established by law
- freedom_of_speech: speech, expression, press

Later upgrade: use local LLM to extract concept edges, but only after deterministic graph works.

## Phase 3: Hybrid Retrieval Flow

Query pipeline:

1. Parse query
   - detect Article numbers
   - detect concepts via aliases
   - tokenize legal terms

2. Candidate retrieval
   - Chroma vector top 30
   - SQLite FTS5 top 30
   - KG expansion:
     - matching Article nodes
     - matching Concept nodes
     - related Articles by shared concept
     - passages belonging to those Articles

3. Rerank
   - reciprocal rank fusion from vector + FTS
   - Article exact-match boost
   - concept-match boost
   - graph-neighborhood boost
   - citation density boost

4. Context assembly
   - include top passages
   - optionally expand parent Article text
   - deduplicate by Article/page
   - keep citations: Article + page range

5. Local LLM answer
   - answer only from retrieved context
   - cite Article/page after every claim
   - if missing evidence, say evidence not found

## Phase 4: Files To Create/Modify

Modify:
- `constitution_rag_godtier.py`

Add:
- `constitution_kg.py`
  - builds KG tables from existing parent/child segments
  - concept alias extraction
  - graph expansion helpers

- `ask_constitution.py`
  - retrieves hybrid context
  - calls local Ollama model for final answer
  - enforces citation prompt

- `tests/test_constitution_kg.py`
  - graph node/edge tests
  - query expansion tests

## Phase 5: Verification Queries

Must pass:

```bash
.venv/bin/python constitution_rag_godtier.py query "Article 14 equality before law" --n 5
.venv/bin/python constitution_rag_godtier.py query "personal liberty article 21" --n 5 --show-parent
.venv/bin/python ask_constitution.py "What does Article 14 say about equality?"
.venv/bin/python ask_constitution.py "Which articles relate to fundamental rights and discrimination?"
```

Expected behavior:
- Article 14 query returns Article 14 near the top.
- Article 21 query returns Article 21 near the top.
- discrimination query connects Article 15 and equality concepts.
- answer generator includes citations.
- no answer without retrieved evidence.

## Phase 6: Later God-Mode Upgrades

- reranker model via local cross-encoder if available
- graph visualization HTML
- Neo4j export if the graph grows beyond SQLite comfort
- Obsidian export: Article notes with backlinks
- FastAPI endpoint for local RAG service
- Streamlit/Open WebUI tool integration

Decision: Build SQLite KG first. Neo4j is overkill right now. We need a sharp knife, not a cathedral with YAML poisoning.
