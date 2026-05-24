#!/usr/bin/env bash
'''exec' "$(dirname "$0")/.venv/bin/python" "$0" "$@"
' '''
"""God-tier local RAG pipeline for the Constitution PDF.

What it builds:
- Chroma vector DB with parent article chunks + smaller child passage chunks.
- SQLite FTS5 lexical index for hybrid retrieval.
- Article/Part/Schedule metadata where the PDF text exposes it.
- Hybrid query: vector candidates + BM25/FTS candidates + lightweight legal rerank.

Default embedding is Chroma's ONNX MiniLM fallback because it already works here.
If Ollama is installed and has an embedding model, use:
  --embedding ollama --ollama-model nomic-embed-text
"""
import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, Sequence

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions
from pypdf import PdfReader
from tqdm import tqdm

try:
    import requests
except Exception:  # pragma: no cover - requests is installed with chromadb in this env
    requests = None


ARTICLE_RE = re.compile(r"(?m)^\s*(?P<num>\d+[A-Z]?)\.\s+(?P<title>[^\n]{3,180})")
PART_RE = re.compile(r"(?m)^\s*PART\s+(?P<part>[IVXLCDM]+[A-Z]?)\b(?:\s*[-—:]?\s*(?P<title>[^\n]{0,160}))?", re.I)
SCHEDULE_RE = re.compile(r"(?m)^\s*(?P<ord>FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH|ELEVENTH|TWELFTH)\s+SCHEDULE\b", re.I)
PAGE_NUMBER_RE = re.compile(r"(?m)^\s*\d{1,4}\s*$")
MULTISPACE_RE = re.compile(r"[ \t]+")
MULTIBLANK_RE = re.compile(r"\n{3,}")
WORD_RE = re.compile(r"[a-zA-Z0-9]+")


@dataclass(slots=True)
class PageText:
    page: int
    text: str


@dataclass(slots=True)
class Segment:
    id: str
    text: str
    page_start: int
    page_end: int
    level: str
    article: str | None
    article_title: str | None
    part: str | None
    part_title: str | None
    schedule: str | None
    parent_id: str | None
    chunk: int


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ").replace("\u00ad", "")
    text = text.replace("―", "-").replace("—", "-")
    text = PAGE_NUMBER_RE.sub("", text)
    text = MULTISPACE_RE.sub(" ", text)
    text = MULTIBLANK_RE.sub("\n\n", text)
    # pypdf sometimes splits words with newline in cursed ways; keep paragraphs but reduce noise.
    text = re.sub(r"(?<![.;:!?])\n(?!\n|\s*(?:PART|[A-Z]+\s+SCHEDULE|\d+[A-Z]?\.))", " ", text)
    return text.strip()


def sha_id(*parts: object, prefix: str = "seg") -> str:
    raw = "|".join(str(p) for p in parts)
    return f"{prefix}_{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:20]}"


def extract_pages(pdf_path: Path) -> list[PageText]:
    reader = PdfReader(str(pdf_path))
    pages: list[PageText] = []
    for i, page in enumerate(tqdm(reader.pages, desc="Extracting PDF"), start=1):
        text = clean_text(page.extract_text() or "")
        if text:
            pages.append(PageText(page=i, text=text))
    if not pages:
        raise SystemExit("No extractable text found. This PDF is probably scanned; OCR it first, mate.")
    return pages


def page_context(text: str, page_num: int, current_part: tuple[str | None, str | None], current_schedule: str | None) -> tuple[tuple[str | None, str | None], str | None]:
    part = current_part
    schedule = current_schedule
    part_match = list(PART_RE.finditer(text))
    if part_match:
        m = part_match[-1]
        part = (m.group("part").upper(), (m.group("title") or "").strip() or None)
        # Real Parts mean we are not inside schedules yet. TOC mentions of schedules
        # should not poison every later Article with TWELFTH SCHEDULE like an idiot curse.
        if page_num < 170:
            schedule = None
    sched_match = list(SCHEDULE_RE.finditer(text))
    if sched_match and page_num >= 170:
        schedule = sched_match[-1].group("ord").upper() + " SCHEDULE"
    return part, schedule


def split_into_article_segments(pdf_path: Path, pages: list[PageText]) -> list[Segment]:
    """Create parent segments, preferably one per Article-ish block.

    Constitution text is messy: table of contents, footnotes, amendments, schedules.
    This parser is deliberately conservative. If it cannot cleanly detect an Article,
    it still preserves page-level parent blocks instead of losing text. No cute magic.
    """
    parents: list[Segment] = []
    current_part: tuple[str | None, str | None] = (None, None)
    current_schedule: str | None = None

    for page in pages:
        current_part, current_schedule = page_context(page.text, page.page, current_part, current_schedule)
        matches = list(ARTICLE_RE.finditer(page.text))
        if not matches:
            text = page.text.strip()
            if text:
                seg_id = sha_id(pdf_path.name, page.page, text[:100], prefix="parent")
                parents.append(Segment(
                    id=seg_id,
                    text=text,
                    page_start=page.page,
                    page_end=page.page,
                    level="page",
                    article=None,
                    article_title=None,
                    part=current_part[0],
                    part_title=current_part[1],
                    schedule=current_schedule,
                    parent_id=None,
                    chunk=0,
                ))
            continue

        # Include any lead-in before first article as page context.
        if matches[0].start() > 80:
            lead = page.text[: matches[0].start()].strip()
            if lead:
                seg_id = sha_id(pdf_path.name, page.page, "lead", lead[:100], prefix="parent")
                parents.append(Segment(seg_id, lead, page.page, page.page, "page", None, None, current_part[0], current_part[1], current_schedule, None, 0))

        for idx, match in enumerate(matches):
            start = match.start()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(page.text)
            text = page.text[start:end].strip()
            if not text:
                continue
            article = match.group("num")
            title = match.group("title").strip().rstrip(".- ")
            seg_id = sha_id(pdf_path.name, "article", article, page.page, text[:100], prefix="parent")
            parents.append(Segment(
                id=seg_id,
                text=text,
                page_start=page.page,
                page_end=page.page,
                level="article",
                article=article,
                article_title=title,
                part=current_part[0],
                part_title=current_part[1],
                schedule=current_schedule,
                parent_id=None,
                chunk=0,
            ))

    return merge_continuations(parents)


def merge_continuations(parents: list[Segment]) -> list[Segment]:
    """Merge obvious continuation pages into previous Article segment.

    Legal PDFs often continue Article text on the next page without repeating the heading.
    If a page-level segment follows an article and starts lowercase/footnote-ish, attach it.
    """
    merged: list[Segment] = []
    for seg in parents:
        if (
            merged
            and merged[-1].level == "article"
            and seg.level == "page"
            and seg.article is None
            and seg.schedule == merged[-1].schedule
            and (seg.page_start == merged[-1].page_end or seg.page_start == merged[-1].page_end + 1)
            and not PART_RE.search(seg.text[:200])
            and not SCHEDULE_RE.search(seg.text[:200])
        ):
            prev = merged[-1]
            prev.text = (prev.text.rstrip() + "\n\n" + seg.text.lstrip()).strip()
            prev.page_end = max(prev.page_end, seg.page_end)
            prev.id = sha_id(prev.article or "article", prev.page_start, prev.page_end, prev.text[:200], prefix="parent")
        else:
            merged.append(seg)
    return merged


def split_child_chunks(parent: Segment, child_size: int, overlap: int) -> list[Segment]:
    if overlap >= child_size:
        raise ValueError("overlap must be smaller than child_size")
    text = parent.text
    chunks: list[Segment] = []
    start = 0
    idx = 1
    while start < len(text):
        end = min(start + child_size, len(text))
        if end < len(text):
            window = text[start:end]
            split_at = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("; "), window.rfind(") "))
            if split_at > child_size * 0.50:
                end = start + split_at + 1
        chunk_text = text[start:end].strip()
        if chunk_text:
            cid = sha_id(parent.id, idx, chunk_text[:160], prefix="child")
            chunks.append(Segment(
                id=cid,
                text=chunk_text,
                page_start=parent.page_start,
                page_end=parent.page_end,
                level="passage",
                article=parent.article,
                article_title=parent.article_title,
                part=parent.part,
                part_title=parent.part_title,
                schedule=parent.schedule,
                parent_id=parent.id,
                chunk=idx,
            ))
            idx += 1
        if end >= len(text):
            break
        start = max(0, end - overlap)
    return chunks


def segment_metadata(seg: Segment, pdf_path: Path) -> dict:
    meta = asdict(seg)
    meta.pop("text", None)
    meta["source"] = str(pdf_path.resolve())
    meta["pdf_name"] = pdf_path.name
    # Chroma metadata must be scalar-ish; kill Nones, keep simple.
    return {k: v for k, v in meta.items() if v is not None}


class OllamaEmbeddingFunction:
    """Ollama embedding wrapper compatible with Chroma.

    Uses Ollama's newer `/api/embed` endpoint with batched input. Text is capped
    before embedding because parent legal chunks can be huge and Ollama returns
    500s when the context gets too fat. Bloody charming.
    """

    def __init__(self, model: str, url: str = "http://127.0.0.1:11434", max_chars: int = 6000) -> None:
        if requests is None:
            raise RuntimeError("requests is unavailable; cannot use Ollama embeddings")
        self.model = model
        self.url = url.rstrip("/")
        self.max_chars = max_chars

    def __call__(self, input: Sequence[str]) -> list[list[float]]:  # Chroma validates param name: input
        return self._embed_texts(input)

    def embed_documents(self, input: Sequence[str]) -> list[list[float]]:
        return self._embed_texts(input)

    def embed_query(self, input: Sequence[str] | str) -> list[list[float]]:
        if isinstance(input, str):
            return self._embed_texts([input])
        return self._embed_texts(input)

    def _embed_texts(self, input: Sequence[str]) -> list[list[float]]:
        texts = [str(text)[: self.max_chars] for text in input]
        resp = requests.post(
            f"{self.url}/api/embed",
            json={"model": self.model, "input": texts},
            timeout=180,
        )
        resp.raise_for_status()
        data = resp.json()
        if "embeddings" in data:
            return data["embeddings"]
        # Fallback for older Ollama builds. Slower, but better than dying like a muppet.
        vectors: list[list[float]] = []
        for text in texts:
            old = requests.post(
                f"{self.url}/api/embeddings",
                json={"model": self.model, "prompt": text},
                timeout=120,
            )
            old.raise_for_status()
            vectors.append(old.json()["embedding"])
        return vectors

    def name(self) -> str:
        return f"ollama-{self.model}"


def get_embedding_function(kind: str, ollama_model: str, ollama_url: str):
    if kind == "default":
        return embedding_functions.DefaultEmbeddingFunction()
    if kind == "ollama":
        return OllamaEmbeddingFunction(model=ollama_model, url=ollama_url)
    raise ValueError(f"Unknown embedding kind: {kind}")


def batched(items: Sequence, size: int) -> Iterable[Sequence]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def reset_sqlite_fts(fts_path: Path) -> sqlite3.Connection:
    fts_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(fts_path))
    conn.execute("DROP TABLE IF EXISTS documents")
    conn.execute("DROP TABLE IF EXISTS documents_fts")
    conn.execute("""
        CREATE TABLE documents (
            id TEXT PRIMARY KEY,
            text TEXT NOT NULL,
            level TEXT NOT NULL,
            page_start INTEGER NOT NULL,
            page_end INTEGER NOT NULL,
            article TEXT,
            article_title TEXT,
            part TEXT,
            part_title TEXT,
            schedule TEXT,
            parent_id TEXT,
            chunk INTEGER NOT NULL,
            metadata_json TEXT NOT NULL
        )
    """)
    conn.execute("""
        CREATE VIRTUAL TABLE documents_fts USING fts5(
            id UNINDEXED,
            text,
            article_title,
            part_title
        )
    """)
    return conn


def insert_fts(conn: sqlite3.Connection, segments: list[Segment], pdf_path: Path) -> None:
    rows = []
    fts_rows = []
    for seg in segments:
        meta = segment_metadata(seg, pdf_path)
        rows.append((
            seg.id, seg.text, seg.level, seg.page_start, seg.page_end, seg.article,
            seg.article_title, seg.part, seg.part_title, seg.schedule, seg.parent_id,
            seg.chunk, json.dumps(meta, ensure_ascii=False),
        ))
        fts_rows.append((seg.id, seg.text, seg.article_title or "", seg.part_title or ""))
    conn.executemany("""
        INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, rows)
    conn.executemany("INSERT INTO documents_fts(id, text, article_title, part_title) VALUES (?, ?, ?, ?)", fts_rows)
    conn.commit()


def build(args: argparse.Namespace) -> None:
    pdf_path = args.pdf.resolve()
    db_path = args.db.resolve()
    fts_path = args.fts.resolve()
    if not pdf_path.exists():
        raise SystemExit(f"PDF not found: {pdf_path}")

    pages = extract_pages(pdf_path)
    parents = split_into_article_segments(pdf_path, pages)
    children: list[Segment] = []
    for parent in parents:
        children.extend(split_child_chunks(parent, args.child_size, args.overlap))

    all_segments = parents + children
    if not children:
        raise SystemExit("No child chunks produced. Parser failed; don't trust an empty goblin DB.")

    db_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_path), settings=Settings(anonymized_telemetry=False))
    emb = get_embedding_function(args.embedding, args.ollama_model, args.ollama_url)

    if args.rebuild:
        for name in (args.parent_collection, args.child_collection):
            try:
                client.delete_collection(name)
            except Exception:
                pass

    parent_col = client.get_or_create_collection(
        name=args.parent_collection,
        embedding_function=emb,
        metadata={"hnsw:space": "cosine", "description": "Constitution parent/article chunks"},
    )
    child_col = client.get_or_create_collection(
        name=args.child_collection,
        embedding_function=emb,
        metadata={"hnsw:space": "cosine", "description": "Constitution passage chunks for retrieval"},
    )

    def add_segments(collection, segments: list[Segment], label: str) -> None:
        ids = [s.id for s in segments]
        docs = [s.text for s in segments]
        metas = [segment_metadata(s, pdf_path) for s in segments]
        for batch_ids, batch_docs, batch_metas in tqdm(
            zip(batched(ids, args.batch_size), batched(docs, args.batch_size), batched(metas, args.batch_size)),
            total=math.ceil(len(ids) / args.batch_size),
            desc=f"Embedding {label}",
        ):
            collection.upsert(ids=list(batch_ids), documents=list(batch_docs), metadatas=list(batch_metas))

    add_segments(parent_col, parents, "parents")
    add_segments(child_col, children, "children")

    conn = reset_sqlite_fts(fts_path)
    insert_fts(conn, all_segments, pdf_path)
    conn.close()

    manifest = {
        "pdf": str(pdf_path),
        "db": str(db_path),
        "fts": str(fts_path),
        "embedding": args.embedding,
        "ollama_model": args.ollama_model if args.embedding == "ollama" else None,
        "parent_collection": args.parent_collection,
        "child_collection": args.child_collection,
        "pages_with_text": len(pages),
        "parent_segments": len(parents),
        "child_segments": len(children),
        "parent_count": parent_col.count(),
        "child_count": child_col.count(),
        "child_size": args.child_size,
        "overlap": args.overlap,
    }
    (db_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def tokenize_query(query: str) -> list[str]:
    stop = {"the", "a", "an", "of", "to", "in", "and", "or", "for", "on", "by", "is", "are", "what", "which", "under"}
    return [w.lower() for w in WORD_RE.findall(query) if len(w) > 1 and w.lower() not in stop]


def sqlite_fts_query(conn: sqlite3.Connection, query: str, limit: int) -> list[dict]:
    terms = tokenize_query(query)
    if not terms:
        return []
    # FTS query uses OR so it catches legal wording variants; reranker tightens it.
    fts_expr = " OR ".join(t.replace('"', '') for t in terms[:12])
    rows = conn.execute(
        """
        SELECT d.id, d.text, d.metadata_json, bm25(documents_fts) AS score
        FROM documents_fts
        JOIN documents d ON d.id = documents_fts.id
        WHERE documents_fts MATCH ? AND d.level = 'passage'
        ORDER BY score
        LIMIT ?
        """,
        (fts_expr, limit),
    ).fetchall()
    out = []
    for rank, (doc_id, text, meta_json, score) in enumerate(rows, start=1):
        out.append({"id": doc_id, "text": text, "meta": json.loads(meta_json), "source": "fts", "rank": rank, "raw_score": float(score)})
    return out


def vector_query(collection, query: str, limit: int) -> list[dict]:
    res = collection.query(query_texts=[query], n_results=limit, include=["documents", "metadatas", "distances"])
    out = []
    docs = res.get("documents", [[]])[0]
    metas = res.get("metadatas", [[]])[0]
    dists = res.get("distances", [[]])[0]
    ids = res.get("ids", [[]])[0]
    for rank, (doc_id, doc, meta, dist) in enumerate(zip(ids, docs, metas, dists), start=1):
        out.append({"id": doc_id, "text": doc, "meta": meta, "source": "vector", "rank": rank, "raw_score": float(dist)})
    return out


def rerank(query: str, candidates: list[dict]) -> list[dict]:
    terms = tokenize_query(query)
    article_nums = set(re.findall(r"\b(?:article\s*)?(\d+[A-Z]?)\b", query, flags=re.I))
    merged: dict[str, dict] = {}

    for cand in candidates:
        item = merged.setdefault(cand["id"], {**cand, "sources": set(), "rrf": 0.0})
        item["sources"].add(cand["source"])
        item["rrf"] += 1.0 / (60 + cand["rank"])
        if cand["source"] == "vector":
            # cosine distance: lower is better. Convert to a small positive contribution.
            item["vector_distance"] = cand["raw_score"]
        if cand["source"] == "fts":
            item["fts_bm25"] = cand["raw_score"]

    ranked = []
    for item in merged.values():
        text_l = item["text"].lower()
        meta = item["meta"]
        term_hits = sum(1 for t in terms if t in text_l)
        coverage = term_hits / max(1, len(terms))
        article_boost = 0.0
        if article_nums and str(meta.get("article", "")).upper() in {a.upper() for a in article_nums}:
            article_boost = 0.25
        hybrid_boost = 0.12 if len(item["sources"]) > 1 else 0.0
        score = item["rrf"] + (coverage * 0.35) + article_boost + hybrid_boost
        item["score"] = score
        item["sources"] = "+".join(sorted(item["sources"]))
        ranked.append(item)

    return sorted(ranked, key=lambda x: x["score"], reverse=True)


def fetch_parent(conn: sqlite3.Connection, parent_id: str | None) -> tuple[str | None, dict | None]:
    if not parent_id:
        return None, None
    row = conn.execute("SELECT text, metadata_json FROM documents WHERE id = ?", (parent_id,)).fetchone()
    if not row:
        return None, None
    return row[0], json.loads(row[1])


def query(args: argparse.Namespace) -> None:
    db_path = args.db.resolve()
    fts_path = args.fts.resolve()
    if not db_path.exists():
        raise SystemExit(f"Chroma DB not found: {db_path}")
    if not fts_path.exists():
        raise SystemExit(f"FTS index not found: {fts_path}")

    client = chromadb.PersistentClient(path=str(db_path), settings=Settings(anonymized_telemetry=False))
    emb = get_embedding_function(args.embedding, args.ollama_model, args.ollama_url)
    child_col = client.get_collection(name=args.child_collection, embedding_function=emb)
    conn = sqlite3.connect(str(fts_path))

    vector_hits = vector_query(child_col, args.query, args.candidates)
    fts_hits = sqlite_fts_query(conn, args.query, args.candidates)
    ranked = rerank(args.query, vector_hits + fts_hits)[: args.n]

    for i, hit in enumerate(ranked, start=1):
        meta = hit["meta"]
        parent_text, parent_meta = fetch_parent(conn, meta.get("parent_id")) if args.show_parent else (None, None)
        label_bits = []
        if meta.get("part"):
            label_bits.append(f"Part {meta['part']}")
        if meta.get("article"):
            label_bits.append(f"Article {meta['article']}")
        if meta.get("article_title"):
            label_bits.append(str(meta["article_title"])[:90])
        if meta.get("schedule"):
            label_bits.append(meta["schedule"])
        label = " | ".join(label_bits) or "Constitution passage"
        pages = f"p.{meta.get('page_start')}" if meta.get("page_start") == meta.get("page_end") else f"p.{meta.get('page_start')}-{meta.get('page_end')}"
        print(f"\n[{i}] score={hit['score']:.4f} sources={hit['sources']} {pages} {label}")
        print("-" * 100)
        text = parent_text if parent_text else hit["text"]
        print(" ".join(text.split())[: args.max_chars])

    conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build/query a hybrid god-tier Constitution RAG index")
    sub = parser.add_subparsers(dest="cmd", required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", type=Path, default=Path("./data/indexes/constitution_godtier_ollama_chroma_db"))
    common.add_argument("--fts", type=Path, default=Path("./data/sqlite/constitution_godtier_ollama_fts.sqlite3"))
    common.add_argument("--parent-collection", default="constitution_parent_articles")
    common.add_argument("--child-collection", default="constitution_child_passages")
    common.add_argument("--embedding", choices=["default", "ollama"], default="ollama")
    common.add_argument("--ollama-model", default="nomic-embed-text")
    common.add_argument("--ollama-url", default="http://127.0.0.1:11434")

    p_build = sub.add_parser("build", parents=[common], help="Build/rebuild indexes")
    p_build.add_argument("pdf", type=Path)
    p_build.add_argument("--child-size", type=int, default=850)
    p_build.add_argument("--overlap", type=int, default=140)
    p_build.add_argument("--batch-size", type=int, default=64)
    p_build.add_argument("--rebuild", action="store_true", help="Delete existing Chroma collections before building")
    p_build.set_defaults(func=build)

    p_query = sub.add_parser("query", parents=[common], help="Hybrid vector + lexical query")
    p_query.add_argument("query")
    p_query.add_argument("--n", type=int, default=5)
    p_query.add_argument("--candidates", type=int, default=30)
    p_query.add_argument("--max-chars", type=int, default=1600)
    p_query.add_argument("--show-parent", action="store_true", help="Show full parent/article text for each passage hit")
    p_query.set_defaults(func=query)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
