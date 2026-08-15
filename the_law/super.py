"""The Law Super Advisor: 4-in-1 hybrid RAG over Indian law PDFs.

Builds one connected Chroma VectorDB + one SQLite FTS5 lexical DB across:
- Constitution of India
- Bharatiya Nyaya Sanhita (BNS)
- Bharatiya Nagarik Suraksha Sanhita (BNSS)
- Bharatiya Sakshya Adhiniyam (BSA)

Console entry point: ``the-law super ...`` (see pyproject.toml / ``the_law.main``).
"""
import argparse
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import textwrap
import time
import html
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
import requests
from chromadb.config import Settings
from pypdf import PdfReader
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from tqdm import tqdm

import the_law.nim as nvidia_nim

from the_law import PROJECT_ROOT as ROOT
DEFAULT_DB = ROOT / "data" / "indexes" / "law_super_chroma_db"
DEFAULT_FTS = ROOT / "data" / "sqlite" / "law_super_fts.sqlite3"
DEFAULT_MANIFEST = DEFAULT_DB / "manifest.json"
DEFAULT_CACHE_DB = ROOT / "data" / "sqlite" / "law_learning_cache.sqlite3"
DEFAULT_KG_HTML = ROOT / "docs" / "law_kg_visual.html"
DEFAULT_PARENT_COLLECTION = "law_parent_units"
DEFAULT_CHILD_COLLECTION = "law_child_passages"
DEFAULT_EMBEDDING_MODEL = "nomic-embed-text"
DEFAULT_CHAT_MODEL = nvidia_nim.default_nvidia_model()
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
VERSION = "0.1.0"

CHAT_BANNER = r"""
████████╗██╗  ██╗███████╗    ██╗      █████╗ ██╗    ██╗
╚══██╔══╝██║  ██║██╔════╝    ██║     ██╔══██╗██║    ██║
   ██║   ███████║█████╗      ██║     ███████║██║ █╗ ██║
   ██║   ██╔══██║██╔══╝      ██║     ██╔══██║██║███╗██║
   ██║   ██║  ██║███████╗    ███████╗██║  ██║╚███╔███╔╝
   ╚═╝   ╚═╝  ╚═╝╚══════╝    ╚══════╝╚═╝  ╚═╝ ╚══╝╚══╝
                         THE LAW
""".strip("\n")

SMALL_TALK_PATTERNS = [
    r"^(hi|hello|hey|oi|yo|sup|namaste|vanakkam)\b[\s!.?,]*(mate|billy|law|sir|bro|son)?[\s!.?,]*$",
    r"^(thanks|thank you|thx|cheers)\b[\s!.?,]*(mate|billy|law|sir|bro|son)?[\s!.?,]*$",
    r"^(good morning|good afternoon|good evening|good night)\b[\s!.?,]*(mate|billy|law|sir|bro|son)?[\s!.?,]*$",
]

def small_talk_reply(text: str) -> str | None:
    cleaned = text.strip().lower()
    for pattern in SMALL_TALK_PATTERNS:
        if re.match(pattern, cleaned, flags=re.I):
            if cleaned.startswith(("thanks", "thank", "thx", "cheers")):
                return "Aye, sorted. Ask the next legal question when you're ready."
            return "Court's open. Ask me the legal question; I won't drag 'hello' through RAG like a drunk clerk."
    return None

CORPUS = [
    {
        "key": "constitution",
        "title": "Constitution of India",
        "path": ROOT / "data" / "pdfs" / "the_constitution_of_india.pdf",
        "unit_type": "article",
    },
    {
        "key": "bns",
        "title": "Bharatiya Nyaya Sanhita, 2023 (BNS)",
        "path": ROOT / "data" / "pdfs" / "BNS.pdf",
        "unit_type": "section",
    },
    {
        "key": "bnss",
        "title": "Bharatiya Nagarik Suraksha Sanhita, 2023 (BNSS)",
        "path": ROOT / "data" / "pdfs" / "Bharatiya_Nagarik_Suraksha_Sanhita_2023.pdf",
        "unit_type": "section",
    },
    {
        "key": "bsa",
        "title": "Bharatiya Sakshya Adhiniyam, 2023 (BSA)",
        "path": ROOT / "data" / "pdfs" / "BSA.pdf",
        "unit_type": "section",
    },
]

PAGE_NUMBER_RE = re.compile(r"(?m)^\s*\d{1,4}\s*$")
MULTISPACE_RE = re.compile(r"[ \t]+")
MULTIBLANK_RE = re.compile(r"\n{3,}")
WORD_RE = re.compile(r"[a-zA-Z0-9]+")
ARTICLE_RE = re.compile(r"(?m)^\s*(?P<num>\d+[A-Z]?)\.\s+(?P<title>[^\n]{3,180})")
SECTION_RE = re.compile(r"(?m)^\s*(?P<num>\d+[A-Z]?)\.\s+(?P<title>[^\n]{3,180})")
CHAPTER_RE = re.compile(r"(?m)^\s*CHAPTER\s+(?P<num>[IVXLCDM]+|\d+)\b(?:\s*[-—:]?\s*(?P<title>[^\n]{0,180}))?", re.I)
PART_RE = re.compile(r"(?m)^\s*PART\s+(?P<num>[IVXLCDM]+[A-Z]?)\b(?:\s*[-—:]?\s*(?P<title>[^\n]{0,180}))?", re.I)
SCHEDULE_RE = re.compile(r"(?m)^\s*(?P<ord>FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH|ELEVENTH|TWELFTH)\s+SCHEDULE\b", re.I)

LEGAL_EXPANSIONS = {
    "fir": "first information report police report information cognizable offence BNSS",
    "bail": "bail bond anticipatory bail regular bail BNSS custody release",
    "rape": "rape sexual offence BNS punishment woman consent",
    "murder": "murder culpable homicide BNS punishment death imprisonment",
    "theft": "theft movable property dishonest taking BNS Section 303 punishment",
    "cattle": "animal bullock movable property theft BNS Section 303",
    "evidence": "evidence admissible admissibility electronic record relevancy proof BSA",
    "confession": "confession admission police officer custody BSA",
    "cm": "Chief Minister Council of Ministers State Governor Constitution Article 163 164 167",
    "pm": "Prime Minister Council of Ministers President Constitution Article 74 75 78",
    "warrant": "warrant summons arrest search seizure BNSS",
}

SYSTEM_PROMPT = """
You are The Law Super Advisor for Indian law study and legal research.
Use ONLY the provided retrieved sources from the local 4-in-1 corpus unless explicitly saying you lack enough source support.
Corpus: Constitution of India, BNS 2023, BNSS 2023, BSA 2023.
Be practical, concise, and citation-heavy. Cite document + Article/Section + page for every legal claim.
Separate criminal offence law (BNS), criminal procedure (BNSS), evidence law (BSA), and constitutional law.
Do not pretend to be a licensed lawyer. For real disputes, tell the user to consult an advocate after giving study guidance.
If sources conflict or are weak, say so plainly. No invented sections. No legal bollocks.
""".strip()

@dataclass(slots=True)
class PageText:
    doc_key: str
    doc_title: str
    page: int
    text: str

@dataclass(slots=True)
class Segment:
    id: str
    text: str
    doc_key: str
    doc_title: str
    pdf_name: str
    source: str
    page_start: int
    page_end: int
    level: str
    unit_type: str
    unit_num: str | None
    unit_title: str | None
    chapter: str | None
    chapter_title: str | None
    part: str | None
    part_title: str | None
    schedule: str | None
    parent_id: str | None
    chunk: int

class OllamaEmbeddingFunction:
    def __init__(self, model: str, url: str = DEFAULT_OLLAMA_URL, max_chars: int = 6000) -> None:
        self.model = model
        self.url = url.rstrip("/")
        self.max_chars = max_chars

    def __call__(self, input: Sequence[str]) -> list[list[float]]:
        return self._embed(input)

    def embed_documents(self, input: Sequence[str]) -> list[list[float]]:
        return self._embed(input)

    def embed_query(self, input: Sequence[str] | str) -> list[list[float]]:
        return self._embed([input] if isinstance(input, str) else input)

    def _embed(self, input: Sequence[str]) -> list[list[float]]:
        texts = [str(t)[: self.max_chars] for t in input]
        return self._embed_batch_safe(texts)

    def _embed_batch_safe(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            r = requests.post(f"{self.url}/api/embed", json={"model": self.model, "input": texts}, timeout=180)
            r.raise_for_status()
            data = r.json()
            if "embeddings" in data:
                return data["embeddings"]
        except Exception:
            # Ollama can reject fat legal batches with 400/500. Split the bastard down.
            if len(texts) > 1:
                mid = len(texts) // 2
                return self._embed_batch_safe(texts[:mid]) + self._embed_batch_safe(texts[mid:])
        out = []
        for text in texts:
            clipped = text[:3000]
            old = requests.post(f"{self.url}/api/embeddings", json={"model": self.model, "prompt": clipped}, timeout=120)
            old.raise_for_status()
            out.append(old.json()["embedding"])
        return out

    def name(self) -> str:
        return f"ollama-{self.model}"

def clean_text(text: str) -> str:
    text = text.replace("\x00", " ").replace("\u00ad", "")
    text = text.replace("―", "-").replace("—", "-")
    text = PAGE_NUMBER_RE.sub("", text)
    text = MULTISPACE_RE.sub(" ", text)
    text = MULTIBLANK_RE.sub("\n\n", text)
    text = re.sub(r"(?<![.;:!?])\n(?!\n|\s*(?:PART|CHAPTER|[A-Z]+\s+SCHEDULE|\d+[A-Z]?\.))", " ", text)
    return text.strip()

def sha_id(*parts: object, prefix: str = "seg") -> str:
    raw = "|".join(str(p) for p in parts)
    return f"{prefix}_{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:24]}"

def batched(items: Sequence, size: int) -> Iterable[Sequence]:
    for i in range(0, len(items), size):
        yield items[i:i + size]

def extract_pages(doc: dict) -> list[PageText]:
    pdf = doc["path"]
    if not pdf.exists():
        raise SystemExit(f"Missing PDF: {pdf}")
    reader = PdfReader(str(pdf))
    pages = []
    for i, page in enumerate(tqdm(reader.pages, desc=f"Extract {doc['key']}"), start=1):
        text = clean_text(page.extract_text() or "")
        if text:
            pages.append(PageText(doc["key"], doc["title"], i, text))
    if not pages:
        raise SystemExit(f"No extractable text in {pdf}; OCR needed, mate.")
    return pages

def context_from_page(text: str, current: dict) -> dict:
    ctx = dict(current)
    if m := list(CHAPTER_RE.finditer(text)):
        last = m[-1]
        ctx["chapter"] = last.group("num").upper()
        ctx["chapter_title"] = (last.group("title") or "").strip() or None
    if m := list(PART_RE.finditer(text)):
        last = m[-1]
        ctx["part"] = last.group("num").upper()
        ctx["part_title"] = (last.group("title") or "").strip() or None
    if m := list(SCHEDULE_RE.finditer(text)):
        ctx["schedule"] = m[-1].group("ord").upper() + " SCHEDULE"
    return ctx

def make_parent(doc: dict, page: PageText, text: str, level: str, unit_num: str | None, unit_title: str | None, ctx: dict, chunk: int = 0) -> Segment:
    pdf = doc["path"].resolve()
    seg_id = sha_id(doc["key"], page.page, level, unit_num or "", text[:180], prefix="parent")
    return Segment(
        id=seg_id,
        text=text.strip(),
        doc_key=doc["key"],
        doc_title=doc["title"],
        pdf_name=pdf.name,
        source=str(pdf),
        page_start=page.page,
        page_end=page.page,
        level=level,
        unit_type=doc["unit_type"],
        unit_num=unit_num,
        unit_title=unit_title,
        chapter=ctx.get("chapter"),
        chapter_title=ctx.get("chapter_title"),
        part=ctx.get("part"),
        part_title=ctx.get("part_title"),
        schedule=ctx.get("schedule"),
        parent_id=None,
        chunk=chunk,
    )

def split_parents(doc: dict, pages: list[PageText]) -> list[Segment]:
    parents: list[Segment] = []
    ctx = {"chapter": None, "chapter_title": None, "part": None, "part_title": None, "schedule": None}
    unit_re = ARTICLE_RE if doc["unit_type"] == "article" else SECTION_RE
    for page in pages:
        ctx = context_from_page(page.text, ctx)
        matches = list(unit_re.finditer(page.text))
        if not matches:
            parents.append(make_parent(doc, page, page.text, "page", None, None, ctx))
            continue
        if matches[0].start() > 120:
            lead = page.text[: matches[0].start()].strip()
            if lead:
                parents.append(make_parent(doc, page, lead, "page", None, None, ctx))
        for idx, m in enumerate(matches):
            start = m.start()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(page.text)
            txt = page.text[start:end].strip()
            if not txt:
                continue
            parents.append(make_parent(doc, page, txt, doc["unit_type"], m.group("num"), m.group("title").strip().rstrip(".- "), ctx))
    return merge_continuations(parents)

def merge_continuations(parents: list[Segment]) -> list[Segment]:
    merged: list[Segment] = []
    for seg in parents:
        if (
            merged and merged[-1].level in {"article", "section"} and seg.level == "page"
            and seg.doc_key == merged[-1].doc_key
            and seg.page_start in {merged[-1].page_end, merged[-1].page_end + 1}
            and not CHAPTER_RE.search(seg.text[:250])
            and not PART_RE.search(seg.text[:250])
            and not SCHEDULE_RE.search(seg.text[:250])
        ):
            prev = merged[-1]
            prev.text = (prev.text.rstrip() + "\n\n" + seg.text.lstrip()).strip()
            prev.page_end = max(prev.page_end, seg.page_end)
            prev.id = sha_id(prev.doc_key, prev.unit_type, prev.unit_num or "", prev.page_start, prev.page_end, prev.text[:180], prefix="parent")
        else:
            merged.append(seg)
    return merged

def split_children(parent: Segment, child_size: int, overlap: int) -> list[Segment]:
    chunks: list[Segment] = []
    start = 0
    idx = 1
    while start < len(parent.text):
        end = min(start + child_size, len(parent.text))
        if end < len(parent.text):
            win = parent.text[start:end]
            split_at = max(win.rfind("\n\n"), win.rfind(". "), win.rfind("; "), win.rfind(") "))
            if split_at > child_size * 0.50:
                end = start + split_at + 1
        txt = parent.text[start:end].strip()
        if txt:
            child = Segment(**{**asdict(parent), "id": sha_id(parent.id, idx, txt[:160], prefix="child"), "text": txt, "level": "passage", "parent_id": parent.id, "chunk": idx})
            chunks.append(child)
            idx += 1
        if end >= len(parent.text):
            break
        start = max(0, end - overlap)
    return chunks

def metadata(seg: Segment) -> dict:
    d = asdict(seg)
    d.pop("text", None)
    return {k: v for k, v in d.items() if v is not None}

def reset_fts(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.execute("DROP TABLE IF EXISTS documents")
    con.execute("DROP TABLE IF EXISTS documents_fts")
    con.execute("""
        CREATE TABLE documents(
            id TEXT PRIMARY KEY, text TEXT NOT NULL,
            doc_key TEXT NOT NULL, doc_title TEXT NOT NULL, pdf_name TEXT NOT NULL, source TEXT NOT NULL,
            level TEXT NOT NULL, unit_type TEXT NOT NULL, unit_num TEXT, unit_title TEXT,
            chapter TEXT, chapter_title TEXT, part TEXT, part_title TEXT, schedule TEXT,
            page_start INTEGER NOT NULL, page_end INTEGER NOT NULL, parent_id TEXT, chunk INTEGER NOT NULL,
            metadata_json TEXT NOT NULL
        )
    """)
    con.execute("""
        CREATE VIRTUAL TABLE documents_fts USING fts5(
            id UNINDEXED, doc_title, unit_title, chapter_title, part_title, text
        )
    """)
    return con

def insert_fts(con: sqlite3.Connection, segments: list[Segment]) -> None:
    rows = []
    fts_rows = []
    for s in segments:
        meta = metadata(s)
        rows.append((s.id, s.text, s.doc_key, s.doc_title, s.pdf_name, s.source, s.level, s.unit_type, s.unit_num, s.unit_title, s.chapter, s.chapter_title, s.part, s.part_title, s.schedule, s.page_start, s.page_end, s.parent_id, s.chunk, json.dumps(meta, ensure_ascii=False)))
        fts_rows.append((s.id, s.doc_title, s.unit_title or "", s.chapter_title or "", s.part_title or "", s.text))
    con.executemany("INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.executemany("INSERT INTO documents_fts(id, doc_title, unit_title, chapter_title, part_title, text) VALUES (?,?,?,?,?,?)", fts_rows)
    con.execute("CREATE INDEX IF NOT EXISTS idx_documents_doc_key ON documents(doc_key)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_documents_unit ON documents(doc_key, unit_num)")
    con.commit()

def build(args: argparse.Namespace) -> None:
    db_path = args.db.resolve()
    fts_path = args.fts.resolve()
    for doc in CORPUS:
        if not doc["path"].exists():
            raise SystemExit(f"Missing required PDF: {doc['path']}")

    all_parents: list[Segment] = []
    docs_manifest = []
    for doc in CORPUS:
        pages = extract_pages(doc)
        parents = split_parents(doc, pages)
        all_parents.extend(parents)
        docs_manifest.append({"key": doc["key"], "title": doc["title"], "pdf": str(doc["path"].resolve()), "pages_with_text": len(pages), "parent_units": len(parents)})

    all_children: list[Segment] = []
    for p in all_parents:
        all_children.extend(split_children(p, args.child_size, args.overlap))
    if not all_children:
        raise SystemExit("No child chunks produced. Empty RAG is decorative garbage.")

    db_path.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_path), settings=Settings(anonymized_telemetry=False))
    if args.rebuild:
        for name in (args.parent_collection, args.child_collection):
            try:
                client.delete_collection(name)
            except Exception:
                pass
    emb = OllamaEmbeddingFunction(args.ollama_model, args.ollama_url)
    parent_col = client.get_or_create_collection(args.parent_collection, embedding_function=emb, metadata={"hnsw:space": "cosine", "description": "4-in-1 Indian law parent units"})
    child_col = client.get_or_create_collection(args.child_collection, embedding_function=emb, metadata={"hnsw:space": "cosine", "description": "4-in-1 Indian law child passages"})

    def add(collection, segments: list[Segment], label: str) -> None:
        ids = [s.id for s in segments]
        docs = [s.text for s in segments]
        metas = [metadata(s) for s in segments]
        for bi, bm, bd in tqdm(zip(batched(ids, args.batch_size), batched(metas, args.batch_size), batched(docs, args.batch_size)), total=math.ceil(len(ids) / args.batch_size), desc=f"Embed {label}"):
            collection.upsert(ids=list(bi), metadatas=list(bm), documents=list(bd))

    add(parent_col, all_parents, "parents")
    add(child_col, all_children, "children")

    con = reset_fts(fts_path)
    insert_fts(con, all_parents + all_children)
    con.close()

    manifest = {
        "db": str(db_path),
        "fts": str(fts_path),
        "parent_collection": args.parent_collection,
        "child_collection": args.child_collection,
        "embedding": "ollama",
        "ollama_model": args.ollama_model,
        "documents": docs_manifest,
        "parent_count": parent_col.count(),
        "child_count": child_col.count(),
        "child_size": args.child_size,
        "overlap": args.overlap,
    }
    db_path.mkdir(parents=True, exist_ok=True)
    (db_path / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))

def connect_fts(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    return con

def tokenize(q: str) -> list[str]:
    stop = {"the", "a", "an", "of", "to", "in", "and", "or", "for", "on", "by", "is", "are", "what", "which", "under", "does", "mean", "with", "from"}
    return [w.lower() for w in WORD_RE.findall(q) if len(w) > 1 and w.lower() not in stop]

def expand_query(q: str) -> str:
    bits = [q]
    low = q.lower()
    for k, v in LEGAL_EXPANSIONS.items():
        if re.search(rf"\b{re.escape(k)}\b", low):
            bits.append(v)
    return "\n".join(bits)

def fts_query(con: sqlite3.Connection, query: str, limit: int) -> list[dict]:
    terms = tokenize(query)
    if not terms:
        return []
    expr = " OR ".join(t.replace('"', '') for t in terms[:14])
    rows = con.execute("""
        SELECT d.id, d.text, d.metadata_json, bm25(documents_fts) AS score
        FROM documents_fts JOIN documents d ON d.id = documents_fts.id
        WHERE documents_fts MATCH ? AND d.level = 'passage'
        ORDER BY score LIMIT ?
    """, (expr, limit)).fetchall()
    return [{"id": r["id"], "text": r["text"], "meta": json.loads(r["metadata_json"]), "source": "fts", "rank": i, "raw_score": float(r["score"])} for i, r in enumerate(rows, 1)]

def vector_query(collection, query: str, limit: int) -> list[dict]:
    res = collection.query(query_texts=[query], n_results=limit, include=["documents", "metadatas", "distances"])
    return [{"id": id_, "text": doc, "meta": meta, "source": "vector", "rank": i, "raw_score": float(dist)} for i, (id_, doc, meta, dist) in enumerate(zip(res.get("ids", [[]])[0], res.get("documents", [[]])[0], res.get("metadatas", [[]])[0], res.get("distances", [[]])[0]), 1)]

def rerank(query: str, candidates: list[dict]) -> list[dict]:
    terms = tokenize(query)
    nums = set(re.findall(r"\b(?:article|section|sec\.?|s\.)\s*(\d+[A-Z]?)\b", query, flags=re.I))
    merged: dict[str, dict] = {}
    for c in candidates:
        item = merged.setdefault(c["id"], {**c, "sources": set(), "rrf": 0.0})
        item["sources"].add(c["source"])
        item["rrf"] += 1 / (60 + c["rank"])
        if c["source"] == "vector": item["vector_distance"] = c["raw_score"]
        if c["source"] == "fts": item["fts_bm25"] = c["raw_score"]
    out = []
    for item in merged.values():
        txt = item["text"].lower()
        meta = item["meta"]
        title = str(meta.get("unit_title") or "").lower()
        searchable = f"{title} {txt} {meta.get('doc_key', '')} {meta.get('unit_type', '')} {meta.get('unit_num', '')}".lower()
        coverage = sum(1 for t in terms if t in searchable) / max(1, len(terms))
        title_coverage = sum(1 for t in terms if t in title) / max(1, len(terms))
        num_boost = 0.30 if nums and str(meta.get("unit_num", "")).upper() in {n.upper() for n in nums} else 0
        hybrid = 0.12 if len(item["sources"]) > 1 else 0
        short_junk_penalty = 0.18 if len(txt) < 160 else 0.0
        item["score"] = item["rrf"] + coverage * 0.35 + title_coverage * 0.20 + num_boost + hybrid - short_junk_penalty
        item["sources"] = "+".join(sorted(item["sources"]))
        out.append(item)
    return sorted(out, key=lambda x: x["score"], reverse=True)


def detect_target_docs(question: str) -> set[str]:
    low = question.lower()
    docs: set[str] = set()
    direct = {
        "constitution": ["constitution", "article", "right to life", "personal liberty", "writ", "fundamental right", "directive principle", "schedule", "parliament", "president", "governor", "chief minister", "prime minister"],
        "bns": ["bns", "nyaya", "offence", "punishment", "murder", "theft", "rape", "hurt", "culpable", "criminal intimidation", "cheating", "robbery", "assault"],
        "bnss": ["bnss", "nagarik", "procedure", "fir", "first information report", "arrest", "custody", "bail", "anticipatory bail", "warrant", "summons", "investigation", "cognizable", "police report", "trial"],
        "bsa": ["bsa", "sakshya", "evidence", "admissible", "admissibility", "electronic", "digital", "electronic record", "proof", "witness", "confession", "secondary evidence"],
    }
    for key, words in direct.items():
        if any(w in low for w in words):
            docs.add(key)
    if not docs or any(w in low for w in ["compare", "difference", "relationship", "connected", "which law", "how does"]):
        # Cross-law questions need enough coverage to avoid one-document tunnel vision.
        if any(w in low for w in ["crime", "criminal", "case", "trial", "police", "court", "accused", "victim"]):
            docs.update({"bns", "bnss", "bsa"})
    return docs

def make_agentic_plan(question: str, max_queries: int = 6) -> list[dict]:
    low = question.lower()
    target_docs = detect_target_docs(question)
    plan: list[dict] = [{"query": question, "reason": "original user question", "doc_key": None}]
    doc_hints = {
        "constitution": "constitutional article rights powers duties India",
        "bns": "BNS offence ingredients punishment section",
        "bnss": "BNSS criminal procedure FIR arrest bail investigation trial section",
        "bsa": "BSA evidence admissibility proof electronic record section",
    }
    for doc in sorted(target_docs):
        plan.append({"query": f"{question} {doc_hints[doc]}", "reason": f"targeted retrieval for {doc.upper()}", "doc_key": doc})
    if "fir" in low and "bnss" not in target_docs:
        plan.append({"query": "first information report cognizable offence police report BNSS", "reason": "FIR expansion", "doc_key": "bnss"})
    if "electronic" in low or "digital" in low:
        plan.append({"query": "electronic digital record admissibility section 61 62 63 BSA", "reason": "electronic evidence expansion", "doc_key": "bsa"})
    if "murder" in low:
        plan.append({"query": "murder culpable homicide punishment BNS section 101 103 105", "reason": "BNS murder expansion", "doc_key": "bns"})
        plan.append({"query": "information relating cognizable offence police officer investigation BNSS section 173", "reason": "BNSS murder-case procedure expansion", "doc_key": "bnss"})
        plan.append({"query": "confession joint trial murder offence accused evidence BSA", "reason": "BSA murder-case evidence expansion", "doc_key": "bsa"})
    # Deduplicate while preserving order.
    out=[]; seen=set()
    for step in plan:
        key=(step["query"].lower(), step.get("doc_key"))
        if key not in seen:
            seen.add(key); out.append(step)
    return out[:max_queries]

def filter_doc_hits(hits: list[dict], doc_key: str | None) -> list[dict]:
    if not doc_key:
        return hits
    return [h for h in hits if h.get("meta", {}).get("doc_key") == doc_key]

def agentic_retrieve(args: argparse.Namespace, question: str) -> dict:
    plan = make_agentic_plan(question, args.agentic_steps)
    all_hits: dict[str, dict] = {}
    trace = []
    original_n = args.n
    original_candidates = args.candidates
    try:
        args.n = max(args.n, args.per_step_n)
        args.candidates = max(args.candidates, args.agentic_candidates)
        for step in plan:
            hits = retrieve(args, step["query"])
            hits = filter_doc_hits(hits, step.get("doc_key")) or hits
            trace.append({
                "query": step["query"],
                "reason": step["reason"],
                "doc_key": step.get("doc_key"),
                "hits": len(hits),
                "top": citation(hits[0]["meta"]) if hits else "none",
            })
            for h in hits[: args.per_step_n]:
                hit_key = h.get("meta", {}).get("parent_id") or h["id"]
                item = all_hits.setdefault(hit_key, {**h, "agent_sources": [], "agent_score": 0.0})
                item["agent_sources"].append(step["reason"])
                item["agent_score"] += h.get("score", 0.0) + (0.15 if step.get("doc_key") == h.get("meta", {}).get("doc_key") else 0.0)
    finally:
        args.n = original_n
        args.candidates = original_candidates
    target_docs = detect_target_docs(question)
    ranked = sorted(all_hits.values(), key=lambda h: h.get("agent_score", h.get("score", 0.0)), reverse=True)
    # Coverage repair: if a detected law family has no hit, force a targeted pass.
    covered = {h.get("meta", {}).get("doc_key") for h in ranked}
    missing = sorted(d for d in target_docs if d not in covered)
    if missing:
        original_n = args.n; original_candidates = args.candidates
        try:
            args.n = args.per_step_n; args.candidates = max(args.candidates, args.agentic_candidates)
            for doc in missing:
                repair_q = f"{question} {doc.upper()} relevant section article"
                repair_hits = filter_doc_hits(retrieve(args, repair_q), doc)
                trace.append({"query": repair_q, "reason": f"coverage repair for {doc.upper()}", "doc_key": doc, "hits": len(repair_hits), "top": citation(repair_hits[0]["meta"]) if repair_hits else "none"})
                for h in repair_hits[: args.per_step_n]:
                    hit_key = h.get("meta", {}).get("parent_id") or h["id"]
                    item = all_hits.setdefault(hit_key, {**h, "agent_sources": [], "agent_score": 0.0})
                    item["agent_sources"].append(f"coverage repair for {doc.upper()}")
                    item["agent_score"] += h.get("score", 0.0) + 0.2
        finally:
            args.n = original_n; args.candidates = original_candidates
    full_ranked = sorted(all_hits.values(), key=lambda h: h.get("agent_score", h.get("score", 0.0)), reverse=True)
    if target_docs:
        scoped_ranked = [h for h in full_ranked if h.get("meta", {}).get("doc_key") in target_docs]
        if scoped_ranked:
            full_ranked = scoped_ranked
    # Coverage-first final selection: agentic RAG is useless if BNS eats the whole context
    # while BNSS/BSA were explicitly targeted. Give each target law family at least one seat.
    selected: list[dict] = []
    selected_ids: set[str] = set()
    for doc in sorted(target_docs):
        doc_hits = [h for h in full_ranked if h.get("meta", {}).get("doc_key") == doc]
        if doc_hits:
            h = doc_hits[0]
            selected.append(h)
            selected_ids.add(h["id"])
    for h in full_ranked:
        if len(selected) >= args.n:
            break
        if h["id"] not in selected_ids:
            selected.append(h)
            selected_ids.add(h["id"])
    ranked = selected[: args.n]
    final_docs = {h.get("meta", {}).get("doc_key") for h in ranked}
    verification = {
        "target_docs": sorted(target_docs),
        "covered_docs": sorted(d for d in final_docs if d),
        "missing_docs": sorted(d for d in target_docs if d not in final_docs),
        "hybrid_hits": sum(1 for h in ranked if "fts" in h.get("sources", "") and "vector" in h.get("sources", "")),
        "total_unique_hits": len(all_hits),
    }
    return {"plan": plan, "trace": trace, "hits": ranked, "verification": verification}

def build_agentic_audit(agent: dict) -> str:
    v = agent["verification"]
    lines = [
        "Agentic retrieval audit:",
        f"- target_docs: {', '.join(v['target_docs']) or 'auto/general'}",
        f"- covered_docs: {', '.join(v['covered_docs']) or 'none'}",
        f"- missing_docs: {', '.join(v['missing_docs']) or 'none'}",
        f"- hybrid_hits: {v['hybrid_hits']}",
        f"- unique_candidates_seen: {v['total_unique_hits']}",
        "- retrieval_steps:",
    ]
    for i, t in enumerate(agent["trace"], 1):
        lines.append(f"  {i}. {t['reason']}: hits={t['hits']}; top={t['top']}")
    return "\n".join(lines)


def punishment_extract(question: str, hits: list[dict]) -> str | None:
    low = question.lower()
    if not any(w in low for w in ("punishment", "penalty", "sentence", "jail", "imprisonment", "fine")):
        return None
    for h in hits:
        meta = h.get("meta", {})
        if meta.get("doc_key") != "bns":
            continue
        cite = citation(meta)
        unit = str(meta.get("unit_num") or "")
        text = " ".join(h.get("text", "").split())
        if unit == "303" and "theft" in low:
            return (
                f"- Theft: imprisonment up to three years, or fine, or both. "
                f"Second/subsequent conviction: rigorous imprisonment from one to five years and fine. "
                f"First-time theft under ₹5,000 with return/restoration: community service. [{cite}]"
            )
        m = re.search(r"\(\d+\)\s*Whoever[^.]{0,900}?shall be punished.*?(?:\.|$)", text, flags=re.I)
        if not m:
            m = re.search(r"Whoever[^.]{0,900}?shall be punished.*?(?:\.|$)", text, flags=re.I)
        if m:
            return f"- {m.group(0)} [{cite}]"
    return None


def agentic_grounded_answer(question: str, hits: list[dict], verification: dict) -> str:
    by_doc: dict[str, dict] = {}
    for h in hits:
        doc = h.get("meta", {}).get("doc_key")
        if doc and doc not in by_doc:
            by_doc[doc] = h
    labels = {"constitution": "Constitution", "bns": "BNS", "bnss": "BNSS", "bsa": "BSA"}
    roles = {
        "constitution": "constitutional rule/rights backdrop",
        "bns": "substantive offence/punishment law",
        "bnss": "criminal procedure: reporting, investigation, trial, court process",
        "bsa": "evidence/proof/admissibility rules",
    }
    lines = ["Direct answer:"]
    direct_punishment = punishment_extract(question, hits)
    if direct_punishment:
        lines.append(direct_punishment)
    elif by_doc:
        parts = []
        for doc in ["constitution", "bns", "bnss", "bsa"]:
            if doc in by_doc:
                parts.append(f"{labels[doc]} gives the {roles[doc]} [{citation(by_doc[doc]['meta'])}]")
        lines.append("- " + "; ".join(parts) + ".")
    else:
        lines.append("- No grounded source hits were retrieved.")
    if not (direct_punishment and set(by_doc) == {"bns"}):
        lines.append("")
        lines.append("Law split:")
        for doc in ["constitution", "bns", "bnss", "bsa"]:
            h = by_doc.get(doc)
            if not h:
                if doc in verification.get("target_docs", []):
                    lines.append(f"- {labels[doc]}: expected, but not found in final retrieved sources.")
                continue
            snippet = " ".join(h["text"].split())[:420]
            lines.append(f"- {labels[doc]}: {citation(h['meta'])}. Evidence: {snippet}...")
    lines.append("")
    lines.append("Citations:")
    for i, h in enumerate(hits, 1):
        lines.append(f"- [S{i}] {citation(h['meta'])}")
    lines.append("")
    missing = verification.get("missing_docs", [])
    conf_label, conf_score = confidence_label(hits, verification)
    lines.append(f"Confidence: {conf_label} ({conf_score})")
    lines.append("")
    lines.append("Verification note:")
    if missing:
        lines.append(f"- Missing expected law families: {', '.join(missing)}. Do not treat the answer as complete.")
    else:
        lines.append(f"- Covered expected law families: {', '.join(verification.get('covered_docs', [])) or 'none'}. Hybrid hits: {verification.get('hybrid_hits', 0)}.")
    lines.append("")
    lines.append("Practical note / caution:")
    lines.append("- This is grounded study guidance from the local corpus, not legal advice. For a real case, consult an advocate.")
    return "\n".join(lines)

def fetch_parent(con: sqlite3.Connection, parent_id: str | None) -> tuple[str | None, dict | None]:
    if not parent_id:
        return None, None
    row = con.execute("SELECT text, metadata_json FROM documents WHERE id=?", (parent_id,)).fetchone()
    if not row:
        return None, None
    return row["text"], json.loads(row["metadata_json"])

def open_retriever(args: argparse.Namespace):
    db_path = args.db.resolve()
    fts_path = args.fts.resolve()
    if not db_path.exists() or not fts_path.exists():
        raise SystemExit("Super law DB not built. Run: ./law_super_advisor.py build --rebuild")
    emb = OllamaEmbeddingFunction(args.ollama_model, args.ollama_url)
    client = chromadb.PersistentClient(path=str(db_path), settings=Settings(anonymized_telemetry=False))
    child = client.get_collection(args.child_collection, embedding_function=emb)
    con = connect_fts(fts_path)
    return child, con

def retrieve(args: argparse.Namespace, question: str) -> list[dict]:
    child, con = open_retriever(args)
    q = expand_query(question)
    if getattr(args, "use_learning", True):
        mems = relevant_learnings(args, question, 3)
        if mems:
            q += "\nPrior useful prompts:\n" + "\n".join(m["prompt"] for m in mems)
    hits = rerank(q, vector_query(child, q, args.candidates) + fts_query(con, q, args.candidates))[: args.n]
    if args.expand_parent:
        expanded = []
        for h in hits:
            parent_text, parent_meta = fetch_parent(con, h["meta"].get("parent_id"))
            if parent_text and parent_meta:
                h = {**h, "text": parent_text, "meta": {**h["meta"], "parent_meta": parent_meta}}
            expanded.append(h)
        hits = expanded
    con.close()
    return hits

def citation(meta: dict) -> str:
    label = f"{meta.get('doc_title', 'Unknown')}"
    unit_type = meta.get("unit_type")
    unit_num = meta.get("unit_num")
    if unit_type and unit_num:
        label += f", {unit_type.title()} {unit_num}"
    elif meta.get("chapter"):
        label += f", Chapter {meta['chapter']}"
    if meta.get("page_start") == meta.get("page_end"):
        label += f", p.{meta.get('page_start')}"
    else:
        label += f", p.{meta.get('page_start')}-{meta.get('page_end')}"
    return label


# ---------- Improvements: cache, self-learning, confidence, KG, chat/study/eval ----------
SESSION_CACHE = {}
CONCEPT_ALIASES = {"murder":["murder","culpable homicide"],"bail":["bail","bond","anticipatory bail"],"fir":["fir","first information report","cognizable offence"],"arrest":["arrest","custody","warrant"],"evidence":["evidence","proof","admissibility","witness"],"electronic evidence":["electronic record","digital","computer output"],"confession":["confession","admission"],"article 21":["article 21","life","personal liberty"],"trial":["trial","court","accused","charge"]}

def normalize_question(q: str) -> str:
    q = re.sub(r"\s+", " ", q.lower()).strip()
    return re.sub(r"[^a-z0-9 ]+", "", q)

def cache_key(q: str) -> str:
    return hashlib.sha256(normalize_question(q).encode()).hexdigest()

def ensure_learning_db(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path)
    con.executescript("""
    CREATE TABLE IF NOT EXISTS answer_cache(qhash TEXT PRIMARY KEY, normalized_question TEXT NOT NULL, question TEXT NOT NULL, answer TEXT NOT NULL, hits_json TEXT NOT NULL, meta_json TEXT NOT NULL, created_at REAL NOT NULL, last_used REAL NOT NULL, uses INTEGER NOT NULL DEFAULT 0);
    CREATE TABLE IF NOT EXISTS prompt_memory(id TEXT PRIMARY KEY, prompt TEXT NOT NULL, normalized_prompt TEXT NOT NULL, notes TEXT NOT NULL, target_docs TEXT NOT NULL, citations TEXT NOT NULL, created_at REAL NOT NULL, uses INTEGER NOT NULL DEFAULT 0);
    CREATE VIRTUAL TABLE IF NOT EXISTS prompt_memory_fts USING fts5(id UNINDEXED, prompt, notes, target_docs, citations);
    """)
    con.commit(); con.close()

def cache_get(args: argparse.Namespace, question: str) -> dict | None:
    key = cache_key(question)
    if key in SESSION_CACHE:
        item = dict(SESSION_CACHE[key]); item["cache_level"] = "L1-memory"; return item
    db = getattr(args, "cache_db", DEFAULT_CACHE_DB); ttl_days = getattr(args, "cache_ttl_days", 14)
    ensure_learning_db(db)
    con = sqlite3.connect(db); con.row_factory = sqlite3.Row
    row = con.execute("SELECT * FROM answer_cache WHERE qhash=?", (key,)).fetchone()
    if not row: con.close(); return None
    if ttl_days > 0 and time.time() - row["created_at"] > ttl_days * 86400: con.close(); return None
    con.execute("UPDATE answer_cache SET last_used=?, uses=uses+1 WHERE qhash=?", (time.time(), key)); con.commit(); con.close()
    item = {"answer": row["answer"], "hits": json.loads(row["hits_json"]), "meta": json.loads(row["meta_json"]), "cache_level": "L2-sqlite-exact"}
    SESSION_CACHE[key] = item
    return item

def cache_set(args: argparse.Namespace, question: str, answer: str, hits: list[dict], meta: dict) -> None:
    db = getattr(args, "cache_db", DEFAULT_CACHE_DB); ensure_learning_db(db)
    key = cache_key(question); now = time.time(); norm = normalize_question(question)
    safe_hits = [{"id": h.get("id"), "citation": citation(h.get("meta", {})), "sources": h.get("sources", ""), "score": h.get("score", h.get("agent_score", 0.0))} for h in hits]
    con = sqlite3.connect(db)
    con.execute("INSERT OR REPLACE INTO answer_cache VALUES (?,?,?,?,?,?,?,?,COALESCE((SELECT uses FROM answer_cache WHERE qhash=?),0))", (key, norm, question, answer, json.dumps(safe_hits), json.dumps(meta), now, now, key))
    con.commit(); con.close(); SESSION_CACHE[key] = {"answer": answer, "hits": safe_hits, "meta": meta}

def add_learning(args: argparse.Namespace, question: str, answer: str, hits: list[dict], verification: dict) -> None:
    if getattr(args, "no_learn", False): return
    db = getattr(args, "cache_db", DEFAULT_CACHE_DB); ensure_learning_db(db)
    cites = "; ".join(citation(h.get("meta", {})) for h in hits[:6]); notes = " ".join(answer.split())[:1200]
    target_docs = ",".join(verification.get("target_docs", []) or sorted({h.get("meta", {}).get("doc_key", "") for h in hits if h.get("meta", {}).get("doc_key")}))
    mid = sha_id(normalize_question(question), target_docs, prefix="mem"); now=time.time()
    con = sqlite3.connect(db)
    con.execute("INSERT OR REPLACE INTO prompt_memory VALUES (?,?,?,?,?,?,?,COALESCE((SELECT uses FROM prompt_memory WHERE id=?),0))", (mid, question, normalize_question(question), notes, target_docs, cites, now, mid))
    con.execute("DELETE FROM prompt_memory_fts WHERE id=?", (mid,)); con.execute("INSERT INTO prompt_memory_fts VALUES (?,?,?,?,?)", (mid, question, notes, target_docs, cites))
    con.commit(); con.close()

def relevant_learnings(args: argparse.Namespace, question: str, limit: int = 3) -> list[dict]:
    db = getattr(args, "cache_db", DEFAULT_CACHE_DB)
    if not Path(db).exists(): return []
    ensure_learning_db(db); terms = tokenize(question)
    if not terms: return []
    expr = " OR ".join(t.replace('"','') for t in terms[:10])
    con = sqlite3.connect(db); con.row_factory = sqlite3.Row
    try:
        rows = con.execute("SELECT m.* FROM prompt_memory_fts JOIN prompt_memory m ON m.id=prompt_memory_fts.id WHERE prompt_memory_fts MATCH ? LIMIT ?", (expr, limit)).fetchall()
    except sqlite3.OperationalError:
        rows = []
    con.close(); return [dict(r) for r in rows]

def confidence_label(hits: list[dict], verification: dict | None = None) -> tuple[str, float]:
    verification = verification or {}
    if not hits: return "Low", 0.0
    hybrid = sum(1 for h in hits if "fts" in h.get("sources", "") and "vector" in h.get("sources", "")) / max(1, len(hits))
    target = set(verification.get("target_docs") or []); covered = set(verification.get("covered_docs") or [h.get("meta", {}).get("doc_key") for h in hits])
    coverage = len(target & covered) / max(1, len(target)) if target else min(1.0, len(covered)/2)
    avg_score = min(1.0, sum(float(h.get("score", h.get("agent_score", 0.0))) for h in hits[:5]) / max(1, min(5, len(hits))))
    score = max(0.0, min(1.0, .38*coverage + .32*hybrid + .30*avg_score - (.25 if verification.get("missing_docs") else 0)))
    return ("High" if score >= .68 else "Medium" if score >= .42 else "Low"), round(score, 2)

def build_kg_tables(fts_path: Path, limit: int = 0) -> dict:
    con = sqlite3.connect(fts_path); con.row_factory = sqlite3.Row
    con.executescript("CREATE TABLE IF NOT EXISTS kg_nodes(id TEXT PRIMARY KEY,type TEXT,label TEXT,metadata_json TEXT DEFAULT '{}'); CREATE TABLE IF NOT EXISTS kg_edges(src TEXT,dst TEXT,type TEXT,weight REAL DEFAULT 1.0,evidence TEXT,metadata_json TEXT DEFAULT '{}',PRIMARY KEY(src,dst,type)); DELETE FROM kg_nodes; DELETE FROM kg_edges;")
    def node(i,t,l,m=None): con.execute("INSERT OR IGNORE INTO kg_nodes VALUES (?,?,?,?)", (i,t,l,json.dumps(m or {})))
    def edge(s,d,t,w=1.0,e='',m=None): con.execute("INSERT OR REPLACE INTO kg_edges VALUES (?,?,?,?,?,?)", (s,d,t,w,(e or '')[:500],json.dumps(m or {})))
    sql="SELECT * FROM documents WHERE unit_num IS NOT NULL ORDER BY doc_key, unit_num" + (" LIMIT ?" if limit else "")
    rows=con.execute(sql, ((limit,) if limit else ())).fetchall()
    for r in rows:
        doc=f"doc:{r['doc_key']}"; node(doc,"document",r['doc_title'],{"doc_key":r['doc_key']})
        unit=f"unit:{r['doc_key']}:{r['unit_type']}:{r['unit_num']}"; label=f"{r['doc_key'].upper()} {str(r['unit_type']).title()} {r['unit_num']}: {r['unit_title'] or ''}".strip()
        node(unit,r['unit_type'] or 'unit',label,{"doc_key":r['doc_key'],"page_start":r['page_start'],"page_end":r['page_end']}); edge(doc,unit,"contains",1,r['text'])
        low=r['text'].lower()
        for concept, aliases in CONCEPT_ALIASES.items():
            if any(a in low for a in aliases):
                cid=f"concept:{concept}"; node(cid,"concept",concept.title(),{"aliases":aliases}); edge(cid,unit,"mentioned_in",.8,r['text']); edge(unit,cid,"mentions",.8,r['text'])
    for concept in CONCEPT_ALIASES:
        cid=f"concept:{concept}"; linked=[x[0] for x in con.execute("SELECT dst FROM kg_edges WHERE src=? AND type='mentioned_in' LIMIT 80",(cid,)).fetchall()]
        for i,a in enumerate(linked):
            for b in linked[i+1:i+8]:
                if len(a.split(':'))>2 and len(b.split(':'))>2 and a.split(':')[1] != b.split(':')[1]: edge(a,b,"related_by_concept",.35,concept); edge(b,a,"related_by_concept",.35,concept)
    con.commit(); counts={"nodes":con.execute("SELECT COUNT(*) FROM kg_nodes").fetchone()[0],"edges":con.execute("SELECT COUNT(*) FROM kg_edges").fetchone()[0]}; con.close(); return counts

def query_kg(fts_path: Path, query: str, limit: int = 40):
    con=sqlite3.connect(fts_path); con.row_factory=sqlite3.Row; nodes=[]
    for t in (tokenize(query)[:5] or [""]): nodes += [dict(r) for r in con.execute("SELECT * FROM kg_nodes WHERE lower(label) LIKE ? LIMIT ?", (f"%{t.lower()}%", limit)).fetchall()]
    seen={}; nodes=[seen.setdefault(n['id'],n) for n in nodes if n['id'] not in seen][:limit]; ids=[n['id'] for n in nodes]; edges=[]
    if ids:
        ph=','.join('?' for _ in ids); sql="SELECT * FROM kg_edges WHERE src IN (" + ph + ") OR dst IN (" + ph + ") LIMIT ?"; edges=[dict(r) for r in con.execute(sql, (*ids,*ids,limit*3)).fetchall()]
    con.close(); return nodes, edges

def render_kg_html(fts_path: Path, query: str = "", limit: int = 80) -> str:
    nodes, edges = query_kg(fts_path, query or "murder evidence bail article", limit)
    W,H=1200,760; cx,cy=W/2,H/2; radius=270; import math as _math
    pos={n['id']:(cx+radius*_math.cos(2*_math.pi*i/max(1,len(nodes))), cy+radius*_math.sin(2*_math.pi*i/max(1,len(nodes)))) for i,n in enumerate(nodes)}
    colors={"document":"#fbbf24","concept":"#22d3ee","section":"#34d399","article":"#a78bfa","passage":"#64748b"}; node_ids=set(pos); edge_svg=[]
    for e in edges:
        if e['src'] in node_ids and e['dst'] in node_ids:
            x1,y1=pos[e['src']]; x2,y2=pos[e['dst']]; edge_svg.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#475569" stroke-width="1" opacity="0.45"/>')
    node_svg=[]
    for n in nodes:
        x,y=pos[n['id']]; c=colors.get(n['type'],"#94a3b8"); label=html.escape(n['label'][:42]); node_svg.append(f'<g><circle cx="{x:.1f}" cy="{y:.1f}" r="18" fill="#0f172a" stroke="{c}" stroke-width="2"/><text x="{x:.1f}" y="{y+34:.1f}" text-anchor="middle" fill="#e2e8f0" font-size="10">{label}</text><title>{html.escape(n["label"])}</title></g>')
    return f"""<!doctype html><html><head><meta charset='utf-8'><title>The Law Knowledge Graph</title><style>body{{margin:0;background:#020617;color:#e2e8f0;font-family:monospace}}.wrap{{padding:24px}}.card{{border:1px solid #1e293b;border-radius:16px;background:#0f172a;padding:16px}}svg{{width:100%;height:auto;background:#020617;border-radius:12px}}h1{{color:#f8fafc}}.sub{{color:#94a3b8}}</style></head><body><div class='wrap'><h1>The Law Knowledge Graph</h1><p class='sub'>Query: {html.escape(query or 'overview')} • nodes={len(nodes)} edges={len(edges)} • local SQLite KG</p><div class='card'><svg viewBox='0 0 {W} {H}' xmlns='http://www.w3.org/2000/svg'><defs><pattern id='grid' width='40' height='40' patternUnits='userSpaceOnUse'><path d='M 40 0 L 0 0 0 40' fill='none' stroke='#1e293b' stroke-width='.5'/></pattern></defs><rect width='100%' height='100%' fill='url(#grid)'/>{''.join(edge_svg)}{''.join(node_svg)}</svg></div><p class='sub'>Open with: xdg-open this-file.html</p></div></body></html>"""

def format_answer_payload(answer,hits,verification,confidence,mode):
    if mode == "json": return json.dumps({"answer":answer,"confidence":{"label":confidence[0],"score":confidence[1]},"verification":verification,"sources":[citation(h.get('meta',{})) for h in hits]}, indent=2)
    return answer

def cmd_kg_build(args):
    c=build_kg_tables(args.fts,args.limit); print(f"KG built: nodes={c['nodes']} edges={c['edges']}")

def cmd_kg_view(args):
    con=sqlite3.connect(args.fts); exists=con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='kg_nodes'").fetchone(); con.close()
    if not exists: build_kg_tables(args.fts,0)
    args.output.parent.mkdir(parents=True, exist_ok=True); args.output.write_text(render_kg_html(args.fts,args.query,args.limit),encoding='utf-8'); print(f"KG visual written: {args.output.resolve()}"); print(f"Open: xdg-open {str(args.output.resolve())!r}")

def cmd_learn_status(args):
    ensure_learning_db(args.cache_db); con=sqlite3.connect(args.cache_db); ac=con.execute("SELECT COUNT(*),COALESCE(SUM(uses),0) FROM answer_cache").fetchone(); pm=con.execute("SELECT COUNT(*),COALESCE(SUM(uses),0) FROM prompt_memory").fetchone(); con.close(); print(f"Learning/cache DB: {args.cache_db.resolve()}\nL2 cached answers: {ac[0]} rows, uses={ac[1]}\nPrompt memories: {pm[0]} rows, uses={pm[1]}")


def app_console() -> Console:
    """Keep the terminal app readable on ultrawide terminals."""
    probe = Console()
    return Console(width=min(max(probe.width, 72), 104), soft_wrap=False)


def render_app_header(console: Console) -> None:
    console.print("\n[bold red]§ THE LAW[/] [dim]local Indian-law RAG[/]")
    console.print("[dim]commands: /help  /sources  /audit  /clear  /exit[/]\n")


def wrap_answer_text(answer: str, width: int = 96) -> str:
    """Plain terminal wrapping; Rich Markdown pads weirdly in captured/ultrawide terminals."""
    out: list[str] = []
    for raw in answer.splitlines():
        line = raw.strip()
        if not line:
            out.append("")
        elif line.endswith(":"):
            out.append(line)
        elif line.startswith("- "):
            out.append(textwrap.fill(line, width=width, subsequent_indent="  "))
        else:
            out.append(textwrap.fill(line, width=width))
    return "\n".join(out)


def render_app_answer(console: Console, answer: str, hits: list[dict], verification: dict) -> None:
    conf = confidence_label(hits, verification)
    source = citation(hits[0]["meta"]) if hits else "no source"
    console.rule(f"[bold red]answer[/] [dim]{conf[0]} {conf[1]} • {source}[/]", style="red")
    console.print(wrap_answer_text(answer, max(68, console.width - 2)), markup=False)
    console.rule(style="red")


def render_app_sources(console: Console, hits: list[dict]) -> None:
    if not hits:
        console.print("[yellow]No sources yet. Ask something first.[/]")
        return
    table = Table(show_header=True, header_style="bold red", box=None, expand=False)
    table.add_column("#", justify="right", style="dim")
    table.add_column("Source")
    table.add_column("Score", justify="right", style="yellow")
    for i, h in enumerate(hits, 1):
        table.add_row(str(i), citation(h["meta"]), f"{h.get('agent_score', h.get('score', 0.0)):.3f}")
    console.print(table)


def cmd_chat(args):
    console=app_console(); render_app_header(console); history=[]; last_sources=[]; last_audit=''
    while True:
        try: q=input('law> ').strip()
        except EOFError: print(); break
        except KeyboardInterrupt: print("\nCourt adjourned. No traceback, no goblin entrails."); break
        if not q: continue
        if q in {'/exit','/quit'}: break
        if q=='/help': console.print('Ask questions. Commands: /sources /audit /clear /exit'); continue
        if q=='/clear': history.clear(); print('history cleared'); continue
        if q=='/sources': render_app_sources(console, last_sources); continue
        if q=='/audit': console.print(last_audit or 'no audit yet'); continue
        if reply := small_talk_reply(q):
            console.rule("[bold red]answer[/]", style="red"); console.print(reply); console.rule(style="red")
            history.append(q)
            continue
        full=q if not history else f"Conversation context: {' | '.join(history[-4:])}\nCurrent question: {q}"
        try:
            agent=agentic_retrieve(args,full); hits=agent['hits']; last_sources=hits; last_audit=build_agentic_audit(agent); answer=agentic_grounded_answer(q,hits,agent['verification']); render_app_answer(console,answer,hits,agent['verification']); add_learning(args,q,answer,hits,agent['verification']); history.append(q)
        except KeyboardInterrupt:
            print("\nCancelled current query. Type /exit to leave.")

def cmd_case(args):
    agent=agentic_retrieve(args,f"case workflow {args.query} offence procedure evidence constitutional rights"); hits=agent['hits']; label,score=confidence_label(hits,agent['verification']); answer=f"Case workflow: {args.query}\nConfidence: {label} ({score})\n\n1. Offence / punishment (BNS)\n2. Procedure / police / court process (BNSS)\n3. Evidence / proof / admissibility (BSA)\n4. Constitutional guardrails if triggered\n\n"+agentic_grounded_answer(args.query,hits,agent['verification']); print(answer); add_learning(args,args.query,answer,hits,agent['verification'])

def cmd_study(args):
    agent=agentic_retrieve(args,f"study guide key sections examples flashcards {args.query}"); hits=agent['hits']; base=agentic_grounded_answer(args.query,hits,agent['verification']); cards=[f"- Q: What matters in {citation(h.get('meta',{}))}?\n  A: {' '.join(h['text'].split())[:220]}..." for h in hits[:5]]; answer=f"Study mode: {args.query}\n\nSimple map:\n{base}\n\nFlashcards:\n"+'\n'.join(cards); print(answer); add_learning(args,args.query,answer,hits,agent['verification'])

def cmd_eval(args):
    if not args.file.exists():
        args.file.parent.mkdir(parents=True, exist_ok=True); args.file.write_text('\n'.join([json.dumps({"query":"What is murder under BNS?","expect_docs":["bns"]}),json.dumps({"query":"How does FIR work under BNSS?","expect_docs":["bnss"]}),json.dumps({"query":"What is electronic evidence under BSA?","expect_docs":["bsa"]}),json.dumps({"query":"How do BNS, BNSS, and BSA connect in a murder case?","expect_docs":["bns","bnss","bsa"]})])+'\n')
    total=passed=0
    for line in args.file.read_text().splitlines():
        if not line.strip(): continue
        total+=1; spec=json.loads(line); agent=agentic_retrieve(args,spec['query']); docs=set(agent['verification'].get('covered_docs',[])); exp=set(spec.get('expect_docs',[])); ok=exp.issubset(docs) and bool(agent['hits']); passed+=int(ok); print(f"{'PASS' if ok else 'FAIL'} {spec['query']} expected={sorted(exp)} covered={sorted(docs)}")
    print(f"Eval: {passed}/{total} passed")

def cmd_search(args: argparse.Namespace) -> None:
    hits = retrieve(args, args.query)
    for i, h in enumerate(hits, 1):
        print(f"\n[{i}] score={h['score']:.4f} sources={h['sources']} {citation(h['meta'])}")
        print("-" * 110)
        print(" ".join(h["text"].split())[: args.max_chars])

def build_context(hits: list[dict], max_chars: int) -> str:
    blocks = []
    used = 0
    for i, h in enumerate(hits, 1):
        cite = citation(h["meta"])
        text = " ".join(h["text"].split())
        block = f"[S{i}] {cite}\n{text}\n"
        if used + len(block) > max_chars:
            break
        blocks.append(block)
        used += len(block)
    return "\n".join(blocks)

def ollama_generate(question: str, context: str, args: argparse.Namespace, audit: str = "") -> str:
    audit_summary = ""
    if audit:
        # Do not feed retrieval-step top hits to the model; it may cite audit text instead of sources.
        audit_summary = audit.split("- retrieval_steps:", 1)[0].strip()
    audit_block = f"\nCoverage audit only. Do NOT cite this audit; cite retrieved sources only:\n{audit_summary}\n" if audit_summary else ""
    prompt = f"""
Retrieved sources:
{context}
{audit_block}
User question: {question}

Answer format only. Do not reveal hidden reasoning or scratchpad. Use retrieved sources for claims and use coverage audit only to mention missing law families:
- Direct answer
- Law split: Constitution / BNS / BNSS / BSA where relevant
- Citations
- Verification note: mention if any expected law family was not found in retrieved sources
- Practical note / caution
"""
    text = nvidia_nim.chat(
        args.chat_model,
        prompt.strip(),
        system=SYSTEM_PROMPT,
        ollama_url=args.ollama_url,
        max_tokens=1500,
    )
    # Some tiny local models leak planning chatter or repeat the answer. Cut the courtroom goblin off.
    leak = re.search(r"(?i)\bnow\s+produce\s+answer[^\n.]*[\n.]?", text)
    if leak:
        if leak.start() > 0:
            text = text[: leak.start()].strip()
        else:
            text = text[leak.end():].strip()
    markers = ["Direct answer:", "Direct answer", "**Direct answer**", "- Direct answer"]
    starts = [text.find(m) for m in markers if text.find(m) > 0]
    if starts:
        text = text[min(starts):].strip()
    # If the model repeats a second Direct answer, keep the first completed answer block.
    second = re.search(r"(?is)(Direct answer:.*?)(?:\n\s*)Direct answer:", text)
    if second:
        text = second.group(1).strip()
    return text

def cmd_ask(args: argparse.Namespace) -> None:
    if reply := small_talk_reply(args.query):
        console = app_console()
        console.rule("[bold red]answer[/]", style="red")
        console.print(reply)
        console.rule(style="red")
        return
    if getattr(args, "use_cache", False) and not getattr(args, "no_llm", False):
        cached = cache_get(args, args.query)
        if cached:
            print(cached["answer"] if getattr(args, "format", "rich") != "json" else json.dumps(cached, indent=2))
            print(f"\nCache: {cached.get('cache_level', 'cached')}")
            return
    audit = ""
    agent = None
    if getattr(args, "agentic", False):
        agent = agentic_retrieve(args, args.query)
        hits = agent["hits"]
        audit = build_agentic_audit(agent)
    else:
        hits = retrieve(args, args.query)
    if args.no_llm:
        if agent:
            print(audit)
            for i, h in enumerate(hits, 1):
                print(f"\n[{i}] agent_score={h.get('agent_score', h.get('score', 0.0)):.4f} sources={h['sources']} {citation(h['meta'])}")
                print("-" * 110)
                print(" ".join(h["text"].split())[: args.max_chars])
        else:
            cmd_search(args)
        return
    if not hits:
        print("No grounded hits. Ask differently or rebuild the corpus, mate.")
        return
    context = build_context(hits, args.context_chars)
    verification = agent["verification"] if agent else {"covered_docs": sorted({h.get("meta", {}).get("doc_key") for h in hits if h.get("meta", {}).get("doc_key")}), "target_docs": [], "missing_docs": [], "hybrid_hits": sum(1 for h in hits if "fts" in h.get("sources", "") and "vector" in h.get("sources", ""))}
    if agent and not getattr(args, "force_llm", False):
        answer = agentic_grounded_answer(args.query, hits, verification)
    else:
        answer = ollama_generate(args.query, context, args, audit=audit)
        label, score = confidence_label(hits, verification)
        answer += f"\n\nConfidence: {label} ({score})"
    conf = confidence_label(hits, verification)
    if getattr(args, "format", "rich") in {"markdown", "json"}:
        print(format_answer_payload(answer, hits, verification, conf, args.format))
    else:
        console = app_console()
        render_app_answer(console, answer, hits, verification)
        if agent and getattr(args, "show_audit", False):
            console.print(audit)
        render_app_sources(console, hits)
    if not getattr(args, "no_learn", False):
        add_learning(args, args.query, answer, hits, verification)
    if getattr(args, "use_cache", False):
        cache_set(args, args.query, answer, hits, {"confidence": conf[0], "confidence_score": conf[1], "verification": verification})

def cmd_status(args: argparse.Namespace) -> None:
    console = Console()
    table = Table(title="The Law Super Advisor corpus")
    table.add_column("Doc")
    table.add_column("PDF")
    table.add_column("Pages")
    table.add_column("Parents")
    table.add_column("Children")
    manifest = {}
    if (args.db / "manifest.json").exists():
        manifest = json.loads((args.db / "manifest.json").read_text(encoding="utf-8"))
    counts = {}
    if args.fts.exists():
        con = connect_fts(args.fts)
        for row in con.execute("SELECT doc_key, SUM(level!='passage') AS parents, SUM(level='passage') AS children FROM documents GROUP BY doc_key"):
            counts[row["doc_key"]] = row
        con.close()
    docs_by_key = {d.get("key"): d for d in manifest.get("documents", [])}
    for doc in CORPUS:
        d = docs_by_key.get(doc["key"], {})
        c = counts.get(doc["key"])
        table.add_row(doc["title"], "yes" if doc["path"].exists() else "missing", str(d.get("pages_with_text", "?")), str(c["parents"] if c else "?"), str(c["children"] if c else "?"))
    console.print(table)
    console.print(f"DB: {args.db.resolve()}")
    console.print(f"FTS: {args.fts.resolve()}")
    if manifest:
        console.print(f"Chroma: parent_count={manifest.get('parent_count')} child_count={manifest.get('child_count')} embedding={manifest.get('ollama_model')}")

def check_ollama(url: str) -> tuple[bool, str]:
    try:
        r = requests.get(f"{url.rstrip('/')}/api/tags", timeout=3)
        r.raise_for_status()
        models = [m.get("name", "") for m in r.json().get("models", [])]
        return True, ", ".join(models[:8]) or "running, no models listed"
    except Exception as exc:
        return False, str(exc)


def cmd_doctor(args: argparse.Namespace) -> None:
    """Open-source-friendly health check: no embeddings, no chat, just readiness."""
    console = Console()
    table = Table(title=f"The Law doctor v{VERSION}")
    table.add_column("Check")
    table.add_column("Status")
    table.add_column("Detail")

    missing_pdfs = [doc["path"].name for doc in CORPUS if not doc["path"].exists()]
    table.add_row("PDF corpus", "OK" if not missing_pdfs else "MISSING", ", ".join(missing_pdfs) if missing_pdfs else "all configured PDFs present")
    table.add_row("Chroma DB", "OK" if args.db.exists() else "MISSING", str(args.db.resolve()))
    table.add_row("SQLite FTS", "OK" if args.fts.exists() else "MISSING", str(args.fts.resolve()))
    table.add_row("Learning cache", "OK" if args.cache_db.exists() else "OPTIONAL", str(args.cache_db.resolve()))

    if args.fts.exists():
        try:
            con = connect_fts(args.fts)
            rows = con.execute("SELECT doc_key, COUNT(*) FROM documents GROUP BY doc_key").fetchall()
            con.close()
            detail = ", ".join(f"{r[0]}={r[1]}" for r in rows) or "schema exists, no rows"
            table.add_row("FTS contents", "OK" if rows else "EMPTY", detail)
        except sqlite3.Error as exc:
            table.add_row("FTS contents", "BROKEN", str(exc))

    ok, detail = check_ollama(args.ollama_url)
    table.add_row("Ollama (embeddings)", "OK" if ok else "OFFLINE", detail)
    nok, ndetail = nvidia_nim.check_nvidia(timeout=10)
    table.add_row("NVIDIA NIM (chat)", "OK" if nok else "OFFLINE", ndetail or "no API key in .env")
    console.print(table)

    if missing_pdfs or not args.db.exists() or not args.fts.exists():
        console.print("\nNext: place PDFs in data/pdfs/, start Ollama (embeddings), set NVIDIA_NIM_API_KEY in .env, then run:")
        console.print("  python law_super_advisor.py build --rebuild")


def main() -> None:
    p = argparse.ArgumentParser(description="4-in-1 Indian law hybrid VectorDB + advisor")
    p.add_argument("--version", action="version", version=f"The Law {VERSION}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--db", type=Path, default=DEFAULT_DB)
    common.add_argument("--fts", type=Path, default=DEFAULT_FTS)
    common.add_argument("--parent-collection", default=DEFAULT_PARENT_COLLECTION)
    common.add_argument("--child-collection", default=DEFAULT_CHILD_COLLECTION)
    common.add_argument("--ollama-model", default=DEFAULT_EMBEDDING_MODEL)
    common.add_argument("--ollama-url", default=DEFAULT_OLLAMA_URL)
    common.add_argument("--cache-db", type=Path, default=DEFAULT_CACHE_DB)
    common.add_argument("--cache-ttl-days", type=int, default=14)
    common.add_argument("--no-learn", action="store_true")
    common.add_argument("--no-learning-retrieval", dest="use_learning", action="store_false", default=True)
    sub = p.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", parents=[common], help="Build/rebuild the connected 4-document VectorDB")
    b.add_argument("--child-size", type=int, default=850)
    b.add_argument("--overlap", type=int, default=140)
    b.add_argument("--batch-size", type=int, default=64)
    b.add_argument("--rebuild", action="store_true")
    b.set_defaults(func=build)

    s = sub.add_parser("search", parents=[common], help="Hybrid search without LLM")
    s.add_argument("query")
    s.add_argument("--n", type=int, default=6)
    s.add_argument("--candidates", type=int, default=36)
    s.add_argument("--max-chars", type=int, default=1500)
    s.add_argument("--expand-parent", action="store_true")
    s.set_defaults(func=cmd_search)

    a = sub.add_parser("ask", parents=[common], help="Ask the local law advisor with citations")
    a.add_argument("query")
    a.add_argument("--n", type=int, default=8)
    a.add_argument("--candidates", type=int, default=42)
    a.add_argument("--context-chars", type=int, default=14000)
    a.add_argument("--chat-model", default=DEFAULT_CHAT_MODEL)
    a.add_argument("--expand-parent", action="store_true", default=True)
    a.add_argument("--no-llm", action="store_true")
    a.add_argument("--max-chars", type=int, default=1500)
    a.add_argument("--agentic", action="store_true", help="Use multi-step agentic retrieval with coverage verification")
    a.add_argument("--agentic-steps", type=int, default=6)
    a.add_argument("--agentic-candidates", type=int, default=56)
    a.add_argument("--per-step-n", type=int, default=5)
    a.add_argument("--show-audit", action="store_true")
    a.add_argument("--format", choices=["rich", "markdown", "json"], default="rich")
    a.add_argument("--use-cache", action="store_true")
    a.add_argument("--force-llm", action="store_true", help="In agentic mode, use the LLM (NVIDIA NIM or local Ollama via --chat-model) for final generation instead of strict deterministic grounded answer")
    a.set_defaults(func=cmd_ask)

    ag = sub.add_parser("agent", parents=[common], help="Agentic RAG ask: plan, retrieve, coverage-check, answer")
    ag.add_argument("query")
    ag.add_argument("--n", type=int, default=10)
    ag.add_argument("--candidates", type=int, default=42)
    ag.add_argument("--context-chars", type=int, default=16000)
    ag.add_argument("--chat-model", default=DEFAULT_CHAT_MODEL)
    ag.add_argument("--expand-parent", action="store_true", default=True)
    ag.add_argument("--no-llm", action="store_true")
    ag.add_argument("--max-chars", type=int, default=1500)
    ag.add_argument("--agentic", action="store_true", default=True)
    ag.add_argument("--agentic-steps", type=int, default=6)
    ag.add_argument("--agentic-candidates", type=int, default=56)
    ag.add_argument("--per-step-n", type=int, default=5)
    ag.add_argument("--show-audit", action="store_true")
    ag.add_argument("--format", choices=["rich", "markdown", "json"], default="rich")
    ag.add_argument("--use-cache", action="store_true")
    ag.add_argument("--force-llm", action="store_true", help="Use the LLM (NVIDIA NIM or local Ollama via --chat-model) for final generation instead of strict deterministic grounded answer")
    ag.set_defaults(func=cmd_ask)

    ch = sub.add_parser("chat", parents=[common], help="Interactive law chat")
    ch.add_argument("--n", type=int, default=10); ch.add_argument("--candidates", type=int, default=42); ch.add_argument("--context-chars", type=int, default=16000); ch.add_argument("--chat-model", default=DEFAULT_CHAT_MODEL); ch.add_argument("--expand-parent", action="store_true", default=True); ch.add_argument("--no-llm", action="store_true"); ch.add_argument("--max-chars", type=int, default=1500); ch.add_argument("--agentic", action="store_true", default=True); ch.add_argument("--agentic-steps", type=int, default=6); ch.add_argument("--agentic-candidates", type=int, default=56); ch.add_argument("--per-step-n", type=int, default=5); ch.set_defaults(func=cmd_chat)
    case = sub.add_parser("case", parents=[common], help="Case workflow")
    case.add_argument("query"); case.add_argument("--n", type=int, default=10); case.add_argument("--candidates", type=int, default=42); case.add_argument("--expand-parent", action="store_true", default=True); case.add_argument("--agentic-steps", type=int, default=6); case.add_argument("--agentic-candidates", type=int, default=56); case.add_argument("--per-step-n", type=int, default=5); case.set_defaults(func=cmd_case)
    study = sub.add_parser("study", parents=[common], help="Study mode")
    study.add_argument("query"); study.add_argument("--n", type=int, default=8); study.add_argument("--candidates", type=int, default=42); study.add_argument("--expand-parent", action="store_true", default=True); study.add_argument("--agentic-steps", type=int, default=6); study.add_argument("--agentic-candidates", type=int, default=56); study.add_argument("--per-step-n", type=int, default=5); study.set_defaults(func=cmd_study)
    ev = sub.add_parser("eval", parents=[common], help="Run legal RAG coverage evals")
    ev.add_argument("--file", type=Path, default=ROOT / "tests" / "legal_queries.jsonl"); ev.add_argument("--n", type=int, default=10); ev.add_argument("--candidates", type=int, default=42); ev.add_argument("--expand-parent", action="store_true", default=True); ev.add_argument("--agentic-steps", type=int, default=6); ev.add_argument("--agentic-candidates", type=int, default=56); ev.add_argument("--per-step-n", type=int, default=5); ev.set_defaults(func=cmd_eval)
    kgb = sub.add_parser("kg-build", parents=[common], help="Build SQLite knowledge graph overlay")
    kgb.add_argument("--limit", type=int, default=0); kgb.set_defaults(func=cmd_kg_build)
    kgv = sub.add_parser("kg-view", parents=[common], help="Write visualized KG HTML")
    kgv.add_argument("query", nargs="?", default="murder evidence bail article 21"); kgv.add_argument("--limit", type=int, default=80); kgv.add_argument("--output", type=Path, default=DEFAULT_KG_HTML); kgv.set_defaults(func=cmd_kg_view)
    learn = sub.add_parser("learn-status", parents=[common], help="Show self-learning prompt memory and cache status")
    learn.set_defaults(func=cmd_learn_status)

    st = sub.add_parser("status", parents=[common], help="Show DB/corpus status")
    st.set_defaults(func=cmd_status)

    doctor = sub.add_parser("doctor", parents=[common], help="Check local readiness for PDFs, DBs, FTS, and Ollama")
    doctor.set_defaults(func=cmd_doctor)

    args = p.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
