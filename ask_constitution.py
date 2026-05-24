#!/usr/bin/env bash
'''exec' "$(dirname "$0")/.venv/bin/python" "$0" "$@"
' '''
"""Ask the local Constitution hybrid RAG using Ollama, with citations."""
import argparse
import json
import os
import re
import sqlite3
from pathlib import Path
from typing import Sequence

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
import requests
from chromadb.config import Settings

from constitution_kg import CONCEPTS, matched_concepts
from constitution_rag_godtier import get_embedding_function, rerank, sqlite_fts_query, vector_query


ROOT = Path(__file__).resolve().parent
DEFAULT_SYSTEM_PROMPT_FILE = ROOT / "THE_LAW_SYSTEM_PROMPT.md"
FALLBACK_SYSTEM_PROMPT = (
    "You are The Law, a precise legal-study assistant. Use only provided sources, "
    "cite every legal claim, stay concise, and refuse to invent legal bollocks."
)


def load_system_prompt(path: Path = DEFAULT_SYSTEM_PROMPT_FILE) -> str:
    """Load The Law's persona/system prompt from disk, with a safe fallback."""
    try:
        text = path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return FALLBACK_SYSTEM_PROMPT
    return text or FALLBACK_SYSTEM_PROMPT


def normalize_legal_question(text: str) -> str:
    """Turn casual phrasing into a retrieval-friendly constitutional question."""
    cleaned = text.strip()
    match = re.match(r"^what\s+does\s+(.+?)\s+mean\s+for\s+you\??$", cleaned, flags=re.I)
    if match:
        topic = match.group(1).strip()
        return f"What does {topic} mean under the Constitution of India?"
    return cleaned


def sanitize_legal_wording(answer: str) -> str:
    """Prevent the model from strengthening sensitive legal wording after generation."""
    replacements = [
        (r"Governor'?s consent", "consultation with the Governor"),
        (r"with Governor input", "after consultation with the Governor"),
        (
            r"defines the legal status of Scheduled Castes through Article\s*341\(1\):",
            "sets out the constitutional notification process for Scheduled Castes in Article 341(1):",
        ),
        (
            r"Article\s*341\s+defines\s+Scheduled Castes",
            "Article 341 lets the President specify/deem Scheduled Castes for constitutional purposes",
        ),
    ]
    cleaned = answer
    for pattern, repl in replacements:
        cleaned = re.sub(pattern, repl, cleaned, flags=re.I)
    return cleaned


def connect(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    return con


def kg_candidates(con: sqlite3.Connection, query: str, limit: int) -> list[dict]:
    concepts = matched_concepts(query)
    article_nums = re.findall(r"\b(?:article\s*)?(\d+[A-Z]?)\b", query, flags=re.I)
    node_ids = [f"concept:{c}" for c in concepts] + [f"article:{a}" for a in article_nums]
    if not node_ids:
        return []

    rows: list[sqlite3.Row] = []
    for node_id in node_ids:
        # Find passages directly connected to the node, or passages connected to related articles.
        rows.extend(con.execute(
            """
            SELECT DISTINCT d.id, d.text, d.metadata_json
            FROM kg_edges e
            JOIN kg_nodes p ON p.id = e.src AND p.type = 'passage'
            JOIN documents d ON ('passage:' || d.id) = p.id
            WHERE e.dst = ?
            LIMIT ?
            """,
            (node_id, limit),
        ).fetchall())
        rows.extend(con.execute(
            """
            SELECT DISTINCT d.id, d.text, d.metadata_json
            FROM kg_edges rel
            JOIN kg_edges pe ON pe.dst = rel.dst OR pe.dst = rel.src
            JOIN kg_nodes p ON p.id = pe.src AND p.type = 'passage'
            JOIN documents d ON ('passage:' || d.id) = p.id
            WHERE rel.src = ? AND rel.type IN ('related_to','mentions')
            LIMIT ?
            """,
            (node_id, limit),
        ).fetchall())

    seen = set()
    out = []
    for rank, row in enumerate(rows, start=1):
        if row["id"] in seen:
            continue
        seen.add(row["id"])
        out.append({
            "id": row["id"],
            "text": row["text"],
            "meta": json.loads(row["metadata_json"]),
            "source": "kg",
            "rank": rank,
            "raw_score": 0.0,
        })
        if len(out) >= limit:
            break
    return out


def exact_article_candidates(con: sqlite3.Connection, query: str, limit: int) -> list[dict]:
    """Guarantee exact Article-number hits survive hybrid retrieval."""
    article_nums = re.findall(r"\b(?:article\s*)?(\d+[A-Z]?)\b", query, flags=re.I)
    if not article_nums:
        return []
    out = []
    seen = set()
    for article in article_nums:
        rows = con.execute(
            """
            SELECT id, text, metadata_json
            FROM documents
            WHERE article = ? AND level = 'passage'
            ORDER BY page_start ASC, chunk ASC
            LIMIT ?
            """,
            (article, limit),
        ).fetchall()
        for row in rows:
            if row["id"] in seen:
                continue
            meta = json.loads(row["metadata_json"])
            if not is_probably_real_article_meta(meta):
                continue
            seen.add(row["id"])
            out.append({
                "id": row["id"],
                "text": row["text"],
                "meta": meta,
                "source": "exact",
                "rank": len(out) + 1,
                "raw_score": 0.0,
            })
            if len(out) >= limit:
                return out
    return out


def retrieve(args: argparse.Namespace) -> list[dict]:
    client = chromadb.PersistentClient(path=str(args.db.resolve()), settings=Settings(anonymized_telemetry=False))
    emb = get_embedding_function(args.embedding, args.ollama_model, args.ollama_url)
    child_col = client.get_collection(name=args.child_collection, embedding_function=emb)
    con = connect(args.fts)

    candidates = []
    candidates.extend(exact_article_candidates(con, args.question, args.candidates))
    candidates.extend(vector_query(child_col, args.question, args.candidates))
    candidates.extend(sqlite_fts_query(con, args.question, args.candidates))

    has_kg = con.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='kg_nodes'").fetchone()
    if has_kg:
        candidates.extend(kg_candidates(con, args.question, args.candidates))

    ranked = rerank(args.question, candidates)
    # Extra KG boost if candidate came from graph.
    for item in ranked:
        if "kg" in item.get("sources", ""):
            item["score"] += 0.10
    ranked = sorted(ranked, key=lambda x: x["score"], reverse=True)

    requested_articles = {a.upper() for a in re.findall(r"\barticle\s+(\d+[A-Z]?)\b", args.question, flags=re.I)}

    # Deduplicate by article/page-ish so context isn't five copies of the same cursed paragraph.
    final = []
    keys = set()
    for hit in ranked:
        meta = hit["meta"]
        if requested_articles and str(meta.get("article", "")).upper() not in requested_articles:
            continue
        if not is_probably_real_article_meta(meta):
            continue
        key = (meta.get("article"), meta.get("page_start"), meta.get("page_end"), meta.get("chunk"))
        if key in keys:
            continue
        keys.add(key)
        final.append(hit)
        if len(final) >= args.n:
            break
    con.close()
    return final


def citation(meta: dict) -> str:
    bits = []
    pdf_name = str(meta.get("pdf_name") or meta.get("source") or "").lower()
    number_label = "Section" if ("bns" in pdf_name or "bharatiya_nyaya" in pdf_name) else "Article"
    if meta.get("article"):
        bits.append(f"{number_label} {meta['article']}")
    if meta.get("part"):
        bits.append(f"Part {meta['part']}")
    p1, p2 = meta.get("page_start"), meta.get("page_end")
    if p1 and p2 and p1 != p2:
        bits.append(f"pp. {p1}-{p2}")
    elif p1:
        bits.append(f"p. {p1}")
    return ", ".join(bits) or "retrieved text"


def is_probably_real_article_meta(meta: dict) -> bool:
    """Filter schedule/footnote/list numbers masquerading as Articles."""
    article = meta.get("article")
    if not article:
        return True
    page = int(meta.get("page_start") or 0)
    title = str(meta.get("article_title") or "").strip().lower()
    if page < 16 or page > 170:
        return False
    bad_prefixes = (
        "subs.", "ins.", "inserted", "omitted", "omitted by", "entry ", "** entry",
        "the constitution (", "clause (", "sub-clause", "explanation.", "for -",
    )
    if title.startswith(bad_prefixes):
        return False
    if "amendment) act" in title and len(title) < 120:
        return False
    return True


def build_context(hits: Sequence[dict], max_chars: int) -> str:
    blocks = []
    used = 0
    for i, hit in enumerate(hits, start=1):
        meta = hit["meta"]
        cite = citation(meta)
        text = " ".join(hit["text"].split())
        block = f"[SOURCE {i}: {cite}]\n{text}\n"
        if used + len(block) > max_chars:
            break
        blocks.append(block)
        used += len(block)
    return "\n".join(blocks)


def ollama_chat(model: str, prompt: str, url: str) -> str:
    resp = requests.post(
        f"{url.rstrip('/')}/api/chat",
        json={
            "model": model,
            "messages": [
                {"role": "system", "content": load_system_prompt()},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {"temperature": 0.1, "num_ctx": 8192},
        },
        timeout=180,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask Constitution RAG via local Ollama")
    parser.add_argument("question")
    parser.add_argument("--db", type=Path, default=Path("./data/indexes/constitution_godtier_ollama_chroma_db"))
    parser.add_argument("--fts", type=Path, default=Path("./data/sqlite/constitution_godtier_ollama_fts.sqlite3"))
    parser.add_argument("--child-collection", default="constitution_child_passages")
    parser.add_argument("--embedding", choices=["default", "ollama"], default="ollama")
    parser.add_argument("--ollama-model", default="nomic-embed-text")
    parser.add_argument("--chat-model", default="nemotron-3-nano:4b")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--candidates", type=int, default=35)
    parser.add_argument("--max-context-chars", type=int, default=9000)
    parser.add_argument("--show-sources", action="store_true")
    args = parser.parse_args()
    args.question = normalize_legal_question(args.question)

    hits = retrieve(args)
    if not hits:
        raise SystemExit("No retrieved evidence. Not asking the model to hallucinate like a drunk parrot.")

    context = build_context(hits, args.max_context_chars)
    if args.show_sources:
        print("RETRIEVED SOURCES")
        print("=" * 100)
        for i, h in enumerate(hits, start=1):
            print(f"[{i}] {citation(h['meta'])} score={h['score']:.4f} sources={h.get('sources')}")
        print("=" * 100)

    prompt = f"""
Question: {args.question}

Use ONLY the sources below. If the sources do not contain enough evidence, say: "I don't have enough retrieved evidence to answer that cleanly." Do not use outside knowledge.

Rules:
- Answer like The Law: direct, lawyerly, skeptical, and citation-first.
- Lead with the short answer before explaining.
- Cite every factual legal claim with source citation like (Article 14, p. 25) or (p. 4).
- If multiple Articles are relevant, list them clearly.
- Do not invent Article numbers, doctrines, case law, dates, or outside legal facts.
- Never strengthen source wording when paraphrasing: consultation ≠ consent, may ≠ shall, deemed ≠ defined.
- For caste questions, do not invent social/history definitions. Say the retrieved Constitution text treats caste as a prohibited discrimination ground and a category used for Scheduled Caste specification; the retrieved text does not define caste's full social meaning.
- Do not say Article 341 defines Scheduled Castes; say it lets the President specify/deem listed castes/races/tribes/parts/groups as Scheduled Castes for constitutional purposes, after consultation with the Governor where the source says so.
- If the user is asking for real-world legal action, explain the general constitutional concept only and tell them to consult a qualified advocate.

Sources:
{context}

Answer:
""".strip()
    print(sanitize_legal_wording(ollama_chat(args.chat_model, prompt, args.ollama_url)))


if __name__ == "__main__":
    main()
