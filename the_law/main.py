"""The Law: Rich-powered CLI for a local Constitution/Indian-law RAG stack."""
import argparse
import html
import io
import json
import os
import re

import sqlite3
import subprocess
import sys
import textwrap
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import quote_plus, unquote, urlparse, parse_qs

import requests
try:
    from pypdf import PdfReader
except Exception:  # pragma: no cover - optional web-PDF enrichment
    PdfReader = None

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
from chromadb.config import Settings
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

from the_law import ask as ask_constitution
from the_law import godtier as rag
from the_law import PROJECT_ROOT as ROOT
import the_law.nim as nvidia_nim

DEFAULT_DB = ROOT / "data" / "indexes" / "constitution_godtier_ollama_chroma_db"
DEFAULT_FTS = ROOT / "data" / "sqlite" / "constitution_godtier_ollama_fts.sqlite3"
DEFAULT_META = ROOT / "data" / "sqlite" / "constitution_metadata.sqlite3"
DEFAULT_WEB_CACHE = ROOT / "data" / "sqlite" / "the_law_web_cache.sqlite3"
DEFAULT_PDF = ROOT / "data" / "pdfs" / "the_constitution_of_india.pdf"
DEFAULT_BNS_DB = ROOT / "data" / "indexes" / "bns_ollama_chroma_db"
DEFAULT_BNS_FTS = ROOT / "data" / "sqlite" / "bns_ollama_fts.sqlite3"
DEFAULT_BNS_PDF = ROOT / "data" / "pdfs" / "BNS.pdf"
DEFAULT_CHILD_COLLECTION = "constitution_child_passages"
DEFAULT_BNS_CHILD_COLLECTION = "bns_child_passages"
DEFAULT_PARENT_COLLECTION = "constitution_parent_articles"
DEFAULT_EMBEDDING = "ollama"
DEFAULT_OLLAMA_MODEL = "nomic-embed-text"
DEFAULT_CHAT_MODEL = nvidia_nim.default_nvidia_model()
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"

BANNER = r"""
████████╗██╗  ██╗███████╗    ██╗      █████╗ ██╗    ██╗
╚══██╔══╝██║  ██║██╔════╝    ██║     ██╔══██╗██║    ██║
   ██║   ███████║█████╗      ██║     ███████║██║ █╗ ██║
   ██║   ██╔══██║██╔══╝      ██║     ██╔══██║██║███╗██║
   ██║   ██║  ██║███████╗    ███████╗██║  ██║╚███╔███╔╝
   ╚═╝   ╚═╝  ╚═╝╚══════╝    ╚══════╝╚═╝  ╚═╝ ╚══╝╚══╝
""".strip("\n")

LEGAL_ABBREVIATIONS = {
    "cm": "Chief Minister Council of Ministers State Governor Article 163 Article 164 Article 167",
    "pm": "Prime Minister Council of Ministers President Article 74 Article 75 Article 78",
    "cji": "Chief Justice of India Supreme Court",
}


def normalize_user_question(text: str) -> str:
    """Strip accidental copied prompts like 'User: User:' from the input."""
    cleaned = text.strip()
    while True:
        new = re.sub(r"^(?:joe|user)\s*:\s*", "", cleaned, flags=re.I).strip()
        if new == cleaned:
            return cleaned
        cleaned = new


def expand_retrieval_query(question: str) -> str:
    """Expand common civics abbreviations before retrieval.

    The PDF does not say 'CM' everywhere; it says 'Chief Minister'. If we embed
    only 'role of CM', retrieval can miss Article 163/164/167 and answer bollocks.
    """
    expanded = [question]
    q = question.lower()
    for abbr, expansion in LEGAL_ABBREVIATIONS.items():
        if re.search(rf"\b{re.escape(abbr)}\b", q):
            expanded.append(expansion)
    return "\n".join(expanded)


SMALL_TALK_PATTERNS = [
    r"^(hi|hello|hey|oi|yo|sup|namaste|vanakkam)\b[\s!.?,]*(mate|billy|law|sir|bro)?[\s!.?,]*$",
    r"^(thanks|thank you|thx|cheers)\b[\s!.?,]*(mate|billy|law|sir|bro)?[\s!.?,]*$",
    r"^(good morning|good afternoon|good evening|good night)\b[\s!.?,]*(mate|billy|law|sir|bro)?[\s!.?,]*$",
]


def small_talk_reply(text: str) -> str | None:
    """Handle greetings without forcing them through RAG courtroom formatting."""
    cleaned = text.strip().lower()
    for pattern in SMALL_TALK_PATTERNS:
        if re.match(pattern, cleaned, flags=re.I):
            if cleaned.startswith(("thanks", "thank", "thx", "cheers")):
                return "Aye, sorted. Ask me the next Article, doctrine, Part, Schedule, or comparison when you're ready."
            return "Court's open. Ask me an Article, doctrine, Part, Schedule, case-linked concept, or comparison."
    return None


def normalize_legal_question(text: str) -> str:
    """Turn casual phrasing into a retrieval-friendly constitutional question."""
    cleaned = text.strip()
    # Users often ask "what does X mean for you" when they mean the bot's legal view.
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


OUT_OF_CORPUS_CRIMINAL_TERMS = {
    "bribe", "bribery", "corruption", "murder", "rape", "theft", "robbery",
    "cheating", "fraud", "assault", "kidnap", "extortion", "dowry",
}
PUNISHMENT_TERMS = {"punishment", "penalty", "sentence", "jail", "imprisonment", "fine"}
BNS_ROUTE_TERMS = OUT_OF_CORPUS_CRIMINAL_TERMS | PUNISHMENT_TERMS | {
    "bns", "bharatiya nyaya sanhita", "penal", "penal code", "offence", "offense",
    "section", "sanhita", "crime", "criminal", "culpable homicide", "hurt",
}


def bns_corpus_ready() -> bool:
    return DEFAULT_BNS_DB.exists() and DEFAULT_BNS_FTS.exists() and DEFAULT_BNS_PDF.exists()


def should_use_bns_corpus(question: str) -> bool:
    q = question.lower()
    return bns_corpus_ready() and any(term in q for term in BNS_ROUTE_TERMS)


def routed_args_for_question(args: argparse.Namespace, question: str) -> argparse.Namespace:
    """Route criminal-law questions into the local BNS corpus instead of web fallback."""
    routed = argparse.Namespace(**vars(args))
    routed.corpus_label = "Constitution of India"
    if should_use_bns_corpus(question):
        routed.db = DEFAULT_BNS_DB
        routed.fts = DEFAULT_BNS_FTS
        routed.pdf = DEFAULT_BNS_PDF
        routed.child_collection = DEFAULT_BNS_CHILD_COLLECTION
        routed.corpus_label = "Bharatiya Nyaya Sanhita, 2023"
    return routed


def number_label_for_meta(meta: dict) -> str:
    pdf_name = str(meta.get("pdf_name") or meta.get("source") or "").lower()
    return "Section" if ("bns" in pdf_name or "bharatiya_nyaya" in pdf_name) else "Article"


def out_of_corpus_reply(question: str) -> str | None:
    """Answer statute/punishment questions the Constitution-only corpus cannot support."""
    q = question.lower()
    has_punishment_intent = any(term in q for term in PUNISHMENT_TERMS)
    has_criminal_term = any(term in q for term in OUT_OF_CORPUS_CRIMINAL_TERMS)
    if not (has_punishment_intent and has_criminal_term):
        return None

    if any(term in q for term in ("bribe", "bribery", "corruption")):
        topic = "bribery/corruption"
        likely_law = "Prevention of Corruption Act and related criminal statutes"
    else:
        topic = "that offence"
        likely_law = "criminal statutes, not the Constitution text in this database"

    return textwrap.dedent(
        f"""
        Not possible from this Constitution-only database, mate.

        This corpus can explain constitutional powers and rights, but it does not contain the statute that defines {topic} or its punishment. The punishment is likely in the {likely_law}, which is outside the current VectorDB.

        What I can do for free:
        - tell you this answer is out-of-corpus instead of hallucinating
        - run `/web {question}` to search the web for the relevant statute
        - if you add the relevant Act/PDF to the corpus, answer with citations from that law too
        """
    ).strip()


def init_web_cache(path: Path) -> None:
    """Create the separate local web-law cache DB used after web/PDF fallback."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(path)) as con:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS web_docs (
                id TEXT PRIMARY KEY,
                question TEXT NOT NULL,
                title TEXT NOT NULL,
                url TEXT NOT NULL,
                source_type TEXT NOT NULL,
                text TEXT NOT NULL,
                answer TEXT NOT NULL,
                retrieved_at TEXT NOT NULL,
                metadata_json TEXT NOT NULL DEFAULT '{}'
            )
            """
        )
        existing_fts = con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name='web_docs_fts'").fetchone()
        if existing_fts and "content=''" in (existing_fts[0] or ""):
            con.execute("DROP TABLE web_docs_fts")
        con.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS web_docs_fts USING fts5(
                id UNINDEXED,
                question,
                title,
                url UNINDEXED,
                text,
                answer
            )
            """
        )
        fts_count = con.execute("SELECT COUNT(*) FROM web_docs_fts").fetchone()[0]
        docs_count = con.execute("SELECT COUNT(*) FROM web_docs").fetchone()[0]
        if docs_count and not fts_count:
            rows = con.execute("SELECT id, question, title, url, text, answer FROM web_docs").fetchall()
            con.executemany(
                "INSERT INTO web_docs_fts (id, question, title, url, text, answer) VALUES (?, ?, ?, ?, ?, ?)",
                rows,
            )
        con.commit()


def web_cache_doc_id(url: str, question: str) -> str:
    """Stable-enough local cache key without adding hash dependencies."""
    safe_url = re.sub(r"[^a-zA-Z0-9]+", "_", url.lower()).strip("_")[:120]
    safe_q = re.sub(r"[^a-zA-Z0-9]+", "_", question.lower()).strip("_")[:80]
    return f"web::{safe_url}::{safe_q}"


def store_web_cache(
    path: Path,
    question: str,
    results: list[dict],
    official_context: str,
    answer: str,
    source_type: str = "web_pdf_fallback",
) -> None:
    """Store official web/PDF fallback material in a separate local DB for future retrieval."""
    init_web_cache(path)
    official = next((r for r in results if "indiacode.nic.in" in r["url"] and r["url"].lower().endswith(".pdf")), None)
    primary = official or (results[0] if results else {"url": "web", "title": "web fallback", "snippet": ""})
    text = official_context.strip() or "\n".join(
        f"{r.get('title', '')}\n{r.get('url', '')}\n{r.get('snippet', '')}" for r in results
    ).strip()
    if not text and not answer.strip():
        return
    doc_id = web_cache_doc_id(primary["url"], question)
    metadata = {
        "sources": results,
        "primary_url": primary.get("url"),
        "primary_title": primary.get("title"),
        "source_type": source_type,
    }
    with sqlite3.connect(str(path)) as con:
        con.execute(
            """
            INSERT OR REPLACE INTO web_docs
            (id, question, title, url, source_type, text, answer, retrieved_at, metadata_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc_id,
                question,
                primary.get("title", "web fallback"),
                primary.get("url", "web"),
                source_type,
                text,
                answer.strip(),
                datetime.now().isoformat(timespec="seconds"),
                json.dumps(metadata, ensure_ascii=False),
            ),
        )
        con.execute("DELETE FROM web_docs_fts WHERE id = ?", (doc_id,))
        con.execute(
            "INSERT INTO web_docs_fts (id, question, title, url, text, answer) VALUES (?, ?, ?, ?, ?, ?)",
            (doc_id, question, primary.get("title", "web fallback"), primary.get("url", "web"), text, answer.strip()),
        )
        con.commit()


def web_cache_match_query(question: str) -> str:
    terms = [t.lower() for t in re.findall(r"[A-Za-z0-9]{3,}", question)]
    stop = {"what", "whats", "punishment", "penalty", "sentence", "jail", "fine", "for", "the", "and", "under", "india"}
    key_terms = [t for t in terms if t not in stop]
    if not key_terms:
        key_terms = terms[:6]
    return " OR ".join(f'"{t}"' for t in key_terms[:8])


def search_web_cache(path: Path, question: str, limit: int = 4) -> list[dict]:
    """Search the separate web-law cache before touching the live web again."""
    if not path.exists():
        return []
    init_web_cache(path)
    match_query = web_cache_match_query(question)
    if not match_query:
        return []
    with sqlite3.connect(str(path)) as con:
        con.row_factory = sqlite3.Row
        try:
            rows = con.execute(
                """
                SELECT d.*, bm25(web_docs_fts) AS rank
                FROM web_docs_fts
                JOIN web_docs d ON d.id = web_docs_fts.id
                WHERE web_docs_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (match_query, limit),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
    hits = []
    for row in rows:
        hits.append({
            "id": row["id"],
            "question": row["question"],
            "title": row["title"],
            "url": row["url"],
            "source_type": row["source_type"],
            "text": row["text"],
            "answer": row["answer"],
            "retrieved_at": row["retrieved_at"],
            "metadata": json.loads(row["metadata_json"] or "{}"),
            "rank": row["rank"],
        })
    return hits


def answer_from_web_cache(question: str, hits: list[dict], chat_model: str, ollama_url: str) -> str:
    """Answer from cached web-law DB only; no live web, no Constitution DB pretending."""
    if not hits:
        return ""
    # If the cached answer was an official-source deterministic answer, reuse it rather than letting
    # the local model mangle section numbers like a drunk clerk.
    top = hits[0]
    if "official source" in top.get("answer", "").lower() or "official india code" in top.get("answer", "").lower():
        return textwrap.dedent(
            f"""
            Local web-law cache hit — no live web used.

            {top['answer']}

            Cached source: {top['title']} — {top['url']}
            Cached at: {top['retrieved_at']}
            """
        ).strip()

    context = "\n\n".join(
        f"[WEB CACHE {i}: {h['title']} | {h['url']} | cached {h['retrieved_at']}]\n{h['text']}\nCached answer note:\n{h['answer']}"
        for i, h in enumerate(hits, start=1)
    )
    prompt = textwrap.dedent(
        f"""
        Question: {question}

        Use ONLY this local web-law cache context. Do not browse the web. Cite sources as [WEB CACHE 1], [WEB CACHE 2].
        If the cache is insufficient, say the local web-law cache is insufficient.

        Context:
        {context}

        Answer:
        """
    ).strip()
    return sanitize_legal_wording(ask_constitution.ollama_chat(chat_model, prompt, ollama_url))


def clean_duckduckgo_url(url: str) -> str:
    """Unwrap DuckDuckGo redirect links."""
    parsed = urlparse(url)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        target = parse_qs(parsed.query).get("uddg", [url])[0]
        return unquote(target)
    return url


def web_search(query: str, limit: int = 5) -> list[dict]:
    """Free DuckDuckGo HTML search. No API key, no scraping circus beyond result snippets."""
    url = f"https://html.duckduckgo.com/html/?q={quote_plus(query)}"
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
    resp.raise_for_status()
    text = resp.text
    title_matches = list(re.finditer(r'<a rel="nofollow" class="result__a" href="(?P<url>.*?)">(?P<title>.*?)</a>', text, flags=re.S))
    results = []
    for idx, title_match in enumerate(title_matches):
        start = title_match.end()
        end = title_matches[idx + 1].start() if idx + 1 < len(title_matches) else len(text)
        block = text[start:end]
        snippet_match = re.search(r'<a class="result__snippet".*?>(?P<snippet>.*?)</a>', block, flags=re.S)
        title = re.sub(r"<.*?>", "", title_match.group("title"))
        snippet = re.sub(r"<.*?>", "", snippet_match.group("snippet") if snippet_match else "")
        result_url = clean_duckduckgo_url(html.unescape(title_match.group("url")).strip())
        if not result_url.startswith(("http://", "https://")):
            continue
        results.append({
            "title": html.unescape(title).strip(),
            "url": result_url,
            "snippet": html.unescape(snippet).strip(),
        })
        if len(results) >= limit:
            break
    return results


def extract_pdf_text_from_url(url: str, max_pages: int = 120) -> str:
    """Fetch and extract text from an official/legal PDF when pypdf is available."""
    if PdfReader is None:
        return ""
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=45)
    resp.raise_for_status()
    if "pdf" not in resp.headers.get("content-type", "").lower() and not url.lower().endswith(".pdf"):
        return ""
    reader = PdfReader(io.BytesIO(resp.content))
    pages = reader.pages[:max_pages]
    return "\n".join((page.extract_text() or "") for page in pages)


def relevant_legal_windows(text: str, terms: list[str], window: int = 1800, max_windows: int = 4) -> str:
    """Pull compact windows around relevant terms from downloaded legal text."""
    lowered = text.lower()
    spans = []
    for term in terms:
        idx = lowered.find(term.lower())
        if idx != -1:
            start = max(0, idx - window // 3)
            end = min(len(text), idx + window)
            spans.append((start, end))
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    chunks = []
    for i, (start, end) in enumerate(merged[:max_windows], start=1):
        chunks.append(f"[OFFICIAL TEXT WINDOW {i}]\n" + " ".join(text[start:end].split()))
    return "\n\n".join(chunks)


def official_context_from_results(question: str, results: list[dict]) -> str:
    """Prefer official India Code PDF text when web search finds it."""
    q = question.lower()
    official = next((r for r in results if "indiacode.nic.in" in r["url"] and r["url"].lower().endswith(".pdf")), None)
    if not official:
        return ""
    try:
        text = extract_pdf_text_from_url(official["url"])
    except Exception:
        return ""

    if any(term in q for term in ("bribe", "bribery", "corruption")):
        terms = [
            "7. Offence relating to public servant being bribed",
            "8. Offence relating to bribing of a public servant",
            "shall be punishable with imprisonment",
            "Matters to be taken into consideration for fixing fine",
        ]
    elif "rape" in q:
        terms = [
            "64. Punishment for rape",
            "less than ten years",
            "65. Punishment for rape in certain cases",
            "70. Gang rape",
            "71. Punishment for repeat offenders",
        ]
    else:
        terms = ["punishment", "shall be punished", "imprisonment", "fine"]

    return relevant_legal_windows(text, terms, window=2600, max_windows=5)


def answer_from_web(question: str, chat_model: str, ollama_url: str, limit: int = 5, web_cache: Path | None = None) -> str:
    """Answer from web snippets with URL citations; deliberately separate from local law corpus."""
    query = re.sub(r"[^A-Za-z0-9\s]", " ", question).strip()
    if any(term in question.lower() for term in ("bribe", "bribery", "corruption")):
        query = "India bribe punishment Prevention of Corruption Act"
    elif "rape" in question.lower():
        query = "India rape punishment Bharatiya Nyaya Sanhita Section 64 official pdf"
    results = web_search(query, limit=limit)
    if not results:
        return "No web results found. The search goblin came back empty."

    sources = "\n".join(
        f"[WEB {i}] {r['title']}\nURL: {r['url']}\nSnippet: {r['snippet']}"
        for i, r in enumerate(results, start=1)
    )
    official_context = official_context_from_results(question, results)
    official_pdf = next((r for r in results if "indiacode.nic.in" in r["url"] and r["url"].lower().endswith(".pdf")), None)
    if official_context and any(term in question.lower() for term in ("bribe", "bribery", "corruption")):
        result_list = "\n".join(f"[{i}] {r['title']} — {r['url']}" for i, r in enumerate(results, start=1))
        official_url = official_pdf["url"] if official_pdf else "official India Code PDF"
        answer_text = textwrap.dedent(
            f"""
            Web fallback from official source, not the Constitution DB:

            - Public servant taking/accepting/attempting to obtain an undue advantage: imprisonment not less than 3 years, may extend to 7 years, and fine. [OFFICIAL INDIA CODE PDF, Section 7]
            - Person bribing a public servant: imprisonment may extend to 7 years, or fine, or both. [OFFICIAL INDIA CODE PDF, Section 8]
            - Person taking undue advantage to influence a public servant by corrupt/illegal means or personal influence: imprisonment not less than 3 years, may extend to 7 years, and fine. [OFFICIAL INDIA CODE PDF, Section 7A]

            Source: {official_url}

            Caveat: This is web/PDF fallback, not your local Constitution VectorDB. Verify current amendments before using it for any real case, mate.

            Web sources checked:
            {result_list}
            """
        ).strip()
        if web_cache:
            store_web_cache(web_cache, question, results, official_context, answer_text)
        return answer_text
    if official_context and "rape" in question.lower():
        result_list = "\n".join(f"[{i}] {r['title']} — {r['url']}" for i, r in enumerate(results, start=1))
        official_url = official_pdf["url"] if official_pdf else "official India Code PDF"
        answer_text = textwrap.dedent(
            f"""
            Web fallback from official source, not the Constitution DB:

            Under the Bharatiya Nyaya Sanhita, 2023:
            - Basic punishment for rape: rigorous imprisonment not less than 10 years, may extend to imprisonment for life, and fine. [OFFICIAL INDIA CODE PDF, Section 64(1)]
            - Aggravated rape cases listed in Section 64(2): rigorous imprisonment not less than 10 years, may extend to imprisonment for life meaning the remainder of natural life, and fine. [OFFICIAL INDIA CODE PDF, Section 64(2)]
            - Rape of a woman under 16: rigorous imprisonment not less than 20 years, may extend to imprisonment for life meaning the remainder of natural life, and fine. [OFFICIAL INDIA CODE PDF, Section 65(1)]
            - Gang rape: rigorous imprisonment not less than 20 years, may extend to imprisonment for life meaning the remainder of natural life, and fine. [OFFICIAL INDIA CODE PDF, Section 70(1)]
            - Gang rape of a woman under 18: imprisonment for life meaning the remainder of natural life, and fine, or death. [OFFICIAL INDIA CODE PDF, Section 70(2)]

            Source: {official_url}

            Caveat: This is web/PDF fallback, not your local Constitution VectorDB. For a real case, verify current amendments and facts with a qualified advocate.

            Web sources checked:
            {result_list}
            """
        ).strip()
        if web_cache:
            store_web_cache(web_cache, question, results, official_context, answer_text)
        return answer_text
    if official_context:
        sources = f"[OFFICIAL INDIA CODE PDF EXTRACT]\n{official_context}\n\n{sources}"
    prompt = textwrap.dedent(
        f"""
        Question: {question}

        Use ONLY these sources. Prefer the official India Code PDF extract over search-result snippets.
        Do not pretend snippets are full legal authority. Cite official extracted text as [OFFICIAL INDIA CODE PDF] and snippets as [WEB 1], [WEB 2], etc.
        If sources are insufficient, say so. Keep it direct and warn the user to verify against the official Act/current amendments.

        Sources:
        {sources}

        Answer:
        """
    ).strip()
    answer = ask_constitution.ollama_chat(chat_model, prompt, ollama_url)
    result_list = "\n".join(f"[{i}] {r['title']} — {r['url']}" for i, r in enumerate(results, start=1))
    answer_text = sanitize_legal_wording(f"{answer}\n\nWeb sources checked:\n{result_list}")
    if web_cache:
        store_web_cache(web_cache, question, results, official_context, answer_text)
    return answer_text


console = Console()


def banner(subtitle: str = "Constitution VectorDB / Hybrid RAG") -> None:
    text = Text(BANNER, style="bold cyan")
    text.append(f"\n{subtitle}", style="bold yellow")
    console.print(Panel(text, border_style="magenta", padding=(1, 2)))


def db_counts(db_path: Path) -> list[tuple[str, int]]:
    if not db_path.exists():
        return []
    client = chromadb.PersistentClient(
        path=str(db_path.resolve()),
        settings=Settings(anonymized_telemetry=False),
    )
    rows: list[tuple[str, int]] = []
    for collection in client.list_collections():
        col = client.get_collection(collection.name)
        rows.append((collection.name, col.count()))
    return rows


def sqlite_count(db_path: Path, table: str) -> int | None:
    if not db_path.exists():
        return None
    if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", table):
        raise ValueError(f"Unsafe SQLite table name: {table!r}")
    sql = 'SELECT COUNT(*) FROM "' + table + '"'
    with sqlite3.connect(str(db_path)) as con:
        return int(con.execute(sql).fetchone()[0])


def sqlite_integrity(db_path: Path) -> str:
    if not db_path.exists():
        return "missing"
    with sqlite3.connect(str(db_path)) as con:
        return str(con.execute("PRAGMA integrity_check").fetchone()[0])


def cmd_status(args: argparse.Namespace) -> None:
    banner("Status: local law machine health check")

    table = Table(title="Artifacts", show_lines=True)
    table.add_column("Artifact", style="bold")
    table.add_column("Path")
    table.add_column("Status", style="green")

    for label, path in [
        ("PDF", args.pdf),
        ("BNS PDF", DEFAULT_BNS_PDF),
        ("Chroma DB", args.db),
        ("BNS Chroma DB", DEFAULT_BNS_DB),
        ("FTS DB", args.fts),
        ("BNS FTS DB", DEFAULT_BNS_FTS),
        ("Metadata DB", args.metadata),
        ("Web-law cache DB", args.web_cache),
        ("Knowledge graph", ROOT / "data" / "exports" / "constitution_kg.graphml"),
        ("Graph HTML", ROOT / "data" / "exports" / "constitution_kg_view.html"),
    ]:
        table.add_row(label, str(path), "present" if path.exists() else "missing")
    console.print(table)

    ctable = Table(title="Chroma Collections")
    ctable.add_column("Collection", style="cyan")
    ctable.add_column("Count", justify="right", style="yellow")
    counts = db_counts(args.db)
    bns_counts = db_counts(DEFAULT_BNS_DB)
    if counts:
        for name, count in counts:
            ctable.add_row(name, str(count))
    if bns_counts:
        for name, count in bns_counts:
            ctable.add_row(name, str(count))
    if not counts and not bns_counts:
        ctable.add_row("<none>", "0")
    console.print(ctable)

    stable = Table(title="SQLite Layers")
    stable.add_column("DB", style="cyan")
    stable.add_column("Integrity", style="green")
    stable.add_column("Important counts", style="yellow")
    stable.add_row(
        "FTS",
        sqlite_integrity(args.fts),
        f"documents={sqlite_count(args.fts, 'documents')}, documents_fts={sqlite_count(args.fts, 'documents_fts')}",
    )
    stable.add_row(
        "BNS FTS",
        sqlite_integrity(DEFAULT_BNS_FTS),
        f"documents={sqlite_count(DEFAULT_BNS_FTS, 'documents')}, documents_fts={sqlite_count(DEFAULT_BNS_FTS, 'documents_fts')}",
    )
    stable.add_row(
        "Metadata",
        sqlite_integrity(args.metadata),
        f"pages={sqlite_count(args.metadata, 'pages')}, articles={sqlite_count(args.metadata, 'articles')}, schedules={sqlite_count(args.metadata, 'schedules')}",
    )
    init_web_cache(args.web_cache)
    stable.add_row(
        "Web-law cache",
        sqlite_integrity(args.web_cache),
        f"web_docs={sqlite_count(args.web_cache, 'web_docs')}, web_docs_fts={sqlite_count(args.web_cache, 'web_docs_fts')}",
    )
    console.print(stable)


def search_hits(args: argparse.Namespace) -> list[dict]:
    client = chromadb.PersistentClient(
        path=str(args.db.resolve()),
        settings=Settings(anonymized_telemetry=False),
    )
    emb = rag.get_embedding_function(args.embedding, args.ollama_model, args.ollama_url)
    child_col = client.get_collection(name=args.child_collection, embedding_function=emb)
    expanded_query = expand_retrieval_query(args.query)
    with sqlite3.connect(str(args.fts)) as con:
        candidates = []
        candidates.extend(rag.vector_query(child_col, expanded_query, args.candidates))
        candidates.extend(rag.sqlite_fts_query(con, expanded_query, args.candidates))
        return rag.rerank(expanded_query, candidates)[: args.n]


def cmd_search(args: argparse.Namespace) -> None:
    banner("Search: vector + FTS hybrid retrieval")
    hits = search_hits(args)
    if not hits:
        console.print("[bold red]No evidence found. The retrieval goblin came back empty.[/]")
        raise SystemExit(1)

    for i, hit in enumerate(hits, start=1):
        meta = hit["meta"]
        bits = []
        if meta.get("article"):
            bits.append(f"{number_label_for_meta(meta)} {meta['article']}")
        if meta.get("part"):
            bits.append(f"Part {meta['part']}")
        page_start = meta.get("page_start")
        page_end = meta.get("page_end")
        if page_start and page_end and page_start != page_end:
            bits.append(f"pp. {page_start}-{page_end}")
        elif page_start:
            bits.append(f"p. {page_start}")
        label = " | ".join(bits) or "Retrieved passage"
        source = hit.get("sources", hit.get("source", "unknown"))
        title = f"[{i}] {label}  score={hit.get('score', 0):.4f}  sources={source}"
        preview = " ".join(hit["text"].split())[: args.max_chars]
        console.print(Panel(preview, title=title, border_style="cyan"))


def web_fallback_answer(question: str, chat_model: str, ollama_url: str, local_reason: str | None = None, web_cache: Path | None = None) -> str:
    """Run web/PDF fallback, then store it in the separate local web-law cache."""
    web_answer = answer_from_web(question, chat_model, ollama_url, web_cache=web_cache)
    reason = local_reason or "The local Constitution VectorDB did not contain enough evidence."
    return textwrap.dedent(
        f"""
        Local Constitution DB result:
        {reason}

        Auto web fallback:
        {web_answer}
        """
    ).strip()


def should_auto_web_fallback(answer: str) -> bool:
    """Detect local-RAG refusal/weak-evidence answers that should trigger web fallback."""
    lowered = answer.lower()
    weak_markers = (
        "i don't have enough retrieved evidence",
        "i don’t have enough retrieved evidence",
        "retrieved sources contain no information",
        "do not address the punishment",
        "out-of-corpus",
    )
    return any(marker in lowered for marker in weak_markers)


def is_followup_to_blocked_topic(question: str) -> bool:
    """Catch a natural follow-up after The Law says local DB cannot answer."""
    q = question.lower().strip(" .?!")
    patterns = (
        "what can you do then",
        "what can you do",
        "then what",
        "so what now",
        "search it",
        "find it",
        "check web",
        "web search",
    )
    return any(pattern in q for pattern in patterns)


def cmd_ask(args: argparse.Namespace) -> None:
    banner("Ask: cited answer from retrieved law text")
    args.question = normalize_legal_question(args.question)
    if args.web:
        with console.status("[bold magenta]Searching the web. Hold the legal goblin still...[/]"):
            answer = answer_from_web(args.question, args.chat_model, args.ollama_url, web_cache=args.web_cache)
        console.print(Panel(Markdown(answer), title="The Law: Web", border_style="yellow"))
        return

    active_args = routed_args_for_question(args, args.question)

    cache_hits = search_web_cache(args.web_cache, args.question)
    if cache_hits and out_of_corpus_reply(args.question) and active_args.corpus_label != "Bharatiya Nyaya Sanhita, 2023":
        answer = answer_from_web_cache(args.question, cache_hits, args.chat_model, args.ollama_url)
        console.print(Panel(Markdown(answer), title="The Law: Local Web Cache", border_style="cyan"))
        return

    if active_args.corpus_label != "Bharatiya Nyaya Sanhita, 2023" and (deterministic_reply := out_of_corpus_reply(args.question)):
        with console.status("[bold magenta]Local DB can't answer. Triggering web/PDF fallback...[/]"):
            answer = web_fallback_answer(args.question, args.chat_model, args.ollama_url, deterministic_reply, args.web_cache)
        console.print(Panel(Markdown(answer), title="The Law: Auto Web Fallback", border_style="yellow"))
        return
    rag_args = SimpleNamespace(
        question=args.question,
        db=active_args.db,
        fts=active_args.fts,
        child_collection=active_args.child_collection,
        embedding=active_args.embedding,
        ollama_model=active_args.ollama_model,
        chat_model=args.chat_model,
        ollama_url=args.ollama_url,
        n=args.n,
        candidates=args.candidates,
        max_context_chars=args.max_context_chars,
        show_sources=args.show_sources,
    )
    hits = ask_constitution.retrieve(rag_args)
    if not hits:
        cache_hits = search_web_cache(args.web_cache, args.question)
        if cache_hits:
            answer = answer_from_web_cache(args.question, cache_hits, args.chat_model, args.ollama_url)
            console.print(Panel(Markdown(answer), title="The Law: Local Web Cache", border_style="cyan"))
            return
        with console.status("[bold magenta]No local evidence. Triggering web/PDF fallback...[/]"):
            answer = web_fallback_answer(args.question, args.chat_model, args.ollama_url, "No retrieved evidence from the local Constitution DB.", args.web_cache)
        console.print(Panel(Markdown(answer), title="The Law: Auto Web Fallback", border_style="yellow"))
        return

    if args.show_sources or args.no_llm:
        table = Table(title="Retrieved Sources", show_lines=True)
        table.add_column("#", justify="right")
        table.add_column("Citation", style="cyan")
        table.add_column("Score", justify="right", style="yellow")
        table.add_column("Sources")
        for i, hit in enumerate(hits, start=1):
            table.add_row(str(i), ask_constitution.citation(hit["meta"]), f"{hit['score']:.4f}", str(hit.get("sources")))
        console.print(table)

    if args.no_llm:
        for i, hit in enumerate(hits, start=1):
            console.print(Panel(" ".join(hit["text"].split())[: args.max_chars], title=f"Source {i}", border_style="yellow"))
        return

    context = ask_constitution.build_context(hits, args.max_context_chars)
    prompt = textwrap.dedent(
        f"""
        Question: {args.question}

        Use ONLY the sources below. If the sources do not contain enough evidence, say: "I don't have enough retrieved evidence to answer that cleanly." Do not use outside knowledge.

        Rules:
        - Answer like The Law: direct, lawyerly, skeptical, and citation-first.
        - Lead with the short answer before explaining.
        - Cite every factual legal claim with source citation like (Article 14, p. 25), (Section 64, p. 37), or (p. 4).
        - If multiple Articles/Sections are relevant, list them clearly.
        - Do not invent Article numbers, doctrines, case law, dates, or outside legal facts.
        - Never strengthen source wording when paraphrasing: consultation ≠ consent, may ≠ shall, deemed ≠ defined.
        - For caste questions, do not invent social/history definitions. Say the retrieved Constitution text treats caste as a prohibited discrimination ground and a category used for Scheduled Caste specification; the retrieved text does not define caste's full social meaning.
        - Do not say Article 341 defines Scheduled Castes; say it lets the President specify/deem listed castes/races/tribes/parts/groups as Scheduled Castes for constitutional purposes, after consultation with the Governor where the source says so.
        - If the user is asking for real-world legal action, explain the general constitutional concept only and tell them to consult a qualified advocate.

        Sources:
        {context}

        Answer:
        """
    ).strip()
    answer = sanitize_legal_wording(ask_constitution.ollama_chat(args.chat_model, prompt, args.ollama_url))
    if should_auto_web_fallback(answer):
        cache_hits = search_web_cache(args.web_cache, args.question)
        if cache_hits:
            answer = answer_from_web_cache(args.question, cache_hits, args.chat_model, args.ollama_url)
            console.print(Panel(Markdown(answer), title="The Law: Local Web Cache", border_style="cyan"))
            return
        with console.status("[bold magenta]Retrieved context was weak. Triggering web/PDF fallback...[/]"):
            answer = web_fallback_answer(args.question, args.chat_model, args.ollama_url, answer, args.web_cache)
        console.print(Panel(Markdown(answer), title="The Law: Auto Web Fallback", border_style="yellow"))
        return
    console.print(Panel(answer, title="Answer", border_style="green"))


def answer_with_context(
    question: str,
    hits: list[dict],
    history: list[dict],
    chat_model: str,
    ollama_url: str,
    max_context_chars: int,
    corpus_label: str = "Constitution of India",
) -> str:
    context = ask_constitution.build_context(hits, max_context_chars)
    recent = "\n".join(
        f"{turn['role'].upper()}: {turn['content']}"
        for turn in history[-8:]
    ) or "No prior turns."
    prompt = textwrap.dedent(
        f"""
        You are The Law, a local legal-study chatbot running in a terminal. Active local corpus: {corpus_label}.
        Your voice is courtroom-sharp: lawyerly, direct, skeptical, citation-first, with a quiet Billy-style edge. Bring evidence, not vibes.

        Conversation so far:
        {recent}

        Current question:
        {question}

        Common abbreviations: CM = Chief Minister; PM = Prime Minister; CJI = Chief Justice of India.

        Use ONLY the retrieved sources below for legal claims. If the sources do not contain enough evidence, say: "I don't have enough retrieved evidence to answer that cleanly."

        Rules:
        - Lead with the direct answer.
        - Treat follow-ups like "explain more", "give examples", "what next", "compare that" as referring to the recent conversation.
        - Cite every factual legal claim with source citations like (Article 14, p. 25), (Section 64, p. 37), or (p. 4).
        - Separate the legal basis from plain-English meaning.
        - End with a short "Next steps" section: 2-4 practical follow-up actions or questions the user can ask next.
        - Do not invent Article numbers, doctrines, case law, dates, or outside legal facts.
        - Never strengthen source wording when paraphrasing: consultation ≠ consent, may ≠ shall, deemed ≠ defined.
        - For caste questions, do not invent social/history definitions. Say the retrieved Constitution text treats caste as a prohibited discrimination ground and a category used for Scheduled Caste specification; the retrieved text does not define caste's full social meaning.
        - Do not say Article 341 defines Scheduled Castes; say it lets the President specify/deem listed castes/races/tribes/parts/groups as Scheduled Castes for constitutional purposes, after consultation with the Governor where the source says so.
        - If the query asks for real-world legal action, explain only the general constitutional concept and advise consulting a qualified advocate.

        Sources:
        {context}

        Answer:
        """
    ).strip()
    return ask_constitution.ollama_chat(chat_model, prompt, ollama_url)


def show_sources(hits: list[dict]) -> None:
    table = Table(title="Retrieved Sources", show_lines=True)
    table.add_column("#", justify="right")
    table.add_column("Citation", style="cyan")
    table.add_column("Score", justify="right", style="yellow")
    table.add_column("Sources")
    for i, hit in enumerate(hits, start=1):
        table.add_row(str(i), ask_constitution.citation(hit["meta"]), f"{hit['score']:.4f}", str(hit.get("sources")))
    console.print(table)


def make_rag_args(args: argparse.Namespace, question: str) -> SimpleNamespace:
    active_args = routed_args_for_question(args, question)
    return SimpleNamespace(
        question=question,
        db=active_args.db,
        fts=active_args.fts,
        child_collection=active_args.child_collection,
        embedding=active_args.embedding,
        ollama_model=active_args.ollama_model,
        chat_model=args.chat_model,
        ollama_url=args.ollama_url,
        n=args.n,
        candidates=args.candidates,
        max_context_chars=args.max_context_chars,
        show_sources=False,
    )


def chat_help() -> None:
    console.print(Panel(textwrap.dedent("""
    Commands:
      /help                 Show this help
      /status               Show DB health
      /sources              Show sources from last answer
      /search <query>        Run retrieval search without LLM answer
      /web <query>           Search the web for out-of-corpus law questions and store result in web-law cache
      /meta <question>       Ask deterministic metadata layer
      /steps <topic>         Ask for a step-by-step study/build path
      /clear                Clear conversation memory
      /save [path]           Save chat transcript as JSON
      /exit                 Leave the courtroom

    Normal usage:
      Type a question, then keep asking follow-ups like:
      - explain that simpler
      - give examples
      - compare Article 14 and 21
      - what should I study next?
    """).strip(), title="The Law Chat Help", border_style="cyan"))


def cmd_chat(args: argparse.Namespace) -> None:
    banner("Interactive chatbot: follow-ups, sources, steps, local RAG")
    console.print("[bold green]The Law is in session.[/] Type [bold]/help[/] for commands, [bold]/exit[/] to quit.\n")
    history: list[dict] = []
    last_hits: list[dict] = []
    last_blocked_question: str | None = None

    while True:
        try:
            user_text = normalize_user_question(Prompt.ask("[bold cyan]You[/]"))
        except (EOFError, KeyboardInterrupt):
            console.print("\n[bold yellow]Court adjourned.[/]")
            return
        if not user_text:
            continue

        lower = user_text.lower()
        if lower in {"/exit", "/quit", "exit", "quit"}:
            console.print("[bold yellow]Court adjourned. Don't let the law goblin bite.[/]")
            return
        if lower == "/help":
            chat_help()
            continue
        if lower == "/clear":
            history.clear()
            last_hits.clear()
            last_blocked_question = None
            console.print("[green]Conversation cleared.[/]")
            continue
        if lower == "/sources":
            if last_hits:
                show_sources(last_hits)
            else:
                console.print("[yellow]No sources yet. Ask something first, mate.[/]")
            continue
        if lower == "/status":
            cmd_status(args)
            continue
        if lower.startswith("/search "):
            search_args = argparse.Namespace(**vars(args))
            search_args.query = user_text.split(" ", 1)[1]
            search_args.max_chars = args.max_chars
            cmd_search(search_args)
            continue
        if lower.startswith("/web "):
            query = user_text.split(" ", 1)[1]
            with console.status("[bold magenta]Searching the web. Hold the legal goblin still...[/]"):
                answer = answer_from_web(query, args.chat_model, args.ollama_url, web_cache=args.web_cache)
            history.append({"role": "user", "content": user_text})
            history.append({"role": "assistant", "content": answer})
            last_hits.clear()
            console.print(Panel(Markdown(answer), title="The Law: Web", border_style="yellow"))
            continue
        if lower.startswith("/meta "):
            meta_args = argparse.Namespace(**vars(args))
            meta_args.question = user_text.split(" ", 1)[1]
            cmd_meta(meta_args)
            continue
        if lower.startswith("/save"):
            parts = user_text.split(maxsplit=1)
            out = Path(parts[1]).expanduser() if len(parts) > 1 else ROOT / f"the_law_chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            out.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
            console.print(f"[green]Saved transcript:[/] {out}")
            continue
        if lower.startswith("/steps "):
            user_text = "Give me a clear step-by-step path for this, with prerequisites and next actions: " + user_text.split(" ", 1)[1]

        small_talk = small_talk_reply(user_text)
        if small_talk:
            history.append({"role": "user", "content": user_text})
            history.append({"role": "assistant", "content": small_talk})
            last_hits.clear()
            console.print(Panel(small_talk, title="The Law", border_style="green"))
            continue

        if last_blocked_question and is_followup_to_blocked_topic(user_text):
            cache_hits = search_web_cache(args.web_cache, last_blocked_question)
            if cache_hits:
                answer = answer_from_web_cache(last_blocked_question, cache_hits, args.chat_model, args.ollama_url)
            else:
                with console.status("[bold magenta]Using the previous blocked topic and triggering web/PDF fallback...[/]"):
                    answer = web_fallback_answer(last_blocked_question, args.chat_model, args.ollama_url, web_cache=args.web_cache)
            history.append({"role": "user", "content": user_text})
            history.append({"role": "assistant", "content": answer})
            last_hits.clear()
            console.print(Panel(Markdown(answer), title="The Law: Auto Web Fallback", border_style="yellow"))
            continue

        user_text = normalize_legal_question(user_text)
        lower = user_text.lower()

        active_args = routed_args_for_question(args, user_text)
        deterministic_reply = out_of_corpus_reply(user_text)
        if deterministic_reply and active_args.corpus_label != "Bharatiya Nyaya Sanhita, 2023":
            cache_hits = search_web_cache(args.web_cache, user_text)
            if cache_hits:
                answer = answer_from_web_cache(user_text, cache_hits, args.chat_model, args.ollama_url)
            else:
                with console.status("[bold magenta]Local DB can't answer. Triggering web/PDF fallback...[/]"):
                    answer = web_fallback_answer(user_text, args.chat_model, args.ollama_url, deterministic_reply, args.web_cache)
            history.append({"role": "user", "content": user_text})
            history.append({"role": "assistant", "content": answer})
            last_blocked_question = user_text
            last_hits.clear()
            console.print(Panel(Markdown(answer), title="The Law: Auto Web Fallback", border_style="yellow"))
            continue

        metadata_answer = answer_metadata_question(args.metadata, user_text)
        if metadata_answer:
            history.append({"role": "user", "content": user_text})
            history.append({"role": "assistant", "content": metadata_answer})
            last_hits.clear()
            console.print(Panel(Markdown(metadata_answer), title="The Law", border_style="green"))
            continue

        history.append({"role": "user", "content": user_text})
        retrieval_query = expand_retrieval_query(user_text)
        if len(history) > 1:
            recent_user_turns = " ".join(t["content"] for t in history[-5:] if t["role"] == "user")
            retrieval_query = expand_retrieval_query(f"{recent_user_turns}\nCurrent: {user_text}")

        with console.status("[bold magenta]Retrieving law goblins from VectorDB...[/]"):
            rag_args = make_rag_args(args, retrieval_query)
            last_hits = ask_constitution.retrieve(rag_args)
        if not last_hits:
            cache_hits = search_web_cache(args.web_cache, user_text)
            if cache_hits:
                answer = answer_from_web_cache(user_text, cache_hits, args.chat_model, args.ollama_url)
            else:
                with console.status("[bold magenta]No local evidence. Triggering web/PDF fallback...[/]"):
                    answer = web_fallback_answer(user_text, args.chat_model, args.ollama_url, "No retrieved evidence from the local Constitution DB.", args.web_cache)
            history.append({"role": "assistant", "content": answer})
            last_blocked_question = user_text
            console.print(Panel(Markdown(answer), title="The Law: Auto Web Fallback", border_style="yellow"))
            continue

        if args.show_sources:
            show_sources(last_hits)

        with console.status("[bold magenta]Asking the law model. If it lies, we take it behind the shed...[/]"):
            answer = sanitize_legal_wording(answer_with_context(user_text, last_hits, history[:-1], args.chat_model, args.ollama_url, args.max_context_chars, active_args.corpus_label))
        if should_auto_web_fallback(answer):
            cache_hits = search_web_cache(args.web_cache, user_text)
            if cache_hits:
                answer = answer_from_web_cache(user_text, cache_hits, args.chat_model, args.ollama_url)
            else:
                with console.status("[bold magenta]Local answer says evidence is weak. Triggering web/PDF fallback...[/]"):
                    answer = web_fallback_answer(user_text, args.chat_model, args.ollama_url, answer, args.web_cache)
            history.append({"role": "assistant", "content": answer})
            last_blocked_question = user_text
            console.print(Panel(Markdown(answer), title="The Law: Auto Web Fallback", border_style="yellow"))
            continue
        history.append({"role": "assistant", "content": answer})
        last_blocked_question = None
        console.print(Panel(Markdown(answer), title="The Law", border_style="green"))


def answer_metadata_question(metadata_path: Path, question: str) -> str | None:
    """Answer deterministic document-structure questions without RAG/LLM.

    Counts and inventories are not semantic questions. Sending them through
    VectorDB retrieval makes the chatbot count whatever random chunks were
    retrieved, which is how you get confident legal bollocks like "10 articles".
    """
    q = question.lower()
    wants_count = any(token in q for token in ("how many", "count", "number of", "total"))
    if not wants_count:
        return None

    with sqlite3.connect(str(metadata_path)) as con:
        if "schedule" in q:
            count = con.execute("SELECT COUNT(*) FROM schedules").fetchone()[0]
            return f"There are **{count} schedules** in this indexed Constitution PDF."
        if "article" in q:
            rows = dict(con.execute("SELECT key, value FROM stats WHERE key LIKE '%article%'"))
            active = rows.get("active_article_slots")
            entries = rows.get("article_entries")
            slots = rows.get("article_number_slots")
            omitted = rows.get("omitted_article_slots")
            return textwrap.dedent(
                f"""
                The indexed Constitution metadata says:

                - **Active article slots:** {active}
                - **Article entries in the metadata table:** {entries}
                - **Total article number slots scanned:** {slots}
                - **Omitted article slots:** {omitted}

                Short answer: use **{active} active article slots** for the practical count. The higher numbers include inserted/suffixed entries and omitted slots, because constitutional numbering is a messy little bastard.
                """
            ).strip()
    return None


def cmd_meta(args: argparse.Namespace) -> None:
    banner("Metadata: deterministic facts, no LLM witchcraft")
    metadata_answer = answer_metadata_question(args.metadata, args.question)
    if metadata_answer:
        console.print(Panel(Markdown(metadata_answer), border_style="green"))
        return

    with sqlite3.connect(str(args.metadata)) as con:
        rows = con.execute(
            """
            SELECT article, title, part, body_page_start, body_page_end
            FROM articles_fts
            JOIN articles ON articles.rowid = articles_fts.rowid
            WHERE articles_fts MATCH ?
            LIMIT ?
            """,
            (args.question, args.n),
        ).fetchall()
    if not rows:
        console.print("[bold red]No metadata hit.[/]")
        raise SystemExit(1)
    table = Table(title="Metadata hits", show_lines=True)
    for col in ["Article", "Title", "Part", "Pages"]:
        table.add_column(col)
    for article, title, part, p1, p2 in rows:
        pages = f"{p1}-{p2}" if p1 != p2 else str(p1)
        table.add_row(str(article), str(title), str(part), pages)
    console.print(table)


def run_child_command(cmd: list[str]) -> int:
    """Run the real CLI child without dumping a parent traceback on Ctrl+C."""
    proc = subprocess.Popen(cmd)
    try:
        return proc.wait()
    except KeyboardInterrupt:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        print("\nCourt adjourned. No traceback, no goblin entrails.")
        return 130


def cmd_super(args: argparse.Namespace) -> None:
    """Dispatch to the 4-in-1 super-law corpus CLI."""
    cmd = [sys.executable, "-m", "the_law.super"] + (args.super_args or ["status"])
    raise SystemExit(run_child_command(cmd))


def cmd_best(args: argparse.Namespace) -> None:
    """One sane command: chat by default, ask by text, or pass through `super ...`."""
    if args.question and args.question[0] == "super":
        args.super_args = args.question[1:]
        cmd_super(args)
        return

    base = [sys.executable, "-m", "the_law.super"]
    if args.question:
        question = " ".join(args.question).strip()
        cmd = base + ["agent", question, "--use-cache"]
    else:
        cmd = base + ["chat"]
    raise SystemExit(run_child_command(cmd))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="The Law",
        description="One-mode 4-in-1 Indian law advisor. No subcommand circus: run with no question for chat, or pass a question for the best agentic cached answer.",
    )
    parser.add_argument("question", nargs="*", help="Optional legal question. Omit to start interactive chat.")
    parser.set_defaults(func=cmd_best)
    return parser


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "super":
        cmd_super(argparse.Namespace(super_args=sys.argv[2:]))
        return
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
