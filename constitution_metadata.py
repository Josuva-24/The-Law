#!/usr/bin/env bash
'''exec' "$(dirname "$0")/.venv/bin/python" "$0" "$@"
' '''
"""Build/query deterministic metadata for the Constitution PDF.

This is the non-LLM layer for facts like article counts, parts, schedules,
pages, TOC titles, omitted articles, and source coverage. Vector search is for
meaning; metadata is for exact structure. Mixing those up is how chatbots become
confident little crime scenes.
"""
import argparse
import json
import re
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from pypdf import PdfReader

ARTICLE_RE = re.compile(r"^(?P<num>\d+[A-Z]?(?:-[A-Z])?|\d+-\d+)\.\s*(?P<title>.+)$")
PART_RE = re.compile(r"^PART\s+(?P<num>[IVXLCDM]+[A-Z]?)(?:\s+(?P<title>.+))?$", re.I)
CHAPTER_RE = re.compile(r"^CHAPTER\s+(?P<num>[IVXLCDM]+)\b[.—\-]*(?P<title>.*)$", re.I)
SCHEDULE_RE = re.compile(r"^(?P<name>FIRST|SECOND|THIRD|FOURTH|FIFTH|SIXTH|SEVENTH|EIGHTH|NINTH|TENTH|ELEVENTH|TWELFTH)\s+SCHEDULE\s*[—-]?(?P<title>.*)$", re.I)
APPENDIX_RE = re.compile(r"^APPENDIX\s*(?P<num>[IVXLCDM]+|I{1,3}|IV)\s*[—-](?P<title>.*)$", re.I)
NOISE_LINES = {"THE CONSTITUTION OF INDIA", "CONTENTS", "____________", "ARTICLES"}


@dataclass(slots=True)
class ArticleEntry:
    article: str
    title: str
    toc_page: int
    part: str | None
    part_title: str | None
    chapter: str | None
    chapter_title: str | None
    omitted: bool
    unit_count: int
    body_page_start: int | None = None
    body_page_end: int | None = None


def clean_line(line: str) -> str:
    return " ".join(line.replace("", "—").replace("―", "—").split())


def unit_count(article: str) -> int:
    if re.fullmatch(r"\d+-\d+", article):
        a, b = map(int, article.split("-"))
        return b - a + 1
    return 1


def roman_sort_key(roman: str | None) -> tuple[int, str]:
    if not roman:
        return (999, "")
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    total = 0
    prev = 0
    for ch in reversed(roman.replace("A", "")):
        val = values.get(ch.upper(), 0)
        total += -val if val < prev else val
        prev = max(prev, val)
    if roman.endswith("A"):
        total += 0.5
    return (int(total * 10), roman)


def article_sort_key(article: str) -> tuple[int, str]:
    m = re.match(r"(\d+)(.*)", article)
    if not m:
        return (9999, article)
    return (int(m.group(1)), m.group(2))


def extract_pdf_pages(pdf: Path) -> list[tuple[int, str]]:
    reader = PdfReader(str(pdf))
    pages: list[tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append((idx, text))
    return pages


def toc_lines(pages: list[tuple[int, str]]) -> Iterable[tuple[int, str]]:
    in_toc = False
    for page_no, text in pages:
        if page_no == 4:
            in_toc = True
        if not in_toc:
            continue
        for raw in text.splitlines():
            line = clean_line(raw)
            if not line or line in NOISE_LINES or re.fullmatch(r"\d+", line):
                continue
            yield page_no, line
            if line.startswith("APPENDIX IV"):
                return


def parse_toc(pages: list[tuple[int, str]]) -> tuple[list[ArticleEntry], list[dict], list[dict], list[dict]]:
    articles: list[ArticleEntry] = []
    parts: list[dict] = []
    chapters: list[dict] = []
    schedules: list[dict] = []
    appendices: list[dict] = []

    current_article: ArticleEntry | None = None
    current_part: str | None = None
    current_part_title: str | None = None
    current_chapter: str | None = None
    current_chapter_title: str | None = None
    in_schedules = False

    def flush_article() -> None:
        nonlocal current_article
        if current_article is not None:
            current_article.title = clean_line(current_article.title).rstrip()
            current_article.omitted = "[omitted" in current_article.title.lower()
            articles.append(current_article)
            current_article = None

    for page_no, line in toc_lines(pages):
        if line == "SCHEDULES":
            flush_article()
            in_schedules = True
            continue

        if in_schedules:
            sm = SCHEDULE_RE.match(line)
            if sm:
                schedules.append({
                    "schedule": sm.group("name").upper() + " SCHEDULE",
                    "title": clean_line(sm.group("title") or ""),
                    "toc_page": page_no,
                })
                continue
            am = APPENDIX_RE.match(line.replace("APPENDIXII", "APPENDIX II"))
            if am:
                appendices.append({"appendix": "APPENDIX " + am.group("num").upper(), "title": clean_line(am.group("title")), "toc_page": page_no})
                continue
            # continuation for schedule/appendix titles
            if appendices and not sm:
                appendices[-1]["title"] = clean_line((appendices[-1]["title"] + " " + line).strip())
            elif schedules and not sm:
                schedules[-1]["title"] = clean_line((schedules[-1]["title"] + " " + line).strip())
            continue

        pm = PART_RE.match(line)
        if pm:
            flush_article()
            current_part = pm.group("num").upper()
            current_part_title = clean_line(pm.group("title") or "") or None
            current_chapter = None
            current_chapter_title = None
            parts.append({"part": current_part, "title": current_part_title or "", "toc_page": page_no})
            continue

        cm = CHAPTER_RE.match(line)
        if cm:
            flush_article()
            current_chapter = cm.group("num").upper()
            current_chapter_title = clean_line(cm.group("title") or line)
            chapters.append({"part": current_part, "chapter": current_chapter, "title": current_chapter_title, "toc_page": page_no})
            continue

        am = ARTICLE_RE.match(line)
        if am:
            flush_article()
            current_article = ArticleEntry(
                article=am.group("num"),
                title=clean_line(am.group("title")),
                toc_page=page_no,
                part=current_part,
                part_title=current_part_title,
                chapter=current_chapter,
                chapter_title=current_chapter_title,
                omitted=False,
                unit_count=unit_count(am.group("num")),
            )
            continue

        # Part title often appears on the line after "PART X".
        if current_article is None and current_part and not current_part_title and line.isupper() and not line.startswith("CHAPTER"):
            current_part_title = line
            parts[-1]["title"] = line
            continue

        # Article title continuation. Avoid swallowing section headings when no article is active.
        if current_article is not None:
            current_article.title = clean_line(current_article.title + " " + line)

    flush_article()
    return articles, parts, chapters, schedules, appendices


def attach_body_pages(articles: list[ArticleEntry], fts: Path | None) -> None:
    if not fts or not fts.exists():
        return
    con = sqlite3.connect(str(fts))
    con.row_factory = sqlite3.Row
    try:
        for entry in articles:
            if entry.omitted or "-" in entry.article and re.fullmatch(r"\d+-\d+", entry.article):
                continue
            row = con.execute(
                """
                SELECT MIN(page_start) AS p1, MAX(page_end) AS p2
                FROM documents
                WHERE article = ?
                  AND level IN ('article', 'passage')
                  AND page_start BETWEEN 22 AND 170
                """,
                (entry.article,),
            ).fetchone()
            if row and row["p1"]:
                entry.body_page_start = int(row["p1"])
                entry.body_page_end = int(row["p2"])
    finally:
        con.close()


def reset_db(path: Path) -> sqlite3.Connection:
    if path.exists():
        path.unlink()
    con = sqlite3.connect(str(path))
    con.executescript(
        """
        PRAGMA journal_mode=WAL;
        CREATE TABLE doc_info(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE pages(page INTEGER PRIMARY KEY, text TEXT NOT NULL, char_count INTEGER NOT NULL, word_count INTEGER NOT NULL);
        CREATE VIRTUAL TABLE pages_fts USING fts5(page UNINDEXED, text);
        CREATE TABLE parts(part TEXT PRIMARY KEY, title TEXT, toc_page INTEGER, article_count INTEGER, active_article_count INTEGER, omitted_article_count INTEGER);
        CREATE TABLE chapters(id INTEGER PRIMARY KEY AUTOINCREMENT, part TEXT, chapter TEXT, title TEXT, toc_page INTEGER);
        CREATE TABLE articles(article TEXT PRIMARY KEY, title TEXT NOT NULL, toc_page INTEGER, part TEXT, part_title TEXT, chapter TEXT, chapter_title TEXT, omitted INTEGER NOT NULL, unit_count INTEGER NOT NULL, body_page_start INTEGER, body_page_end INTEGER);
        CREATE VIRTUAL TABLE articles_fts USING fts5(article UNINDEXED, title, part_title, chapter_title);
        CREATE TABLE schedules(schedule TEXT PRIMARY KEY, title TEXT, toc_page INTEGER);
        CREATE TABLE appendices(appendix TEXT PRIMARY KEY, title TEXT, toc_page INTEGER);
        CREATE TABLE stats(key TEXT PRIMARY KEY, value INTEGER NOT NULL);
        """
    )
    return con


def build(args: argparse.Namespace) -> None:
    pdf = args.pdf.resolve()
    if not pdf.exists():
        raise SystemExit(f"PDF not found: {pdf}")
    pages = extract_pdf_pages(pdf)
    articles, parts, chapters, schedules, appendices = parse_toc(pages)
    attach_body_pages(articles, args.fts)

    con = reset_db(args.out.resolve())
    reader = PdfReader(str(pdf))
    info = {
        "pdf": str(pdf),
        "pdf_name": pdf.name,
        "pages": str(len(pages)),
        "title_page_as_on": "9th December, 2020" if "9th December, 2020" in (pages[0][1] if pages else "") else "",
        "pdf_metadata": json.dumps({k: str(v) for k, v in (reader.metadata or {}).items()}, ensure_ascii=False),
    }
    con.executemany("INSERT INTO doc_info(key, value) VALUES (?, ?)", info.items())

    page_rows = []
    page_fts_rows = []
    for page_no, text in pages:
        clean = text.replace("\x00", " ")
        page_rows.append((page_no, clean, len(clean), len(re.findall(r"\w+", clean))))
        page_fts_rows.append((page_no, clean))
    con.executemany("INSERT INTO pages VALUES (?, ?, ?, ?)", page_rows)
    con.executemany("INSERT INTO pages_fts(page, text) VALUES (?, ?)", page_fts_rows)

    article_rows = []
    article_fts_rows = []
    for e in sorted(articles, key=lambda x: article_sort_key(x.article)):
        article_rows.append((e.article, e.title, e.toc_page, e.part, e.part_title, e.chapter, e.chapter_title, int(e.omitted), e.unit_count, e.body_page_start, e.body_page_end))
        article_fts_rows.append((e.article, e.title, e.part_title or "", e.chapter_title or ""))
    con.executemany("INSERT INTO articles VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", article_rows)
    con.executemany("INSERT INTO articles_fts(article, title, part_title, chapter_title) VALUES (?, ?, ?, ?)", article_fts_rows)

    for p in parts:
        part_articles = [a for a in articles if a.part == p["part"]]
        active = sum(a.unit_count for a in part_articles if not a.omitted)
        omitted = sum(a.unit_count for a in part_articles if a.omitted)
        total = sum(a.unit_count for a in part_articles)
        con.execute("INSERT INTO parts VALUES (?, ?, ?, ?, ?, ?)", (p["part"], p["title"], p["toc_page"], total, active, omitted))
    con.executemany("INSERT INTO chapters(part, chapter, title, toc_page) VALUES (:part, :chapter, :title, :toc_page)", chapters)
    con.executemany("INSERT INTO schedules VALUES (:schedule, :title, :toc_page)", schedules)
    con.executemany("INSERT INTO appendices VALUES (:appendix, :title, :toc_page)", appendices)

    stats = {
        "pdf_pages": len(pages),
        "article_entries": len(articles),
        "article_number_slots": sum(a.unit_count for a in articles),
        "active_article_slots": sum(a.unit_count for a in articles if not a.omitted),
        "omitted_article_slots": sum(a.unit_count for a in articles if a.omitted),
        "parts": len(parts),
        "chapters": len(chapters),
        "schedules": len(schedules),
        "appendices": len(appendices),
    }
    con.executemany("INSERT INTO stats VALUES (?, ?)", stats.items())
    con.commit()
    con.close()

    manifest = {"metadata_db": str(args.out.resolve()), **stats}
    args.out.with_suffix(".json").write_text(json.dumps({"doc_info": info, "stats": stats, "articles": [asdict(a) for a in articles], "parts": parts, "schedules": schedules, "appendices": appendices}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


def connect(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    return con


def answer_metadata_question(question: str, db: Path) -> str | None:
    if not db.exists():
        return None
    q = question.lower().strip()
    con = connect(db)
    try:
        def stat(key: str) -> int:
            return int(con.execute("SELECT value FROM stats WHERE key = ?", (key,)).fetchone()[0])

        if re.search(r"\b(how many|count|number of)\b", q) and "article" in q:
            active = stat("active_article_slots")
            total = stat("article_number_slots")
            omitted = stat("omitted_article_slots")
            entries = stat("article_entries")
            return (
                f"According to the PDF contents metadata: {active} active article-number slots.\n"
                f"Total article-number slots listed: {total}. Omitted slots: {omitted}. TOC entries: {entries}.\n"
                f"Source: articles table in {db}"
            )
        if re.search(r"\b(how many|count|number of)\b", q) and "part" in q:
            return f"According to the PDF contents metadata: {stat('parts')} Parts. Source: parts table in {db}"
        if re.search(r"\b(how many|count|number of)\b", q) and "schedule" in q:
            return f"According to the PDF contents metadata: {stat('schedules')} Schedules. Source: schedules table in {db}"
        if re.search(r"\b(how many|count|number of)\b", q) and "appendix" in q:
            return f"According to the PDF contents metadata: {stat('appendices')} Appendices. Source: appendices table in {db}"
        if re.search(r"\b(how many|count|number of)\b", q) and "page" in q:
            return f"The PDF has {stat('pdf_pages')} pages. Source: pages table in {db}"

        m = re.search(r"\barticle\s+([0-9]+[a-z]?(?:-[a-z])?)\b", q, re.I)
        if m and any(word in q for word in ["title", "metadata", "where", "page", "which part", "what is"]):
            art = m.group(1).upper()
            row = con.execute("SELECT * FROM articles WHERE upper(article)=?", (art,)).fetchone()
            if row:
                pages = "no body page mapped" if row["body_page_start"] is None else (f"p. {row['body_page_start']}" if row["body_page_start"] == row["body_page_end"] else f"pp. {row['body_page_start']}-{row['body_page_end']}")
                omitted = "omitted" if row["omitted"] else "active"
                part = f"Part {row['part']} - {row['part_title']}" if row["part"] else "No part metadata"
                return f"Article {row['article']}: {row['title']}\nStatus: {omitted}\nPart: {part}\nBody pages: {pages}\nSource: articles table in {db}"

        if ("list" in q or "show" in q) and "omitted" in q and "article" in q:
            rows = con.execute("SELECT article, title FROM articles WHERE omitted=1 ORDER BY CAST(article AS INTEGER), article").fetchall()
            return "Omitted article entries from PDF contents:\n" + "\n".join(f"- {r['article']}: {r['title']}" for r in rows)

        if ("list" in q or "show" in q) and "schedule" in q:
            rows = con.execute("SELECT schedule, title FROM schedules ORDER BY rowid").fetchall()
            return "Schedules from PDF contents:\n" + "\n".join(f"- {r['schedule']}: {r['title']}" for r in rows)

        if ("list" in q or "show" in q) and "part" in q:
            rows = con.execute("SELECT part, title, active_article_count FROM parts ORDER BY toc_page, part").fetchall()
            return "Parts from PDF contents:\n" + "\n".join(f"- Part {r['part']}: {r['title']} ({r['active_article_count']} active article slots)" for r in rows)
    finally:
        con.close()
    return None


def query(args: argparse.Namespace) -> None:
    answer = answer_metadata_question(args.question, args.db.resolve())
    if answer:
        print(answer)
        return
    raise SystemExit("No deterministic metadata answer matched that question.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build/query Constitution PDF metadata")
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("pdf", type=Path)
    b.add_argument("--fts", type=Path, default=Path("./data/sqlite/constitution_godtier_ollama_fts.sqlite3"))
    b.add_argument("--out", type=Path, default=Path("./data/sqlite/constitution_metadata.sqlite3"))
    b.set_defaults(func=build)
    q = sub.add_parser("query")
    q.add_argument("question")
    q.add_argument("--db", type=Path, default=Path("./data/sqlite/constitution_metadata.sqlite3"))
    q.set_defaults(func=query)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
