#!/usr/bin/env bash
'''exec' "$(dirname "$0")/.venv/bin/python" "$0" "$@"
' '''
"""Build and query a lightweight SQLite knowledge graph for the Constitution RAG DB."""
import argparse
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path

import networkx as nx

CONCEPTS: dict[str, list[str]] = {
    "equality": ["equality before law", "equal protection", "equal opportunity", "equality"],
    "discrimination": ["discrimination", "religion, race, caste, sex", "place of birth", "untouchability"],
    "freedom_of_speech": ["freedom of speech", "speech and expression", "expression"],
    "life_and_personal_liberty": ["life and personal liberty", "personal liberty", "procedure established by law", "protection of life"],
    "religion": ["freedom of conscience", "profess", "practice and propagate religion", "religion"],
    "education": ["education", "educational institutions", "right to education"],
    "property": ["property", "compulsory acquisition", "estate"],
    "citizenship": ["citizenship", "citizen", "termination of citizenship"],
    "emergency": ["emergency", "proclamation of emergency", "president's rule"],
    "amendment": ["amendment", "article 368", "amend this constitution"],
    "parliament": ["parliament", "house of the people", "council of states", "lok sabha", "rajya sabha"],
    "president": ["president", "vice-president", "union executive"],
    "governor": ["governor", "state executive"],
    "judiciary": ["judiciary", "court", "judicial", "jurisdiction"],
    "supreme_court": ["supreme court", "chief justice of india"],
    "high_court": ["high court", "high courts"],
    "directive_principles": ["directive principles", "state policy", "part iv"],
    "fundamental_duties": ["fundamental duties", "article 51a"],
    "fundamental_rights": ["fundamental rights", "part iii"],
    "elections": ["election", "elections", "electoral roll", "election commission"],
    "schedules": ["schedule", "scheduled", "first schedule", "seventh schedule"],
}

WORD_RE = re.compile(r"[a-zA-Z0-9]+")


def connect(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(path))
    con.row_factory = sqlite3.Row
    return con


def ensure_schema(con: sqlite3.Connection) -> None:
    con.executescript(
        """
        DROP TABLE IF EXISTS kg_nodes;
        DROP TABLE IF EXISTS kg_edges;
        CREATE TABLE kg_nodes (
            id TEXT PRIMARY KEY,
            type TEXT NOT NULL,
            label TEXT NOT NULL,
            metadata_json TEXT NOT NULL DEFAULT '{}'
        );
        CREATE TABLE kg_edges (
            src TEXT NOT NULL,
            dst TEXT NOT NULL,
            type TEXT NOT NULL,
            weight REAL NOT NULL DEFAULT 1.0,
            evidence TEXT,
            metadata_json TEXT NOT NULL DEFAULT '{}',
            PRIMARY KEY (src, dst, type)
        );
        CREATE INDEX idx_kg_edges_src ON kg_edges(src);
        CREATE INDEX idx_kg_edges_dst ON kg_edges(dst);
        CREATE INDEX idx_kg_edges_type ON kg_edges(type);
        """
    )
    con.commit()


def node(con: sqlite3.Connection, node_id: str, node_type: str, label: str, **meta) -> None:
    con.execute(
        "INSERT OR REPLACE INTO kg_nodes(id,type,label,metadata_json) VALUES (?,?,?,?)",
        (node_id, node_type, label, json.dumps(meta, ensure_ascii=False)),
    )


def edge(con: sqlite3.Connection, src: str, dst: str, edge_type: str, weight: float = 1.0, evidence: str | None = None, **meta) -> None:
    con.execute(
        """
        INSERT OR REPLACE INTO kg_edges(src,dst,type,weight,evidence,metadata_json)
        VALUES (?,?,?,?,?,?)
        """,
        (src, dst, edge_type, weight, evidence, json.dumps(meta, ensure_ascii=False)),
    )


def matched_concepts(text: str) -> set[str]:
    low = text.lower()
    hits: set[str] = set()
    for concept, aliases in CONCEPTS.items():
        for alias in aliases:
            if alias.lower() in low:
                hits.add(concept)
                break
    return hits


def is_canonical_article_row(row: sqlite3.Row) -> bool:
    """Reject TOC entries, footnote numbers, and schedule/list item numbers.

    The PDF has lots of lines like `14. Subs. by...` and Schedule entry `14.`.
    Calling all of those Article 14 is how a knowledge graph becomes soup with a
    law degree. Keep only likely real constitutional Articles.
    """
    if not row["article"]:
        return False
    page = int(row["page_start"])
    title = (row["article_title"] or "").strip().lower()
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


def build(args: argparse.Namespace) -> None:
    con = connect(args.fts)
    ensure_schema(con)

    for concept, aliases in CONCEPTS.items():
        node(con, f"concept:{concept}", "concept", concept.replace("_", " "), aliases=aliases)

    docs = con.execute("SELECT * FROM documents").fetchall()
    article_to_concepts: dict[str, set[str]] = defaultdict(set)
    article_to_passages: dict[str, list[str]] = defaultdict(list)

    for row in docs:
        meta = json.loads(row["metadata_json"])
        doc_id = row["id"]
        text = row["text"]
        level = row["level"]

        node(con, f"passage:{doc_id}", "passage", f"{level} {doc_id}", **meta)

        part = row["part"]
        if part:
            part_id = f"part:{part}"
            node(con, part_id, "part", f"Part {part}", title=row["part_title"])
            edge(con, f"passage:{doc_id}", part_id, "belongs_to", 0.7)

        schedule = row["schedule"]
        if schedule:
            sched_id = f"schedule:{schedule.lower().replace(' ', '_')}"
            node(con, sched_id, "schedule", schedule)
            edge(con, f"passage:{doc_id}", sched_id, "belongs_to", 0.7)

        article = row["article"]
        article_id = None
        if article and is_canonical_article_row(row):
            article_id = f"article:{article}"
            node(con, article_id, "article", f"Article {article}", title=row["article_title"], page_start=row["page_start"], page_end=row["page_end"])
            edge(con, f"passage:{doc_id}", article_id, "belongs_to", 1.0)
            article_to_passages[article_id].append(doc_id)
            if part:
                edge(con, article_id, f"part:{part}", "belongs_to", 1.0)

        concepts = matched_concepts(text + " " + (row["article_title"] or "") + " " + (row["part_title"] or ""))
        for concept in concepts:
            concept_id = f"concept:{concept}"
            evidence = " ".join(text.split())[:280]
            edge(con, f"passage:{doc_id}", concept_id, "mentions", 0.8, evidence=evidence)
            if article_id:
                article_to_concepts[article_id].add(concept)
                edge(con, article_id, concept_id, "mentions", 1.0, evidence=evidence)

    # Article-article relatedness by shared concepts.
    articles = list(article_to_concepts)
    for i, a in enumerate(articles):
        for b in articles[i + 1 :]:
            shared = article_to_concepts[a] & article_to_concepts[b]
            if shared:
                weight = min(1.0, 0.2 + len(shared) * 0.15)
                edge(con, a, b, "related_to", weight, shared_concepts=sorted(shared))
                edge(con, b, a, "related_to", weight, shared_concepts=sorted(shared))

    con.commit()
    counts = {
        "nodes": con.execute("SELECT count(*) FROM kg_nodes").fetchone()[0],
        "edges": con.execute("SELECT count(*) FROM kg_edges").fetchone()[0],
        "articles": con.execute("SELECT count(*) FROM kg_nodes WHERE type='article'").fetchone()[0],
        "concepts": con.execute("SELECT count(*) FROM kg_nodes WHERE type='concept'").fetchone()[0],
    }
    print(json.dumps(counts, indent=2))


def query(args: argparse.Namespace) -> None:
    con = connect(args.fts)
    q = args.query.lower()
    concepts = [c for c, aliases in CONCEPTS.items() if c.replace("_", " ") in q or any(a.lower() in q for a in aliases)]
    article_nums = re.findall(r"\b(?:article\s*)?(\d+[A-Z]?)\b", args.query, flags=re.I)
    starts = [f"concept:{c}" for c in concepts] + [f"article:{a}" for a in article_nums]
    if not starts:
        tokens = [t.lower() for t in WORD_RE.findall(args.query) if len(t) > 2]
        rows = con.execute(
            "SELECT id,label,type FROM kg_nodes WHERE lower(label) LIKE ? LIMIT ?",
            (f"%{' '.join(tokens[:2]) if tokens else q}%", args.limit),
        ).fetchall()
        starts = [r["id"] for r in rows]

    seen = set()
    for start in starts:
        if start in seen:
            continue
        seen.add(start)
        row = con.execute("SELECT * FROM kg_nodes WHERE id=?", (start,)).fetchone()
        if not row:
            continue
        print(f"\nNODE {row['id']} [{row['type']}] {row['label']}")
        edges = con.execute(
            """
            SELECT e.*, n.label AS dst_label, n.type AS dst_type
            FROM kg_edges e JOIN kg_nodes n ON n.id=e.dst
            WHERE e.src=?
            ORDER BY e.weight DESC
            LIMIT ?
            """,
            (start, args.limit),
        ).fetchall()
        for e in edges:
            print(f"  -{e['type']}({e['weight']:.2f})-> {e['dst']} [{e['dst_type']}] {e['dst_label']}")


def export_graphml(args: argparse.Namespace) -> None:
    con = connect(args.fts)
    g = nx.MultiDiGraph()
    for row in con.execute("SELECT * FROM kg_nodes"):
        g.add_node(row["id"], type=row["type"], label=row["label"])
    for row in con.execute("SELECT * FROM kg_edges"):
        g.add_edge(row["src"], row["dst"], type=row["type"], weight=row["weight"])
    nx.write_graphml(g, args.output)
    print(f"exported {g.number_of_nodes()} nodes / {g.number_of_edges()} edges to {args.output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Constitution knowledge graph")
    parser.add_argument("--fts", type=Path, default=Path("./data/sqlite/constitution_godtier_ollama_fts.sqlite3"))
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.set_defaults(func=build)
    q = sub.add_parser("query")
    q.add_argument("query")
    q.add_argument("--limit", type=int, default=12)
    q.set_defaults(func=query)
    e = sub.add_parser("export-graphml")
    e.add_argument("output", type=Path, default=Path("data/exports/constitution_kg.graphml"), nargs="?")
    e.set_defaults(func=export_graphml)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
