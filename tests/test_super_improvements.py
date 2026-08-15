import argparse
import importlib.util
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("law_super_advisor", ROOT / "law_super_advisor.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_detect_target_docs_routes_core_legal_terms():
    assert mod.detect_target_docs("Article 21 right to life") == {"constitution"}
    assert "bnss" in mod.detect_target_docs("anticipatory bail after arrest")
    assert "bsa" in mod.detect_target_docs("digital evidence admissibility")
    assert mod.detect_target_docs("punishment for cattle theft") == {"bns"}
    assert {"bns", "bnss", "bsa"}.issubset(mod.detect_target_docs("murder trial evidence workflow"))


def test_punishment_extract_reads_bns_theft_penalty():
    hits = [{
        "text": "303. Theft.-(1) definition. (2) Whoever commits theft shall be punished with imprisonment of either description for a term which may extend to three years, or with fine, or with both and in case of second or subsequent conviction of any person under this section, he shall be punished with rigorous imprisonment for a term which shall not be less than one year but which may extend to five years and with fine: Provided that in cases of theft where the value of the stolen property is less than five thousand rupees, and a person is convicted for the first time, shall upon return of the value of property or restoration of the stolen property, shall be punished with community service.",
        "meta": {"doc_key": "bns", "doc_title": "BNS", "unit_type": "section", "unit_num": "303", "page_start": 88, "page_end": 89},
    }]
    answer = mod.punishment_extract("punishment for cattle theft", hits)
    assert answer is not None
    assert "three years" in answer
    assert "community service" in answer


def test_confidence_label_uses_hybrid_and_coverage():
    hits = [
        {"sources": "fts+vector", "score": 0.7, "meta": {"doc_key": "bns"}},
        {"sources": "fts+vector", "score": 0.6, "meta": {"doc_key": "bnss"}},
    ]
    verification = {"missing_docs": [], "target_docs": ["bns", "bnss"], "covered_docs": ["bns", "bnss"], "hybrid_hits": 2}
    label, score = mod.confidence_label(hits, verification)
    assert label in {"High", "Medium"}
    assert score > 0.55


def test_cache_roundtrip(tmp_path):
    db = tmp_path / "cache.sqlite3"
    args = argparse.Namespace(cache_db=db, cache_ttl_days=7)
    mod.ensure_learning_db(db)
    assert mod.cache_get(args, "What is murder?") is None
    mod.cache_set(args, "What is murder?", "answer", [{"id": "s1"}], {"confidence": "High"})
    cached = mod.cache_get(args, "what is murder")
    assert cached is not None
    assert cached["answer"] == "answer"
    assert cached["meta"]["confidence"] == "High"


def test_kg_build_creates_nodes_and_edges(tmp_path):
    db = tmp_path / "kg.sqlite3"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE documents (id TEXT PRIMARY KEY, text TEXT NOT NULL, doc_key TEXT NOT NULL, doc_title TEXT NOT NULL, level TEXT NOT NULL, unit_type TEXT NOT NULL, unit_num TEXT, unit_title TEXT, page_start INTEGER, page_end INTEGER, metadata_json TEXT NOT NULL)")
    con.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?,?,?,?,?)", (
        "p1", "Murder evidence bail confession", "bns", "BNS", "passage", "section", "101", "Murder", 1, 2, "{}"
    ))
    con.commit(); con.close()
    counts = mod.build_kg_tables(db, limit=100)
    assert counts["nodes"] > 0
    assert counts["edges"] > 0
    html = mod.render_kg_html(db, "murder", limit=20)
    assert "The Law Knowledge Graph" in html
    assert "Murder" in html or "murder" in html


def test_small_talk_bypasses_retrieval():
    reply = mod.small_talk_reply("hello mate")
    assert reply is not None
    assert "Court's open" in reply
    assert "Article 87" not in reply


def test_banner_contains_the_law_ascii():
    assert "THE LAW" in mod.CHAT_BANNER


def test_doctor_helpers_do_not_require_network(monkeypatch):
    class Boom:
        def raise_for_status(self):
            raise RuntimeError("offline")

    monkeypatch.setattr(mod.requests, "get", lambda *args, **kwargs: Boom())
    ok, detail = mod.check_ollama("http://127.0.0.1:11434")
    assert ok is False
    assert "offline" in detail


def test_version_is_public_string():
    assert isinstance(mod.VERSION, str)
    assert mod.VERSION.count(".") >= 1
