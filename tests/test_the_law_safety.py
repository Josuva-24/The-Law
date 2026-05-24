import sqlite3

import pytest

import the_law


def test_sqlite_count_validates_table_identifier(tmp_path):
    db = tmp_path / "sample.sqlite3"
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE documents(id INTEGER)")
        con.execute("INSERT INTO documents VALUES (1)")

    assert the_law.sqlite_count(db, "documents") == 1
    with pytest.raises(ValueError):
        the_law.sqlite_count(db, 'documents"; DROP TABLE documents; --')


def test_best_command_passes_super_args(monkeypatch):
    captured = {}

    def fake_cmd_super(args):
        captured["super_args"] = args.super_args

    monkeypatch.setattr(the_law, "cmd_super", fake_cmd_super)
    the_law.cmd_best(type("Args", (), {"question": ["super", "status"]})())
    assert captured["super_args"] == ["status"]
