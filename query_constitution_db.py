#!/usr/bin/env bash
'''exec' "$(dirname "$0")/.venv/bin/python" "$0" "$@"
' '''
"""Query the Constitution Chroma DB from the terminal."""
import argparse
import os
from pathlib import Path

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions


def main() -> None:
    parser = argparse.ArgumentParser(description="Query local Chroma vector DB")
    parser.add_argument("query", help="Search question/text")
    parser.add_argument("--db", type=Path, default=Path("./data/indexes/constitution_chroma_db"))
    parser.add_argument("--collection", default="constitution_of_india")
    parser.add_argument("--n", type=int, default=5, help="Number of results")
    args = parser.parse_args()

    client = chromadb.PersistentClient(
        path=str(args.db.resolve()),
        settings=Settings(anonymized_telemetry=False),
    )
    collection = client.get_collection(
        name=args.collection,
        embedding_function=embedding_functions.DefaultEmbeddingFunction(),
    )

    results = collection.query(
        query_texts=[args.query],
        n_results=args.n,
        include=["documents", "metadatas", "distances"],
    )

    for i, (doc, meta, distance) in enumerate(
        zip(results["documents"][0], results["metadatas"][0], results["distances"][0]),
        start=1,
    ):
        page = meta.get("page")
        chunk = meta.get("chunk")
        print(f"\n[{i}] page={page} chunk={chunk} distance={distance:.4f}")
        print("-" * 80)
        preview = " ".join(doc.split())[:1000]
        print(preview)


if __name__ == "__main__":
    main()
