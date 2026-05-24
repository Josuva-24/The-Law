#!/usr/bin/env bash
'''exec' "$(dirname "$0")/.venv/bin/python" "$0" "$@"
' '''
"""Ingest a PDF into a persistent Chroma vector database."""
import argparse
import hashlib
import os
import re
from pathlib import Path
from typing import Iterable

# Keep Chroma from phoning home like a needy little goblin.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

from pypdf import PdfReader
from tqdm import tqdm
import chromadb
from chromadb.config import Settings
from chromadb.utils import embedding_functions


def clean_text(text: str) -> str:
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 200) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)

        # Prefer ending chunks at paragraph/sentence boundaries when possible.
        if end < n:
            window = text[start:end]
            split_at = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("; "))
            if split_at > chunk_size * 0.55:
                end = start + split_at + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= n:
            break
        start = max(0, end - overlap)

    return chunks


def stable_id(pdf_path: Path, page_num: int, chunk_idx: int, text: str) -> str:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]
    return f"{pdf_path.stem}:p{page_num}:c{chunk_idx}:{digest}"


def batched(items: list, size: int) -> Iterable[list]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def main() -> None:
    parser = argparse.ArgumentParser(description="PDF -> Chroma vector DB")
    parser.add_argument("pdf", type=Path, help="Path to PDF")
    parser.add_argument("--db", type=Path, default=Path("./data/indexes/constitution_chroma_db"), help="Persistent Chroma DB directory")
    parser.add_argument("--collection", default="constitution_of_india", help="Chroma collection name")
    parser.add_argument("--chunk-size", type=int, default=1200)
    parser.add_argument("--overlap", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    pdf_path = args.pdf.resolve()
    db_path = args.db.resolve()
    if not pdf_path.exists():
        raise SystemExit(f"PDF not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    total_pages = len(reader.pages)

    docs: list[str] = []
    ids: list[str] = []
    metas: list[dict] = []

    for page_idx, page in enumerate(tqdm(reader.pages, desc="Extracting PDF pages"), start=1):
        text = clean_text(page.extract_text() or "")
        if not text:
            continue
        for chunk_idx, chunk in enumerate(chunk_text(text, args.chunk_size, args.overlap), start=1):
            ids.append(stable_id(pdf_path, page_idx, chunk_idx, chunk))
            docs.append(chunk)
            metas.append({
                "source": str(pdf_path),
                "pdf_name": pdf_path.name,
                "page": page_idx,
                "chunk": chunk_idx,
                "total_pages": total_pages,
            })

    if not docs:
        raise SystemExit("No text extracted. This PDF may be scanned/image-only; run OCR first.")

    db_path.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(
        path=str(db_path),
        settings=Settings(anonymized_telemetry=False),
    )
    embedding_fn = embedding_functions.DefaultEmbeddingFunction()
    collection = client.get_or_create_collection(
        name=args.collection,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )

    # Re-ingestion should be deterministic, not duplicate garbage.
    existing = collection.get(ids=ids, include=[])
    existing_ids = set(existing.get("ids", []))
    new_indexes = [i for i, id_ in enumerate(ids) if id_ not in existing_ids]

    for batch_indexes in tqdm(list(batched(new_indexes, args.batch_size)), desc="Embedding + inserting chunks"):
        collection.add(
            ids=[ids[i] for i in batch_indexes],
            documents=[docs[i] for i in batch_indexes],
            metadatas=[metas[i] for i in batch_indexes],
        )

    print("DONE")
    print(f"PDF: {pdf_path}")
    print(f"DB: {db_path}")
    print(f"Collection: {args.collection}")
    print(f"Pages: {total_pages}")
    print(f"Chunks extracted: {len(docs)}")
    print(f"Chunks inserted: {len(new_indexes)}")
    print(f"Collection count: {collection.count()}")


if __name__ == "__main__":
    main()
