"""The Law: hybrid Indian-law RAG (local Ollama embeddings + NVIDIA NIM chat).

Package layout
--------------
- ``the_law.super``   Main 4-in-1 CLI (Constitution + BNS + BNSS + BSA).
- ``the_law.main``     One-mode dispatcher / interactive assistant entry.
- ``the_law.ask``      Ask-the-Constitution RAG helper (used by ``main`` / ``chat``).
- ``the_law.chat``     Interactive terminal chat CLI.
- ``the_law.godtier``  Constitution + BNS hybrid retrieval build/query.
- ``the_law.nim``      Shared hybrid backend (NVIDIA NIM chat + local Ollama embeddings).
- ``the_law.legacy``   Older Constitution-era standalone tooling.

Console entry point: ``the-law`` (see pyproject.toml).
"""
from pathlib import Path

__version__ = "0.1.0"

# Repository root: one level above this package directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"