#!/usr/bin/env bash
'''exec' "$(dirname "$0")/.venv/bin/python" "$0" "$@"
' '''
"""Interactive terminal chatbot for the local Constitution Hybrid RAG + KG."""
import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import requests

from ask_constitution import build_context, citation, retrieve
from constitution_metadata import answer_metadata_question

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")


@dataclass
class ChatTurn:
    question: str
    answer: str


class Spinner:
    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def write(self, text: str) -> None:
        if self.enabled:
            print(text, flush=True)


def ollama_chat_stream(model: str, messages: list[dict], url: str, temperature: float, num_ctx: int) -> str:
    resp = requests.post(
        f"{url.rstrip('/')}/api/chat",
        json={
            "model": model,
            "messages": messages,
            "stream": True,
            "options": {"temperature": temperature, "num_ctx": num_ctx},
        },
        stream=True,
        timeout=240,
    )
    resp.raise_for_status()
    chunks: list[str] = []
    for line in resp.iter_lines():
        if not line:
            continue
        data = json.loads(line.decode("utf-8"))
        token = data.get("message", {}).get("content", "")
        if token:
            print(token, end="", flush=True)
            chunks.append(token)
        if data.get("done"):
            break
    print()
    return "".join(chunks).strip()


def format_sources(hits: Sequence[dict]) -> str:
    lines = []
    for i, hit in enumerate(hits, start=1):
        lines.append(f"[{i}] {citation(hit['meta'])} score={hit.get('score', 0):.4f} sources={hit.get('sources')}")
    return "\n".join(lines)


def build_prompt(question: str, context: str, history: Sequence[ChatTurn]) -> str:
    recent = ""
    if history:
        recent_lines = []
        for turn in history[-3:]:
            recent_lines.append(f"User: {turn.question}\nAssistant: {turn.answer[:900]}")
        recent = "\n\nRecent conversation for pronoun/context resolution only:\n" + "\n\n".join(recent_lines)

    return f"""
Question: {question}
{recent}

Use ONLY the retrieved Constitution sources below for factual legal claims. The conversation history is only for understanding follow-up wording; it is not evidence.

Rules:
- Cite every factual claim using source citations like (Article 14, p. 25) or (p. 4).
- If the sources do not contain enough evidence, say: "I don't have enough retrieved evidence to answer that."
- Keep answers clear and useful for legal study.
- If multiple Articles are relevant, list them cleanly.
- Do not invent Article numbers, cases, doctrines, or facts.
- If the user asks for comparison, use bullets or a tiny table.

Retrieved sources:
{context}

Answer:
""".strip()


def make_retrieve_args(args: argparse.Namespace, question: str) -> argparse.Namespace:
    return argparse.Namespace(
        question=question,
        db=args.db,
        fts=args.fts,
        child_collection=args.child_collection,
        embedding=args.embedding,
        ollama_model=args.ollama_model,
        ollama_url=args.ollama_url,
        n=args.n,
        candidates=args.candidates,
    )


def retrieval_question(question: str, history: Sequence[ChatTurn]) -> str:
    """Expand follow-up questions before retrieval.

    The LLM can understand pronouns from chat history, but the retriever is a dumb
    little goblin unless we feed it the previous topic. Keep this short so it
    doesn't pollute retrieval with the whole conversation.
    """
    if not history:
        return question
    return f"Previous question: {history[-1].question}\nCurrent question: {question}"


def answer_once(args: argparse.Namespace, question: str, history: list[ChatTurn]) -> str:
    metadata_answer = answer_metadata_question(question, args.metadata)
    if metadata_answer:
        print(metadata_answer)
        return metadata_answer

    search_text = retrieval_question(question, history)
    hits = retrieve(make_retrieve_args(args, search_text))
    if not hits:
        answer = "I don't have enough retrieved evidence to answer that."
        print(answer)
        return answer

    if args.show_sources:
        print("\nSources:")
        print(format_sources(hits))
        print()

    context = build_context(hits, args.max_context_chars)
    prompt = build_prompt(question, context, history)
    messages = [
        {
            "role": "system",
            "content": "You are a local Constitution of India RAG chatbot. Be accurate, cite sources, and never use outside knowledge as evidence.",
        },
        {"role": "user", "content": prompt},
    ]
    return ollama_chat_stream(args.chat_model, messages, args.ollama_url, args.temperature, args.num_ctx)


def print_banner(args: argparse.Namespace) -> None:
    print("Constitution Hybrid RAG Chatbot")
    print("Local stack: Chroma + SQLite FTS5 + KG + metadata DB + Ollama")
    print(f"Chat model: {args.chat_model} | Embeddings: {args.ollama_model}")
    print("Commands: /help, /sources, /clear, /exit")
    print("Ask like: What does Article 14 say about equality?")
    print("-" * 80)


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive local Constitution RAG chatbot")
    parser.add_argument("--db", type=Path, default=Path("./data/indexes/constitution_godtier_ollama_chroma_db"))
    parser.add_argument("--fts", type=Path, default=Path("./data/sqlite/constitution_godtier_ollama_fts.sqlite3"))
    parser.add_argument("--metadata", type=Path, default=Path("./data/sqlite/constitution_metadata.sqlite3"))
    parser.add_argument("--child-collection", default="constitution_child_passages")
    parser.add_argument("--embedding", choices=["default", "ollama"], default="ollama")
    parser.add_argument("--ollama-model", default="nomic-embed-text")
    parser.add_argument("--chat-model", default="nemotron-3-nano:4b")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--candidates", type=int, default=35)
    parser.add_argument("--max-context-chars", type=int, default=9000)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--show-sources", action="store_true", help="Show retrieved sources before every answer")
    parser.add_argument("--once", help="Ask one question and exit")
    args = parser.parse_args()

    history: list[ChatTurn] = []

    if args.once:
        answer_once(args, args.once, history)
        return

    print_banner(args)
    show_sources = args.show_sources

    while True:
        try:
            question = input("\nYou > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSorted. Exiting.")
            break

        if not question:
            continue

        cmd = question.lower()
        if cmd in {"/exit", "exit", "quit", "/quit", ":q"}:
            print("Sorted. Exiting.")
            break
        if cmd == "/help":
            print("Commands:")
            print("  /sources  toggle source display")
            print("  /clear    clear chat history")
            print("  /exit     quit")
            print("Ask legal-study questions. I retrieve sources every turn, so follow-ups work but evidence still comes from the DB.")
            continue
        if cmd == "/sources":
            show_sources = not show_sources
            args.show_sources = show_sources
            print(f"Sources: {'on' if show_sources else 'off'}")
            continue
        if cmd == "/clear":
            history.clear()
            print("History cleared.")
            continue

        args.show_sources = show_sources
        try:
            answer = answer_once(args, question, history)
            history.append(ChatTurn(question=question, answer=answer))
            if len(history) > 8:
                history[:] = history[-8:]
        except requests.HTTPError as e:
            print(f"Ollama/API error: {e}")
        except Exception as e:
            print(f"Chatbot error: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
