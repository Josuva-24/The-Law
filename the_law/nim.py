#!/usr/bin/env python3
"""Hybrid LLM chat backend for The Law.

Routing strategy (the "hybrid" model):
  - Embeddings stay local on Ollama (nomic-embed-text). Untouched here.
  - Chat generation goes to NVIDIA NIM by default (OpenAI-compatible
    https://integrate.api.nvidia.com/v1).
  - If --chat-model names a local Ollama model (a bare name with tags like
    "llama3.1:8b", i.e. no org "/" prefix), it routes to local Ollama instead.

So you can point --chat-model at a local Ollama model later, or use the NVIDIA
cloud model now, without touching embeddings or rebuilding the Chroma index.
"""
import json
import os
import re
from pathlib import Path

import requests

# Project root so the local .env (git-ignored) is always found, no matter cwd.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"

DEFAULT_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_NVIDIA_MODEL = "nvidia/llama-3.1-nemotron-nano-8b-v1"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"

NVIDIA_API_KEY_ENV = "NVIDIA_NIM_API_KEY"
NVIDIA_BASE_URL_ENV = "NVIDIA_NIM_BASE_URL"
NVIDIA_MODEL_ENV = "NVIDIA_CHAT_MODEL"


def _load_env() -> None:
    """Populate env from the local .env file (no new dependency)."""
    if os.environ.get(NVIDIA_API_KEY_ENV):
        return
    if not ENV_FILE.exists():
        return
    try:
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    except OSError:
        pass


_load_env()


def nim_api_key() -> str:
    return (os.environ.get(NVIDIA_API_KEY_ENV) or "").strip()


def nim_base_url() -> str:
    return (os.environ.get(NVIDIA_BASE_URL_ENV) or DEFAULT_NVIDIA_BASE_URL).rstrip("/")


def default_nvidia_model() -> str:
    return os.environ.get(NVIDIA_MODEL_ENV) or DEFAULT_NVIDIA_MODEL


def is_nvidia_model(model: str) -> bool:
    """Hybrid routing rule: org-prefixed names (containing '/') go to NVIDIA.

    Ollama model names look like "llama3.1:8b" (tag after ':'), while NVIDIA
    NIM hosted models carry an org prefix like "meta/llama-3.1-8b-instruct".
    """
    return bool(re.search(r"/", model or ""))


def _nvidia_headers() -> dict:
    key = nim_api_key()
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def check_nvidia(url: str | None = None, timeout: int = 10) -> tuple[bool, str]:
    """Ping the NVIDIA NIM models catalog to report readiness."""
    try:
        r = requests.get(f"{(url or nim_base_url()).rstrip('/')}/models", headers=_nvidia_headers(), timeout=timeout)
        r.raise_for_status()
        models = r.json().get("data", [])
        names = [m.get("id", "") for m in models][:8]
        return True, ", ".join(names) or "NIM reachable"
    except Exception as exc:
        return False, str(exc)


def nvidia_chat(
    messages: list[dict],
    model: str | None = None,
    temperature: float = 0.1,
    max_tokens: int = 1500,
    timeout: int = 240,
) -> str:
    """Non-streaming chat completion against NVIDIA NIM."""
    url = f"{nim_base_url()}/chat/completions"
    payload = {
        "model": model or default_nvidia_model(),
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    resp = requests.post(url, headers=_nvidia_headers(), json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    return data["choices"][0]["message"]["content"].strip()


def nvidia_chat_stream(
    model: str,
    messages: list[dict],
    temperature: float = 0.1,
    max_tokens: int = 1500,
    on_token=None,
    timeout: int = 240,
) -> str:
    """Streaming full answer assembly against NVIDIA NIM (OpenAI SSE)."""
    url = f"{nim_base_url()}/chat/completions"
    payload = {
        "model": model or default_nvidia_model(),
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
    }
    resp = requests.post(url, headers=_nvidia_headers(), json=payload, stream=True, timeout=timeout)
    resp.raise_for_status()
    chunks: list[str] = []
    for raw in resp.iter_lines():
        if not raw:
            continue
        line = raw.decode("utf-8")
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            event = json.loads(data)
        except ValueError:
            continue
        delta = event.get("choices", [{}])[0].get("delta", {}) or {}
        token = delta.get("content", "")
        if token:
            if on_token:
                on_token(token)
            chunks.append(token)
    return "".join(chunks).strip()


def ollama_chat(messages: list[dict], model: str, url: str = DEFAULT_OLLAMA_URL, num_ctx: int = 8192) -> str:
    """Non-streaming chat against local Ollama /api/chat."""
    resp = requests.post(
        f"{url.rstrip('/')}/api/chat",
        json={"model": model, "messages": messages, "stream": False, "options": {"temperature": 0.1, "num_ctx": num_ctx}},
        timeout=240,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()


def ollama_chat_stream(messages: list[dict], model: str, url: str, temperature: float, num_ctx: int, on_token=None) -> str:
    """Streaming chat against local Ollama /api/chat."""
    resp = requests.post(
        f"{url.rstrip('/')}/api/chat",
        json={"model": model, "messages": messages, "stream": True, "options": {"temperature": temperature, "num_ctx": num_ctx}},
        stream=True,
        timeout=240,
    )
    resp.raise_for_status()
    chunks: list[str] = []
    for raw in resp.iter_lines():
        if not raw:
            continue
        data = json.loads(raw.decode("utf-8"))
        token = data.get("message", {}).get("content", "")
        if token:
            if on_token:
                on_token(token)
            chunks.append(token)
        if data.get("done"):
            break
    return "".join(chunks).strip()


def backend_name(model: str) -> str:
    return "nvidia" if is_nvidia_model(model) else "ollama"


def chat(
    model: str,
    prompt: str,
    system: str | None = None,
    ollama_url: str = DEFAULT_OLLAMA_URL,
    temperature: float = 0.1,
    max_tokens: int = 1500,
    num_ctx: int = 8192,
    timeout: int = 240,
) -> str:
    """Top-level router: generate a single-turn answer on NVIDIA or local Ollama.

    The `prompt` is sent as a single user message. An optional `system` persona
    is honoured by the non-remote provider.
    """
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    if is_nvidia_model(model):
        return nvidia_chat(messages, model=model, temperature=temperature, max_tokens=max_tokens, timeout=timeout)
    return ollama_chat(messages, model=model, url=ollama_url, num_ctx=num_ctx)