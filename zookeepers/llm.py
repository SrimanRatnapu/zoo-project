"""A thin client for any chat model with an OpenAI-style API (hosted, or local Qwen through vLLM or Ollama).

Set ZK_LLM_URL (ends in /v1 or similar), ZK_LLM_MODEL and, if needed, ZK_LLM_KEY.
Everything in the app works without it, with plainer wording.
"""
from __future__ import annotations

import os
import time

import httpx


class LLM:
    def __init__(self, url: str, model: str, key: str = ""):
        self.url, self.model, self.key = url.rstrip("/"), model, key

    @classmethod
    def from_env(cls) -> "LLM | None":
        url, model = os.getenv("ZK_LLM_URL"), os.getenv("ZK_LLM_MODEL")
        return cls(url, model, os.getenv("ZK_LLM_KEY", "")) if url and model else None

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
        body = {"model": self.model, "messages": messages, "temperature": 0}
        if tools:
            body["tools"] = tools
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        for wait in (1, 4, None):  # hosted models are often busy for a moment
            r = httpx.post(f"{self.url}/chat/completions", json=body, headers=headers, timeout=90)
            if r.status_code not in (429, 500, 502, 503) or wait is None:
                break
            time.sleep(wait)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]
