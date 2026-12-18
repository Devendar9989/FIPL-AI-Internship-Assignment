"""Optional LLM client adapter (disabled by default when LLM_PROVIDER=none)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import httpx

from solution.config import Settings

PROVIDER_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gemini-2.0-flash": (0.10, 0.40),
    "gemini-2.5-flash": (0.15, 0.60),
    "llama-3.1-8b-instant": (0.05, 0.08),
}


@dataclass
class LLMResult:
    text: str
    input_tokens: int
    output_tokens: int
    cost_usd: float
    model: str


def _estimate_cost(model: str, in_tok: int, out_tok: int, provider: str) -> float:
    if provider in {"none", "ollama"}:
        return 0.0
    m_low = model.lower()
    for key, (in_rate, out_rate) in PROVIDER_PRICING_PER_1M.items():
        if key in m_low:
            return round((in_tok * in_rate + out_tok * out_rate) / 1_000_000.0, 6)
    return 0.0


class OptionalLLMClient:
    """Calls configured OpenAI-compatible, Gemini, Groq, or Ollama endpoint when enabled."""

    def __init__(self, settings: Settings) -> None:
        self.provider = settings.llm_provider
        self.model = settings.llm_model
        self.api_key = settings.llm_api_key
        self.base_url = settings.llm_base_url
        self.ollama_host = settings.ollama_host

    @property
    def enabled(self) -> bool:
        if self.provider == "none" or not self.model:
            return False
        if self.provider == "ollama":
            return True
        return bool(self.api_key)

    def summarize_grounded_solution(
        self,
        ticket_text: str,
        evidence_snippets: list[str],
        missing_info: list[str],
        requires_technical_team: bool,
    ) -> LLMResult | None:
        """Optionally refine public response wording strictly from retrieved KB snippets."""
        if not self.enabled or not evidence_snippets:
            return None

        system_prompt = (
            "You are an ERP support assistant. Summarize ONLY the provided verified knowledge-base facts "
            "into 1-2 concise sentences for the public solution summary. Never invent steps, settings, "
            "or citation IDs. Never include internal database locks, hotfix IDs, or worker service names."
        )
        user_prompt = json.dumps(
            {
                "ticket": ticket_text[:600],
                "missing_information": missing_info,
                "requires_technical_team": requires_technical_team,
                "verified_kb_facts": evidence_snippets[:3],
            },
            ensure_ascii=False,
        )

        try:
            if self.provider == "ollama":
                url = f"{self.ollama_host.rstrip('/')}/api/chat"
                resp = httpx.post(
                    url,
                    json={
                        "model": self.model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "stream": False,
                        "options": {"temperature": 0.0},
                    },
                    timeout=10.0,
                )
                resp.raise_for_status()
                data = resp.json()
                text = str(data.get("message", {}).get("content", "")).strip()
                in_tok = int(data.get("prompt_eval_count", 0))
                out_tok = int(data.get("eval_count", 0))
                return LLMResult(text=text, input_tokens=in_tok, output_tokens=out_tok, cost_usd=0.0, model=f"ollama/{self.model}")

            if self.provider in {"openai", "groq"}:
                default_base = "https://api.groq.com/openai/v1" if self.provider == "groq" else "https://api.openai.com/v1"
                base = (self.base_url or default_base).rstrip("/")
                resp = httpx.post(
                    f"{base}/chat/completions",
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json={
                        "model": self.model,
                        "temperature": 0.0,
                        "max_tokens": 180,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                    },
                    timeout=10.0,
                )
                resp.raise_for_status()
                data = resp.json()
                text = str(data["choices"][0]["message"]["content"]).strip()
                usage = data.get("usage", {})
                in_tok = int(usage.get("prompt_tokens", 0))
                out_tok = int(usage.get("completion_tokens", 0))
                cost = _estimate_cost(self.model, in_tok, out_tok, self.provider)
                return LLMResult(
                    text=text,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cost_usd=cost,
                    model=f"{self.provider}/{self.model}",
                )

            if self.provider == "gemini":
                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{self.model}:generateContent?key={self.api_key}"
                )
                resp = httpx.post(
                    url,
                    json={
                        "contents": [{"parts": [{"text": f"{system_prompt}\n\n{user_prompt}"}]}],
                        "generationConfig": {"temperature": 0.0, "maxOutputTokens": 180},
                    },
                    timeout=10.0,
                )
                resp.raise_for_status()
                data = resp.json()
                text = str(data["candidates"][0]["content"]["parts"][0]["text"]).strip()
                meta = data.get("usageMetadata", {})
                in_tok = int(meta.get("promptTokenCount", 0))
                out_tok = int(meta.get("candidatesTokenCount", 0))
                cost = _estimate_cost(self.model, in_tok, out_tok, self.provider)
                return LLMResult(
                    text=text,
                    input_tokens=in_tok,
                    output_tokens=out_tok,
                    cost_usd=cost,
                    model=f"gemini/{self.model}",
                )
        except Exception:
            return None

        return None
