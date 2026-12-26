from __future__ import annotations

import logging
import os
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import requests

from agentweather.config import Settings

logger = logging.getLogger(__name__)

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_PRIMARY_MODEL = "openai/gpt-oss-120b"
DEFAULT_FALLBACK_MODEL = "openai/gpt-oss-20b"


@dataclass
class LLMCallResult:
    call_id: str
    agent_name: str
    city: str
    timestamp: str
    model: str
    prompt_chars: int
    prompt_preview: str
    response_text: str
    latency_ms: float
    status: str  # "ok" | "fallback"
    fallback_used: bool
    error_message: str
    total_tokens: int

    def to_log_dict(self) -> dict[str, Any]:
        return {
            "call_id": self.call_id,
            "agent_name": self.agent_name,
            "city": self.city,
            "timestamp": self.timestamp,
            "model": self.model,
            "prompt_chars": self.prompt_chars,
            "prompt_preview": self.prompt_preview[:500],
            "response_preview": self.response_text[:400],
            "latency_ms": round(self.latency_ms, 1),
            "status": self.status,
            "fallback_used": self.fallback_used,
            "error_message": self.error_message[:300],
            "total_tokens": self.total_tokens,
        }


class GroqLLMClient:
    """Resilient Groq chat client with primary -> fallback model failover and deterministic text fallback."""

    def __init__(
        self,
        settings: Settings | None = None,
        api_key: str | None = None,
        model: str | None = None,
        fallback_model: str | None = None,
        timeout_sec: float = 25.0,
    ) -> None:
        env_key = os.getenv("GROQ_API_KEY", "")
        cfg_key = getattr(settings, "groq_api_key", "") if settings is not None else ""
        self.api_key = api_key if api_key is not None else (cfg_key or env_key)

        cfg_primary = getattr(settings, "groq_primary_model", "") if settings is not None else ""
        cfg_fallback = getattr(settings, "groq_fallback_model", "") if settings is not None else ""

        self.model = model or cfg_primary or os.getenv("GROQ_PRIMARY_MODEL", DEFAULT_PRIMARY_MODEL)
        self.fallback_model = (
            fallback_model or cfg_fallback or os.getenv("GROQ_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL)
        )
        self.timeout_sec = timeout_sec

    def _call_model(
        self,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, int]:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": model_id,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if model_id.startswith("openai/gpt-oss"):
            payload["reasoning_effort"] = "low"
            payload["max_completion_tokens"] = max(max_tokens, 750)
        else:
            payload["max_completion_tokens"] = max_tokens

        resp = requests.post(GROQ_CHAT_URL, headers=headers, json=payload, timeout=self.timeout_sec)
        if not resp.ok:
            detail = resp.text[:300].replace("\n", " ")
            raise RuntimeError(f"Groq HTTP {resp.status_code} ({model_id}): {detail}")

        data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"Groq response ({model_id}) contained no choices.")
        content = (choices[0].get("message", {}).get("content") or "").strip()
        if not content:
            raise RuntimeError(f"Groq ({model_id}) returned empty message content.")
        tokens = int(data.get("usage", {}).get("total_tokens", 0))
        return content, tokens

    def _post_completion(
        self, system_prompt: str, user_prompt: str, temperature: float, max_tokens: int
    ) -> tuple[str, int]:
        if not self.api_key:
            raise RuntimeError("GROQ_API_KEY is not configured.")

        candidates = [self.model]
        if self.fallback_model and self.fallback_model != self.model:
            candidates.append(self.fallback_model)

        last_err: Exception | None = None
        for idx, model_id in enumerate(candidates):
            try:
                text, tokens = self._call_model(model_id, system_prompt, user_prompt, temperature, max_tokens)
                self._last_served_model = model_id
                return text, tokens
            except Exception as err:
                last_err = err
                if idx < len(candidates) - 1:
                    logger.warning(
                        "Primary Groq model '%s' failed (%s); trying fallback '%s'.",
                        model_id,
                        err,
                        candidates[idx + 1],
                    )
        assert last_err is not None
        raise last_err

    def invoke_with_fallback(
        self,
        agent_name: str,
        city: str,
        system_prompt: str,
        user_prompt: str,
        fallback_text: str,
        temperature: float = 0.2,
        max_tokens: int = 450,
    ) -> LLMCallResult:
        """Invoke Groq LLM; on any failure/timeout return deterministic fallback and log telemetry."""
        call_id = f"{agent_name}_{city}_{uuid.uuid4().hex[:10]}"
        ts = datetime.now(timezone.utc).isoformat()
        prompt_preview = f"[SYSTEM] {system_prompt} | [USER] {user_prompt}"[:500]
        self._last_served_model = self.model
        t0 = time.perf_counter()

        try:
            text, tokens = self._post_completion(system_prompt, user_prompt, temperature, max_tokens)
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return LLMCallResult(
                call_id=call_id,
                agent_name=agent_name,
                city=city,
                timestamp=ts,
                model=self._last_served_model,
                prompt_chars=len(system_prompt) + len(user_prompt),
                prompt_preview=prompt_preview,
                response_text=text,
                latency_ms=latency_ms,
                status="ok",
                fallback_used=False,
                error_message="",
                total_tokens=tokens,
            )
        except Exception as err:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            logger.warning("%s (%s) LLM call failed; activating deterministic fallback: %s", agent_name, city, err)
            return LLMCallResult(
                call_id=call_id,
                agent_name=agent_name,
                city=city,
                timestamp=ts,
                model=self.model,
                prompt_chars=len(system_prompt) + len(user_prompt),
                prompt_preview=prompt_preview,
                response_text=fallback_text,
                latency_ms=latency_ms,
                status="fallback",
                fallback_used=True,
                error_message=str(err),
                total_tokens=0,
            )