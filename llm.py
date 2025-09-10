import os
from typing import Any, Dict, List

import asyncio

try:
    # Prefer the official OpenAI Python SDK v1+
    from openai import AsyncOpenAI as _AsyncOpenAI
except Exception:  # pragma: no cover
    _AsyncOpenAI = None  # type: ignore


class AsyncLLM:
    def __init__(self, model: str = "gpt-4o-mini"):
        # Allow overriding via env
        self.model = os.getenv("OPENAI_MODEL", model)
        try:
            self.temperature = float(os.getenv("OPENAI_TEMPERATURE", "0.2"))
        except ValueError:
            self.temperature = 0.2
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not set in environment")
        if _AsyncOpenAI is None:
            raise RuntimeError("openai SDK v1+ not available. Install 'openai>=1.0.0'.")
        self.client = _AsyncOpenAI(api_key=api_key)

    async def chat(self, system: str, user: str) -> str:
        resp = await self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=self.temperature,
        )
        return resp.choices[0].message.content or ""


