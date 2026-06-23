"""OpenRouter chat (tool-calling) and vision client over the OpenAI SDK."""

from __future__ import annotations

import base64
from pathlib import Path
from typing import Any

from src.config import Config, load_config


class LLMClient:
    def __init__(self, config: Config | None = None) -> None:
        from openai import OpenAI

        from src.observability import maybe_wrap_openai

        self.config = config or load_config()
        if not self.config.has_api_key:
            raise RuntimeError(
                "Missing OpenRouter API key. Set 'openrouter_api_key' in config.json."
            )
        self._client = maybe_wrap_openai(
            OpenAI(
                base_url=self.config.base_url,
                api_key=self.config.openrouter_api_key,
            )
        )

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict] | None = None,
        temperature: float = 0.0,
        model: str | None = None,
    ) -> Any:
        """Chat completion with optional tool-calling. Returns the message object."""
        try:
            resp = self._client.chat.completions.create(
                model=model or self.config.chat_model,
                messages=messages,
                tools=tools,
                temperature=temperature,
            )
            return resp.choices[0].message
        except Exception as exc:
            raise RuntimeError(f"LLM chat failed: {exc}") from exc

    def ask_image(
        self,
        prompt: str,
        image_path: str | Path,
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> str:
        """Ask the vision model about a rendered page/figure image."""
        path = Path(image_path)
        if not path.exists():
            raise FileNotFoundError(f"Image not found: {path}")
        data_url = "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()
        try:
            resp = self._client.chat.completions.create(
                model=self.config.vision_model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    }
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return resp.choices[0].message.content or ""
        except Exception as exc:
            raise RuntimeError(f"LLM vision failed: {exc}") from exc
