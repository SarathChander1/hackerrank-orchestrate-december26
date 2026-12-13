
from __future__ import annotations

import json
import mimetypes
import os
import re
import time

from pathlib import Path
from typing import Any, Sequence

from google import genai
from google.genai import types


class GeminiClient:
    """
    Reusable Gemini client for creative inspection.

    Supports:
    - Text prompts
    - One or multiple image inputs
    - JSON responses
    - Retry handling for temporary API failures
    - Token usage reporting
    """

    def __init__(
        self,
        model: str | None = None,
        max_retries: int = 3,
        temperature: float = 0.2,
    ) -> None:

        api_key = os.getenv("GEMINI_API_KEY")

        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured. "
                "Set it in your environment before running."
            )

        self.model = (
            model
            or os.getenv("GEMINI_MODEL")
            or "gemini-3.5-flash-lite"
        )

        self.max_retries = max(1, max_retries)
        self.temperature = temperature

        self.client = genai.Client(api_key=api_key)

    @staticmethod
    def _load_image(image_path: str | Path) -> types.Part:
        """Load a local image and convert it into a Gemini input part."""

        path = Path(image_path)

        if not path.exists():
            raise FileNotFoundError(
                f"Image file not found: {path.resolve()}"
            )

        if not path.is_file():
            raise ValueError(f"Not a file: {path}")

        mime_type, _ = mimetypes.guess_type(path.name)

        supported_types = {
            "image/jpeg",
            "image/png",
            "image/webp",
            "image/heic",
            "image/heif",
        }

        if mime_type not in supported_types:
            raise ValueError(
                f"Unsupported image format: {path.suffix}"
            )

        return types.Part.from_bytes(
            data=path.read_bytes(),
            mime_type=mime_type,
        )

    @staticmethod
    def _parse_json(response_text: str) -> dict[str, Any]:
        """Parse and validate a JSON object returned by Gemini."""

        if not response_text or not response_text.strip():
            raise ValueError("Gemini returned an empty response.")

        cleaned = response_text.strip()

        # Remove Markdown code fences if the model includes them.
        cleaned = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            cleaned,
            flags=re.IGNORECASE,
        ).strip()

        try:
            result = json.loads(cleaned)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Gemini returned invalid JSON: {exc}"
            ) from exc

        if not isinstance(result, dict):
            raise ValueError(
                "Expected a JSON object from Gemini, "
                f"received {type(result).__name__}."
            )

        return result

    @staticmethod
    def _get_usage(response: Any) -> dict[str, int]:
        """Extract token usage when the API provides it."""

        usage = getattr(response, "usage_metadata", None)

        if usage is None:
            return {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
            }

        return {
            "input_tokens": getattr(
                usage, "prompt_token_count", 0
            ) or 0,
            "output_tokens": getattr(
                usage, "candidates_token_count", 0
            ) or 0,
            "total_tokens": getattr(
                usage, "total_token_count", 0
            ) or 0,
        }

    def generate_json(
        self,
        prompt: str,
        image_paths: Sequence[str | Path] | None = None,
        max_output_tokens: int = 2048,
    ) -> dict[str, Any]:
        """
        Generate a JSON object from Gemini.

        Args:
            prompt: Instructions for the model.
            image_paths: Optional local image paths.
            max_output_tokens: Maximum generated output tokens.

        Returns:
            {
                "data": {...},
                "model": "...",
                "usage": {...}
            }
        """

        if not prompt or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        contents: list[Any] = [prompt]

        for image_path in image_paths or []:
            contents.append(self._load_image(image_path))

        config = types.GenerateContentConfig(
            temperature=self.temperature,
            max_output_tokens=max_output_tokens,
            response_mime_type="application/json",
        )

        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.models.generate_content(
                    model=self.model,
                    contents=contents,
                    config=config,
                )

                response_text = response.text

                return {
                    "data": self._parse_json(response_text),
                    "model": self.model,
                    "usage": self._get_usage(response),
                }

            except Exception as exc:
                status_code = (
                    getattr(exc, "code", None)
                    or getattr(exc, "status_code", None)
                )

                retryable = status_code in {
                    429, 500, 502, 503, 504
                }

                if not retryable or attempt >= self.max_retries:
                    raise

                delay = min(2 ** (attempt - 1), 8)

                print(
                    f"Gemini temporary error: {exc}. "
                    f"Retrying in {delay}s "
                    f"({attempt}/{self.max_retries})..."
                )

                time.sleep(delay)

        raise RuntimeError("Gemini request failed.")
