import logging
import os
import time
from typing import Literal, Optional

from google import genai
from google.genai import types
from pydantic import BaseModel

from evaluation.config import eval_settings


logger = logging.getLogger(__name__)


class GeminiJudgeError(Exception):
    """Raised when the Gemini judge call fails."""


class _JudgeFactAssessmentSchema(BaseModel):
    fact_id: str
    status: Literal[
        "supported",
        "partially_supported",
        "missing",
        "contradicted",
        "not_applicable",
    ]
    context_available: bool
    context_grounded: Optional[bool] = None
    answer_evidence: Optional[str] = None
    context_evidence: Optional[str] = None
    explanation: Optional[str] = None


class _JudgeUnsupportedClaimSchema(BaseModel):
    claim: str
    severity: Literal["critical", "high", "medium", "low"]
    claim_type: Literal[
        "factually_incorrect",
        "context_unsupported",
        "contradictory",
        "invented",
    ]
    explanation: str


class _JudgeResponseSchema(BaseModel):
    fact_assessments: list[_JudgeFactAssessmentSchema]
    unsupported_claims: list[_JudgeUnsupportedClaimSchema]
    answer_claims: list[str]


class GeminiJudgeClient:
    """Structured-output LLM judge backed by Google GenAI SDK."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
    ):
        resolved_key = (
            api_key
            or eval_settings.GEMINI_API_KEY
            or os.getenv("GEMINI_API_KEY")
        )
        if not resolved_key:
            raise GeminiJudgeError(
                "Missing Gemini API key. Set EVAL_GEMINI_API_KEY in "
                "app/.env or evaluation/.env.eval (or GEMINI_API_KEY in env)."
            )

        self.model = model or eval_settings.GEMINI_MODEL
        self.client = genai.Client(api_key=resolved_key)

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> str:
        start = time.perf_counter()
        resolved_temp = (
            temperature if temperature is not None else eval_settings.TEMPERATURE
        )
        resolved_tokens = (
            max_output_tokens
            if max_output_tokens is not None
            else eval_settings.MAX_OUTPUT_TOKENS
        )

        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=resolved_temp,
                    max_output_tokens=resolved_tokens,
                    response_mime_type="application/json",
                    response_schema=_JudgeResponseSchema,
                ),
            )

            elapsed = time.perf_counter() - start
            text = (response.text or "").strip()

            logger.info(
                "[GEMINI_JUDGE] model=%s elapsed=%.2fs response_chars=%d",
                self.model,
                elapsed,
                len(text),
            )

            if not text:
                raise GeminiJudgeError("Gemini judge returned an empty response.")

            return text

        except GeminiJudgeError:
            raise
        except Exception as exc:
            logger.exception("Gemini judge request failed")
            raise GeminiJudgeError(f"Gemini judge failed: {exc}") from exc