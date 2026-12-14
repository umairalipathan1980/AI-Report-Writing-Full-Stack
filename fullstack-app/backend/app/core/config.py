import os
from typing import Any, Dict, Literal, Optional


DEFAULT_WRITER_MODEL = os.getenv("WRITER_MODEL", "gpt-6.1-terra")
DEFAULT_REVIEWER_MODEL = os.getenv("REVIEWER_MODEL", os.getenv("REVIEW_MODEL", "gpt-6.2-sol"))
DEFAULT_REVISER_MODEL = os.getenv("REVISER_MODEL", "gpt-6.1-terra")


# Levels accepted by every selectable model. Sent to the API as "reasoning_effort".
ReasoningLevel = Literal["low", "medium", "high", "xhigh"]
DEFAULT_REASONING_LEVEL: ReasoningLevel = "medium"

# Reasoning tokens count towards this cap, so a low value can leave the answer
# truncated or empty at higher reasoning levels.
MAX_COMPLETION_TOKENS = 32000


def build_api_config(
    use_azure: bool,
    writer_model: Optional[str] = None,
    reviewer_model: Optional[str] = None,
    reviser_model: Optional[str] = None,
    reasoning_level: Optional[ReasoningLevel] = None,
) -> Dict[str, Any]:
    """Build the API config. 'model' is the writer; 'review_model' and
    'revision_model' are used by the verification and revision agents.
    'reasoning_effort' applies to all of them."""
    writer_model = writer_model or DEFAULT_WRITER_MODEL
    reviewer_model = reviewer_model or DEFAULT_REVIEWER_MODEL
    reviser_model = reviser_model or DEFAULT_REVISER_MODEL
    reasoning_level = reasoning_level or DEFAULT_REASONING_LEVEL

    # Model names are passed through as is; Azure deployments must use the same names.

    if use_azure:
        return {
            "use_azure": True,
            "api_key": os.getenv("AZURE_API_KEY"),
            "azure_endpoint": os.getenv("AZURE_ENDPOINT"),
            "azure_audio_endpoint": os.getenv("AZURE_ENDPOINT"),
            "api_version": os.getenv("AZURE_API_VERSION", "2025-03-01-preview"),
            "model": writer_model,
            "review_model": reviewer_model,
            "revision_model": reviser_model,
            "transcription_model": "gpt-4o-transcribe",
            "reasoning_effort": reasoning_level,
            "verbosity": "low",
            "max_completion_tokens": MAX_COMPLETION_TOKENS,
        }

    return {
        "use_azure": False,
        "api_key": os.getenv("OPENAI_API_KEY"),
        "model": writer_model,
        "review_model": reviewer_model,
        "revision_model": reviser_model,
        "transcription_model": "gpt-4o-transcribe",
        "reasoning_effort": reasoning_level,
        "verbosity": "low",
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
    }


def validate_api_keys(api_config: Dict[str, Any]) -> None:
    if api_config.get("use_azure"):
        if not api_config.get("api_key"):
            raise ValueError("AZURE_API_KEY not found in environment variables.")
        if not api_config.get("azure_endpoint"):
            raise ValueError("AZURE_ENDPOINT not found in environment variables.")
    else:
        if not api_config.get("api_key"):
            raise ValueError("OPENAI_API_KEY not found in environment variables.")
