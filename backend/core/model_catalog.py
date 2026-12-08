"""Models users may pick in the chat UI, and the billing tier of each model.

Only models in the provider cascade (settings.GROQ_MODELS, OPENROUTER_FREE_MODELS,
GEMINI_MODELS) can be selected, so a client cannot route traffic to an arbitrary
provider-prefixed model on the organisation's keys.
"""
from typing import Dict, List

from backend.core.config import settings

_MODEL_DETAILS: Dict[str, Dict[str, object]] = {
    "groq/qwen/qwen3.8-27b": {
        "name": "Qwen3.8 27B (Groq)",
        "context_window": 32768,
        "description": "Lowest latency; the default for routing and answers",
    },
    "groq/openai/gpt-oss-120b": {
        "name": "GPT-OSS 120B (Groq)",
        "context_window": 131072,
        "description": "Larger open model for harder reasoning",
    },
    "openrouter/nvidia/nemotron-3.5-lightning:free": {
        "name": "Nemotron 3.5 Lightning",
        "context_window": 1048576,
        "description": "OpenRouter free tier, long context",
    },
    "gemini/gemini-3-flash-preview": {
        "name": "Gemini 3 Flash (preview)",
        "context_window": 1048576,
        "description": "Google AI Studio fallback",
    },
}

_PROVIDER_LABELS = {"groq": "Groq", "openrouter": "OpenRouter", "gemini": "Gemini"}


def cascade_models() -> List[str]:
    """Every model the provider cascade is allowed to call, in priority order."""
    return [*settings.GROQ_MODELS, *settings.OPENROUTER_FREE_MODELS, *settings.GEMINI_MODELS]


def is_free_tier_model(model: str) -> bool:
    """True when calls to this model are not billed to the organisation."""
    provider = model.split("/", 1)[0] if "/" in model else ""
    if provider == "openrouter":
        return model.endswith(":free")
    if provider == "groq":
        return settings.GROQ_FREE_TIER
    if provider == "gemini":
        return settings.GEMINI_FREE_TIER
    return False


def selectable_models() -> List[Dict[str, object]]:
    """Models shown in the UI picker: cascade models that have display details."""
    allowed = set(cascade_models())
    items: List[Dict[str, object]] = []
    for model_id, details in _MODEL_DETAILS.items():
        if model_id not in allowed:
            continue
        provider = model_id.split("/", 1)[0]
        free = is_free_tier_model(model_id)
        items.append(
            {
                "id": model_id,
                "name": details["name"],
                "provider": _PROVIDER_LABELS.get(provider, provider),
                "context_window": details["context_window"],
                "is_free": free,
                "badge": ":free" if free else "paid",
                "description": details["description"],
            }
        )
    return items


def is_selectable_model(model_id: str) -> bool:
    return any(item["id"] == model_id for item in selectable_models())
