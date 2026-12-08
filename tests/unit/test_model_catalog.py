import pytest
from pydantic import ValidationError

from backend.core import model_catalog
from backend.core.config import settings
from backend.routers.chat import ChatMessageRequest, RegenerateRequest


def test_selectable_models_are_all_in_cascade():
    cascade = set(model_catalog.cascade_models())
    items = model_catalog.selectable_models()
    assert items, "picker must offer at least one model"
    assert all(item["id"] in cascade for item in items)


def test_chat_request_rejects_unknown_model():
    with pytest.raises(ValidationError):
        ChatMessageRequest(message="hi", selected_model="openrouter/anthropic/claude-opus-4")
    with pytest.raises(ValidationError):
        RegenerateRequest(message_id="00000000-0000-0000-0000-000000000001", selected_model="gpt-4o")


def test_chat_request_accepts_catalog_model_and_empty():
    model_id = model_catalog.selectable_models()[0]["id"]
    assert ChatMessageRequest(message="hi", selected_model=model_id).selected_model == model_id
    assert ChatMessageRequest(message="hi", selected_model="").selected_model is None


def test_free_tier_is_decided_per_model(monkeypatch):
    assert model_catalog.is_free_tier_model("openrouter/x/y:free") is True
    assert model_catalog.is_free_tier_model("openrouter/x/y") is False
    monkeypatch.setattr(settings, "GROQ_FREE_TIER", False)
    assert model_catalog.is_free_tier_model("groq/qwen/qwen3.8-27b") is False
    assert model_catalog.is_free_tier_model("unknown-model") is False
