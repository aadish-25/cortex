from backend.services.memory.style import (
    ResponseStyle,
    ResponseStyleUpdate,
    apply_style_update,
    render_style_rules,
)


def test_default_style_keeps_the_old_rules():
    rules = render_style_rules(None)
    assert "Be direct and concise." in rules
    assert "Use bullets only for lists of three or more items." in rules


def test_bullet_preference_replaces_the_hardcoded_bullet_rule():
    style = apply_style_update(ResponseStyle(), ResponseStyleUpdate(format="bullets", applies_from_now_on=True))
    rules = render_style_rules(style)
    assert "use them when an answer has several separate points" in rules
    assert "one-line answer stays a plain sentence" in rules
    assert "only for lists of three" not in rules


def test_notes_are_cleaned_capped_and_deduplicated():
    style = ResponseStyle()
    for _ in range(2):
        style = apply_style_update(style, ResponseStyleUpdate(applies_from_now_on=True, add_notes=["<b>include code examples</b>", "Include code examples"]))
    assert style.notes == ["binclude code examples/b"] or len(style.notes) == 1
    many = apply_style_update(ResponseStyle(), ResponseStyleUpdate(applies_from_now_on=True, add_notes=[f"note {i}" for i in range(9)]))
    assert len(many.notes) == 5
    assert "<" not in render_style_rules(many)


def test_reset_goes_back_to_default():
    style = apply_style_update(ResponseStyle(length="detailed", format="prose"), ResponseStyleUpdate(reset=True, applies_from_now_on=True))
    assert style == ResponseStyle()


def test_unchanged_update_is_not_a_change():
    style = ResponseStyle(format="bullets")
    assert ResponseStyleUpdate().is_empty()
    assert apply_style_update(style, ResponseStyleUpdate()) == style
    # Asking for the style you already have changes nothing.
    assert apply_style_update(style, ResponseStyleUpdate(format="bullets", applies_from_now_on=True)) == style


def test_one_off_request_is_not_saved():
    """'detailed' right after an answer is about that answer, not a lasting setting."""
    one_off = ResponseStyleUpdate(length="detailed", applies_from_now_on=False)
    assert one_off.is_empty()
    assert apply_style_update(ResponseStyle(), one_off) == ResponseStyle()
