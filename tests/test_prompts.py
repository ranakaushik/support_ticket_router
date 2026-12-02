from app.prompts.templates import (
    CLASSIFICATION_PROMPT,
    REPLY_PROMPTS,
    render_escalation_reply,
    render_fallback_reply,
)

VARS = {"ticket_id": "T-9", "subject": "S", "body": "B", "customer_tier": "free"}


def test_classification_prompt_renders() -> None:
    messages = CLASSIFICATION_PROMPT.format_messages(subject="S", body="B")
    assert "needs_human" in messages[0].content
    assert "Subject: S" in messages[1].content


def test_reply_prompts_exist_for_each_routable_category() -> None:
    assert set(REPLY_PROMPTS) == {"billing", "technical", "account"}
    for prompt in REPLY_PROMPTS.values():
        messages = prompt.format_messages(**VARS)
        assert 'id="T-9"' in messages[1].content


def test_escalation_reply_contains_required_text() -> None:
    reply = render_escalation_reply("T-1", "free")
    assert "Your request requires review by a specialist." in reply
    assert "A member of our support team will contact you shortly." in reply
    assert "prioritized" not in reply
    assert "prioritized" in render_escalation_reply("T-1", "enterprise")


def test_fallback_reply_names_team() -> None:
    assert "billing team" in render_fallback_reply("T-1", "free", "billing")
