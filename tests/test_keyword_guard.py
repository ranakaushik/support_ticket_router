import pytest

from app.config import DEFAULT_ESCALATION_KEYWORDS
from app.services.keyword_guard import KeywordGuard


@pytest.mark.parametrize("keyword", DEFAULT_ESCALATION_KEYWORDS)
def test_each_default_keyword_triggers(keyword_guard: KeywordGuard, keyword: str) -> None:
    assert keyword_guard.is_triggered(f"Please note: {keyword} incoming.")


@pytest.mark.parametrize(
    "text",
    [
        "My LAWYER will be in touch",
        "I am filing a Chargeback",
        "This is a gdpr   request for my data",
        "Formal legal\nnotice attached",
        "I've spoken to my lawyers",
        "Two chargebacks already",
    ],
)
def test_matching_is_case_and_whitespace_insensitive(
    keyword_guard: KeywordGuard, text: str
) -> None:
    assert keyword_guard.is_triggered(text)


@pytest.mark.parametrize(
    "text",
    [
        "How do I reset my password?",
        "Is your product GDPR compliant?",  # "GDPR" alone is not "GDPR request"
        "The legal team approved the noticeboard feature",
        "flawyerish",  # whole words only
    ],
)
def test_does_not_trigger_on_unrelated_text(keyword_guard: KeywordGuard, text: str) -> None:
    assert not keyword_guard.is_triggered(text)


def test_find_matches_returns_unique_normalised_phrases(keyword_guard: KeywordGuard) -> None:
    matches = keyword_guard.find_matches("Lawyer here", "my LAWYER and a Legal  Notice")
    assert matches == ["lawyer", "legal notice"]


def test_empty_keyword_list_never_triggers() -> None:
    assert not KeywordGuard(["", "  "]).is_triggered("lawyer chargeback")
