"""Deterministic keyword guard that forces escalation on legal/compliance language."""

import re
from collections.abc import Iterable


class KeywordGuard:
    """Case-insensitive, whole-word phrase matcher.

    Multi-word phrases tolerate arbitrary whitespace ("legal   notice") and simple
    plurals are matched ("lawyers", "chargebacks").
    """

    def __init__(self, keywords: Iterable[str]) -> None:
        cleaned = [k.strip() for k in keywords if k and k.strip()]
        self._keywords: tuple[str, ...] = tuple(cleaned)
        self._pattern: re.Pattern[str] | None = None
        if cleaned:
            alternatives = (r"\s+".join(map(re.escape, k.split())) for k in cleaned)
            self._pattern = re.compile(
                r"\b(?:" + "|".join(alternatives) + r")(?:s|es)?\b", re.IGNORECASE
            )

    @property
    def keywords(self) -> tuple[str, ...]:
        return self._keywords

    def find_matches(self, *texts: str) -> list[str]:
        """Return unique matched phrases (normalised to lower case), in order of appearance."""
        if self._pattern is None:
            return []
        seen: dict[str, None] = {}
        for text in texts:
            for match in self._pattern.finditer(text or ""):
                seen.setdefault(" ".join(match.group(0).lower().split()), None)
        return list(seen)

    def is_triggered(self, *texts: str) -> bool:
        return bool(self.find_matches(*texts))
