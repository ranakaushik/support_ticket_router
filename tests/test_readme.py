from pathlib import Path

from app.graph.workflow import generate_mermaid
from scripts.generate_mermaid import extract_block

README = Path(__file__).resolve().parents[1] / "README.md"


def test_readme_mermaid_matches_graph() -> None:
    """Fails if the graph changed but `python -m scripts.generate_mermaid` wasn't re-run."""
    assert extract_block(README.read_text()) == generate_mermaid()
