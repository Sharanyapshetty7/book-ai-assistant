import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text("utf-8")


def test_readme_lists_every_endpoint():
    from app.backend.main import create_app
    from app.backend.services.documents import DocumentService
    import tempfile
    app = create_app(DocumentService(tempfile.mkdtemp()))
    for route in app.openapi()["paths"]:
        assert route in README or route.replace("{document_id}", "{id}") in README, route


def test_readme_has_the_measured_numbers():
    for value in ("0.56", "0.33", "0.67", "0.59", "0.61", "9.9", "111 automated tests", "92%"):
        assert value in README


def test_readme_is_honest_about_limits():
    assert "## Limitations" in README
    assert "image has not been built" in README          # Docker is not verified yet
    assert "not yet re-run" in README                    # RAGAS covers only 2 questions


def test_docs_exist_and_have_no_secrets():
    for name in ("README.md", "docs/DEMO.md", "docs/INTERVIEW_NOTES.md"):
        text = (ROOT / name).read_text("utf-8")
        assert not re.search(r"AIza[0-9A-Za-z_\-]{20,}", text)
    assert README.count("```mermaid") == 2
