"""Static checks of the deployment files. They do not build the image (needs Docker)."""
import ast
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_IMPORTS = {   # import name -> package listed in requirements.txt
    "langchain_core": "langchain-core", "langgraph": "langgraph",
    "langchain_text_splitters": "langchain-text-splitters",
    "langchain_chroma": "langchain-chroma", "langchain_google_genai": "langchain-google-genai",
    "langchain_huggingface": "langchain-huggingface", "sentence_transformers": "sentence-transformers",
    "chromadb": "chromadb", "streamlit": "streamlit", "pypdf": "pypdf", "dotenv": "python-dotenv",
    "fastapi": "fastapi", "httpx": "httpx", "pydantic": "pydantic",   # pydantic comes with fastapi
}
ALLOWED_TRANSITIVE = {"pydantic"}


def requirement_names(filename):
    names = set()
    for line in (ROOT / filename).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith(("#", "-r")):
            names.add(re.split(r"[=<>\[]", line)[0].lower())
    return names


def top_level_imports(path):
    tree = ast.parse(path.read_text("utf-8"))
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(n.name.split(".")[0] for n in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return found


def test_runtime_code_only_needs_runtime_requirements():
    runtime = requirement_names("requirements.txt")
    for path in (ROOT / "app").rglob("*.py"):
        if "evaluation" in path.parts:
            continue                                  # evaluation is a development tool
        for name in top_level_imports(path):
            if name in sys.stdlib_module_names or name == "app":
                continue
            assert name in RUNTIME_IMPORTS, f"{path.name} imports unlisted package {name}"
            package = RUNTIME_IMPORTS[name]
            assert package in runtime or package in ALLOWED_TRANSITIVE, f"{package} missing"


def test_langchain_community_is_not_used():
    for path in (ROOT / "app").rglob("*.py"):
        assert "langchain_community" not in top_level_imports(path)


def test_dev_tools_stay_out_of_the_image():
    runtime = requirement_names("requirements.txt")
    assert not runtime & {"pytest", "ragas", "reportlab"}
    assert {"pytest", "ragas", "reportlab"} <= requirement_names("requirements-dev.txt")


def test_compose_file_is_sound():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    api, ui = compose["services"]["api"], compose["services"]["ui"]
    assert api["env_file"] == ".env" and "environment" not in api    # no key in the file
    assert "healthcheck" in api and ui["depends_on"]["api"]["condition"] == "service_healthy"
    assert ui["environment"]["API_URL"] == "http://api:8000"
    assert any(v.startswith("chroma_data:/data") for v in api["volumes"])
    assert set(compose["volumes"]) == {"chroma_data", "hf_cache"}
    assert api["image"] == ui["image"]
    assert "GOOGLE_API_KEY" not in (ROOT / "docker-compose.yml").read_text().replace("GOOGLE_API_KEY comes", "")


def test_dockerfile_basics():
    text = (ROOT / "Dockerfile").read_text()
    assert "USER app" in text and "CHROMA_DB_PATH=/data/chroma_db" in text
    assert not re.search(r"COPY\s+.*\.env", text) and "GOOGLE_API_KEY" not in text
    assert "uvicorn" in text and "--host\", \"0.0.0.0" in text


def test_secrets_and_data_are_excluded():
    ignored = (ROOT / ".dockerignore").read_text().split()
    for item in (".env", "chroma_db/", "*.pdf", ".git", ".venv/"):
        assert item in ignored
    assert ".env" in (ROOT / ".gitignore").read_text().split()
    example = (ROOT / ".env.example").read_text()
    assert "GOOGLE_API_KEY=your_key_here" in example
    assert not re.search(r"AIza[0-9A-Za-z_\-]{20,}", example)       # no real key pattern
