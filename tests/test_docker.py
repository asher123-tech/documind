"""Tests validating Stage 7 Docker configuration files."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_dockerfile_uses_python_311_and_exposes_ports() -> None:
    """Dockerfile should use Python 3.11-slim, install requirements, and expose 8000/8501."""
    dockerfile = (ROOT_DIR / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.11-slim" in dockerfile
    assert "requirements.txt" in dockerfile
    assert "EXPOSE 8000 8501" in dockerfile


def test_docker_compose_wires_api_and_ui_services() -> None:
    """docker-compose.yml should define api & ui with internal API_URL and healthcheck."""
    compose = (ROOT_DIR / "docker-compose.yml").read_text(encoding="utf-8")
    assert "src.api.app:app" in compose
    assert "streamlit run ui/app.py" in compose
    assert "API_URL=http://api:8000" in compose
    assert "service_healthy" in compose
    assert "hf_cache:" in compose


def test_dockerignore_excludes_secrets_and_local_artifacts() -> None:
    """Ensure .dockerignore skips .env, .venv, and local vector DB / PDFs."""
    dockerignore = (ROOT_DIR / ".dockerignore").read_text(encoding="utf-8")
    for entry in [".env", ".venv/", "chroma_db/", "__pycache__/"]:
        assert entry in dockerignore
