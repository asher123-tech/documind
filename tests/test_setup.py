"""Stage 1 smoke tests verifying project layout and secret hygiene."""

from pathlib import Path


ROOT_DIR = Path(__file__).resolve().parent.parent


def test_required_project_files_exist() -> None:
    """Verify core repository skeleton files and directories are present."""
    expected_paths = [
        ROOT_DIR / "requirements.txt",
        ROOT_DIR / ".gitignore",
        ROOT_DIR / ".env.example",
        ROOT_DIR / "README.md",
        ROOT_DIR / "src" / "__init__.py",
        ROOT_DIR / "src" / "config.py",
        ROOT_DIR / "src" / "ingestion" / "__init__.py",
        ROOT_DIR / "src" / "retrieval" / "__init__.py",
        ROOT_DIR / "src" / "generation" / "__init__.py",
        ROOT_DIR / "src" / "api" / "__init__.py",
        ROOT_DIR / "ui" / "__init__.py",
        ROOT_DIR / "eval" / "__init__.py",
        ROOT_DIR / "data" / ".gitkeep",
    ]
    for path in expected_paths:
        assert path.exists(), f"Missing expected project path: {path}"


def test_gitignore_covers_secrets_and_caches() -> None:
    """Ensure .env, caches, data files, and vector DB directories are ignored."""
    gitignore_text = (ROOT_DIR / ".gitignore").read_text(encoding="utf-8")
    required_entries = [".env", "__pycache__/", "chroma_db/", "data/*"]
    for entry in required_entries:
        assert entry in gitignore_text, f"{entry} must be listed in .gitignore"


def test_env_example_has_placeholder_only() -> None:
    """Ensure .env.example defines GEMINI_API_KEY without a real secret."""
    env_example = (ROOT_DIR / ".env.example").read_text(encoding="utf-8")
    assert "GEMINI_API_KEY=your_gemini_api_key_here" in env_example


def test_settings_defaults() -> None:
    """Ensure Settings loads defaults cleanly without requiring .env."""
    from src.config import Settings

    cfg = Settings(_env_file=None)
    assert cfg.chunk_size == 800
    assert cfg.chunk_overlap == 150
    assert cfg.top_k == 5

