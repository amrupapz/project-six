from __future__ import annotations

from pathlib import Path

from project_six.models import Document

SUPPORTED_SUFFIXES = {".md", ".txt"}


def load_documents(root: str | Path) -> list[Document]:
    """Read every .md/.txt file under root, sorted by path so runs are reproducible."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"corpus folder not found: {root}")
    docs = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES:
            text = path.read_text(encoding="utf-8")
            docs.append(Document(source=path.relative_to(root).as_posix(), text=text))
    return docs
