"""Load the FAQ documents and split them into chunks."""

import re
from dataclasses import dataclass
from pathlib import Path

DOC_ID = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str


def load_documents(docs_dir):
    """One Document per .md file. The doc id is the file name without .md; the title is
    the first '# ' heading."""
    docs = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        doc_id = path.stem
        if not DOC_ID.match(doc_id):
            raise ValueError(f"{path.name}: doc ids must be lowercase words joined by '-'")
        lines = path.read_text(encoding="utf-8").splitlines()
        if not lines or not lines[0].startswith("# "):
            raise ValueError(f"{path.name}: the first line must be a '# ' title")
        body = "\n".join(lines[1:]).strip()
        docs.append(Document(doc_id, lines[0][2:].strip(), body))
    if not docs:
        raise ValueError(f"no .md documents in {docs_dir}")
    return docs


def chunk_text(text, size, overlap):
    """Split text into windows of `size` words; each window repeats the last `overlap`
    words of the previous one. Whitespace, including paragraph breaks, becomes one space."""
    if size < 1:
        raise ValueError("chunk size must be at least 1 word")
    if not 0 <= overlap < size:
        raise ValueError("overlap must be at least 0 and smaller than the chunk size")
    words = text.split()
    if not words:
        return []
    chunks, step = [], size - overlap
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def chunk_documents(docs, size, overlap):
    chunks = []
    for doc in docs:
        for i, text in enumerate(chunk_text(doc.text, size, overlap)):
            chunks.append(Chunk(f"{doc.doc_id}#{i}", doc.doc_id, doc.title, text))
    return chunks
