"""
Shared utilities for the local notes-RAG tool.

Everything here runs locally: PDF text extraction, chunking, embeddings via
Ollama, and a persistent Chroma vector store on disk.
"""

import os
from pathlib import Path

import chromadb
import ollama

BASE_DIR = Path(__file__).parent
NOTES_DIR = BASE_DIR / "notes"
DB_DIR = BASE_DIR / "chroma_db"
STUDY_DIR = BASE_DIR / "study_guides"

# Override these with environment variables if you use different models,
# e.g.  OLLAMA_CHAT_MODEL=mistral python chat.py
EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.environ.get("OLLAMA_CHAT_MODEL", "llama3")


def extract_pdf_pages(path):
    """Return a list of (page_number, text) tuples for a PDF file."""
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append((i, text))
    return pages


def chunk_text(text, chunk_size=1200, overlap=200):
    """Split text into overlapping chunks, breaking on paragraph/sentence
    boundaries where possible so chunks don't cut off mid-thought."""
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + chunk_size, length)

        if end < length:
            boundary = text.rfind("\n", start, end)
            if boundary == -1 or boundary <= start + chunk_size * 0.5:
                boundary = text.rfind(". ", start, end)
            if boundary != -1 and boundary > start + chunk_size * 0.5:
                end = boundary + 1

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= length:
            break
        start = max(end - overlap, start + 1)

    return chunks


def get_collection(name="notes"):
    """Get (or create) the persistent Chroma collection on disk."""
    client = chromadb.PersistentClient(path=str(DB_DIR))
    return client.get_or_create_collection(name=name)


def embed(text, model=None):
    """Embed a piece of text using a local Ollama embedding model."""
    model = model or EMBED_MODEL
    resp = ollama.embeddings(model=model, prompt=text)
    return resp["embedding"]