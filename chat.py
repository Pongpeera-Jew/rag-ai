"""
Interactive Q&A over your notes, answered only from what's actually in them.

Usage:
    python chat.py

Then just type questions. Special commands:
    /study <topic>   generate and save a Markdown study guide on a topic
    /exit            quit
"""

import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import ollama

import rag_utils as ru

# Set to False if you don't want images auto-opened in your OS's default
# viewer (paths are always printed either way).
AUTO_OPEN_IMAGES = True

TOP_K = 5
STUDY_TOP_K = 15

SYSTEM_PROMPT = (
    "You are a helpful study assistant. Answer the user's question using ONLY "
    "the excerpts from their notes provided below as context. Some excerpts "
    "are descriptions of diagrams, charts, or graphs from the notes -- treat "
    "these as you would any other fact, and feel free to explain the "
    "relationships, correlations, or trends they describe. If the answer "
    "isn't contained in the excerpts, say you couldn't find it in their notes "
    "rather than guessing or using outside knowledge. When you use a fact "
    "from an excerpt, cite it inline like (source.pdf, p.3)."
)

STUDY_PROMPT_TEMPLATE = """Using ONLY the excerpts below from the user's notes, write a structured Markdown study guide about "{topic}". Include, in this order:

1. A short overview (2-4 sentences)
2. Key concepts as headed sections with clear explanations
3. A "Key Terms" section with short definitions
4. A "Flashcards" section with at least 8 question/answer pairs
5. A "Sources" section listing the files and pages used

If the excerpts don't cover the topic well, say so plainly rather than making things up.

Excerpts:
{context}
"""


def retrieve(query, k):
    query_embedding = ru.embed(query)
    collection = ru.get_collection()
    results = collection.query(query_embeddings=[query_embedding], n_results=k)
    docs = results["documents"][0] if results["documents"] else []
    metas = results["metadatas"][0] if results["metadatas"] else []
    return docs, metas


def format_context(docs, metas):
    parts = []
    for doc, meta in zip(docs, metas):
        parts.append(f"[{meta['source']}, p.{meta['page']}]\n{doc}")
    return "\n\n---\n\n".join(parts)


def collect_images(metas):
    """Pull out image paths attached to the retrieved chunks, de-duplicated
    and in order of first appearance."""
    seen = set()
    paths = []
    for meta in metas:
        for p in meta.get("images", "").split("|"):
            if p and p not in seen:
                seen.add(p)
                paths.append(p)
    return paths


def show_images(paths):
    """Print relevant image paths and try to open them in the OS's default
    viewer. Opening is best-effort -- if it fails, the printed path still
    lets the person open it manually."""
    if not paths:
        return

    print("\nRelevant image(s):")
    for p in paths:
        print(f"  {p}")
        caption_path = Path(p).with_suffix(".txt")
        if caption_path.exists():
            caption = caption_path.read_text().strip()
            preview = caption if len(caption) <= 220 else caption[:220] + "..."
            print(f"    {preview}")

    if not AUTO_OPEN_IMAGES:
        return

    for p in paths:
        try:
            if sys.platform == "darwin":
                subprocess.Popen(["open", p])
            elif sys.platform.startswith("win"):
                import os
                os.startfile(p)  # noqa: no cross-platform equivalent
            else:
                subprocess.Popen(
                    ["xdg-open", p],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
        except Exception:
            pass  # non-fatal -- the printed path above is the fallback


def stream_chat(messages):
    full = ""
    for chunk in ollama.chat(model=ru.CHAT_MODEL, messages=messages, stream=True):
        piece = chunk["message"]["content"]
        print(piece, end="", flush=True)
        full += piece
    print()
    return full


def ask(question):
    docs, metas = retrieve(question, TOP_K)
    if not docs:
        print("Your notes index is empty. Run `python ingest.py` first.")
        return

    context = format_context(docs, metas)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": f"Notes excerpts:\n\n{context}\n\nQuestion: {question}",
        },
    ]

    print("\nAssistant: ", end="", flush=True)
    stream_chat(messages)

    sources = sorted({f"{m['source']} (p.{m['page']})" for m in metas})
    print("Sources: " + ", ".join(sources))

    show_images(collect_images(metas))


def make_study_guide(topic):
    docs, metas = retrieve(topic, STUDY_TOP_K)
    if not docs:
        print("Your notes index is empty. Run `python ingest.py` first.")
        return

    context = format_context(docs, metas)
    prompt = STUDY_PROMPT_TEMPLATE.format(topic=topic, context=context)
    messages = [{"role": "user", "content": prompt}]

    print(f"\nGenerating study guide on '{topic}'...\n")
    full = stream_chat(messages)

    ru.STUDY_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-") or "study-guide"
    filename = ru.STUDY_DIR / f"{slug}-{datetime.now().strftime('%Y%m%d-%H%M%S')}.md"
    filename.write_text(full)
    print(f"\nSaved to {filename}")

    show_images(collect_images(metas))


def main():
    print("Ask questions about your notes.")
    print("Type /study <topic> for a study guide, /exit to quit.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        if not question:
            continue
        if question in ("/exit", "/quit"):
            break
        if question.startswith("/study"):
            topic = question[len("/study"):].strip()
            if not topic:
                print("Usage: /study <topic>")
                continue
            make_study_guide(topic)
            continue

        ask(question)


if __name__ == "__main__":
    main()