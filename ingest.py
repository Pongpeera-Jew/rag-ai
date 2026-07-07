"""
Scan notes/ for PDFs, extract + chunk their text, embed each chunk with a
local Ollama model, and store it in a persistent local Chroma database.

Re-running this script only re-processes PDFs that are new or have changed
(tracked by a manifest.json file next to the database), so it's safe to run
again whenever you add or update notes.

Usage:
    python ingest.py
"""

import hashlib
import json

import rag_utils as ru

MANIFEST_PATH = ru.DB_DIR / "manifest.json"


def load_manifest():
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text())
    return {}


def save_manifest(manifest):
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))


def remove_deleted_files(collection, manifest, current_files):
    """Drop chunks (and manifest entries) for any PDF that was previously
    indexed but no longer exists in notes/."""
    removed = set(manifest.keys()) - current_files
    for rel_name in sorted(removed):
        print(f"Removing (file deleted): {rel_name}")
        collection.delete(where={"source": rel_name})
        del manifest[rel_name]
    return manifest


def main():
    ru.NOTES_DIR.mkdir(exist_ok=True)
    pdf_files = sorted(ru.NOTES_DIR.rglob("*.pdf"))
    current_files = {str(p.relative_to(ru.NOTES_DIR)) for p in pdf_files}

    collection = ru.get_collection()
    manifest = load_manifest()
    manifest = remove_deleted_files(collection, manifest, current_files)

    if not pdf_files:
        save_manifest(manifest)
        print(f"No PDFs found in {ru.NOTES_DIR}/. Add your notes there and re-run.")
        return

    for pdf_path in pdf_files:
        rel_name = str(pdf_path.relative_to(ru.NOTES_DIR))
        mtime = pdf_path.stat().st_mtime

        if manifest.get(rel_name) == mtime:
            print(f"Skipping unchanged: {rel_name}")
            continue

        print(f"Processing: {rel_name}")

        # Clear any old chunks for this file before re-adding (handles edits)
        collection.delete(where={"source": rel_name})

        pages = ru.extract_pdf_pages(pdf_path)
        total_chunks = 0

        for page_num, page_text in pages:
            chunks = ru.chunk_text(page_text)
            for idx, chunk in enumerate(chunks):
                embedding = ru.embed(chunk)
                doc_id = hashlib.md5(
                    f"{rel_name}:{page_num}:{idx}".encode()
                ).hexdigest()
                collection.add(
                    ids=[doc_id],
                    embeddings=[embedding],
                    documents=[chunk],
                    metadatas=[{"source": rel_name, "page": page_num, "chunk": idx}],
                )
                total_chunks += 1

        if total_chunks == 0:
            print("  -> no extractable text found (likely a scanned/image PDF)")
        else:
            print(f"  -> {total_chunks} chunks indexed")

        manifest[rel_name] = mtime

    save_manifest(manifest)
    print("\nDone. Run `python chat.py` to ask questions about your notes.")


if __name__ == "__main__":
    main()