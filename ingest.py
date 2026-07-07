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
import shutil
from pathlib import Path

import rag_utils as ru

MANIFEST_PATH = ru.DB_DIR / "manifest.json"


def load_manifest():
    if MANIFEST_PATH.exists():
        return json.loads(MANIFEST_PATH.read_text())
    return {}


def save_manifest(manifest):
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))


def label_for(rel_name):
    """Turn a notes-relative PDF path into a filesystem-safe label used to
    name its extracted-images subfolder, so files with the same filename in
    different subfolders don't collide."""
    stem = rel_name[:-4] if rel_name.lower().endswith(".pdf") else rel_name
    return stem.replace("/", "__").replace("\\", "__")


def clear_images_for(rel_name):
    image_dir = ru.IMAGES_DIR / label_for(rel_name)
    if image_dir.exists():
        shutil.rmtree(image_dir)


def remove_deleted_files(collection, manifest, current_files):
    """Drop chunks, extracted images, and manifest entries for any PDF that
    was previously indexed but no longer exists in notes/."""
    removed = set(manifest.keys()) - current_files
    for rel_name in sorted(removed):
        print(f"Removing (file deleted): {rel_name}")
        collection.delete(where={"source": rel_name})
        clear_images_for(rel_name)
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

        # Clear any old chunks/images for this file before re-adding (handles edits)
        collection.delete(where={"source": rel_name})
        clear_images_for(rel_name)

        pages = ru.extract_pdf_pages(pdf_path, label=label_for(rel_name))
        total_chunks = 0
        total_images = 0
        total_captions = 0
        ocr_pages = 0

        for page_num, page_text, image_paths, used_ocr in pages:
            if used_ocr:
                ocr_pages += 1
            total_images += len(image_paths)
            all_page_images = "|".join(image_paths)
            chunk_idx = 0

            # 1. Index the page's text (native or OCR'd)
            for chunk in ru.chunk_text(page_text):
                embedding = ru.embed(chunk)
                doc_id = hashlib.md5(
                    f"{rel_name}:{page_num}:{chunk_idx}".encode()
                ).hexdigest()
                collection.add(
                    ids=[doc_id],
                    embeddings=[embedding],
                    documents=[chunk],
                    metadatas=[{
                        "source": rel_name,
                        "page": page_num,
                        "chunk": chunk_idx,
                        "images": all_page_images,
                        "kind": "text",
                    }],
                )
                total_chunks += 1
                chunk_idx += 1

            # 2. Caption each image with a local vision model and index the
            #    description too, so diagrams/charts become searchable and
            #    explainable, not just "an image exists here".
            if ru.ENABLE_IMAGE_CAPTIONS:
                for img_path in image_paths:
                    caption = ru.caption_image(img_path)
                    if not caption:
                        continue

                    Path(img_path).with_suffix(".txt").write_text(caption)
                    caption_text = (
                        f"[Image on page {page_num} of {rel_name}]: {caption}"
                    )
                    embedding = ru.embed(caption_text)
                    doc_id = hashlib.md5(
                        f"{rel_name}:{page_num}:{chunk_idx}".encode()
                    ).hexdigest()
                    collection.add(
                        ids=[doc_id],
                        embeddings=[embedding],
                        documents=[caption_text],
                        metadatas=[{
                            "source": rel_name,
                            "page": page_num,
                            "chunk": chunk_idx,
                            "images": img_path,
                            "kind": "image_caption",
                        }],
                    )
                    total_chunks += 1
                    total_captions += 1
                    chunk_idx += 1

            # 3. Fallback: if this page contributed nothing at all (no text,
            #    captions disabled or failed), still index a bare placeholder
            #    so its image(s) can be found by filename/page.
            if chunk_idx == 0 and image_paths:
                placeholder = (
                    f"[Page {page_num} of {rel_name}: image or diagram, "
                    "no caption available]"
                )
                embedding = ru.embed(placeholder)
                doc_id = hashlib.md5(
                    f"{rel_name}:{page_num}:{chunk_idx}".encode()
                ).hexdigest()
                collection.add(
                    ids=[doc_id],
                    embeddings=[embedding],
                    documents=[placeholder],
                    metadatas=[{
                        "source": rel_name,
                        "page": page_num,
                        "chunk": chunk_idx,
                        "images": all_page_images,
                        "kind": "placeholder",
                    }],
                )
                total_chunks += 1

        if total_chunks == 0:
            print("  -> no extractable text found, even with OCR")
        else:
            summary = f"  -> {total_chunks} chunks indexed"
            extras = []
            if ocr_pages:
                extras.append(f"{ocr_pages} page(s) via OCR")
            if total_images:
                extras.append(f"{total_images} image(s) extracted")
            if total_captions:
                extras.append(f"{total_captions} image(s) captioned")
            if extras:
                summary += " (" + ", ".join(extras) + ")"
            print(summary)

        manifest[rel_name] = mtime

    save_manifest(manifest)
    print("\nDone. Run `python chat.py` to ask questions about your notes.")


if __name__ == "__main__":
    main()