"""
Shared utilities for the local notes-RAG tool.

Everything here runs locally: PDF text extraction, chunking, embeddings via
Ollama, and a persistent Chroma vector store on disk.
"""

import io
import os
from pathlib import Path
import fitz  # PyMuPDF
from PIL import Image
import chromadb
import ollama

BASE_DIR = Path(__file__).parent
NOTES_DIR = BASE_DIR / "notes"
DB_DIR = BASE_DIR / "chroma_db"
STUDY_DIR = BASE_DIR / "study_guides"
IMAGES_DIR = BASE_DIR / "extracted_images"

# Override these with environment variables if you use different models,
# e.g.  OLLAMA_CHAT_MODEL=mistral python chat.py
EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.environ.get("OLLAMA_CHAT_MODEL", "llama3")
VISION_MODEL = os.environ.get("OLLAMA_VISION_MODEL", "moondream")

# Set ENABLE_IMAGE_CAPTIONS=0 to skip vision captioning (faster ingest, but
# the assistant won't understand what's actually drawn in diagrams/charts).
ENABLE_IMAGE_CAPTIONS = os.environ.get("ENABLE_IMAGE_CAPTIONS", "1") != "0"

# If a page has less real text than this, treat it as a scanned/image page
# and fall back to OCR.
OCR_TEXT_THRESHOLD = 20
OCR_DPI = 300

# Skip small/decorative embedded images (icons, bullets, logos) below this
# size in pixels (width or height).
MIN_IMAGE_DIM = 100

# On Windows, Tesseract often isn't on PATH -- point at it directly if needed:
#   set TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
_TESSERACT_CMD = os.environ.get("TESSERACT_CMD")
if _TESSERACT_CMD:
    import pytesseract

    pytesseract.pytesseract.tesseract_cmd = _TESSERACT_CMD


def ocr_page(page, dpi=OCR_DPI):
    """Render a page to an image and run local Tesseract OCR on it."""
    import pytesseract
    from PIL import Image

    pix = page.get_pixmap(dpi=dpi)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    return pytesseract.image_to_string(img).strip()

def extract_page_images(doc, page, stem, page_num):
    """Save embedded images safely by forcing clean RGB PNG conversion 
    to prevent file corruption and decoder crashes in Ollama.
    """
    saved = []
    for idx, img_info in enumerate(page.get_images(full=True)):
        xref = img_info[0]
        
        try:
            base = doc.extract_image(xref)
        except Exception:
            continue

        width, height = base.get("width", 0), base.get("height", 0)
        if width < MIN_IMAGE_DIM or height < MIN_IMAGE_DIM:
            continue

        out_dir = IMAGES_DIR / stem
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"page{page_num}_img{idx}.png"

        # Strategy A: Try layout screenshot bounding box
        rects = page.get_image_rects(xref)
        if rects:
            try:
                pix = page.get_pixmap(clip=rects[0], dpi=150)
                pix.save(str(out_path))
                saved.append(str(out_path))
                continue 
            except Exception:
                pass 

        # Strategy B: Fallback (Convert any raw layout/CMYK/JPEG strictly into a real PNG)
        try:
            img_data = base["image"]
            pil_img = Image.open(io.BytesIO(img_data))
            
            # Always create a solid white background canvas
            canvas = Image.new("RGB", pil_img.size, (255, 255, 255))
            
            # Clean up transparency layers safely
            if pil_img.mode in ("RGBA", "LA"):
                mask = pil_img.split()[-1]
            elif pil_img.mode == "P" and "transparency" in pil_img.info:
                pil_img = pil_img.convert("RGBA")
                mask = pil_img.split()[-1]
            else:
                mask = None
                if pil_img.mode != "RGB":
                    pil_img = pil_img.convert("RGB")
            
            # Paste the image on the white canvas and save as a genuine PNG
            canvas.paste(pil_img, mask=mask)
            canvas.save(out_path, "PNG") 
                
            saved.append(str(out_path))
        except Exception as e:
            print(f"    (All extraction strategies failed for xref {xref}: {e})")
            
    return saved

CAPTION_PROMPT = (
    "You are helping build a study aid from a student's notes. Describe this "
    "image in detail for someone who cannot see it. If it is a diagram, "
    "chart, graph, or Venn diagram, explain: what type of visual it is, what "
    "each axis/circle/label/segment represents, and the relationships, "
    "overlaps, correlations, or trends it shows -- be explicit about how "
    "things relate to each other, not just what's present. If it's a plain "
    "photo or decorative image, say so briefly instead. Reference any "
    "visible text or labels directly."
)


def caption_image(image_path, model=None):
    """Ask a local Ollama vision model to describe an image -- this is what
    lets the assistant later explain the relationships/correlations in a
    diagram or chart, rather than just knowing an image exists on that page."""
    model = model or VISION_MODEL
    try:
        resp = ollama.chat(
            model=model,
            messages=[{
                "role": "user",
                "content": CAPTION_PROMPT,
                "images": [str(image_path)],
            }],
        )
        return resp["message"]["content"].strip()
    except Exception as e:
        print(f"    (vision captioning failed for {Path(image_path).name}: {e})")
        return ""


def extract_pdf_pages(path, label=None):
    """Return a list of (page_number, text, image_paths, used_ocr) tuples
    for a PDF.

    Text is extracted natively where possible. Pages with little or no
    extractable text (typically scanned pages) fall back to OCR. Embedded
    images above a minimum size are saved to disk and their paths returned
    so they can be surfaced later when relevant.

    `label` controls the subfolder name under extracted_images/ -- pass the
    notes-relative path (sanitized) so files with the same name in different
    subfolders don't collide. Defaults to the bare filename stem.
    """

    doc = fitz.open(str(path))
    stem = label if label is not None else Path(path).stem
    pages = []

    for i in range(len(doc)):
        page = doc[i]
        page_num = i + 1

        text = page.get_text().strip()
        used_ocr = False
        if len(text) < OCR_TEXT_THRESHOLD:
            ocr_text = ocr_page(page)
            if ocr_text:
                text = ocr_text
                used_ocr = True

        image_paths = extract_page_images(doc, page, stem, page_num)

        pages.append((page_num, text, image_paths, used_ocr))

    doc.close()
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