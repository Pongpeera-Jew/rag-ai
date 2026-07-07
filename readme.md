# Notes RAG

Ask questions about your own PDF notes, answered by a local Ollama model —
nothing leaves your machine. It also generates Markdown study guides on any
topic, pulled straight from your notes.

## How it works

1. `ingest.py` reads every PDF in `notes/`, splits it into overlapping chunks,
   embeds each chunk with a local Ollama embedding model, and stores the
   result in a local Chroma vector database (`chroma_db/`).
2. `chat.py` embeds your question, finds the most relevant chunks from your
   notes, and asks a local Ollama chat model to answer using *only* that
   context — with the source file and page cited.

## Setup

**1. Pull the models you'll need** (one embedding model, one chat model):

```bash
ollama pull nomic-embed-text
ollama pull llama3.1
```

You can use any chat model you already have — see "Using different models"
below.

**2. Install Python dependencies** (a virtual environment is recommended):

```bash
python3 -m venv venv
source venv/bin/activate   # on Windows: venv\Scripts\activate
pip install -r requirements.txt
```

**3. Add your notes**

Create a `notes/` folder next to these scripts and drop your PDFs in
(subfolders are fine too):

```
notes-rag/
├── notes/
│   ├── biology-ch4.pdf
│   └── history/
│       └── ww2-notes.pdf
├── ingest.py
├── chat.py
└── rag_utils.py
```

**4. Build the index**

```bash
python ingest.py
```

Re-run this any time you add or edit PDFs — it only re-processes files that
are new or changed.

**5. Ask questions**

```bash
python chat.py
```

```
You: What caused the Calvin cycle to slow down in low light?
Assistant: ...answer grounded in your notes, with citations...
Sources: biology-ch4.pdf (p.2), biology-ch4.pdf (p.3)

You: /study photosynthesis
Generating study guide on 'photosynthesis'...
...
Saved to study_guides/photosynthesis-20260706-153447.md
```

Type `/exit` to quit.

## Using different models

Override the defaults with environment variables:

```bash
OLLAMA_CHAT_MODEL=mistral OLLAMA_EMBED_MODEL=mxbai-embed-large python chat.py
```

Run `ollama list` to see what you already have installed.

## Notes on limitations

- Scanned/image-only PDFs won't extract text (no OCR here) — ingest.py will
  flag any PDF where it found nothing to index.
- Answers are only as good as what's actually in your notes; if the model
  can't find something in the retrieved excerpts, it's instructed to say so
  rather than guess.
- `TOP_K` (how many chunks are retrieved per question) and chunk size/overlap
  are adjustable constants at the top of `chat.py` and in `rag_utils.py` if
  you want to tune retrieval quality.