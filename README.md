# Week 7 - Day 1: RAG Project

Implements both tasks in the supplied Week 7 Day 1 PDF.

## Setup (PowerShell)
```powershell
py -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```
Edit `.env` and add your Groq API key for real LLM responses.

## Task 1
```powershell
python -m src.task1_why_rag
```
Asks five questions about a private sample leave policy before and after supplying the policy context. Saves `outputs/task1_comparison.csv`. With no Groq key, it clearly labels the result as an offline demonstration (not an LLM).

## Task 2
```powershell
python -m src.indexer
```
Loads five sample PDF, DOCX and TXT files; parses; chunks; embeds with Sentence Transformers; and stores vectors in local Qdrant at `qdrant_storage/`. Run it twice to check idempotency. Each point stores source, page, section, chunk index and stable ID.

Default chunk settings are 500 characters with 80 overlap. If your Week 6 settings differ, update `CHUNK_SIZE` and `CHUNK_OVERLAP` in `.env`.

## Indexing / RAG diagram
```mermaid
flowchart LR
 A[PDF / DOCX / TXT] --> B[Load]
 B --> C[Parse + page/section]
 C --> D[Chunk]
 D --> E[Embed: Sentence Transformers]
 E --> F[Store: Qdrant]
 G[Question] --> H[Retrieve facts]
 F --> H
 H --> I[Add facts to prompt]
 I --> J[Grounded answer]
```

## Folder layout
- `data/documents/`: five sample documents
- `src/`: loading, parsing, chunking, embeddings, Qdrant indexing and Task 1
- `outputs/`: generated Task 1 comparison CSV
- `.env.example`: configuration template

Do not commit `.env`, `.venv` or `qdrant_storage/` to GitHub. The sample policy is fictional training data.
