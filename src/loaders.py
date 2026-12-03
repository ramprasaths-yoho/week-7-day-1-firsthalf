from pathlib import Path
from pypdf import PdfReader
from docx import Document

SUPPORTED = {".pdf", ".docx", ".txt"}

def load_documents(folder):
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"Document folder not found: {folder}")
    return [{"path": p, "source": p.name} for p in sorted(folder.rglob("*"))
            if p.is_file() and p.suffix.lower() in SUPPORTED]

def parse_document(record):
    path = record["path"]
    ext = path.suffix.lower()
    result = []
    if ext == ".pdf":
        for number, page in enumerate(PdfReader(str(path)).pages, 1):
            text = (page.extract_text() or "").strip()
            if text:
                result.append({"page": number, "section": f"Page {number}", "text": text})
    elif ext == ".docx":
        doc = Document(str(path))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        if paragraphs:
            result.append({"page": 1, "section": "Document body", "text": "\n".join(paragraphs)})
        for table_no, table in enumerate(doc.tables, 1):
            rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
            if rows:
                result.append({"page": 1, "section": f"Table {table_no}", "text": "\n".join(rows)})
    else:
        text = path.read_text(encoding="utf-8").strip()
        if text:
            result.append({"page": 1, "section": "Text file", "text": text})
    return result
