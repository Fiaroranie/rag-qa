import logging
import uuid
from pathlib import Path

from config import Config
from models import DocumentChunk

logger = logging.getLogger(__name__)


def load_file(filepath: str) -> str:
    path = Path(filepath)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        return _load_pdf(path)
    elif suffix in (".txt", ".md"):
        return path.read_text(encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {suffix}. Supported: .pdf .txt .md")


def _load_pdf(path: Path) -> str:
    try:
        import pypdf
    except ImportError:
        raise ImportError("pypdf is required for PDF support. Run: pip install pypdf")

    text_parts = []
    with open(path, "rb") as f:
        reader = pypdf.PdfReader(f)
        for page in reader.pages:
            text = page.extract_text()
            if text:
                text_parts.append(text)

    return "\n".join(text_parts)


def chunk_text(text: str, source: str) -> list[DocumentChunk]:
    size = Config.CHUNK_SIZE
    overlap = Config.CHUNK_OVERLAP
    chunks = []
    start = 0

    while start < len(text):
        end = start + size
        content = text[start:end].strip()

        if content:
            chunks.append(
                DocumentChunk(
                    content=content,
                    source=source,
                    chunk_id=str(uuid.uuid4()),
                )
            )

        start += size - overlap

    logger.info(f"[Processor] '{source}' → {len(chunks)} chunks")
    return chunks


def process_file(filepath: str) -> list[DocumentChunk]:
    source = Path(filepath).name
    logger.info(f"[Processor] Loading: {filepath}")
    text = load_file(filepath)
    return chunk_text(text, source)
