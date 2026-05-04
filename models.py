from dataclasses import dataclass, field


@dataclass
class DocumentChunk:
    content: str
    source: str
    chunk_id: str


@dataclass
class QAResult:
    question: str
    answer: str
    sources: list[str]
    chunks_retrieved: int
