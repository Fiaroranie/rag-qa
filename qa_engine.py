import logging

import anthropic

from config import Config
from models import DocumentChunk, QAResult

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a precise question-answering assistant. Answer questions based ONLY on the provided context.

Rules:
- If the answer is in the context, answer clearly and concisely
- If the answer is NOT in the context, say: "I couldn't find relevant information in the uploaded documents."
- Always cite which document your answer comes from
- Do not use any knowledge outside of the provided context"""


class QAEngine:
    def __init__(self, client: anthropic.Anthropic) -> None:
        self.client = client

    def answer(self, question: str, chunks: list[DocumentChunk]) -> QAResult:
        logger.info(f"[QAEngine] Answering: {question}")

        context = self._build_context(chunks)
        sources = list({c.source for c in chunks})

        print("\n[Answer]\n")
        parts: list[str] = []

        with self.client.messages.stream(
            model=Config.MODEL,
            max_tokens=1024,
            system=[
                {
                    "type": "text",
                    "text": SYSTEM_PROMPT,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"Context from uploaded documents:\n\n{context}\n\n"
                        f"Question: {question}"
                    ),
                }
            ],
        ) as stream:
            for chunk in stream.text_stream:
                print(chunk, end="", flush=True)
                parts.append(chunk)
        print()

        return QAResult(
            question=question,
            answer="".join(parts),
            sources=sources,
            chunks_retrieved=len(chunks),
        )

    @staticmethod
    def _build_context(chunks: list[DocumentChunk]) -> str:
        return "\n\n---\n\n".join(
            f"[Source: {c.source}]\n{c.content}" for c in chunks
        )
