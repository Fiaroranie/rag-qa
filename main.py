#!/usr/bin/env python3
"""RAG Knowledge Base Q&A System — CLI entry point."""

import argparse
import logging
import sys

import anthropic

from config import Config
from document_processor import process_file
from vector_store import VectorStore
from qa_engine import QAEngine

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def cmd_add(args: argparse.Namespace, store: VectorStore) -> None:
    for filepath in args.files:
        chunks = process_file(filepath)
        store.add(chunks)
    print(f"\n✅ Done. Knowledge base now has {store.count()} chunks total.")


def cmd_ask(args: argparse.Namespace, store: VectorStore) -> None:
    if store.count() == 0:
        print("❌ Knowledge base is empty. Add documents first with: python main.py add <file>")
        sys.exit(1)

    client = anthropic.Anthropic(api_key=Config.API_KEY)
    engine = QAEngine(client)

    chunks = store.query(args.question)
    result = engine.answer(args.question, chunks)

    print(f"\n📄 Sources: {', '.join(result.sources)}")
    print(f"🔍 Chunks retrieved: {result.chunks_retrieved}")


def cmd_reset(store: VectorStore) -> None:
    store.reset()
    print("✅ Knowledge base cleared.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RAG Knowledge Base Q&A — powered by Claude API",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  python main.py add report.pdf notes.txt
  python main.py ask "什么是深度学习？"
  python main.py reset
        """,
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # --- add ---
    p_add = sub.add_parser("add", help="Add documents to the knowledge base")
    p_add.add_argument("files", nargs="+", metavar="FILE", help=".pdf .txt .md files")

    # --- ask ---
    p_ask = sub.add_parser("ask", help="Ask a question")
    p_ask.add_argument("question", help="Your question")

    # --- reset ---
    sub.add_parser("reset", help="Clear the knowledge base")

    args = parser.parse_args()

    try:
        Config.validate()
        store = VectorStore()

        if args.command == "add":
            cmd_add(args, store)
        elif args.command == "ask":
            cmd_ask(args, store)
        elif args.command == "reset":
            cmd_reset(store)

    except (ValueError, EnvironmentError, FileNotFoundError) as e:
        logger.error(str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
