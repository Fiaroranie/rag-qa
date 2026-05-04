import tempfile
from pathlib import Path

import anthropic
import streamlit as st

from config import Config
from document_processor import process_file
from vector_store import VectorStore
from qa_engine import QAEngine

# ── Page config ──────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Knowledge Base",
    page_icon="📚",
    layout="wide",
)

# ── Init session state ────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []

if "store" not in st.session_state:
    st.session_state.store = VectorStore()

store: VectorStore = st.session_state.store


# ── Sidebar ───────────────────────────────────────────────────
with st.sidebar:
    st.title("📚 Knowledge Base")
    st.metric("Chunks stored", store.count())

    st.divider()
    st.subheader("Upload Documents")
    uploaded_files = st.file_uploader(
        "Supports PDF, TXT, MD",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )

    if st.button("Add to Knowledge Base", type="primary", disabled=not uploaded_files):
        with st.spinner("Processing documents..."):
            for uploaded in uploaded_files:
                suffix = Path(uploaded.name).suffix
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded.read())
                    tmp_path = tmp.name

                chunks = process_file(tmp_path)
                # Keep original filename as source
                for c in chunks:
                    c.source = uploaded.name
                store.add(chunks)

        st.success(f"✅ Added {len(uploaded_files)} file(s). Total chunks: {store.count()}")
        st.rerun()

    st.divider()
    if st.button("🗑️ Clear Knowledge Base", type="secondary"):
        store.reset()
        st.session_state.messages = []
        st.success("Knowledge base cleared.")
        st.rerun()


# ── Main area ─────────────────────────────────────────────────
st.title("🤖 RAG Knowledge Base Q&A")
st.caption("Upload documents in the sidebar, then ask questions below.")

# Chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "sources" in msg:
            st.caption(f"📄 Sources: {', '.join(msg['sources'])}  |  🔍 Chunks: {msg['chunks']}")

# Input
if question := st.chat_input("Ask a question about your documents..."):
    if store.count() == 0:
        st.warning("⚠️ Knowledge base is empty. Please upload documents first.")
        st.stop()

    # Show user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Searching knowledge base..."):
            chunks = store.query(question)

        client = anthropic.Anthropic(api_key=Config.API_KEY)
        engine = QAEngine(client)

        # Stream answer
        placeholder = st.empty()
        full_answer = ""

        with client.messages.stream(
            model=Config.MODEL,
            max_tokens=1024,
            system=[
                {
                    "type": "text",
                    "text": """You are a precise question-answering assistant. Answer questions based ONLY on the provided context.
- If the answer is in the context, answer clearly and concisely
- If the answer is NOT in the context, say: "I couldn't find relevant information in the uploaded documents."
- Always cite which document your answer comes from""",
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            messages=[
                {
                    "role": "user",
                    "content": (
                        f"Context:\n\n{engine._build_context(chunks)}\n\nQuestion: {question}"
                    ),
                }
            ],
        ) as stream:
            for text in stream.text_stream:
                full_answer += text
                placeholder.markdown(full_answer + "▌")
            placeholder.markdown(full_answer)

        sources = list({c.source for c in chunks})
        st.caption(f"📄 Sources: {', '.join(sources)}  |  🔍 Chunks retrieved: {len(chunks)}")

        st.session_state.messages.append({
            "role": "assistant",
            "content": full_answer,
            "sources": sources,
            "chunks": len(chunks),
        })
