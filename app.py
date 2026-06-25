"""
RAG Q&A System — Streamlit Web Interface
Run: streamlit run app.py
"""

import os
import sys
import streamlit as st
from src.rag_pipeline import (
    load_documents,
    split_documents,
    build_vectorstore,
    load_vectorstore,
    build_qa_chain,
    ask,
)

INDEX_PATH = "faiss_index"

# ── Page config ──────────────────────────────
st.set_page_config(
    page_title="RAG Q&A System",
    page_icon="🔍",
    layout="centered",
)

st.title("🔍 RAG-Based Q&A System")
st.markdown(
    "Upload your documents, then ask any question. "
    "Answers are grounded in your files — no hallucinations."
)
st.divider()

# ── Sidebar ───────────────────────────────────
with st.sidebar:
    st.header("⚙️ Configuration")

    api_key = st.text_input("OpenAI API Key", type="password", placeholder="sk-...")
    if api_key:
        os.environ["OPENAI_API_KEY"] = api_key

    st.divider()
    st.header("📂 Upload Documents")
    uploaded_files = st.file_uploader(
        "Upload .txt or .pdf files",
        type=["txt", "pdf"],
        accept_multiple_files=True,
    )

    if uploaded_files and st.button("🔨 Build Index", use_container_width=True):
        os.makedirs("data", exist_ok=True)
        for f in uploaded_files:
            with open(f"data/{f.name}", "wb") as out:
                out.write(f.read())

        with st.spinner("Loading and indexing documents..."):
            docs = load_documents("data")
            chunks = split_documents(docs)
            vs = build_vectorstore(chunks, INDEX_PATH)
            st.session_state["vectorstore"] = vs
        st.success(f"✅ Indexed {len(docs)} document(s)!")

    st.divider()
    st.markdown("**Made by [Satish Odigali](https://github.com/sathish-07-prog)**")

# ── Load existing index ───────────────────────
if "vectorstore" not in st.session_state and os.path.exists(INDEX_PATH):
    if os.getenv("OPENAI_API_KEY"):
        with st.spinner("Loading existing index..."):
            st.session_state["vectorstore"] = load_vectorstore(INDEX_PATH)

# ── Chat history ──────────────────────────────
if "messages" not in st.session_state:
    st.session_state["messages"] = []

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            st.caption(f"📄 Sources: {', '.join(msg['sources'])}")

# ── Chat input ────────────────────────────────
question = st.chat_input("Ask a question about your documents...")

if question:
    if not os.getenv("OPENAI_API_KEY"):
        st.error("Please enter your OpenAI API Key in the sidebar.")
    elif "vectorstore" not in st.session_state:
        st.warning("Please upload documents and build the index first.")
    else:
        # Show user message
        st.session_state["messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        # Get answer
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                qa_chain = build_qa_chain(st.session_state["vectorstore"])
                response = ask(qa_chain, question)

            st.markdown(response["answer"])
            if response["sources"]:
                st.caption(f"📄 Sources: {', '.join(response['sources'])}")

        st.session_state["messages"].append({
            "role": "assistant",
            "content": response["answer"],
            "sources": response["sources"],
        })
