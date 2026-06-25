"""
RAG Q&A System — Command Line Interface
Run: python main.py
"""

import os
import sys
from src.rag_pipeline import (
    load_documents,
    split_documents,
    build_vectorstore,
    load_vectorstore,
    build_qa_chain,
    ask,
)

INDEX_PATH = "faiss_index"


def build_index():
    """Load documents, build embeddings, and save the FAISS index."""
    docs = load_documents("data")
    if not docs:
        print("⚠️  No documents found in 'data/' folder.")
        print("    Add .txt or .pdf files there, then run again.")
        sys.exit(1)
    chunks = split_documents(docs)
    build_vectorstore(chunks, INDEX_PATH)
    print("\n🎉 Index built successfully! Run the app again to start asking questions.\n")


def main():
    print("=" * 55)
    print("      🔍 RAG-Based Q&A System by Satish Odigali")
    print("=" * 55)

    # Check for OpenAI key
    if not os.getenv("OPENAI_API_KEY"):
        print("\n❌ OPENAI_API_KEY not found.")
        print("   Create a .env file with: OPENAI_API_KEY=your_key_here\n")
        sys.exit(1)

    # Build index if it doesn't exist
    if not os.path.exists(INDEX_PATH):
        print("\n📂 No index found. Building from documents in 'data/'...\n")
        build_index()

    # Load vector store and QA chain
    vectorstore = load_vectorstore(INDEX_PATH)
    qa_chain = build_qa_chain(vectorstore)

    print("\n✅ System ready! Type your question below.")
    print("   Commands: 'rebuild' → re-index docs | 'quit' → exit\n")

    while True:
        question = input("You: ").strip()

        if not question:
            continue
        if question.lower() in ("quit", "exit", "q"):
            print("👋 Goodbye!")
            break
        if question.lower() == "rebuild":
            build_index()
            vectorstore = load_vectorstore(INDEX_PATH)
            qa_chain = build_qa_chain(vectorstore)
            continue

        response = ask(qa_chain, question)
        print(f"\n🤖 Answer: {response['answer']}")
        if response["sources"]:
            print(f"📄 Sources: {', '.join(response['sources'])}")
        print()


if __name__ == "__main__":
    main()
