"""
RAG-Based Q&A System
Author: Satish Odigali
GitHub: https://github.com/sathish-07-prog
"""

import os
from typing import List
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

load_dotenv()


# ──────────────────────────────────────────────
# 1. Document Loading
# ──────────────────────────────────────────────
def load_documents(data_dir: str = "data") -> List:
    """Load all .txt and .pdf files from the data directory."""
    documents = []

    # Load text files
    txt_loader = DirectoryLoader(
        data_dir,
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        silent_errors=True,
    )
    documents.extend(txt_loader.load())

    # Load PDF files
    pdf_loader = DirectoryLoader(
        data_dir,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader,
        silent_errors=True,
    )
    documents.extend(pdf_loader.load())

    print(f"✅ Loaded {len(documents)} document(s) from '{data_dir}/'")
    return documents


# ──────────────────────────────────────────────
# 2. Text Splitting
# ──────────────────────────────────────────────
def split_documents(documents: List, chunk_size: int = 500, chunk_overlap: int = 50) -> List:
    """Split documents into smaller chunks for embedding."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    print(f"✅ Split into {len(chunks)} chunk(s)")
    return chunks


# ──────────────────────────────────────────────
# 3. Vector Store (FAISS)
# ──────────────────────────────────────────────
def build_vectorstore(chunks: List, index_path: str = "faiss_index") -> FAISS:
    """Create and save a FAISS vector store from document chunks."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(index_path)
    print(f"✅ Vector store saved to '{index_path}/'")
    return vectorstore


def load_vectorstore(index_path: str = "faiss_index") -> FAISS:
    """Load an existing FAISS vector store from disk."""
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    vectorstore = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
    print(f"✅ Vector store loaded from '{index_path}/'")
    return vectorstore


# ──────────────────────────────────────────────
# 4. RAG Chain
# ──────────────────────────────────────────────
PROMPT_TEMPLATE = """
You are a helpful assistant. Use ONLY the context below to answer the question.
If the answer is not in the context, say "I don't have enough information to answer that."

Context:
{context}

Question: {question}

Answer:"""


def build_qa_chain(vectorstore: FAISS, k: int = 4) -> RetrievalQA:
    """Build a RetrievalQA chain with a custom prompt."""
    llm = ChatOpenAI(model="gpt-3.5-turbo", temperature=0)

    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": k})

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt},
    )
    return qa_chain


# ──────────────────────────────────────────────
# 5. Query
# ──────────────────────────────────────────────
def ask(qa_chain: RetrievalQA, question: str) -> dict:
    """Run a question through the RAG chain and return the answer + sources."""
    result = qa_chain.invoke({"query": question})
    sources = list({doc.metadata.get("source", "Unknown") for doc in result["source_documents"]})
    return {
        "question": question,
        "answer": result["result"],
        "sources": sources,
    }
