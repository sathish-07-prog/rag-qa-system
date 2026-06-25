# 🔍 RAG-Based Q&A System

A production-ready **Retrieval-Augmented Generation (RAG)** pipeline built with **Python**, **LangChain**, and **FAISS**. Ask questions about your own documents and get accurate, grounded answers — no hallucinations.

> **Built by [Satish Odigali](https://github.com/sathish-07-prog)**

---

## 🚀 Demo

| CLI Mode | Web UI (Streamlit) |
|---|---|
| Ask questions from the terminal | Upload docs & chat in a browser |

---

## 🧠 How It Works

```
Your Documents (.txt / .pdf)
        │
        ▼
  Text Splitting (LangChain)
        │
        ▼
  Embeddings (OpenAI text-embedding-3-small)
        │
        ▼
  Vector Store (FAISS)
        │
   ─────┴───── (at query time)
        │
  Similarity Search  ◄──── Your Question
        │
        ▼
  Retrieved Chunks + Question
        │
        ▼
  LLM (GPT-3.5-turbo) → Answer + Sources
```

---

## 🗂️ Project Structure

```
rag-qa-system/
│
├── src/
│   └── rag_pipeline.py       # Core RAG logic (load → split → embed → retrieve → answer)
│
├── data/
│   └── sample_knowledge_base.txt   # Sample document to test with
│
├── tests/
│   └── test_rag_pipeline.py  # Unit tests (pytest)
│
├── .github/
│   └── workflows/
│       └── ci.yml            # GitHub Actions CI pipeline
│
├── main.py                   # CLI entry point
├── app.py                    # Streamlit web UI
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## ⚙️ Setup & Installation

### 1. Clone the repository

```bash
git clone https://github.com/sathish-07-prog/rag-qa-system.git
cd rag-qa-system
```

### 2. Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure your API key

```bash
cp .env.example .env
```

Open `.env` and add your OpenAI API key:

```
OPENAI_API_KEY=sk-your-key-here
```

> Get a free API key at [platform.openai.com](https://platform.openai.com)

---

## ▶️ Running the App

### Option A — CLI (Terminal)

```bash
python main.py
```

The app will automatically index documents from the `data/` folder on first run, then enter an interactive Q&A loop.

```
You: What is RAG?
🤖 Answer: RAG stands for Retrieval-Augmented Generation. It combines a retrieval system...
📄 Sources: data/sample_knowledge_base.txt
```

**Commands inside the CLI:**
| Command | Action |
|---|---|
| Any question | Get an AI answer |
| `rebuild` | Re-index all documents in `data/` |
| `quit` / `exit` | Exit the program |

---

### Option B — Web UI (Streamlit)

```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

1. Enter your OpenAI API key in the sidebar
2. Upload `.txt` or `.pdf` files
3. Click **Build Index**
4. Start asking questions!

---

## 📄 Adding Your Own Documents

Drop any `.txt` or `.pdf` files into the `data/` folder, then run:

```bash
python main.py
# Type 'rebuild' when prompted, or on first run it builds automatically
```

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python 3.11 | Core language |
| LangChain | RAG framework, document loaders, chains |
| OpenAI API | Embeddings + LLM (GPT-3.5-turbo) |
| FAISS | Vector similarity search |
| Streamlit | Web UI |
| pytest | Unit testing |
| GitHub Actions | CI/CD pipeline |

---

## 🔮 Future Improvements

- [ ] Support for more file formats (DOCX, CSV, web URLs)
- [ ] Switch to local LLMs (Ollama / LLaMA) for free inference
- [ ] Conversational memory (multi-turn chat)
- [ ] Deploy to Streamlit Cloud / Hugging Face Spaces

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

## 👤 Author

**Satish Odigali**
- GitHub: [@sathish-07-prog](https://github.com/sathish-07-prog)
- LinkedIn: [satish-odigali](https://www.linkedin.com/in/satish-odigali-7b0040360)
- Email: sathish26052002@gmail.com
