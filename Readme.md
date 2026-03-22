# 📄 RAG System — Chat with Your Documents

A full-stack **Retrieval-Augmented Generation (RAG)** application that lets you upload your own documents and have a real conversation with them. Drop in a PDF, DOCX, or TXT file, and start asking questions — the system finds the relevant context from your files and uses Google Gemini to craft accurate, grounded answers.

---

## ✨ What It Does

Instead of asking a general-purpose AI that might hallucinate answers, this app anchors every response to *your* documents. Here's the flow:

1. You upload a file (PDF, Word doc, or plain text)
2. The backend parses it, splits it into chunks, and generates vector embeddings
3. Those vectors get stored in [Pinecone](https://www.pinecone.io/), a cloud vector database
4. When you ask a question, the system finds the most relevant chunks via similarity search
5. Those chunks, along with your question, are sent to **Google Gemini**, which generates a focused, document-backed answer

No hallucinations about things your documents don't say. Just clean, honest retrieval.

---

## 🛠 Tech Stack

| Layer | Technology |
|---|---|
| **Backend** | Python, FastAPI, LangChain |
| **LLM** | Google Gemini (`gemini-2.5-flash` by default) |
| **Embeddings** | Google Gemini Embeddings (`gemini-embedding-001`) |
| **Vector DB** | Pinecone |
| **Frontend** | React, Vite, TailwindCSS |
| **Document Parsing** | PyPDF, python-docx, pandas |

---

## ⚡ Quick Start

### Prerequisites

Before you clone and run anything, make sure you have the following:

- **Python 3.9+**
- **Node.js 16+**
- A **[Google AI Studio API Key](https://aistudio.google.com/app/apikey)** — used for both the Gemini LLM and embeddings
- A **[Pinecone API Key](https://app.pinecone.io/)** — used for the vector database

> **Note:** Both services have free tiers that are more than enough to get started.

---

### Step 1 — Backend Setup

The backend is a FastAPI server that handles document ingestion and answering queries.

```bash
# 1. Move into the backend folder
cd backend

# 2. Create a virtual environment
python -m venv venv

# 3. Activate it
# On Windows:
.\venv\Scripts\Activate.ps1
# On Mac/Linux:
# source venv/bin/activate

# 4. Install all dependencies
pip install -r requirements.txt
```

**Configure your environment:**

Copy the template file and fill in your API keys:

```bash
cp .env.template .env
```

Then open `.env` and set at least these three values:

```env
GOOGLE_API_KEY=your_google_api_key_here
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX_NAME=rag-documents
```

**Start the server:**

```bash
python start.py
```

The backend will be live at **`http://localhost:8000`**.

> You can also run it directly with `uvicorn main:app --reload` if you prefer.

---

### Step 2 — Frontend Setup

The frontend is a React + Vite app where you interact with the system.

```bash
# 1. Move into the frontend folder
cd frontend

# 2. Install dependencies
npm install

# 3. Start the dev server
npm run dev
```

The app will open at **`http://localhost:5173`**.

---

## 📖 How to Use It

### Uploading a Document

1. Open the app in your browser (`http://localhost:5173`)
2. Click **"Choose a file"** and pick a `.pdf`, `.docx`, or `.txt` file
3. Hit upload — the system will automatically:
   - Extract the text from your file
   - Split it into overlapping chunks (default: 1000 characters with 200-character overlap)
   - Generate vector embeddings for each chunk
   - Store everything in your Pinecone index

### Asking Questions

Once your document is ingested, just type your question in the chat input and hit send. The system will:

1. Search Pinecone for the 4 most relevant chunks (configurable via `TOP_K`)
2. Feed those chunks as context to Google Gemini
3. Return a focused answer grounded in your document

That's it. No setup beyond what's above.

---

## 📂 Project Structure

```
rag-system-task/
│
├── backend/
│   ├── main.py               # FastAPI app + all API routes
│   ├── ingestion.py          # Document parsing, chunking, and Pinecone upload
│   ├── inference.py          # Query handling, retrieval, and answer generation
│   ├── embeddings_factory.py # Pluggable embedding provider abstraction
│   ├── config.py             # All configuration and environment variables
│   ├── crud.py               # Utility helpers
│   ├── start.py              # Convenience startup script
│   ├── delete_index.py       # Script to wipe your Pinecone index
│   ├── requirements.txt      # Python dependencies
│   └── .env.template         # Environment variable template (copy to .env)
│
├── frontend/
│   ├── src/
│   │   ├── App.jsx            # Root component + layout
│   │   ├── components/
│   │   │   └── Chat.jsx       # Chat interface component
│   │   ├── index.css          # Global styles
│   │   └── main.jsx           # React entry point
│   ├── index.html
│   ├── vite.config.js
│   └── package.json
│
├── docs/
│   ├── EMBEDDING_MIGRATION_GUIDE.md   # How to switch embedding providers
│   └── EMBEDDING_MODEL_GUIDE.md       # Practical embedding model comparison
│
└── Readme.md
```

---

## 🔌 Embedding Providers

The system is built to be **embedding-provider agnostic**. You can swap providers without touching any core logic — just update your `.env`.

| Provider | Model Example | Dimensions | Best For |
|---|---|---|---|
| **Google Gemini** *(default)* | `gemini-embedding-001` | 3072 | General use, multilingual (100+ languages) |
| **OpenAI** | `text-embedding-3-large` | 3072 | Maximum accuracy |
| **OpenAI (small)** | `text-embedding-3-small` | 1536 | Lower cost, still great quality |
| **Cohere** | `embed-english-v3.0` | 1024 | Search-optimized workloads |
| **Local (Sentence Transformers)** | `all-MiniLM-L6-v2` | 384 | Zero cost, offline, fast |

**To switch providers**, update these two lines in `backend/.env`:

```env
EMBEDDING_PROVIDER=openai          # google | openai | cohere | local
EMBEDDING_MODEL_NAME=text-embedding-3-large
```

> ⚠️ After switching embedding models, you need to re-create your Pinecone index (dimensions must match) and re-ingest your documents. See `docs/EMBEDDING_MIGRATION_GUIDE.md` for the full walkthrough.

---

## ⚙️ Configuration Reference

All configuration lives in `backend/.env`. Here are the most useful knobs to turn:

| Variable | Default | Description |
|---|---|---|
| `GOOGLE_API_KEY` | — | Required. Your Google AI Studio key |
| `PINECONE_API_KEY` | — | Required. Your Pinecone key |
| `PINECONE_INDEX_NAME` | `rag-documents` | Name of your Pinecone index |
| `EMBEDDING_PROVIDER` | `google` | Embedding backend (`google`, `openai`, `cohere`, `local`) |
| `EMBEDDING_MODEL_NAME` | `gemini-embedding-001` | The specific model to use |
| `MODEL_NAME` | `gemini-2.5-flash` | Gemini LLM for answer generation |
| `TEMPERATURE` | `0.7` | LLM creativity (0 = deterministic, 1 = creative) |
| `CHUNK_SIZE` | `1000` | Characters per document chunk |
| `CHUNK_OVERLAP` | `200` | Overlap between adjacent chunks |
| `TOP_K` | `4` | Number of chunks to retrieve per query |
| `USE_SEMANTIC_CHUNKING` | `false` | Use embedding-based chunking instead of character splitting |
| `USE_RERANKER` | `false` | Enable Cohere reranker for higher retrieval accuracy |

---

## 💡 Tips & Optimizations

**Getting better answers?** Try these without switching models:

- **Increase `TOP_K`** (e.g., `TOP_K=8`) to give the LLM more context to work with
- **Enable the reranker** — set `USE_RERANKER=true` with a Cohere API key; it picks the best chunks out of a larger retrieval pool
- **Reduce embedding dimensions** (Gemini supports 768, 1536, or 3072) — smaller dimensions are faster and cheaper with only a small accuracy trade-off:

  ```env
  EMBEDDING_DIMENSION=768
  ```

**Lower your costs?** Consider switching to `text-embedding-3-small` (OpenAI) or a local Sentence Transformers model. The local option is completely free and works offline.

---

## 💰 Cost Estimate

Using the default `gemini-embedding-001` at **$0.15 per 1M tokens**:

| Scale | Documents | Queries/Month | Est. Monthly Cost |
|---|---|---|---|
| Small | 10,000 | 1,000 | ~$8 |
| Medium | 100,000 | 10,000 | ~$78 |
| Large | 1,000,000 | 100,000 | ~$795 |

For production workloads, switching to a local embedding model eliminates this cost entirely.

---

## 🐛 Troubleshooting

**Backend won't start?**
Make sure your virtual environment is activated, and double-check that `GOOGLE_API_KEY` and `PINECONE_API_KEY` in your `.env` are set correctly (no quotes, no trailing spaces).

**Frontend isn't loading?**
Vite defaults to port `5173`. If something else is using that port, it'll pick the next available one — just check the terminal output for the actual URL.

**Getting import or dependency errors?**
Try a clean reinstall:
```bash
pip install -r requirements.txt --force-reinstall
```

**The model says it doesn't know something that's in my document?**
Your document may not be ingested yet, or the relevant chunk might not be in the top-K results. Try increasing `TOP_K` in your `.env`, or enable the reranker for more precise retrieval.

**Pinecone dimension mismatch error?**
This happens when you switch embedding models without recreating the index. Delete your existing index (use `backend/delete_index.py`) and re-ingest your documents with the new model.

---

## 📝 License

This project is open for personal and educational use. Feel free to fork, extend, and build on top of it.
