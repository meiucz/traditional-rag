# Embedding Model Selection Guide

> **The Golden Rule:** There is no single "best" model. The best model is the one that fits your specific trade-off between **Accuracy**, **Speed**, **Cost**, and **Domain**.

---

## 🎯 Decision Framework

Use this flowchart to choose the right embedding model:

```
START: What's your primary concern?
│
├─ "I need maximum accuracy"
│  └─> Use: text-embedding-3-large (OpenAI)
│      Cost: $0.13/1M tokens | Dimensions: 3072
│
├─ "I need to minimize costs"
│  └─> Use: text-embedding-3-small (OpenAI)
│      Cost: $0.02/1M tokens | Dimensions: 1536
│      OR: Local models (FREE)
│
├─ "I need ultra-low latency / offline"
│  └─> Use: sentence-transformers/all-MiniLM-L6-v2
│      Cost: FREE | Dimensions: 384 | Latency: <10ms
│
├─ "I have specialized domain content"
│  ├─ Legal docs → nlpaueb/legal-bert-base-uncased
│  ├─ Medical docs → microsoft/BiomedNLP-PubMedBERT
│  ├─ Code docs → Salesforce/codet5-base
│  └─ Scientific papers → allenai/scibert_scivocab_uncased
│
└─ "I have general/multilingual content"
   └─> Use: gemini-embedding-001 (Current default) ✅
       Cost: $0.15/1M tokens | Dimensions: 3072
       Supports: 100+ languages
```

---

## 📊 Popular Model Comparison

| Model | Provider | Dimensions | Cost/1M tokens | Best For | Quality Score |
|-------|----------|------------|----------------|----------|---------------|
| **gemini-embedding-001** | Google | 3072 | $0.15 | General, multilingual | 68.32 (MTEB) |
| text-embedding-3-large | OpenAI | 3072 | $0.13 | Maximum accuracy | ~72 (MTEB est.) |
| text-embedding-3-small | OpenAI | 1536 | $0.02 | High volume, low cost | ~65 (MTEB est.) |
| cohere-embed-v3 | Cohere | 1024 | $0.10 | Search, classification | 64.47 (MTEB) |
| all-MiniLM-L6-v2 | Local | 384 | FREE | Speed, offline | 58.8 (MTEB) |
| all-mpnet-base-v2 | Local | 768 | FREE | Better quality, offline | 63.3 (MTEB) |
| bge-large-en-v1.5 | Local | 1024 | FREE | Best local quality | 64.23 (MTEB) |

*MTEB = Massive Text Embedding Benchmark (higher is better)*

---

## 🔧 Implementation Examples

### Example 1: Switch to OpenAI (Higher Accuracy)

**Step 1:** Update `.env`
```env
# Add OpenAI key
OPENAI_API_KEY=sk-...

# Update model name
EMBEDDING_MODEL_NAME=text-embedding-3-large

# Keep dimension the same
PINECONE_DIMENSION=3072
```

**Step 2:** Update `backend/ingestion.py` and `backend/inference.py`
```python
# BEFORE:
from langchain_google_genai import GoogleGenerativeAIEmbeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model=settings.EMBEDDING_MODEL_NAME,
    google_api_key=settings.GOOGLE_API_KEY
)

# AFTER:
from langchain_openai import OpenAIEmbeddings
embeddings = OpenAIEmbeddings(
    model=settings.EMBEDDING_MODEL_NAME,
    openai_api_key=settings.OPENAI_API_KEY
)
```

**Step 3:** Delete old Pinecone index and re-ingest documents
```powershell
# Delete old index
python backend/delete_index.py

# Re-upload your documents via the UI
```

---

### Example 2: Switch to Local Model (Zero Cost)

**Step 1:** Install sentence-transformers
```powershell
pip install sentence-transformers
```

**Step 2:** Update `.env`
```env
# Local model (no API key needed)
EMBEDDING_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2

# Update dimension to match model
PINECONE_DIMENSION=384
```

**Step 3:** Update `backend/ingestion.py` and `backend/inference.py`
```python
# BEFORE:
from langchain_google_genai import GoogleGenerativeAIEmbeddings
embeddings = GoogleGenerativeAIEmbeddings(
    model=settings.EMBEDDING_MODEL_NAME,
    google_api_key=settings.GOOGLE_API_KEY
)

# AFTER:
from langchain_huggingface import HuggingFaceEmbeddings
embeddings = HuggingFaceEmbeddings(
    model_name=settings.EMBEDDING_MODEL_NAME
)
```

**Step 4:** Create new index and re-ingest
```powershell
# The system will auto-create new index with dimension=384
# Re-upload your documents via the UI
```

---

### Example 3: Optimize Current Gemini Model (No Change Required)

**Speed/Cost Optimization:** Reduce dimensions using Matryoshka Representation Learning

**Update `backend/ingestion.py` and `backend/inference.py`:**
```python
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-001",
    google_api_key=settings.GOOGLE_API_KEY,
    task_type="retrieval_document",  # or "retrieval_query"
    output_dimensionality=768  # Reduce from 3072 to 768
)
```

**Update `.env`:**
```env
PINECONE_DIMENSION=768
```

**Benefits:**
- 4x smaller storage
- 3-4x faster queries
- Lower costs
- Only ~2-3% accuracy drop

---

## 🧪 Testing Different Models

Before fully switching, create a test script to compare models:

```python
# test_embeddings.py
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_openai import OpenAIEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
import time

# Test query
query = "What is the refund policy?"

# Test models
models = {
    "Gemini": GoogleGenerativeAIEmbeddings(model="gemini-embedding-001"),
    "OpenAI-Large": OpenAIEmbeddings(model="text-embedding-3-large"),
    "OpenAI-Small": OpenAIEmbeddings(model="text-embedding-3-small"),
    "Local-Mini": HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2"),
}

for name, model in models.items():
    start = time.time()
    embedding = model.embed_query(query)
    latency = (time.time() - start) * 1000
    
    print(f"{name:15} | Dimensions: {len(embedding):4} | Latency: {latency:6.1f}ms")
```

**Example Output:**
```
Gemini          | Dimensions: 3072 | Latency:  156.2ms
OpenAI-Large    | Dimensions: 3072 | Latency:  142.8ms
OpenAI-Small    | Dimensions: 1536 | Latency:   98.3ms
Local-Mini      | Dimensions:  384 | Latency:    8.7ms
```

---

## 💰 Cost Calculator

Use this formula to estimate your monthly costs:

```
Monthly Cost = (Documents × Avg Tokens/Doc × $Cost/1M tokens) + (Queries × Avg Tokens/Query × $Cost/1M tokens)
```

**Example:** 50,000 documents, 5,000 queries/month

| Model | Doc Cost | Query Cost | Total/Month |
|-------|----------|------------|-------------|
| gemini-embedding-001 ($0.15/1M) | $18.75 | $1.88 | **$20.63** |
| text-embedding-3-small ($0.02/1M) | $2.50 | $0.25 | **$2.75** |
| Local (FREE) | $0.00 | $0.00 | **$0.00** |

*Assumes average 250 tokens/document*

---

## ⚡ Performance Optimization Checklist

Before changing models, optimize your current setup:

### ✅ Configuration Optimizations
- [ ] Increase `TOP_K` from 4 to 8-10 for better coverage
- [ ] Add similarity score threshold filtering
- [ ] Implement query result caching
- [ ] Optimize chunk size and overlap

### ✅ Architecture Optimizations
- [ ] Add reranking with cross-encoder
- [ ] Implement hybrid search (semantic + keyword)
- [ ] Use metadata filtering for targeted retrieval
- [ ] Add query expansion for better matching

### ✅ Cost Optimizations
- [ ] Cache common query embeddings
- [ ] Batch document embeddings during ingestion
- [ ] Consider dimension reduction (MRL)
- [ ] Monitor and optimize API usage

---

## 🎓 When to Use Each Model Type

### Use API-Based Models (Gemini, OpenAI) When:
✅ You need state-of-the-art quality  
✅ You want hassle-free deployment  
✅ Your volume is low-to-medium  
✅ You need multilingual support  
✅ You don't want to manage infrastructure  

### Use Local Models (sentence-transformers) When:
✅ You need ultra-low latency (<10ms)  
✅ You want zero marginal costs  
✅ You need offline/edge deployment  
✅ You have privacy/security requirements  
✅ You have high query volume  

### Use Domain-Specific Models When:
✅ Your content is highly specialized  
✅ General models underperform on your data  
✅ You need technical vocabulary understanding  
✅ You can fine-tune or find pretrained models  

---

## 📚 Additional Resources

- **Detailed Evaluation:** See `EMBEDDING_MODEL_EVALUATION.md` for current model analysis
- **MTEB Leaderboard:** https://huggingface.co/spaces/mteb/leaderboard
- **Sentence Transformers:** https://www.sbert.net/
- **OpenAI Embeddings:** https://platform.openai.com/docs/guides/embeddings
- **Google Gemini Embeddings:** https://ai.google.dev/docs/embeddings_guide

---

## 🚀 Quick Start Examples

### Run Local Performance Test
```powershell
cd backend
python test_embeddings.py
```

### Compare Retrieval Quality
```powershell
# Create test dataset with known questions/answers
python evaluate_retrieval.py --models gemini,openai-large,local
```

### Switch Models in 3 Steps
```powershell
# 1. Update .env with new model
# 2. Update code imports
# 3. Delete old index and re-ingest
python delete_index.py
```

---

**Remember:** The best embedding model is the one that meets YOUR specific needs for accuracy, speed, cost, and domain. Don't chase benchmarks—test on your actual data!
