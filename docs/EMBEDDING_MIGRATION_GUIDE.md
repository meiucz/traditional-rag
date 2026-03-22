# Embedding Provider Migration Guide

This guide shows you how to switch between different embedding providers in your RAG system.

---

## Quick Switch Guide

### 1. Choose Your Provider

Based on your needs:

| Need | Recommended | Configuration |
|------|------------|---------------|
| **Best for most users** | Google Gemini | `EMBEDDING_PROVIDER=google`<br>`EMBEDDING_MODEL_NAME=gemini-embedding-001` |
| **Maximum accuracy** | OpenAI Large | `EMBEDDING_PROVIDER=openai`<br>`EMBEDDING_MODEL_NAME=text-embedding-3-large` |
| **Minimum cost** | OpenAI Small | `EMBEDDING_PROVIDER=openai`<br>`EMBEDDING_MODEL_NAME=text-embedding-3-small` |
| **Zero API costs** | Local (free) | `EMBEDDING_PROVIDER=local`<br>`EMBEDDING_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2` |
| **Fastest speed** | Local (free) | `EMBEDDING_PROVIDER=local`<br>`EMBEDDING_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2` |

### 2. Install Dependencies

Based on your choice:

**Google Gemini (default):**
```powershell
# Already installed in base requirements.txt
```

**OpenAI:**
```powershell
pip install langchain-openai openai
```

**Cohere:**
```powershell
pip install langchain-cohere cohere
```

**Local (Sentence Transformers):**
```powershell
pip install langchain-huggingface sentence-transformers torch
```

### 3. Update .env File

Edit `backend/.env` with your chosen provider:

```env
# Change these two lines:
EMBEDDING_PROVIDER=<your_provider>
EMBEDDING_MODEL_NAME=<your_model>

# Add API key if needed:
OPENAI_API_KEY=<your_key>  # Only if using OpenAI
COHERE_API_KEY=<your_key>  # Only if using Cohere
```

### 4. Restart Backend

```powershell
# Stop the current backend (Ctrl+C)
# Then restart:
uv run main.py
# or
python main.py
```

### 5. Handle Dimension Changes

If the new model has a different dimension than your current Pinecone index:

```powershell
# Delete old index
python delete_index.py

# The system will auto-create the new index with correct dimension
# Then re-upload your documents via the UI
```

---

## Detailed Migration Examples

### Example 1: Google Gemini → OpenAI (for better accuracy)

**Step 1:** Install OpenAI dependencies
```powershell
cd backend
pip install langchain-openai openai
```

**Step 2:** Get OpenAI API key from https://platform.openai.com/api-keys

**Step 3:** Update `.env`
```env
# Add your OpenAI API key
OPENAI_API_KEY=sk-proj-...

# Change provider and model
EMBEDDING_PROVIDER=openai
EMBEDDING_MODEL_NAME=text-embedding-3-large

# Optional: Keep same dimension as Gemini to avoid re-indexing
EMBEDDING_DIMENSION=3072
```

**Step 4:** Restart backend
```powershell
# Stop current backend (Ctrl+C)
uv run main.py
```

**Step 5:** Test it
```powershell
# Upload a document and ask a question
# The system now uses OpenAI embeddings!
```

**Dimension Note:** 
- OpenAI text-embedding-3-large default = 3072D (same as Gemini)
- No need to delete index if keeping 3072D
- If you want to change dimension, delete index and re-upload docs

---

### Example 2: Google Gemini → Local (for zero API costs)

**Step 1:** Install local dependencies
```powershell
cd backend
pip install langchain-huggingface sentence-transformers torch
```

**Step 2:** Update `.env`
```env
# Change provider and model
EMBEDDING_PROVIDER=local
EMBEDDING_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2

# No API key needed for local!

# Optional: Use GPU if available
# EMBEDDING_DEVICE=cuda  # or mps for Mac
```

**Step 3:** Delete old Pinecone index (dimension changes from 3072 → 384)
```powershell
python delete_index.py
```

**Step 4:** Restart backend
```powershell
uv run main.py
```

**Step 5:** Re-upload documents
- Go to your frontend
- Upload your documents again
- The system creates a new index with 384D automatically

**Performance:**
- ✅ Zero embedding costs
- ✅ Ultra-low latency (<10ms)
- ⚠️ Slightly lower accuracy than Gemini/OpenAI
- ℹ️ First run downloads model (~100MB), then it's cached locally

---

### Example 3: Reduce Google Gemini dimensions (for speed/cost)

Keep using Gemini but reduce dimensions using Matryoshka Representation Learning:

**Step 1:** Update `.env`
```env
# Keep Google provider
EMBEDDING_PROVIDER=google
EMBEDDING_MODEL_NAME=gemini-embedding-001

# Reduce dimension from 3072 to 768
EMBEDDING_DIMENSION=768
```

**Step 2:** Delete old index
```powershell
python delete_index.py
```

**Step 3:** Restart and re-upload
```powershell
uv run main.py
# Then re-upload documents via UI
```

**Benefits:**
- 4x smaller embeddings
- Faster queries
- Lower storage costs
- Only ~2-3% accuracy drop

---

## Testing Before You Switch

Before fully migrating, test the new provider:

```powershell
cd backend
python test_embeddings.py
```

This script will:
1. Test all available providers
2. Measure latency for each
3. Show dimension for each
4. Identify any missing dependencies
5. Help you choose the best option

Example output:
```
Testing: google - gemini-embedding-001
✓ Initialization: 125.3ms
✓ Embedding generation: 156.2ms
✓ Dimension: 3072

Testing: local - sentence-transformers/all-MiniLM-L6-v2
✓ Initialization: 892.1ms
✓ Embedding generation: 8.7ms
✓ Dimension: 384

🏆 Fastest: local (8.7ms)
📊 Highest Dimension: google (3072D)
```

---

## Model Recommendations

### Google Gemini

**Models:**
- `gemini-embedding-001` - Recommended, 3072D

**Pros:**
- Excellent quality (68.32 MTEB score)
- Multilingual (100+ languages)
- Can reduce dimensions (768, 1536, 3072)
- Good pricing ($0.15/1M tokens)

**Cons:**
- API-dependent
- Network latency

**Best for:** General purpose, multilingual content, balanced cost/quality

---

### OpenAI

**Models:**
- `text-embedding-3-large` - Best quality, 3072D, $0.13/1M
- `text-embedding-3-small` - Cheaper, 1536D, $0.02/1M
- `text-embedding-ada-002` - Legacy, 1536D, $0.10/1M

**Pros:**
- State-of-the-art quality
- Flexible dimensions
- Reliable API

**Cons:**
- API-dependent
- Slightly more per token than Gemini

**Best for:** Maximum accuracy, production applications

---

### Cohere

**Models:**
- `embed-english-v3.0` - English, 1024D
- `embed-multilingual-v3.0` - Multilingual, 1024D

**Pros:**
- Good quality
- Specialized for search
- Embedding type options

**Cons:**
- API-dependent
- Less commonly used

**Best for:** Search-focused applications

---

### Local (Sentence Transformers)

**Recommended Models:**

| Model | Dimension | Speed | Quality | Use Case |
|-------|-----------|-------|---------|----------|
| `sentence-transformers/all-MiniLM-L6-v2` | 384 | ⚡⚡⚡ | ⭐⭐⭐ | Speed-critical, edge devices |
| `sentence-transformers/all-mpnet-base-v2` | 768 | ⚡⚡ | ⭐⭐⭐⭐ | Balanced speed/quality |
| `BAAI/bge-base-en-v1.5` | 768 | ⚡⚡ | ⭐⭐⭐⭐⭐ | Best local quality |
| `BAAI/bge-large-en-v1.5` | 1024 | ⚡ | ⭐⭐⭐⭐⭐ | Maximum local quality |

**Pros:**
- Zero API costs
- Ultra-low latency
- Offline capability
- Privacy (data never leaves your server)

**Cons:**
- Requires local resources (CPU/GPU)
- Slightly lower quality than API models
- First-time model download (50-500MB)

**Best for:** High volume, offline, privacy-sensitive, cost-conscious

---

## Troubleshooting

### Problem: "Provider X not supported" error

**Solution:** Install the required dependencies
```powershell
# For OpenAI:
pip install langchain-openai openai

# For Cohere:
pip install langchain-cohere cohere

# For Local:
pip install langchain-huggingface sentence-transformers torch
```

---

### Problem: "Dimension mismatch" error

**Solution:** Your Pinecone index has a different dimension than your new model

1. Check expected dimension:
   ```powershell
   python test_embeddings.py
   ```

2. Delete old index:
   ```powershell
   python delete_index.py
   ```

3. Restart backend (creates new index automatically)

4. Re-upload documents

---

### Problem: Local model is slow

**Solution:** Use GPU acceleration

```env
# In .env, change from cpu to cuda (NVIDIA) or mps (Mac M1/M2)
EMBEDDING_DEVICE=cuda

# Make sure PyTorch is installed with GPU support
# Visit: https://pytorch.org/get-started/locally/
```

---

### Problem: Out of memory with local models

**Solution:** Use a smaller model

```env
# Switch from large to small model
EMBEDDING_MODEL_NAME=sentence-transformers/all-MiniLM-L6-v2
```

---

## Cost Comparison Calculator

### Example: 50,000 documents, 5,000 queries/month

Assumptions:
- Average 250 tokens per document chunk
- Average 50 tokens per query

| Provider | Model | Monthly Cost |
|----------|-------|--------------|
| **Google** | gemini-embedding-001 | $20.63 |
| **OpenAI** | text-embedding-3-large | $17.88 |
| **OpenAI** | text-embedding-3-small | $2.75 |
| **Cohere** | embed-english-v3.0 | $13.75 |
| **Local** | any | $0.00 |

**Note:** Local models have zero marginal cost but require compute resources (server CPU/GPU).

---

## Rollback Procedure

If something goes wrong, rollback to your previous setup:

1. **Restore .env from backup:**
   ```powershell
   # If you made a backup:
   cp .env.backup .env
   ```

2. **Or manually revert settings:**
   ```env
   EMBEDDING_PROVIDER=google
   EMBEDDING_MODEL_NAME=gemini-embedding-001
   # EMBEDDING_DIMENSION=
   ```

3. **Restart backend:**
   ```powershell
   uv run main.py
   ```

4. **If index was deleted, keep using the new one or restore from backup**

---

## Best Practices

✅ **Always test first** with `test_embeddings.py`

✅ **Backup your .env** before making changes

✅ **Document your changes** in a migration log

✅ **Monitor performance** after switching (latency, accuracy)

✅ **Keep old docs** for a few days in case you need to rollback

✅ **Test on a copy** of your data first if possible

---

## Getting Help

- **Documentation:** See `docs/EMBEDDING_MODEL_GUIDE.md`
- **Evaluation:** See `EMBEDDING_MODEL_EVALUATION.md`
- **Issues:** Check `test_embeddings.py` output for specific errors
- **Dependencies:** Run `pip list | grep langchain` to see installed packages
