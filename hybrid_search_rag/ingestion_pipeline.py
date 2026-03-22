import os
import json
import time
import math
import hashlib
import re
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
import google.generativeai as genai
from langchain_text_splitters import RecursiveCharacterTextSplitter
from tqdm import tqdm

# ══════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
EMBEDDING_MODEL = "models/gemini-embedding-001"
EMBEDDING_DIMENSION = 3072  # gemini-embedding-001 outputs 3072-dim vectors
BATCH_SIZE = 50

# ══════════════════════════════════════════════════════════════
# LOAD ENV
# ══════════════════════════════════════════════════════════════
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "hybrid-rag-index")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not all([PINECONE_API_KEY, PINECONE_INDEX_NAME, GOOGLE_API_KEY]):
    print("❌ Error: Please set PINECONE_API_KEY, PINECONE_INDEX_NAME, and GOOGLE_API_KEY in your .env file.")
    exit(1)

# Configure APIs
genai.configure(api_key=GOOGLE_API_KEY)
pc = Pinecone(api_key=PINECONE_API_KEY)


# ══════════════════════════════════════════════════════════════
# DENSE EMBEDDINGS (Gemini)
# ══════════════════════════════════════════════════════════════
def get_dense_embedding(text: str) -> list[float]:
    """Get a dense embedding vector from Gemini."""
    result = genai.embed_content(
        model=EMBEDDING_MODEL,
        content=text,
        task_type="retrieval_document"
    )
    return result['embedding']


# ══════════════════════════════════════════════════════════════
# SPARSE EMBEDDINGS (BM25)
# ══════════════════════════════════════════════════════════════
class SimpleBM25:
    """Custom BM25 encoder for generating sparse vectors."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_count = 0
        self.avg_doc_len = 0.0
        self.df: dict[str, int] = {}
        self.idf: dict[str, float] = {}

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Lowercase and split on non-alphanumeric characters."""
        return re.findall(r'\w+', text.lower())

    def fit(self, corpus: list[str]):
        """Fit BM25 on a list of document texts."""
        self.doc_count = len(corpus)
        total_len = 0

        for doc in corpus:
            tokens = self.tokenize(doc)
            total_len += len(tokens)
            unique_tokens = set(tokens)
            for t in unique_tokens:
                self.df[t] = self.df.get(t, 0) + 1

        self.avg_doc_len = total_len / self.doc_count if self.doc_count > 0 else 0.0

        for t, f in self.df.items():
            self.idf[t] = math.log((self.doc_count - f + 0.5) / (f + 0.5) + 1)

    def get_sparse_vector(self, text: str) -> dict:
        """Generate a sparse vector for a document chunk."""
        tokens = self.tokenize(text)
        doc_len = len(tokens)
        counts: dict[str, int] = {}
        for t in tokens:
            counts[t] = counts.get(t, 0) + 1

        indices = []
        values = []
        for t, tf in counts.items():
            if t not in self.idf:
                continue

            # BM25 scoring formula
            num = tf * (self.k1 + 1)
            den = tf + self.k1 * (1 - self.b + self.b * doc_len / self.avg_doc_len)
            value = self.idf[t] * (num / den)

            # Hash token to a stable integer index
            idx = int(hashlib.md5(t.encode()).hexdigest(), 16) % (2**31 - 1)
            indices.append(idx)
            values.append(float(value))

        return {"indices": indices, "values": values}

    def dump(self, path: str):
        """Save BM25 parameters to JSON."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump({
                "k1": self.k1,
                "b": self.b,
                "avg_doc_len": self.avg_doc_len,
                "idf": self.idf,
                "doc_count": self.doc_count
            }, f, indent=2)


# ══════════════════════════════════════════════════════════════
# SAMPLE DOCUMENTS (replace with your own)
# ══════════════════════════════════════════════════════════════
SAMPLE_DOCS = [
    """Pinecone is a vector database designed for machine learning applications. 
    It allows you to store, search, and manage high-dimensional vector embeddings 
    at scale. Pinecone supports both dense and sparse vector search, making it 
    ideal for hybrid retrieval systems. The serverless architecture means you 
    don't need to manage infrastructure.""",

    """Gemini is a family of generative AI models developed by Google DeepMind. 
    Gemini models can process text, images, audio, and video. The Gemini API 
    provides access to both generation and embedding capabilities. 
    Gemini-embedding-001 is the latest embedding model, producing 3072-dimensional 
    vectors that capture semantic meaning of text.""",

    """Hybrid search combines dense (semantic) and sparse (keyword) retrieval 
    for better results. Dense vectors capture meaning — synonyms, paraphrases, 
    and conceptual similarity. Sparse vectors (like BM25) excel at exact keyword 
    matching — error codes, proper nouns, and specific terms. By combining both, 
    hybrid search handles a wider range of queries than either method alone.""",

    """HyDE (Hypothetical Document Embeddings) is a retrieval technique that 
    generates a hypothetical answer to the user's question before searching. 
    The hypothesis is embedded and used as the search query instead of the 
    original question. This works because answer-shaped text is closer in 
    vector space to your actual document chunks than question-shaped text.""",

    """Multi-Query retrieval generates multiple variations of the user's question 
    using different vocabulary and phrasing. Each variation retrieves its own set 
    of chunks, and the results are merged with deduplication. This captures 
    documents that use different terminology than the original query. For example, 
    'rate limiting' might miss docs about 'request throttling' or 'API quotas'.""",

    """Rate limiting occurs when too many API requests are sent in a short period. 
    APIs enforce rate limits using techniques like token buckets and sliding windows. 
    When rate limited, you typically receive HTTP 429 (Too Many Requests). 
    The recommended solution is exponential backoff: wait 1s, then 2s, then 4s, 
    with jitter added to avoid thundering herd problems.""",

    """Vector databases like Pinecone, Weaviate, and Qdrant are purpose-built 
    for similarity search. They use approximate nearest neighbor (ANN) algorithms 
    to find similar vectors efficiently. Key metrics include cosine similarity, 
    Euclidean distance, and dot product. For hybrid search, dot product metric 
    is required because it allows combining dense and sparse scores.""",
]


# ══════════════════════════════════════════════════════════════
# MAIN INGESTION
# ══════════════════════════════════════════════════════════════
def main():
    print("=" * 50)
    print("HYBRID RAG - INGESTION PIPELINE")
    print("=" * 50)

    # ── 1. Load documents ────────────────────────────────────
    docs_dir = os.path.join(os.path.dirname(__file__), "..", "docs")
    documents = []

    if os.path.exists(docs_dir):
        for filename in sorted(os.listdir(docs_dir)):
            if filename.endswith((".md", ".txt")):
                filepath = os.path.join(docs_dir, filename)
                with open(filepath, "r", encoding="utf-8") as f:
                    documents.append({
                        "content": f.read(),
                        "metadata": {"source": filename}
                    })

    if not documents:
        print("[Docs] No files found in ../docs. Using built-in sample data.")
        documents = [
            {"content": doc, "metadata": {"source": f"sample_{i}"}}
            for i, doc in enumerate(SAMPLE_DOCS)
        ]
    else:
        print(f"[Docs] Loaded {len(documents)} documents from {docs_dir}")

    # ── 2. Chunk documents ───────────────────────────────────
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP
    )

    chunks = []
    for doc in documents:
        texts = text_splitter.split_text(doc["content"])
        for i, text in enumerate(texts):
            chunk_id = f"{doc['metadata']['source']}_{i}".replace(" ", "_")
            chunks.append({
                "id": chunk_id,
                "text": text.strip(),
                "metadata": {**doc["metadata"], "text": text.strip()}
            })

    print(f"[Chunking] {len(documents)} docs → {len(chunks)} chunks")

    # ── 3. Train BM25 ───────────────────────────────────────
    print("[BM25] Training...")
    bm25 = SimpleBM25()
    bm25.fit([c["text"] for c in chunks])
    bm25.dump("bm25_params.json")
    print("[BM25] Trained and saved to bm25_params.json")

    # ── 4. Create Pinecone index ─────────────────────────────
    existing_indexes = [idx.name for idx in pc.list_indexes()]
    if PINECONE_INDEX_NAME in existing_indexes:
        print(f"[Pinecone] Index '{PINECONE_INDEX_NAME}' already exists. Deleting for fresh start...")
        pc.delete_index(PINECONE_INDEX_NAME)
        time.sleep(5)

    print(f"[Pinecone] Creating index: {PINECONE_INDEX_NAME} (dim={EMBEDDING_DIMENSION}, metric=dotproduct)")
    pc.create_index(
        name=PINECONE_INDEX_NAME,
        dimension=EMBEDDING_DIMENSION,
        metric="dotproduct",
        spec=ServerlessSpec(cloud="aws", region="us-east-1")
    )

    # Wait until ready
    print("[Pinecone] Waiting for index to be ready...")
    while not pc.describe_index(PINECONE_INDEX_NAME).status['ready']:
        time.sleep(1)
    print("[Pinecone] Index is ready!")

    index = pc.Index(PINECONE_INDEX_NAME)

    # ── 5. Generate vectors and upload ───────────────────────
    print(f"[Upsert] Generating embeddings and uploading {len(chunks)} vectors...")

    for i in tqdm(range(0, len(chunks), BATCH_SIZE), desc="Uploading"):
        batch = chunks[i:i + BATCH_SIZE]
        ids = [c["id"] for c in batch]

        # Dense embeddings from Gemini
        dense_embs = []
        for c in batch:
            emb = get_dense_embedding(c["text"])
            dense_embs.append(emb)

        # Sparse embeddings from BM25
        sparse_embs = [bm25.get_sparse_vector(c["text"]) for c in batch]

        # Build upsert payload
        vectors = []
        for vid, dense, sparse, chunk in zip(ids, dense_embs, sparse_embs, batch):
            vectors.append({
                "id": vid,
                "values": dense,
                "sparse_values": sparse,
                "metadata": chunk["metadata"]
            })

        index.upsert(vectors=vectors)

    print(f"[Upsert] Done! {len(chunks)} vectors stored in Pinecone.")
    print()
    print("✅ Ingestion complete! Now run inference_pipeline.py to query.")


if __name__ == "__main__":
    main()
