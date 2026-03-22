import os
import json
import hashlib
import re
from dotenv import load_dotenv
from pinecone import Pinecone
import google.generativeai as genai

# CONFIG — Adjust these to tune performance

TOP_K = 5            # chunks to retrieve per query (try 3–10)
ALPHA = 0.5          # 0=keyword-heavy, 1=semantic-heavy, 0.5=balanced
USE_HYDE = True       # generate hypothetical answer before embedding
USE_MULTI_QUERY = True  # generate query variations for wider coverage
NUM_VARIATIONS = 4     # how many variations to generate (3–5 recommended)

EMBEDDING_MODEL = "models/gemini-embedding-001"
LLM_MODEL = "gemini-2.0-flash"

# LOAD ENV & INIT
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "hybrid-rag-index")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not all([PINECONE_API_KEY, PINECONE_INDEX_NAME, GOOGLE_API_KEY]):
    print("❌ Error: Set PINECONE_API_KEY, PINECONE_INDEX_NAME, GOOGLE_API_KEY in .env")
    exit(1)

genai.configure(api_key=GOOGLE_API_KEY)
llm = genai.GenerativeModel(LLM_MODEL)

pc = Pinecone(api_key=PINECONE_API_KEY)
index = pc.Index(PINECONE_INDEX_NAME)



# BM25 (inference-only — loads trained params)
class SimpleBM25Inference:
    """Loads pre-trained BM25 params and generates sparse query vectors."""

    def __init__(self, params_path: str):
        with open(params_path, "r", encoding="utf-8") as f:
            params = json.load(f)
        self.k1 = params["k1"]
        self.b = params["b"]
        self.avg_doc_len = params["avg_doc_len"]
        self.idf = params["idf"]
        self.doc_count = params["doc_count"]

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return re.findall(r'\w+', text.lower())

    def get_query_sparse_vector(self, text: str) -> dict:
        """Sparse vector for query — uses 1.0 per term so dotproduct = sum(doc BM25 scores)."""
        tokens = set(self.tokenize(text))
        indices = []
        values = []
        for t in tokens:
            if t in self.idf:
                idx = int(hashlib.md5(t.encode()).hexdigest(), 16) % (2**31 - 1)
                indices.append(idx)
                values.append(1.0)
        return {"indices": indices, "values": values}


# Load BM25 params
BM25_PATH = os.path.join(os.path.dirname(__file__), "bm25_params.json")
if not os.path.exists(BM25_PATH):
    print("❌ bm25_params.json not found. Run ingestion_pipeline.py first.")
    exit(1)

bm25 = SimpleBM25Inference(BM25_PATH)


# ══════════════════════════════════════════════════════════════
# EMBEDDING
# ══════════════════════════════════════════════════════════════
def get_dense_embedding(text: str) -> list[float]:
    """Get a dense embedding from Gemini (retrieval_query task type)."""
    result = genai.embed_content(
        model=EMBEDDING_MODEL,
        content=text,
        task_type="retrieval_query"
    )
    return result['embedding']


# ══════════════════════════════════════════════════════════════
# HYBRID SEARCH (always on)
# ══════════════════════════════════════════════════════════════
def hybrid_search(query_text: str, top_k: int = TOP_K, alpha: float = ALPHA) -> list[dict]:
    """
    Hybrid retrieval: blend dense (Gemini) + sparse (BM25) vectors.
    alpha=1.0 → pure dense, alpha=0.0 → pure BM25, 0.5 → balanced.
    Returns list of {id, score, text, source}.
    """
    dense_vec = get_dense_embedding(query_text)
    sparse_vec = bm25.get_query_sparse_vector(query_text)

    # Scale by alpha
    scaled_dense = [v * alpha for v in dense_vec]
    scaled_sparse = {
        'indices': sparse_vec['indices'],
        'values': [v * (1.0 - alpha) for v in sparse_vec['values']]
    }

    result = index.query(
        vector=scaled_dense,
        sparse_vector=scaled_sparse,
        top_k=top_k,
        include_metadata=True
    )

    chunks = []
    for match in result.get('matches', []):
        chunks.append({
            "id": match['id'],
            "score": match['score'],
            "text": match['metadata'].get('text', ''),
            "source": match['metadata'].get('source', 'unknown'),
        })
    return chunks


# ══════════════════════════════════════════════════════════════
# HyDE — Hypothetical Document Embeddings
# ══════════════════════════════════════════════════════════════
def generate_hypothetical_answer(question: str) -> str:
    """
    Generate a hypothetical answer to the question.
    This answer is used as the search query (not shown to user).
    """
    prompt = (
        "You are a knowledgeable assistant. Write a short, factual paragraph "
        "that directly answers the following question. Do not say 'I don't know'. "
        "Write as if you are an authoritative source. Keep it to 3-4 sentences.\n\n"
        f"Question: {question}\n\n"
        "Answer:"
    )
    response = llm.generate_content(prompt)
    return response.text.strip()


# ══════════════════════════════════════════════════════════════
# MULTI-QUERY RETRIEVAL
# ══════════════════════════════════════════════════════════════
def generate_query_variations(question: str, num_variations: int = NUM_VARIATIONS) -> list[str]:
    """
    Generate N differently-phrased variations of the question.
    Uses different vocabulary and angles to maximize coverage.
    """
    prompt = (
        f"You are a helpful assistant that generates search queries. "
        f"Given the following question, generate {num_variations} different versions "
        f"of the same question using different vocabulary, phrasing, and angles. "
        f"Each variation should capture the same intent but use different words.\n\n"
        f"Output ONLY the variations, one per line, without numbering or bullets.\n\n"
        f"Original question: {question}\n\n"
        f"Variations:"
    )
    response = llm.generate_content(prompt)
    raw = response.text.strip()

    # Parse — one variation per line, clean up
    variations = []
    for line in raw.split('\n'):
        line = line.strip()
        # Remove numbering like "1.", "1)", "- ", etc.
        line = re.sub(r'^[\d]+[.)]\s*', '', line)
        line = re.sub(r'^[-•*]\s*', '', line)
        line = line.strip()
        if line and len(line) > 10:
            variations.append(line)

    # Always include the original question
    return [question] + variations[:num_variations]


# ══════════════════════════════════════════════════════════════
# DEDUPLICATION
# ══════════════════════════════════════════════════════════════
def deduplicate_chunks(all_chunks: list[dict]) -> list[dict]:
    """
    Merge chunks from multiple queries. If the same chunk appears
    multiple times, keep only the copy with the highest score.
    """
    best: dict[str, dict] = {}
    for chunk in all_chunks:
        cid = chunk["id"]
        if cid not in best or chunk["score"] > best[cid]["score"]:
            best[cid] = chunk
    # Sort by score descending
    return sorted(best.values(), key=lambda x: x["score"], reverse=True)


# ══════════════════════════════════════════════════════════════
# FULL RETRIEVAL PIPELINE
# ══════════════════════════════════════════════════════════════
def retrieve(question: str, use_hyde: bool = USE_HYDE,
             use_multi_query: bool = USE_MULTI_QUERY) -> list[dict]:
    """
    Full retrieval pipeline:
      1. (optional) Multi-Query → generate N variations
      2. For each query:
         a. (optional) HyDE → generate hypothetical answer
         b. Hybrid Search → dense + sparse retrieval
      3. Deduplicate all results
    """
    # Step 1: Get list of queries
    if use_multi_query:
        queries = generate_query_variations(question)
        print(f"  📝 Multi-Query: {len(queries)} queries (original + {len(queries)-1} variations)")
        for i, q in enumerate(queries):
            label = "original" if i == 0 else f"var {i}"
            print(f"     [{label}] {q}")
    else:
        queries = [question]

    # Step 2: Retrieve for each query
    all_chunks = []
    for q in queries:
        if use_hyde:
            hyde_answer = generate_hypothetical_answer(q)
            search_text = hyde_answer
        else:
            search_text = q

        chunks = hybrid_search(search_text)
        all_chunks.extend(chunks)

    # Step 3: Deduplicate
    unique_chunks = deduplicate_chunks(all_chunks)
    print(f"  📊 Retrieved {len(all_chunks)} total → {len(unique_chunks)} unique chunks")

    return unique_chunks


# ══════════════════════════════════════════════════════════════
# ANSWER GENERATION
# ══════════════════════════════════════════════════════════════
def generate_answer(question: str, chunks: list[dict]) -> str:
    """Generate a final answer from retrieved context using Gemini."""
    if not chunks:
        return "I couldn't find any relevant information to answer your question."

    context = "\n\n".join(
        f"[Source: {c['source']}] {c['text']}" for c in chunks
    )

    prompt = f"""You are a helpful AI assistant. Answer the user's question using ONLY the provided context.
If the context doesn't contain enough information, say so honestly.
Be clear, concise, and cite sources when possible.

Context:
{context}

Question: {question}

Answer:"""

    response = llm.generate_content(prompt)
    return response.text.strip()


# ══════════════════════════════════════════════════════════════
# RAG PIPELINE (retrieve + generate)
# ══════════════════════════════════════════════════════════════
def ask(question: str, use_hyde: bool = USE_HYDE,
        use_multi_query: bool = USE_MULTI_QUERY) -> str:
    """Full RAG: retrieve context, then generate answer."""
    chunks = retrieve(question, use_hyde=use_hyde, use_multi_query=use_multi_query)
    answer = generate_answer(question, chunks)
    return answer


# ══════════════════════════════════════════════════════════════
# COMPARE UTILITIES
# ══════════════════════════════════════════════════════════════
def compare_multi_query(question: str):
    """Side-by-side comparison: Multi-Query ON vs OFF."""
    print(f"\n{'='*60}")
    print(f"COMPARE: Multi-Query ON vs OFF")
    print(f"Question: {question}")
    print(f"{'='*60}")

    # Single query
    print(f"\n🔴 Single-Query (Multi-Query OFF):")
    single_chunks = retrieve(question, use_hyde=USE_HYDE, use_multi_query=False)
    single_ids = {c['id'] for c in single_chunks}
    for c in single_chunks:
        print(f"   [{c['score']:.4f}] ({c['source']}) {c['text'][:100]}...")

    # Multi-query
    print(f"\n🔵 Multi-Query ON:")
    multi_chunks = retrieve(question, use_hyde=USE_HYDE, use_multi_query=True)
    multi_ids = {c['id'] for c in multi_chunks}
    for c in multi_chunks:
        print(f"   [{c['score']:.4f}] ({c['source']}) {c['text'][:100]}...")

    # Diff
    only_multi = multi_ids - single_ids
    only_single = single_ids - multi_ids
    shared = single_ids & multi_ids

    print(f"\n📊 Analysis:")
    print(f"   Shared chunks: {len(shared)}")
    if only_multi:
        print(f"\n   🔷 Only Multi-Query found ({len(only_multi)} chunks):")
        for c in multi_chunks:
            if c['id'] in only_multi:
                print(f"      • {c['text'][:120]}...")
    if only_single:
        print(f"\n   🔶 Only Single-Query found ({len(only_single)} chunks):")
        for c in single_chunks:
            if c['id'] in only_single:
                print(f"      • {c['text'][:120]}...")
    if not only_multi and not only_single:
        print("   Both methods found the same chunks.")


def compare_hyde(question: str):
    """Side-by-side comparison: HyDE ON vs OFF."""
    print(f"\n{'='*60}")
    print(f"COMPARE: HyDE ON vs OFF")
    print(f"Question: {question}")
    print(f"{'='*60}")

    # Without HyDE
    print(f"\n🔴 Standard (HyDE OFF):")
    standard_chunks = retrieve(question, use_hyde=False, use_multi_query=USE_MULTI_QUERY)
    standard_ids = {c['id'] for c in standard_chunks}
    for c in standard_chunks:
        print(f"   [{c['score']:.4f}] ({c['source']}) {c['text'][:100]}...")

    # With HyDE
    print(f"\n🔵 HyDE ON:")
    hyde_chunks = retrieve(question, use_hyde=True, use_multi_query=USE_MULTI_QUERY)
    hyde_ids = {c['id'] for c in hyde_chunks}
    for c in hyde_chunks:
        print(f"   [{c['score']:.4f}] ({c['source']}) {c['text'][:100]}...")

    # Diff
    only_hyde = hyde_ids - standard_ids
    only_standard = standard_ids - hyde_ids
    shared = standard_ids & hyde_ids

    print(f"\n📊 Analysis:")
    print(f"   Shared chunks: {len(shared)}")
    if only_hyde:
        print(f"\n   🔷 Only HyDE found ({len(only_hyde)} chunks):")
        for c in hyde_chunks:
            if c['id'] in only_hyde:
                print(f"      • {c['text'][:120]}...")
    if only_standard:
        print(f"\n   🔶 Only Standard found ({len(only_standard)} chunks):")
        for c in standard_chunks:
            if c['id'] in only_standard:
                print(f"      • {c['text'][:120]}...")
    if not only_hyde and not only_standard:
        print("   Both methods found the same chunks.")


# ══════════════════════════════════════════════════════════════
# MODE DISPLAY
# ══════════════════════════════════════════════════════════════
def get_mode_string(use_hyde: bool, use_multi_query: bool) -> str:
    """Get a human-readable string for the current mode."""
    parts = ["Hybrid"]
    if use_hyde:
        parts.append("HyDE")
    if use_multi_query:
        parts.append("MultiQuery")
    return " + ".join(parts)


# ══════════════════════════════════════════════════════════════
# AUTOMATIC TESTS
# ══════════════════════════════════════════════════════════════
def run_auto_tests(use_hyde: bool, use_multi_query: bool):
    """Run 3 automatic test queries to verify the pipeline is working."""
    test_questions = [
        "What is hybrid search and how does it work?",
        "How do I handle API rate limiting errors?",
        "What is the difference between dense and sparse retrieval?",
    ]

    print(f"\n{'='*60}")
    print("AUTOMATIC TEST QUERIES")
    print(f"Mode: {get_mode_string(use_hyde, use_multi_query)}")
    print(f"{'='*60}")

    for i, q in enumerate(test_questions, 1):
        print(f"\n{'─'*50}")
        print(f"Test {i}: {q}")
        print(f"{'─'*50}")
        try:
            answer = ask(q, use_hyde=use_hyde, use_multi_query=use_multi_query)
            print(f"\n💬 Answer:\n{answer}")
        except Exception as e:
            print(f"❌ Error: {e}")

    print(f"\n{'='*60}")
    print("Tests complete! Entering interactive mode...")
    print(f"{'='*60}")


# ══════════════════════════════════════════════════════════════
# INTERACTIVE MAIN
# ══════════════════════════════════════════════════════════════
def main():
    global USE_HYDE, USE_MULTI_QUERY

    print("=" * 60)
    print("  HYBRID RAG — INFERENCE PIPELINE")
    print("  Hybrid Search + HyDE + Multi-Query Retrieval")
    print("=" * 60)
    print(f"\n  Config: TOP_K={TOP_K}, ALPHA={ALPHA}, NUM_VARIATIONS={NUM_VARIATIONS}")
    print(f"  Model:  {LLM_MODEL}")
    print(f"  Embed:  {EMBEDDING_MODEL}")
    print(f"  Mode:   {get_mode_string(USE_HYDE, USE_MULTI_QUERY)}")
    print()

    # Run automatic tests
    run_auto_tests(USE_HYDE, USE_MULTI_QUERY)

    # Interactive loop
    print(f"\nCommands: mode | toggle hyde | toggle multiquery | compare mq/hyde <question> | quit")
    print()

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        # ── quit ──
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break

        # ── mode ──
        elif user_input.lower() == "mode":
            print(f"  Current mode: {get_mode_string(USE_HYDE, USE_MULTI_QUERY)}")
            print(f"  TOP_K={TOP_K}, ALPHA={ALPHA}, NUM_VARIATIONS={NUM_VARIATIONS}")

        # ── toggle hyde ──
        elif user_input.lower() == "toggle hyde":
            USE_HYDE = not USE_HYDE
            state = "ON" if USE_HYDE else "OFF"
            print(f"  → HyDE {state}")
            print(f"  Current mode: {get_mode_string(USE_HYDE, USE_MULTI_QUERY)}")

        # ── toggle multiquery ──
        elif user_input.lower() == "toggle multiquery":
            USE_MULTI_QUERY = not USE_MULTI_QUERY
            state = "ON" if USE_MULTI_QUERY else "OFF"
            print(f"  → Multi-Query {state}")
            print(f"  Current mode: {get_mode_string(USE_HYDE, USE_MULTI_QUERY)}")

        # ── compare mq <question> ──
        elif user_input.lower().startswith("compare mq "):
            question = user_input[len("compare mq "):].strip()
            if question:
                compare_multi_query(question)
            else:
                print("  Usage: compare mq <your question>")

        # ── compare hyde <question> ──
        elif user_input.lower().startswith("compare hyde "):
            question = user_input[len("compare hyde "):].strip()
            if question:
                compare_hyde(question)
            else:
                print("  Usage: compare hyde <your question>")

        # ── normal question ──
        else:
            mode = get_mode_string(USE_HYDE, USE_MULTI_QUERY)
            print(f"\n  🔍 Searching [{mode}]...")
            try:
                answer = ask(user_input, use_hyde=USE_HYDE, use_multi_query=USE_MULTI_QUERY)
                print(f"\n  Assistant [{mode}]:")
                print(f"  {'─'*50}")
                print(f"  {answer}")
                print(f"  {'─'*50}")
            except Exception as e:
                print(f"  ❌ Error: {e}")

        print()


if __name__ == "__main__":
    main()
