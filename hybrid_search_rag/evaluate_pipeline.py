import os
import sys
import json
import hashlib
import re
import time
from datetime import datetime
from dotenv import load_dotenv
from pinecone import Pinecone
import google.generativeai as genai

# ══════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════
TOP_K = 5
ALPHA = 0.5
USE_HYDE = True
USE_MULTI_QUERY = True
NUM_VARIATIONS = 4

EMBEDDING_MODEL = "models/gemini-embedding-001"
LLM_MODEL = "gemini-2.0-flash"

# ══════════════════════════════════════════════════════════════
# LOAD ENV & INIT
# ══════════════════════════════════════════════════════════════
load_dotenv()

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "hybrid-rag-index")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not all([PINECONE_API_KEY, PINECONE_INDEX_NAME, GOOGLE_API_KEY]):
    print("❌ Error: Set PINECONE_API_KEY, PINECONE_INDEX_NAME, GOOGLE_API_KEY in .env")
    sys.exit(1)

genai.configure(api_key=GOOGLE_API_KEY)
gemini_llm = genai.GenerativeModel(LLM_MODEL)

pc = Pinecone(api_key=PINECONE_API_KEY)
pinecone_index = pc.Index(PINECONE_INDEX_NAME)


# ══════════════════════════════════════════════════════════════
# BM25 (inference-only — loads trained params)
# ══════════════════════════════════════════════════════════════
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
        tokens = set(self.tokenize(text))
        indices = []
        values = []
        for t in tokens:
            if t in self.idf:
                idx = int(hashlib.md5(t.encode()).hexdigest(), 16) % (2**31 - 1)
                indices.append(idx)
                values.append(1.0)
        return {"indices": indices, "values": values}


BM25_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bm25_params.json")
if not os.path.exists(BM25_PATH):
    print("❌ bm25_params.json not found. Run ingestion_pipeline.py first.")
    sys.exit(1)

bm25 = SimpleBM25Inference(BM25_PATH)


# ══════════════════════════════════════════════════════════════
# RETRIEVAL FUNCTIONS (self-contained, no imports from inference)
# ══════════════════════════════════════════════════════════════
def get_dense_embedding(text: str) -> list[float]:
    result = genai.embed_content(
        model=EMBEDDING_MODEL,
        content=text,
        task_type="retrieval_query"
    )
    return result['embedding']


def hybrid_search(query_text: str, top_k: int = TOP_K, alpha: float = ALPHA) -> list[dict]:
    dense_vec = get_dense_embedding(query_text)
    sparse_vec = bm25.get_query_sparse_vector(query_text)

    scaled_dense = [v * alpha for v in dense_vec]
    scaled_sparse = {
        'indices': sparse_vec['indices'],
        'values': [v * (1.0 - alpha) for v in sparse_vec['values']]
    }

    result = pinecone_index.query(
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


def generate_hypothetical_answer(question: str) -> str:
    prompt = (
        "You are a knowledgeable assistant. Write a short, factual paragraph "
        "that directly answers the following question. Do not say 'I don't know'. "
        "Write as if you are an authoritative source. Keep it to 3-4 sentences.\n\n"
        f"Question: {question}\n\nAnswer:"
    )
    response = gemini_llm.generate_content(prompt)
    return response.text.strip()


def generate_query_variations(question: str, num_variations: int = NUM_VARIATIONS) -> list[str]:
    prompt = (
        f"You are a helpful assistant that generates search queries. "
        f"Given the following question, generate {num_variations} different versions "
        f"of the same question using different vocabulary, phrasing, and angles. "
        f"Each variation should capture the same intent but use different words.\n\n"
        f"Output ONLY the variations, one per line, without numbering or bullets.\n\n"
        f"Original question: {question}\n\nVariations:"
    )
    response = gemini_llm.generate_content(prompt)
    raw = response.text.strip()

    variations = []
    for line in raw.split('\n'):
        line = line.strip()
        line = re.sub(r'^[\d]+[.)]\s*', '', line)
        line = re.sub(r'^[-•*]\s*', '', line)
        line = line.strip()
        if line and len(line) > 10:
            variations.append(line)

    return [question] + variations[:num_variations]


def deduplicate_chunks(all_chunks: list[dict]) -> list[dict]:
    best: dict[str, dict] = {}
    for chunk in all_chunks:
        cid = chunk["id"]
        if cid not in best or chunk["score"] > best[cid]["score"]:
            best[cid] = chunk
    return sorted(best.values(), key=lambda x: x["score"], reverse=True)


def retrieve(question: str, use_hyde: bool = True, use_multi_query: bool = True,
             alpha: float = ALPHA, top_k: int = TOP_K, verbose: bool = False) -> list[dict]:
    """Full retrieval pipeline with configurable parameters."""
    if use_multi_query:
        queries = generate_query_variations(question)
        if verbose:
            print(f"    📝 Multi-Query: {len(queries)} queries")
    else:
        queries = [question]

    all_chunks = []
    for q in queries:
        if use_hyde:
            search_text = generate_hypothetical_answer(q)
        else:
            search_text = q
        chunks = hybrid_search(search_text, top_k=top_k, alpha=alpha)
        all_chunks.extend(chunks)

    unique_chunks = deduplicate_chunks(all_chunks)
    if verbose:
        print(f"    📊 {len(all_chunks)} total → {len(unique_chunks)} unique chunks")
    return unique_chunks


def generate_answer(question: str, chunks: list[dict]) -> str:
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

    response = gemini_llm.generate_content(prompt)
    return response.text.strip()


# ══════════════════════════════════════════════════════════════
# TEST DATASET
# Replace these with questions about YOUR documents.
# ground_truth = what the correct answer should contain
# (used to measure Context Recall — did we retrieve the right info?)
# ══════════════════════════════════════════════════════════════
TEST_DATASET = [
    {
        "question": "What is hybrid search and how does it combine dense and sparse retrieval?",
        "ground_truth": (
            "Hybrid search combines dense (semantic) and sparse (keyword/BM25) retrieval "
            "for better results. Dense vectors capture meaning like synonyms and conceptual "
            "similarity. Sparse vectors (BM25) excel at exact keyword matching for error codes, "
            "names, and specific terms. By combining both, hybrid search handles a wider range "
            "of queries than either method alone."
        ),
    },
    {
        "question": "What is HyDE and how does it improve retrieval?",
        "ground_truth": (
            "HyDE (Hypothetical Document Embeddings) is a retrieval technique that generates "
            "a hypothetical answer to the user's question before searching. The hypothesis is "
            "embedded and used as the search query instead of the original question. This works "
            "because answer-shaped text is closer in vector space to actual document chunks than "
            "question-shaped text."
        ),
    },
    {
        "question": "How do you handle API rate limiting errors?",
        "ground_truth": (
            "Rate limiting occurs when too many API requests are sent in a short period. "
            "APIs enforce rate limits using techniques like token buckets and sliding windows. "
            "When rate limited, you receive HTTP 429 (Too Many Requests). The recommended "
            "solution is exponential backoff: wait 1s, then 2s, then 4s, with jitter added "
            "to avoid thundering herd problems."
        ),
    },
    {
        "question": "What is multi-query retrieval and why is it useful?",
        "ground_truth": (
            "Multi-Query retrieval generates multiple variations of the user's question "
            "using different vocabulary and phrasing. Each variation retrieves its own set "
            "of chunks, and the results are merged with deduplication. This captures "
            "documents that use different terminology than the original query."
        ),
    },
    {
        "question": "Why must Pinecone use dotproduct metric for hybrid search?",
        "ground_truth": (
            "For hybrid search, dot product metric is required because it allows combining "
            "dense and sparse scores. Vector databases like Pinecone use approximate nearest "
            "neighbor algorithms to find similar vectors efficiently. Key metrics include "
            "cosine similarity, Euclidean distance, and dot product."
        ),
    },
]


# ══════════════════════════════════════════════════════════════
# RUN PIPELINE ON TEST DATASET
# ══════════════════════════════════════════════════════════════
def run_pipeline_on_dataset(
    dataset: list[dict],
    use_hyde: bool = True,
    use_multi_query: bool = True,
    alpha: float = 0.5,
    top_k: int = 5,
    verbose: bool = True,
) -> dict:
    """
    Run the RAG pipeline on every question in the dataset.
    Returns dict with lists: questions, answers, contexts, ground_truths.
    """
    questions = []
    answers = []
    contexts = []
    ground_truths = []

    total = len(dataset)
    for i, entry in enumerate(dataset, 1):
        question = entry["question"]
        ground_truth = entry["ground_truth"]

        if verbose:
            print(f"  [{i}/{total}] {question[:60]}...")

        # Retrieve
        chunks = retrieve(
            question,
            use_hyde=use_hyde,
            use_multi_query=use_multi_query,
            alpha=alpha,
            top_k=top_k,
            verbose=False,
        )

        # Generate answer
        answer = generate_answer(question, chunks)

        # Collect context strings
        context_texts = [c["text"] for c in chunks]

        questions.append(question)
        answers.append(answer)
        contexts.append(context_texts)
        ground_truths.append(ground_truth)

        if verbose:
            print(f"       → {len(chunks)} chunks, answer: {answer[:80]}...")

        # Small delay to avoid rate limiting
        time.sleep(0.5)

    return {
        "questions": questions,
        "answers": answers,
        "contexts": contexts,
        "ground_truths": ground_truths,
    }


# ══════════════════════════════════════════════════════════════
# RAGAs EVALUATION
# ══════════════════════════════════════════════════════════════
def evaluate_with_ragas(pipeline_results: dict) -> dict[str, float]:
    """
    Evaluate pipeline results using RAGAs.
    Returns dict with faithfulness, answer_relevancy, context_recall scores.

    Falls back to manual Gemini-based scoring if RAGAs import fails.
    """
    try:
        return _evaluate_ragas_library(pipeline_results)
    except Exception as e:
        print(f"  ⚠️  RAGAs library evaluation failed: {e}")
        print(f"  ↳  Falling back to manual Gemini-based evaluation...")
        return _evaluate_manual(pipeline_results)


def _evaluate_ragas_library(pipeline_results: dict) -> dict[str, float]:
    """Evaluate using the RAGAs library with Gemini as the judge LLM."""
    from ragas import evaluate as ragas_evaluate
    from ragas.metrics import Faithfulness, ResponseRelevancy, ContextRecall
    from ragas import EvaluationDataset, SingleTurnSample
    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings

    # Create LangChain wrappers for RAGAs
    evaluator_llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(
            model=LLM_MODEL,
            google_api_key=GOOGLE_API_KEY,
            temperature=0.0,
        )
    )
    evaluator_embeddings = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(
            model=EMBEDDING_MODEL,
            google_api_key=GOOGLE_API_KEY,
        )
    )

    # Build RAGAs samples
    samples = []
    for i in range(len(pipeline_results["questions"])):
        sample = SingleTurnSample(
            user_input=pipeline_results["questions"][i],
            response=pipeline_results["answers"][i],
            retrieved_contexts=pipeline_results["contexts"][i],
            reference=pipeline_results["ground_truths"][i],
        )
        samples.append(sample)

    eval_dataset = EvaluationDataset(samples=samples)

    # Define metrics
    metrics = [
        Faithfulness(llm=evaluator_llm),
        ResponseRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
        ContextRecall(llm=evaluator_llm),
    ]

    # Run evaluation
    print("  🔬 Running RAGAs evaluation (this may take a minute)...")
    result = ragas_evaluate(
        dataset=eval_dataset,
        metrics=metrics,
    )

    # Extract scores
    scores = {}
    result_dict = result.to_pandas().mean(numeric_only=True).to_dict()

    # Map RAGAs column names to our display names
    name_map = {
        "faithfulness": "faithfulness",
        "response_relevancy": "answer_relevancy",
        "context_recall": "context_recall",
    }

    for ragas_name, display_name in name_map.items():
        if ragas_name in result_dict:
            val = result_dict[ragas_name]
            scores[display_name] = float(val) if val == val else 0.0  # handle NaN
        else:
            scores[display_name] = 0.0

    return scores


def _evaluate_manual(pipeline_results: dict) -> dict[str, float]:
    """
    Manual evaluation using Gemini as the judge.
    Implements the same three metrics as RAGAs without the library dependency.
    """
    faithfulness_scores = []
    relevancy_scores = []
    recall_scores = []

    total = len(pipeline_results["questions"])

    for i in range(total):
        question = pipeline_results["questions"][i]
        answer = pipeline_results["answers"][i]
        contexts = pipeline_results["contexts"][i]
        ground_truth = pipeline_results["ground_truths"][i]
        context_str = "\n".join(contexts) if contexts else "(no context)"

        # ── Faithfulness ──
        faith_prompt = f"""You are an evaluation judge. Score the FAITHFULNESS of the answer.
Faithfulness means: every claim in the answer must be supported by the provided context.
Claims that are not backed by the context count as hallucination.

Context:
{context_str}

Answer:
{answer}

Score from 0.0 to 1.0 where:
- 1.0 = every claim in the answer is supported by the context
- 0.0 = the answer is entirely hallucinated / not supported
Output ONLY a single decimal number, nothing else."""

        # ── Answer Relevancy ──
        rel_prompt = f"""You are an evaluation judge. Score the ANSWER RELEVANCY.
Answer Relevancy means: does the answer directly address the question that was asked?
An answer that is factually correct but off-topic should score low.

Question:
{question}

Answer:
{answer}

Score from 0.0 to 1.0 where:
- 1.0 = the answer perfectly addresses the question
- 0.0 = the answer is completely off-topic
Output ONLY a single decimal number, nothing else."""

        # ── Context Recall ──
        recall_prompt = f"""You are an evaluation judge. Score the CONTEXT RECALL.
Context Recall means: does the retrieved context contain all the information
needed to produce the ground truth answer?

Ground Truth (what the answer should contain):
{ground_truth}

Retrieved Context:
{context_str}

Score from 0.0 to 1.0 where:
- 1.0 = the context contains ALL information from the ground truth
- 0.0 = the context contains NONE of the ground truth information
Output ONLY a single decimal number, nothing else."""

        try:
            f_resp = gemini_llm.generate_content(faith_prompt)
            f_score = _parse_score(f_resp.text)
            faithfulness_scores.append(f_score)
        except Exception:
            faithfulness_scores.append(0.0)

        time.sleep(0.3)

        try:
            r_resp = gemini_llm.generate_content(rel_prompt)
            r_score = _parse_score(r_resp.text)
            relevancy_scores.append(r_score)
        except Exception:
            relevancy_scores.append(0.0)

        time.sleep(0.3)

        try:
            c_resp = gemini_llm.generate_content(recall_prompt)
            c_score = _parse_score(c_resp.text)
            recall_scores.append(c_score)
        except Exception:
            recall_scores.append(0.0)

        time.sleep(0.3)

    return {
        "faithfulness": sum(faithfulness_scores) / len(faithfulness_scores) if faithfulness_scores else 0.0,
        "answer_relevancy": sum(relevancy_scores) / len(relevancy_scores) if relevancy_scores else 0.0,
        "context_recall": sum(recall_scores) / len(recall_scores) if recall_scores else 0.0,
    }


def _parse_score(text: str) -> float:
    """Parse a float score from LLM output."""
    text = text.strip()
    # Find the first decimal number in the text
    match = re.search(r'(\d+\.?\d*)', text)
    if match:
        val = float(match.group(1))
        return min(max(val, 0.0), 1.0)  # clamp to [0, 1]
    return 0.0


# ══════════════════════════════════════════════════════════════
# DISPLAY RESULTS
# ══════════════════════════════════════════════════════════════
def display_scores(config_name: str, scores: dict[str, float]):
    """Pretty-print evaluation scores."""
    avg = sum(scores.values()) / len(scores) if scores else 0.0

    def _indicator(s: float) -> str:
        if s >= 0.75:
            return "✅"
        elif s >= 0.5:
            return "⚠️"
        else:
            return "❌"

    print(f"\nRESULTS: {config_name}")
    print("─" * 60)
    print(f"  Faithfulness:     {scores.get('faithfulness', 0):.4f}  {_indicator(scores.get('faithfulness', 0))}")
    print(f"  Answer Relevancy: {scores.get('answer_relevancy', 0):.4f}  {_indicator(scores.get('answer_relevancy', 0))}")
    print(f"  Context Recall:   {scores.get('context_recall', 0):.4f}  {_indicator(scores.get('context_recall', 0))}")
    print(f"  {'─'*28}")
    print(f"  Average:          {avg:.4f}")
    print()


# ══════════════════════════════════════════════════════════════
# CONFIGURATION COMPARISON
# ══════════════════════════════════════════════════════════════
CONFIGS = [
    {
        "name": "A — Standard Hybrid (α=0.5)",
        "use_hyde": False,
        "use_multi_query": False,
        "alpha": 0.5,
    },
    {
        "name": "B — Hybrid + HyDE (α=0.5)",
        "use_hyde": True,
        "use_multi_query": False,
        "alpha": 0.5,
    },
    {
        "name": "C — Keyword-heavy (α=0.2)",
        "use_hyde": False,
        "use_multi_query": False,
        "alpha": 0.2,
    },
    {
        "name": "D — Semantic-heavy (α=0.8)",
        "use_hyde": False,
        "use_multi_query": False,
        "alpha": 0.8,
    },
    {
        "name": "E — HyDE + Semantic-heavy (α=0.8)",
        "use_hyde": True,
        "use_multi_query": False,
        "alpha": 0.8,
    },
]


def evaluate_config(dataset: list[dict] = TEST_DATASET) -> list[dict]:
    """
    Run evaluation across all CONFIGS and produce a comparison table.
    Returns list of {name, scores} dicts.
    """
    all_results = []

    for cfg in CONFIGS:
        name = cfg["name"]
        print(f"\n{'='*60}")
        print(f"  Evaluating: {name}")
        print(f"{'='*60}")

        pipeline_results = run_pipeline_on_dataset(
            dataset,
            use_hyde=cfg["use_hyde"],
            use_multi_query=cfg["use_multi_query"],
            alpha=cfg["alpha"],
            top_k=TOP_K,
            verbose=True,
        )

        scores = evaluate_with_ragas(pipeline_results)
        display_scores(name, scores)

        all_results.append({"name": name, "scores": scores})

    # ── Comparison table ──
    print("\n")
    print("CONFIGURATION COMPARISON TABLE")
    print("─" * 75)
    header = f"{'Config':<45} {'Faith':>7} {'Relevancy':>10} {'Recall':>8} {'Average':>8}"
    print(header)
    print("─" * 75)

    best_avg = -1
    best_name = ""

    for r in all_results:
        s = r["scores"]
        avg = sum(s.values()) / len(s) if s else 0.0
        faith = s.get("faithfulness", 0)
        rel = s.get("answer_relevancy", 0)
        rec = s.get("context_recall", 0)

        marker = ""
        if avg > best_avg:
            best_avg = avg
            best_name = r["name"]

        print(f"{r['name']:<45} {faith:>7.4f} {rel:>10.4f} {rec:>8.4f} {avg:>8.4f}")

    # Mark the best one
    print("─" * 75)
    print(f"  ← BEST: {best_name} (avg: {best_avg:.4f})")
    print()

    return all_results


# ══════════════════════════════════════════════════════════════
# SAVE RESULTS TO JSON
# ══════════════════════════════════════════════════════════════
def save_results(results: list[dict] | dict, suffix: str = ""):
    """Save evaluation results to a timestamped JSON file."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"eval_results_{timestamp}{suffix}.json"

    output = {
        "timestamp": datetime.now().isoformat(),
        "config": {
            "top_k": TOP_K,
            "alpha": ALPHA,
            "embedding_model": EMBEDDING_MODEL,
            "llm_model": LLM_MODEL,
        },
        "results": results,
    }

    filepath = os.path.join(os.path.dirname(os.path.abspath(__file__)), filename)
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    print(f"📁 Results saved to: {filename}")
    return filepath


# ══════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════
def main():
    print("=" * 60)
    print("  HYBRID RAG — EVALUATION PIPELINE (RAGAs)")
    print("  Faithfulness · Answer Relevancy · Context Recall")
    print("=" * 60)
    print(f"\n  Config:  TOP_K={TOP_K}, ALPHA={ALPHA}")
    print(f"  Model:   {LLM_MODEL}")
    print(f"  Embed:   {EMBEDDING_MODEL}")
    print(f"  Dataset: {len(TEST_DATASET)} test questions")
    print()

    # Check for --compare flag
    compare_mode = "--compare" in sys.argv

    if compare_mode:
        # ── Full configuration comparison ──
        print("🔄 Running full configuration comparison...")
        print("   This will test 5 configurations × your test dataset.")
        print("   Estimated time: 3–8 minutes depending on dataset size.\n")

        all_scores = evaluate_config(TEST_DATASET)
        save_results(all_scores, suffix="_comparison")

    else:
        # ── Default: single evaluation with current config ──
        config_name = f"Hybrid"
        parts = ["Hybrid"]
        if USE_HYDE:
            parts.append("HyDE")
        if USE_MULTI_QUERY:
            parts.append("MultiQuery")
        config_name = " + ".join(parts) + f" (α={ALPHA})"

        print(f"  Mode: {config_name}")
        print(f"\n{'─'*60}")
        print("  Running pipeline on test dataset...\n")

        pipeline_results = run_pipeline_on_dataset(
            TEST_DATASET,
            use_hyde=USE_HYDE,
            use_multi_query=USE_MULTI_QUERY,
            alpha=ALPHA,
            top_k=TOP_K,
            verbose=True,
        )

        print(f"\n{'─'*60}")
        print("  Scoring with RAGAs...\n")

        scores = evaluate_with_ragas(pipeline_results)
        display_scores(config_name, scores)

        # Save
        result_data = {
            "config_name": config_name,
            "use_hyde": USE_HYDE,
            "use_multi_query": USE_MULTI_QUERY,
            "alpha": ALPHA,
            "scores": scores,
            "details": {
                "questions": pipeline_results["questions"],
                "answers": pipeline_results["answers"],
                "num_contexts": [len(c) for c in pipeline_results["contexts"]],
            },
        }
        save_results(result_data)

        # ── Recommendations ──
        print("📋 Recommendations:")
        if scores.get("context_recall", 1) < 0.7:
            print("   ⚠️  Context Recall is low — retriever is missing relevant chunks.")
            print("       → Try: increase TOP_K, enable HyDE or Multi-Query, adjust ALPHA")
        if scores.get("faithfulness", 1) < 0.7:
            print("   ⚠️  Faithfulness is low — LLM may be hallucinating.")
            print("       → Try: lower temperature, tighten generation prompt")
        if scores.get("answer_relevancy", 1) < 0.7:
            print("   ⚠️  Answer Relevancy is low — LLM may be going off-topic.")
            print("       → Try: improve generation prompt, lower temperature")
        if all(v >= 0.75 for v in scores.values()):
            print("   ✅ All scores look good! Your pipeline is performing well.")
        print()

        print("💡 Tip: Run `python evaluate_pipeline.py --compare` to test all")
        print("   configurations side-by-side and find the best one.")

    print("\nDone!")


if __name__ == "__main__":
    main()
