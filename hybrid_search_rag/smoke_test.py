"""Quick smoke test for hybrid search."""
import os
from dotenv import load_dotenv
from pinecone import Pinecone
import google.generativeai as genai

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
pc = Pinecone(api_key=os.getenv("PINECONE_API_KEY"))
index = pc.Index("hybrid-rag-index")

# Test embedding
emb = genai.embed_content(
    model="models/gemini-embedding-001",
    content="What is hybrid search?",
    task_type="retrieval_query"
)["embedding"]
print(f"Embedding dim: {len(emb)}")

# Test query
result = index.query(vector=emb, top_k=3, include_metadata=True)
print(f"Matches: {len(result.matches)}")
for m in result.matches:
    text = m.metadata.get("text", "")[:80]
    print(f"  [{m.score:.4f}] {text}...")

print("\nSmoke test PASSED!")
