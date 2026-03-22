import time
from typing import List, Literal, Optional, Tuple
from operator import itemgetter

from pydantic import BaseModel

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough
from langchain_core.documents import Document

from langchain_google_genai import ChatGoogleGenerativeAI

from pinecone import Pinecone


from config import settings


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ChatRequest(BaseModel):
    question: str
    history: List[ChatTurn] = []


class SourceChunk(BaseModel):
    document_id: str
    filename: Optional[str] = None
    chunk_id: Optional[str] = None
    score: Optional[float] = None
    snippet: str


class ChatMetrics(BaseModel):
    routing_time_ms: Optional[float] = None
    retrieval_time_ms: float
    generation_time_ms: float
    total_time_ms: float

class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceChunk]
    tool_used: Literal["rag", "search"]
    routing_reasoning: Optional[str] = None
    metrics: Optional[ChatMetrics] = None


# --- Global Singletons for Ultra-Low Latency ---
_CACHED_OBJECTS = {}

def _get_pinecone_index():
    """Get the raw Pinecone index."""
    if "pinecone_index" not in _CACHED_OBJECTS:
        pc = Pinecone(api_key=settings.PINECONE_API_KEY)
        _CACHED_OBJECTS["pinecone_index"] = pc.Index(settings.PINECONE_INDEX_NAME)
    return _CACHED_OBJECTS["pinecone_index"]


def _get_llm() -> ChatGoogleGenerativeAI:
    """Cached singleton of the LLM."""
    if "llm" not in _CACHED_OBJECTS:
        _CACHED_OBJECTS["llm"] = ChatGoogleGenerativeAI(
            model=settings.MODEL_NAME,
            temperature=settings.TEMPERATURE,
            google_api_key=settings.GOOGLE_API_KEY,
        )
    return _CACHED_OBJECTS["llm"]


async def _retrieve_docs(query: str, k: int = None) -> List[Document]:
    """Retrieve documents directly from Pinecone."""
    if k is None:
        k = settings.RERANK_RETRIEVE_COUNT if settings.USE_RERANKER else settings.TOP_K
        
    # Get embeddings
    from embeddings_factory import get_embeddings
    embeddings = get_embeddings(
        provider=settings.EMBEDDING_PROVIDER,
        model_name=settings.EMBEDDING_MODEL_NAME,
        api_key=settings.get_embedding_api_key(),
        dimension=settings.EMBEDDING_DIMENSION,
    )
    
    query_vec = embeddings.embed_query(query)
    index = _get_pinecone_index()
    
    res = index.query(vector=query_vec, top_k=k, include_metadata=True)
    
    docs = []
    for match in res.get("matches", []):
        metadata = match.get("metadata", {})
        text = metadata.pop("text", "")
        # Add score to metadata
        metadata["relevance_score"] = match.get("score", 0.0)
        docs.append(Document(page_content=text, metadata=metadata))
        
    if settings.USE_RERANKER and docs:
        return await _rerank_docs(query, docs)
    
    return docs


async def _rerank_docs(query: str, docs: List[Document]) -> List[Document]:
    """Manually rerank docs using Cohere."""
    try:
        import cohere
        co = cohere.Client(settings.COHERE_API_KEY)
        
        doc_texts = [d.page_content for d in docs]
        rerank_res = co.rerank(
            query=query,
            documents=doc_texts,
            top_n=settings.RERANKER_TOP_N,
            model=settings.RERANKER_MODEL
        )
        
        reranked = []
        for result in rerank_res.results:
            orig_doc = docs[result.index]
            orig_doc.metadata["relevance_score"] = result.relevance_score
            reranked.append(orig_doc)
        return reranked
    except Exception as e:
        print(f"Reranking error: {e}")
        return docs[:settings.TOP_K]


def _get_prompt_template() -> ChatPromptTemplate:
    """Cached singleton of the prompt template."""
    if "prompt" not in _CACHED_OBJECTS:
        system_prompt = (
            "You are a helpful AI assistant that answers questions strictly based on the "
            "provided context. If the answer is not in the context, say you don't know. "
            "Always be concise and cite the sources when possible."
        )
        _CACHED_OBJECTS["prompt"] = ChatPromptTemplate.from_messages([
            ("system", system_prompt),
            MessagesPlaceholder(variable_name="history"),
            ("human", "Question: {question}\n\nContext:\n{context}"),
        ])
    return _CACHED_OBJECTS["prompt"]



class RoutingDecision(BaseModel):
    tool: Literal["rag", "search"]
    reasoning: str
    search_query: str

ROUTER_PROMPT = """You are a query routing expert. Classify the question and select the optimal retrieval tool.

ROUTING RULES:

🔹 RAG (Pinecone/Internal DB):
- Internal docs, policies, codebase
- Private company knowledge
- Indexed technical documentation
- Keywords: "our", "internal", "company"

🔹 SEARCH (Google/Tavily):
- Current events, news, real-time data
- Public information, general facts
- Recent developments (post-knowledge cutoff)
- Verification of public claims

EXAMPLES:

Q: "What is our employee onboarding process?"
→ {{"tool": "rag", "reasoning": "Company-specific internal process", "search_query": "employee onboarding process steps"}}

Q: "Who won the 2024 US election?"
→ {{"tool": "search", "reasoning": "Recent current event requiring up-to-date info", "search_query": "2024 US election winner results"}}

Q: "Explain our API authentication flow"
→ {{"tool": "rag", "reasoning": "Technical documentation in internal knowledge base", "search_query": "API authentication flow implementation"}}

Q: "What is the current stock price of Tesla?"
→ {{"tool": "search", "reasoning": "Real-time financial data", "search_query": "Tesla stock price today"}}

NOW ROUTE THIS QUERY:
"{question}"

Return ONLY valid JSON with: tool, reasoning, search_query
"""

async def _google_search(query: str, num_results: int = 5) -> str:
    """Perform a search and return the results as a string."""
    try:
        from duckduckgo_search import DDGS
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=num_results))
            return "\n\n".join(f"Title: {r['title']}\nSnippet: {r['body']}" for r in results)
    except Exception as e:
        return f"Error performing search: {str(e)}"

async def _route_query(question: str) -> RoutingDecision:
    """Use the LLM to decide the routing path."""
    llm = _get_llm()
    # We use a structured output approach or manual parsing.
    # Manual parsing for robustness with the user-provided prompt.
    prompt = ROUTER_PROMPT.format(question=question)
    
    # We can try using with_structured_output if the model supports it
    try:
        structured_llm = llm.with_structured_output(RoutingDecision)
        decision = await structured_llm.ainvoke(prompt)
        return decision
    except Exception:
        # Fallback to manual parsing if structured output fails
        response = await llm.ainvoke(prompt)
        content = response.content
        import json
        import re
        # Find JSON block
        match = re.search(r'\{.*\}', content, re.DOTALL)
        if match:
            data = json.loads(match.group())
            return RoutingDecision(**data)
        raise ValueError(f"Failed to parse routing decision: {content}")

def _history_to_messages(history: List[ChatTurn]):
    messages = []
    for turn in history:
        if turn.role == "user":
            messages.append(HumanMessage(content=turn.content))
        else:
            messages.append(AIMessage(content=turn.content))
    return messages


async def chat(request: ChatRequest) -> ChatResponse:
    """
    Main RAG chat entry point: uses routing + retrieval (RAG/Search) + Gemini chat model.
    """
    start_total = time.time()
    
    # 1. Route the question
    start_routing = time.time()
    decision = await _route_query(request.question)
    routing_time = (time.time() - start_routing) * 1000
    
    source_type: Literal["RAG", "SEARCH"] = "RAG" if decision.tool == "rag" else "SEARCH"
    sources: List[SourceChunk] = []
    context_text = ""
    
    # 2. Retrieve context based on routing decision
    start_retrieval = time.time()
    if decision.tool == "rag":
        # Use the search_query from the router decision
        docs = await _retrieve_docs(decision.search_query)
        
        for doc in docs:
            md = doc.metadata or {}
            score = md.get("relevance_score", 0.0)
            sources.append(
                SourceChunk(
                    document_id=md.get("document_id", "unknown"),
                    filename=md.get("filename"),
                    chunk_id=md.get("chunk_id"),
                    score=float(score),
                    snippet=doc.page_content[:500],
                )
            )
        context_parts = [doc.page_content for doc in docs]
        context_text = "\n\n---\n\n".join(context_parts)
        source_type = "RAG"

    else:
        # SEARCH path
        search_results = await _google_search(decision.search_query)
        context_text = search_results
        sources.append(
            SourceChunk(
                document_id="web_search",
                filename="Web Search Results",
                snippet=search_results[:500],
            )
        )
        source_type = "SEARCH"
    
    retrieval_time = (time.time() - start_retrieval) * 1000
    
    # 3. Generate answer
    llm = _get_llm()
    
    system_prompt = (
        f"You are a helpful AI assistant. Answer the user's question using the provided context from {source_type}. "
        "If the answer is not in the context, use your general knowledge but mention that it was not in the provided sources. "
        "Always be concise and cite the sources when possible."
    )
    
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder(variable_name="history"),
        ("human", "Question: {question}\n\nContext:\n{context}"),
    ])
    
    messages_history = _history_to_messages(request.history)
    start_gen = time.time()
    prompt_value = await prompt_template.ainvoke({
        "question": request.question,
        "context": context_text,
        "history": messages_history
    })
    
    answer_msg: AIMessage = await llm.ainvoke(prompt_value)
    generation_time = (time.time() - start_gen) * 1000

    # 4. Extract and normalize answer text
    answer_text = answer_msg.content
    if isinstance(answer_text, list):
        answer_text = "".join(part.get("text", "") if isinstance(part, dict) else str(part) for part in answer_text)
    elif isinstance(answer_text, dict):
        answer_text = answer_text.get("text", str(answer_text))
    elif not isinstance(answer_text, str):
        answer_text = str(answer_text)
    
    total_time = (time.time() - start_total) * 1000
    
    metrics = ChatMetrics(
        routing_time_ms=routing_time,
        retrieval_time_ms=retrieval_time,
        generation_time_ms=generation_time,
        total_time_ms=total_time
    )
    
    return ChatResponse(
        answer=answer_text, 
        sources=sources, 
        tool_used=decision.tool,
        routing_reasoning=decision.reasoning,
        metrics=metrics
    )

