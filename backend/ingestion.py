import io
import logging
import uuid
from typing import List, Tuple

from fastapi import UploadFile
from pydantic import BaseModel

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker

from pinecone import Pinecone

from config import settings

# Configure logging
logger = logging.getLogger(__name__)


class IngestionResult(BaseModel):
    document_id: str
    chunks_indexed: int


def _load_file_content(file: UploadFile) -> str:
    """
    Load text content from supported file types.
    Uses in-memory parsing (no temp files needed).
    """
    filename = file.filename or "uploaded"
    
    # Read file content into memory
    content = file.file.read()
    logger.debug(f"Loaded file: {filename}, size: {len(content)} bytes")

    if filename.lower().endswith(".pdf"):
        from pypdf import PdfReader

        # Use BytesIO to read PDF from memory
        reader = PdfReader(io.BytesIO(content))
        texts = [page.extract_text() or "" for page in reader.pages]
        text = "\n\n".join(texts)
        logger.debug(f"Extracted {len(texts)} pages from PDF, total text length: {len(text)} chars")
        return text

    if filename.lower().endswith(".docx"):
        import docx  # python-docx

        # Use BytesIO to read DOCX from memory
        doc = docx.Document(io.BytesIO(content))
        text = "\n".join(p.text for p in doc.paragraphs)
        logger.debug(f"Extracted {len(doc.paragraphs)} paragraphs from DOCX, total text length: {len(text)} chars")
        return text

    if filename.lower().endswith((".xlsx", ".xls")):
        import pandas as pd

        # Read Excel from memory
        # We use BytesIO to wrap the bytes content
        df_dict = pd.read_excel(io.BytesIO(content), sheet_name=None)
        
        texts = []
        for sheet_name, df in df_dict.items():
            texts.append(f"Sheet: {sheet_name}")
            # Convert dataframe to a string representation (markdown-like or comma separated)
            # CSV format is often good for RAG as it preserves structure
            texts.append(df.to_csv(index=False))
            
        text = "\n\n".join(texts)
        logger.debug(f"Extracted {len(df_dict)} sheets from Excel, total text length: {len(text)} chars")
        return text

    if filename.lower().endswith(".csv"):
        import pandas as pd
        
        # Read CSV from memory
        df = pd.read_csv(io.BytesIO(content))
        text = df.to_csv(index=False)
        logger.debug(f"Extracted CSV content, total text length: {len(text)} chars")
        return text

    # Fallback: treat as plain text
    text = content.decode("utf-8", errors="ignore")
    logger.debug(f"Decoded TXT file, total text length: {len(text)} chars")
    return text


def _split_text(text: str, document_id: str, filename: str) -> List[Document]:
    if settings.USE_SEMANTIC_CHUNKING:
        logger.info(f"Using semantic chunking for {filename}")
        from embeddings_factory import get_embeddings
            
        embeddings = get_embeddings(
            provider=settings.EMBEDDING_PROVIDER,
            model_name=settings.EMBEDDING_MODEL_NAME,
            api_key=settings.get_embedding_api_key(),
            dimension=settings.EMBEDDING_DIMENSION,
            device=settings.EMBEDDING_DEVICE,
        )
        splitter = SemanticChunker(
            embeddings, 
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=settings.SEMANTIC_CHUNKING_THRESHOLD
        )
    else:
        logger.debug(f"Using recursive character splitting for {filename}")
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
        )
        
    docs = splitter.create_documents(
        texts=[text],
        metadatas=[{"document_id": document_id, "filename": filename}],
    )
    # Enrich with chunk ids
    for i, d in enumerate(docs):
        d.metadata["chunk_id"] = f"{document_id}-{i}"
    return docs


def _upsert_to_pinecone(docs: List[Document]):
    """Manual upsert using raw Pinecone client."""
    pc = Pinecone(api_key=settings.PINECONE_API_KEY)
    
    # Ensure index
    if settings.PINECONE_INDEX_NAME not in pc.list_indexes().names():
        pc.create_index(
            name=settings.PINECONE_INDEX_NAME,
            dimension=settings.get_pinecone_dimension(),
            metric="cosine",
            spec={"serverless": {"cloud": "aws", "region": "us-east-1"}},
        )
    
    index = pc.Index(settings.PINECONE_INDEX_NAME)
    
    # Get embeddings
    from embeddings_factory import get_embeddings
    embeddings = get_embeddings(
        provider=settings.EMBEDDING_PROVIDER,
        model_name=settings.EMBEDDING_MODEL_NAME,
        api_key=settings.get_embedding_api_key(),
        dimension=settings.EMBEDDING_DIMENSION,
    )
    
    # Batch upsert
    batch_size = 100
    for i in range(0, len(docs), batch_size):
        batch = docs[i:i + batch_size]
        texts = [d.page_content for d in batch]
        # langchain embeddings return List[List[float]] for embed_documents
        vectors = embeddings.embed_documents(texts)
        
        upsert_data = []
        for doc, vec in zip(batch, vectors):
            upsert_data.append({
                "id": doc.metadata["chunk_id"],
                "values": vec,
                "metadata": {**doc.metadata, "text": doc.page_content}
            })
        index.upsert(vectors=upsert_data)



def ingest_upload(file: UploadFile, extra_metadata: dict | None = None) -> IngestionResult:
    """
    Ingest an uploaded file: parse, chunk, embed, and store in Pinecone.
    """
    logger.info(f"Processing file: {file.filename}")
    
    # Generate unique document ID (UUID v4)
    document_id = str(uuid.uuid4())
    logger.debug(f"Generated document_id: {document_id}")
    
    # Load file content as text
    text = _load_file_content(file)
    
    # Validate that document contains extractable text
    if not text.strip():
        error_msg = f"Document '{file.filename}' contains no extractable text"
        logger.warning(error_msg)
        raise ValueError(error_msg)
    
    # Get filename
    filename = file.filename or document_id
    
    # Split text into chunks
    docs = _split_text(text, document_id=document_id, filename=filename)
    logger.info(f"Created {len(docs)} chunks from document")

    # Add extra metadata if provided
    if extra_metadata:
        for d in docs:
            d.metadata.update(extra_metadata)
        logger.debug(f"Added extra metadata: {extra_metadata}")

    # Get vector store and add documents
    logger.debug("Getting vector store and embedding documents...")
    _upsert_to_pinecone(docs)
    logger.info(f"Successfully indexed {len(docs)} chunks in Pinecone")

    return IngestionResult(document_id=document_id, chunks_indexed=len(docs))


def ingest_text(text: str, metadata: dict | None = None) -> IngestionResult:
    """
    Ingest raw text (no file).
    """
    document_id = str(uuid.uuid4())
    filename = metadata.get("filename") if metadata else f"text-{document_id}"
    docs = _split_text(text, document_id=document_id, filename=filename)

    if metadata:
        for d in docs:
            d.metadata.update(metadata)

    _upsert_to_pinecone(docs)

    return IngestionResult(document_id=document_id, chunks_indexed=len(docs))

