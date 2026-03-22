import logging
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# Configure logging
logger = logging.getLogger(__name__)

# File size limit: 500MB
MAX_FILE_SIZE = 500 * 1024 * 1024  # 500MB

from config import settings
from crud import Stats, delete_all, delete_by_filter, delete_by_id, get_stats
from ingestion import IngestionResult, ingest_text, ingest_upload
from inference import ChatRequest, ChatResponse, chat

app = FastAPI(title="RAG System Backend", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allow all origins for local development to prevent port conflicts
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class TextIngestRequest(BaseModel):
    text: str
    metadata: Optional[Dict[str, Any]] = None


class QueryRequest(BaseModel):
    query: str


class FilterDeleteRequest(BaseModel):
    filter: Dict[str, Any]


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/create/upload", response_model=IngestionResult)
async def create_upload(file: UploadFile = File(...)) -> IngestionResult:
    """
    Upload and ingest a document (PDF, TXT, DOCX).
    Validates file type, size, and processes the document.
    """
    logger.info(f"Received upload request for file: {file.filename}")
    
    # STEP 2.1: Validate filename exists
    if not file.filename:
        logger.warning("Upload request missing filename")
        raise HTTPException(status_code=400, detail="Filename is required")
    
    # STEP 2.2: Validate file type
    allowed_extensions = {".pdf", ".txt", ".docx", ".xlsx", ".xls", ".csv"}
    filename_lower = file.filename.lower()
    if not any(filename_lower.endswith(ext) for ext in allowed_extensions):
        logger.warning(f"Unsupported file type: {file.filename}")
        raise HTTPException(
            status_code=400, 
            detail=f"Only {', '.join(allowed_extensions).replace('.', '').upper()} files are supported"
        )
    
    # STEP 2.3: Validate file size
    # Read file content to check size (will be read again in ingestion, but needed for validation)
    # Note: We read here to validate size, then reset file pointer so ingestion can read it again
    content = await file.read()
    await file.seek(0)  # Reset file pointer using UploadFile's async method
    
    if len(content) > MAX_FILE_SIZE:
        logger.warning(f"File too large: {file.filename} ({len(content)} bytes)")
        raise HTTPException(
            status_code=400,
            detail=f"File too large. Maximum size is {MAX_FILE_SIZE / (1024 * 1024):.0f}MB"
        )
    
    logger.debug(f"File validation passed: {file.filename} ({len(content)} bytes)")
    
    # STEP 2.4: Call ingestion function directly
    try:
        result = ingest_upload(file)
        logger.info(f"Successfully ingested file: {file.filename}, created {result.chunks_indexed} chunks")
        return result
    except ValueError as e:
        # Handle empty document error
        logger.error(f"Validation error: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        # Handle other errors
        logger.error(f"Error ingesting file {file.filename}: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Error processing file: {str(e)}")


@app.post("/create/text", response_model=IngestionResult)
async def create_text(payload: TextIngestRequest) -> IngestionResult:
    return ingest_text(payload.text, metadata=payload.metadata)


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(payload: ChatRequest) -> ChatResponse:
    try:
        return await chat(payload)
    except Exception as e:
        logger.error(f"Error in chat endpoint: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Chat error: {str(e)}")


@app.post("/read/query", response_model=ChatResponse)
async def read_query(payload: QueryRequest) -> ChatResponse:
    """
    Simpler query endpoint that wraps /chat without history.
    """
    chat_request = ChatRequest(question=payload.query, history=[])
    return await chat(chat_request)


@app.get("/read/stats", response_model=Stats)
async def read_stats() -> Stats:
    return get_stats()


@app.delete("/delete/all")
async def delete_all_endpoint() -> Dict[str, str]:
    delete_all()
    return {"status": "ok"}


@app.delete("/delete/document/{document_id}")
async def delete_document(document_id: str) -> Dict[str, str]:
    delete_by_id(document_id)
    return {"status": "ok"}


@app.delete("/delete/filter")
async def delete_by_filter_endpoint(payload: FilterDeleteRequest) -> Dict[str, str]:
    delete_by_filter(payload.filter)
    return {"status": "ok"}


@app.get("/")
def root():
    return {"message": "RAG backend is running", "docs_url": "/docs"}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8001, reload=True)

