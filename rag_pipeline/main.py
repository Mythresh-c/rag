"""
main.py — FastAPI Backend for the Enterprise Knowledge Worker RAG Pipeline

Endpoints:
    POST   /upload   — Upload a PDF, process it, store in ChromaDB
    POST   /query    — Ask a question (strategy, template, LLM selectable)
    GET    /stats    — Collection statistics (chunks, documents)
    DELETE /reset    — Clear Chrome and start fresh
    GET    /health   — Health check for Groq and Ollama backends

Run with:
    uvicorn main:app --reload --port 8000
"""

from dotenv import load_dotenv
load_dotenv()

import os
import shutil
import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from rag.document_processor import DocumentProcessor
from rag.retrieval_strategies import RetrievalManager
from rag.prompt_templates import PromptManager
from rag.llm_manager import LLMManager
from rag.evaluator import RAGEvaluator

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-28s | %(levelname)-7s | %(message)s",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Load environment & Create directories
# ---------------------------------------------------------------------------
DATA_PATH = os.getenv("DATA_PATH", "./data")
os.makedirs(DATA_PATH, exist_ok=True)

# ---------------------------------------------------------------------------
# FastAPI application
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Enterprise Knowledge Worker — RAG API",
    description="Production-ready Retrieval-Augmented Generation pipeline "
                "with multiple retrieval strategies and LLM failover.",
    version="1.0.0",
)

@app.on_event("startup")
async def startup_event():
    groq_key = os.getenv("GROQ_API_KEY", "")
    masked_key = f"{groq_key[:4]}...{groq_key[-4:]}" if len(groq_key) > 8 else "NOT SET"
    print("\n" + "="*50)
    print("STARTING FULL PIPELINE")
    print(f"Data Path: {DATA_PATH}")
    print(f"Groq API Key (masked): {masked_key}")
    print(f"Ollama Base URL: {os.getenv('OLLAMA_BASE_URL')}")
    print("="*50 + "\n")

# Allow Streamlit (or any frontend) to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Initialise RAG components (singletons for the lifetime of the server)
# ---------------------------------------------------------------------------
doc_processor = DocumentProcessor()
retrieval_manager = RetrievalManager(doc_processor.get_vectorstore())
prompt_manager = PromptManager()
llm_manager = LLMManager()
evaluator = RAGEvaluator(retrieval_manager, llm_manager)

logger.info("All RAG components initialised.")


# ---------------------------------------------------------------------------
# Pydantic request / response models
# ---------------------------------------------------------------------------
class QueryRequest(BaseModel):
    """Payload for the /query endpoint."""
    question: str
    strategy: str = "similarity"      # similarity | mmr | hybrid
    template: str = "basic"           # basic | detailed | bullet
    llm_provider: str = "auto"        # groq | ollama | auto


class QueryResponse(BaseModel):
    """Response from the /query endpoint."""
    answer: str
    question: str
    strategy: str
    template: str
    llm_used: str
    model: str
    chunks_used: int
    source_chunks: list
    failover: Optional[bool] = None


# ===========================================================================
# ENDPOINTS
# ===========================================================================

# ---- GET /test-groq -------------------------------------------------------
@app.get("/test-groq")
async def test_groq():
    """Simple endpoint to test Groq configuration without running RAG."""
    import os
    from groq import Groq
    
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or api_key == "your_groq_api_key_here":
        return {"status": "error", "message": "GROQ_API_KEY not properly configured in .env"}
        
    try:
        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            messages=[{"role": "user", "content": "Say 'hello world'"}],
            model="llama-3.3-70b-versatile",
            max_tokens=10
        )
        return {
            "status": "success",
            "message": "Groq API is reachable!",
            "response": response.choices[0].message.content
        }
    except Exception as exc:
        return {"status": "error", "message": f"Groq API failed: {exc}"}


# ---- POST /upload ---------------------------------------------------------
@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """
    Upload a PDF document, process it (chunk + embed), and store in ChromaDB.

    The file is saved to the data/ directory first, then run through the
    DocumentProcessor pipeline.
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted.")

    # Save the upload to disk
    save_path = os.path.join(DATA_PATH, file.filename)
    try:
        with open(save_path, "wb") as f:
            content = await file.read()
            f.write(content)
        logger.info("Saved uploaded file to %s", save_path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"File save failed: {exc}")

    # Process through the RAG pipeline
    try:
        result = doc_processor.process_pdf(save_path)
        # Refresh retrieval manager's vectorstore reference after new docs
        retrieval_manager.vectorstore = doc_processor.get_vectorstore()
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Document processing failed: {exc}")


# ---- POST /query ----------------------------------------------------------
@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Run a RAG query: retrieve relevant chunks → format prompt → call LLM.

    All three axes are configurable:
        - Retrieval strategy (similarity / mmr / hybrid)
        - Prompt template (basic / detailed / bullet)
        - LLM provider (groq / ollama / auto)
    """
    # Validate strategy
    valid_strategies = {"similarity", "mmr", "hybrid"}
    if request.strategy not in valid_strategies:
        raise HTTPException(status_code=400, detail=f"strategy must be one of {valid_strategies}")

    # Validate template
    valid_templates = {"basic", "detailed", "bullet"}
    if request.template not in valid_templates:
        raise HTTPException(status_code=400, detail=f"template must be one of {valid_templates}")

    # Step 1 — Retrieve chunks
    try:
        docs = retrieval_manager.retrieve(request.question, strategy=request.strategy)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {exc}")

    if not docs:
        raise HTTPException(status_code=404, detail="No relevant chunks found. Upload a PDF first.")

    # Step 2 — Format the prompt
    context = PromptManager.format_context(docs)
    prompt_template = prompt_manager.get_prompt(request.template)
    formatted_prompt = prompt_template.format(context=context, question=request.question)

    # Step 3 — Call the LLM
    try:
        answer, llm_meta = llm_manager.generate(formatted_prompt, provider=request.llm_provider)
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"LLM generation failed: {exc}")

    # Build source-chunk summaries for the UI
    source_chunks = [
        {
            "content": doc.page_content[:300],
            "source_file": doc.metadata.get("source_file", "unknown"),
            "page_number": doc.metadata.get("page_number", 0),
            "chunk_id": doc.metadata.get("chunk_id", ""),
        }
        for doc in docs
    ]

    return QueryResponse(
        answer=answer,
        question=request.question,
        strategy=request.strategy,
        template=request.template,
        llm_used=llm_meta.get("llm_used", "unknown"),
        model=llm_meta.get("model", "unknown"),
        chunks_used=len(docs),
        source_chunks=source_chunks,
        failover=llm_meta.get("failover"),
    )


# ---- GET /stats -----------------------------------------------------------
@app.get("/stats")
async def stats():
    """Return collection-level statistics: total chunks, documents, etc."""
    return doc_processor.get_stats()


# ---- DELETE /reset --------------------------------------------------------
@app.delete("/reset")
async def reset():
    """Clear ChromaDB and remove all uploaded PDFs."""
    result = doc_processor.reset()

    # Also refresh the retrieval manager's vectorstore reference
    retrieval_manager.vectorstore = doc_processor.get_vectorstore()

    # Optionally clear uploaded files
    for f in Path(DATA_PATH).glob("*.pdf"):
        f.unlink(missing_ok=True)

    return result


# ---- GET /health ----------------------------------------------------------
@app.get("/health")
async def health():
    """Check reachability of Groq API and Ollama server."""
    llm_health = llm_manager.health_check()
    return {
        "status": "healthy",
        "llm_backends": llm_health,
        "vectorstore": doc_processor.get_stats(),
    }


# ---- POST /evaluate -------------------------------------------------------
@app.post("/evaluate")
async def evaluate(llm_provider: str = "auto"):
    """
    Run the accuracy evaluator across all three strategies and return
    a comparison summary.
    """
    try:
        results = evaluator.run_evaluation(llm_provider=llm_provider)
        return results
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {exc}")


# ---- GET /documents -------------------------------------------------------
@app.get("/documents")
async def documents():
    """Return per-document chunk details."""
    return doc_processor.get_document_details()


# ---------------------------------------------------------------------------
# Run directly (development): python main.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
