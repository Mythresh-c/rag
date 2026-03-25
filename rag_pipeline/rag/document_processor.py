"""
document_processor.py — PDF Loading, Chunking & ChromaDB Ingestion

Responsibilities:
    1. Load PDF files using PyPDFLoader
    2. Split documents into overlapping chunks with metadata
    3. Generate embeddings via HuggingFace sentence-transformers
    4. Persist chunks + embeddings in a local ChromaDB collection
    5. Support incremental ingestion (multiple PDFs, no overwrites)
"""

import os
import uuid
import logging
from pathlib import Path
from typing import List, Dict, Any

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./chroma_db")
DATA_PATH = os.getenv("DATA_PATH", "./data")
COLLECTION_NAME = "enterprise_knowledge"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200


class DocumentProcessor:
    """
    Handles the full document pipeline: load → chunk → embed → store.

    The embedding model (all-MiniLM-L6-v2) runs locally and requires no
    API key, making the ingestion step completely free.
    """

    def __init__(self, chroma_db_path: str = CHROMA_DB_PATH):
        """Initialise embeddings, text splitter, and vector store."""

        # Free, local embedding model — runs on CPU
        self.embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        # Recursive splitter preserves paragraph/sentence boundaries
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE,
            chunk_overlap=CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        self.chroma_db_path = chroma_db_path

        # Open (or create) a persistent ChromaDB collection
        self.vectorstore = Chroma(
            collection_name=COLLECTION_NAME,
            embedding_function=self.embeddings,
            persist_directory=self.chroma_db_path,
        )
        logger.info("DocumentProcessor initialised — ChromaDB at %s", self.chroma_db_path)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process_pdf(self, file_path: str) -> Dict[str, Any]:
        """
        Full pipeline for a single PDF.

        Args:
            file_path: Absolute or relative path to the PDF file.

        Returns:
            dict with keys: filename, pages, chunks, status
        """
        file_path = str(Path(file_path).resolve())
        filename = Path(file_path).name
        logger.info("Processing PDF: %s", filename)

        # Step 1 — Load pages from the PDF
        pages = self._load_pdf(file_path)
        if not pages:
            return {"filename": filename, "pages": 0, "chunks": 0, "status": "error",
                    "message": "No pages extracted from PDF."}

        # Step 2 — Split into chunks and attach metadata
        chunks = self._chunk_documents(pages, filename)

        # Step 3 — Add chunks to ChromaDB (incremental — never overwrites)
        self._store_chunks(chunks)

        result = {
            "filename": filename,
            "pages": len(pages),
            "chunks": len(chunks),
            "status": "success",
            "message": f"Processed {len(pages)} pages into {len(chunks)} chunks.",
        }
        logger.info("PDF processed: %s", result)
        return result

    def get_vectorstore(self) -> Chroma:
        """Return the underlying Chroma vector store for retrieval."""
        return self.vectorstore

    def get_stats(self) -> Dict[str, Any]:
        """
        Return collection-level statistics.

        Useful for the /stats API endpoint and the Documents tab in the UI.
        """
        collection = self.vectorstore._collection
        count = collection.count()

        # Gather unique source filenames from stored metadata
        sources: set = set()
        if count > 0:
            results = collection.get(include=["metadatas"])
            for meta in results.get("metadatas", []):
                if meta and "source_file" in meta:
                    sources.add(meta["source_file"])

        return {
            "total_chunks": count,
            "total_documents": len(sources),
            "documents": sorted(sources),
            "collection_name": COLLECTION_NAME,
            "embedding_model": EMBEDDING_MODEL,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
        }

    def get_document_details(self) -> List[Dict[str, Any]]:
        """Return per-document chunk counts."""
        collection = self.vectorstore._collection
        count = collection.count()
        if count == 0:
            return []

        results = collection.get(include=["metadatas"])
        doc_chunks: Dict[str, int] = {}
        for meta in results.get("metadatas", []):
            if meta and "source_file" in meta:
                src = meta["source_file"]
                doc_chunks[src] = doc_chunks.get(src, 0) + 1

        return [{"filename": f, "chunks": c} for f, c in sorted(doc_chunks.items())]

    def reset(self) -> Dict[str, str]:
        """Delete the entire ChromaDB collection and recreate it empty."""
        try:
            self.vectorstore.delete_collection()
            # Recreate so subsequent calls still work
            self.vectorstore = Chroma(
                collection_name=COLLECTION_NAME,
                embedding_function=self.embeddings,
                persist_directory=self.chroma_db_path,
            )
            logger.info("ChromaDB collection reset.")
            return {"status": "success", "message": "Vector store cleared."}
        except Exception as exc:
            logger.exception("Reset failed")
            return {"status": "error", "message": str(exc)}

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_pdf(self, file_path: str) -> List[Document]:
        """Load all pages from a PDF using PyPDFLoader."""
        try:
            loader = PyPDFLoader(file_path)
            pages = loader.load()
            logger.info("Loaded %d pages from %s", len(pages), file_path)
            return pages
        except Exception as exc:
            logger.exception("Failed to load PDF: %s", file_path)
            raise RuntimeError(f"PDF loading failed: {exc}") from exc

    def _chunk_documents(self, pages: List[Document], filename: str) -> List[Document]:
        """
        Split pages into overlapping chunks and enrich each chunk's metadata
        with: source_file, page_number, and a unique chunk_id.
        """
        chunks = self.text_splitter.split_documents(pages)

        for idx, chunk in enumerate(chunks):
            chunk.metadata.update({
                "source_file": filename,
                "page_number": chunk.metadata.get("page", 0) + 1,
                "chunk_id": f"{filename}_{idx}_{uuid.uuid4().hex[:8]}",
            })

        logger.info("Created %d chunks for %s", len(chunks), filename)
        return chunks

    def _store_chunks(self, chunks: List[Document]) -> None:
        """Add chunks to the existing ChromaDB collection (incremental)."""
        if not chunks:
            return

        self.vectorstore.add_documents(
            documents=chunks,
            ids=[c.metadata["chunk_id"] for c in chunks],
        )
        logger.info("Stored %d chunks in ChromaDB.", len(chunks))
