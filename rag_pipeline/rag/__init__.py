"""
Enterprise Knowledge Worker — RAG Pipeline Package

This package implements a production-grade Retrieval-Augmented Generation
pipeline with multiple retrieval strategies, LLM fallback support, and
a built-in accuracy evaluator.

Modules:
    document_processor  — PDF loading, chunking, and ChromaDB ingestion
    retrieval_strategies — Similarity, MMR, and Hybrid retrieval
    prompt_templates    — QA, analytical, and bullet-point prompt formats
    llm_manager         — Groq / Ollama with automatic failover
    evaluator           — Cross-strategy accuracy comparison
"""

from rag.document_processor import DocumentProcessor
from rag.retrieval_strategies import RetrievalManager
from rag.prompt_templates import PromptManager
from rag.llm_manager import LLMManager
from rag.evaluator import RAGEvaluator

__all__ = [
    "DocumentProcessor",
    "RetrievalManager",
    "PromptManager",
    "LLMManager",
    "RAGEvaluator",
]
