"""
retrieval_strategies.py — Three Retrieval Approaches

Strategy 1 · Similarity Search
    Pure cosine-similarity lookup against the vector store.

Strategy 2 · MMR (Maximal Marginal Relevance)
    Balances relevance with diversity to reduce redundant chunks.

Strategy 3 · Hybrid Search (BM25 + Semantic)
    Keyword-based BM25 retriever ensembled with the semantic retriever
    for the best of both worlds.

All strategies return a list of LangChain Document objects with metadata.
"""

import logging
from typing import List, Literal

from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever

logger = logging.getLogger(__name__)

# Type alias used by the API layer
StrategyName = Literal["similarity", "mmr", "hybrid"]

# Retrieval defaults
TOP_K = 5
MMR_FETCH_K = 10
MMR_LAMBDA = 0.7


class RetrievalManager:
    """
    Unified interface for the three retrieval strategies.

    Usage:
        manager = RetrievalManager(vectorstore)
        docs = manager.retrieve("What is RAG?", strategy="mmr")
    """

    def __init__(self, vectorstore: Chroma):
        """
        Args:
            vectorstore: An initialised Chroma vector store instance.
        """
        self.vectorstore = vectorstore

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        strategy: StrategyName = "similarity",
        top_k: int = TOP_K,
    ) -> List[Document]:
        """
        Dispatch to the selected retrieval strategy.

        Args:
            query:    The user's natural-language question.
            strategy: One of "similarity", "mmr", or "hybrid".
            top_k:    Number of chunks to return.

        Returns:
            List of Document objects with page_content and metadata.
        """
        strategy_map = {
            "similarity": self._similarity_search,
            "mmr": self._mmr_search,
            "hybrid": self._hybrid_search,
        }

        if strategy not in strategy_map:
            raise ValueError(f"Unknown strategy '{strategy}'. Choose from {list(strategy_map)}")

        logger.info("Retrieving with strategy=%s, top_k=%d", strategy, top_k)
        docs = strategy_map[strategy](query, top_k)
        logger.info("Retrieved %d chunks via %s", len(docs), strategy)
        return docs

    # ------------------------------------------------------------------
    # Strategy 1 — Similarity Search
    # ------------------------------------------------------------------

    def _similarity_search(self, query: str, top_k: int) -> List[Document]:
        """
        Basic cosine-similarity search.

        How it works:
            The query is embedded using the same model that embedded the
            chunks, then the top_k nearest neighbours are returned.
        """
        return self.vectorstore.similarity_search(query, k=top_k)

    # ------------------------------------------------------------------
    # Strategy 2 — MMR (Maximal Marginal Relevance)
    # ------------------------------------------------------------------

    def _mmr_search(self, query: str, top_k: int) -> List[Document]:
        """
        MMR reduces redundancy by penalising chunks that are too similar
        to chunks already selected.

        Parameters:
            fetch_k     — candidate pool size (10)
            k           — final number of results (top_k)
            lambda_mult — trade-off: 1.0 = pure relevance, 0.0 = pure diversity
        """
        return self.vectorstore.max_marginal_relevance_search(
            query,
            k=top_k,
            fetch_k=MMR_FETCH_K,
            lambda_mult=MMR_LAMBDA,
        )

    # ------------------------------------------------------------------
    # Strategy 3 — Hybrid Search (BM25 + Semantic Ensemble)
    # ------------------------------------------------------------------

    def _hybrid_search(self, query: str, top_k: int) -> List[Document]:
        """
        Combine sparse keyword matching (BM25) with dense semantic search,
        then fuse results using LangChain's EnsembleRetriever.

        Steps:
            1. Pull all stored documents from ChromaDB for BM25 indexing.
            2. Build an in-memory BM25Retriever over those documents.
            3. Wrap the Chroma store as a retriever.
            4. Ensemble the two with equal weighting (0.5 / 0.5).
        """
        # Fetch every document from the collection for BM25 indexing
        all_docs = self._get_all_documents()

        if not all_docs:
            logger.warning("No documents in store — falling back to similarity search.")
            return self._similarity_search(query, top_k)

        # Sparse retriever (keyword matching via BM25)
        bm25_retriever = BM25Retriever.from_documents(all_docs, k=top_k)

        # Dense retriever (semantic via Chroma)
        semantic_retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k},
        )

        # Fuse results: 50 % keyword weight, 50 % semantic weight
        ensemble = EnsembleRetriever(
            retrievers=[bm25_retriever, semantic_retriever],
            weights=[0.5, 0.5],
        )

        results = ensemble.invoke(query)
        # EnsembleRetriever may return more than top_k; trim to guarantee limit
        return results[:top_k]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_all_documents(self) -> List[Document]:
        """
        Retrieve every document stored in ChromaDB.

        Needed so BM25 can build its inverted index over the corpus.
        """
        collection = self.vectorstore._collection
        count = collection.count()
        if count == 0:
            return []

        results = collection.get(include=["documents", "metadatas"])
        docs: List[Document] = []
        for content, meta in zip(
            results.get("documents", []),
            results.get("metadatas", []),
        ):
            if content:
                docs.append(Document(page_content=content, metadata=meta or {}))

        return docs
