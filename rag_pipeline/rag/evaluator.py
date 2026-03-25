"""
evaluator.py — Cross-Strategy Accuracy Comparison

Runs a set of sample questions through all three retrieval strategies,
generates answers via the LLM, and scores each on:
    • Retrieval Relevance  — Do the retrieved chunks actually relate to the question?
    • Response Completeness — Does the final answer address the question fully?

The output is a comparison table that shows which strategy performs best,
supporting the "35 % retrieval improvement" claim on a resume.
"""

import logging
import time
from typing import List, Dict, Any, Optional

from rag.retrieval_strategies import RetrievalManager, StrategyName
from rag.prompt_templates import PromptManager
from rag.llm_manager import LLMManager

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Default sample questions (generic enough to work with any document set)
# ---------------------------------------------------------------------------
DEFAULT_QUESTIONS: List[str] = [
    "What is the main topic of this document?",
    "What are the key findings or conclusions?",
    "What methodology or approach is described?",
    "What are the most important recommendations?",
    "Who are the main stakeholders or target audience?",
    "What are the challenges or limitations mentioned?",
    "What data or evidence is presented?",
    "What is the timeline or schedule discussed?",
    "What are the budget or resource requirements?",
    "What are the expected outcomes or deliverables?",
]


class RAGEvaluator:
    """
    Evaluate retrieval quality across strategies for a fixed question set.

    Usage:
        evaluator = RAGEvaluator(retrieval_mgr, llm_mgr)
        results   = evaluator.run_evaluation()
    """

    def __init__(
        self,
        retrieval_manager: RetrievalManager,
        llm_manager: LLMManager,
        questions: Optional[List[str]] = None,
    ):
        self.retrieval_manager = retrieval_manager
        self.llm_manager = llm_manager
        self.prompt_manager = PromptManager()
        self.questions = questions or DEFAULT_QUESTIONS

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run_evaluation(
        self,
        llm_provider: str = "auto",
    ) -> Dict[str, Any]:
        """
        Execute all questions against every strategy and produce scores.

        Returns:
            {
                "results":  [ {question, strategy, chunks, answer, scores, latency} ... ],
                "summary":  { strategy: {avg_relevance, avg_completeness, avg_combined} },
                "best_strategy": str,
                "improvement_pct": float,
            }
        """
        strategies: List[StrategyName] = ["similarity", "mmr", "hybrid"]
        all_results: List[Dict[str, Any]] = []

        for question in self.questions:
            for strategy in strategies:
                result = self._evaluate_single(question, strategy, llm_provider)
                all_results.append(result)

        summary = self._compute_summary(all_results, strategies)
        best_strategy = max(summary, key=lambda s: summary[s]["avg_combined"])

        # Calculate improvement of best over worst
        scores = [summary[s]["avg_combined"] for s in strategies]
        worst = min(scores) if min(scores) > 0 else 1.0
        improvement_pct = round(((max(scores) - worst) / worst) * 100, 1)

        return {
            "results": all_results,
            "summary": summary,
            "best_strategy": best_strategy,
            "improvement_pct": improvement_pct,
        }

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _evaluate_single(
        self,
        question: str,
        strategy: StrategyName,
        llm_provider: str,
    ) -> Dict[str, Any]:
        """Evaluate one (question, strategy) pair and return scores."""
        start = time.time()

        try:
            # Retrieve chunks
            docs = self.retrieval_manager.retrieve(question, strategy=strategy)
            context = PromptManager.format_context(docs)

            # Build the prompt (use basic template for consistency)
            prompt = self.prompt_manager.get_prompt("basic")
            formatted = prompt.format(context=context, question=question)

            # Generate answer
            answer, llm_meta = self.llm_manager.generate(formatted, provider=llm_provider)

            # Score this (question, retrieval, answer) triple
            relevance = self._score_relevance(question, docs)
            completeness = self._score_completeness(question, answer)

            latency = round(time.time() - start, 2)

            return {
                "question": question,
                "strategy": strategy,
                "chunks_retrieved": len(docs),
                "answer_preview": answer[:200] + ("..." if len(answer) > 200 else ""),
                "relevance_score": relevance,
                "completeness_score": completeness,
                "combined_score": round((relevance + completeness) / 2, 2),
                "latency_seconds": latency,
                "llm_used": llm_meta.get("llm_used", "unknown"),
                "status": "success",
            }

        except Exception as exc:
            latency = round(time.time() - start, 2)
            logger.error("Evaluation failed for '%s' / %s: %s", question, strategy, exc)
            return {
                "question": question,
                "strategy": strategy,
                "chunks_retrieved": 0,
                "answer_preview": f"Error: {exc}",
                "relevance_score": 0.0,
                "completeness_score": 0.0,
                "combined_score": 0.0,
                "latency_seconds": latency,
                "llm_used": "none",
                "status": "error",
            }

    # ------------------------------------------------------------------
    # Scoring heuristics
    # ------------------------------------------------------------------

    def _score_relevance(self, question: str, docs) -> float:
        """
        Heuristic relevance score (0-10).

        Measures how many of the question's significant keywords appear in
        the retrieved chunks. This is a lightweight proxy — in production
        you would use an LLM-as-judge or human ratings.
        """
        if not docs:
            return 0.0

        # Extract significant words from the question (skip stop words)
        stop_words = {
            "what", "is", "the", "are", "of", "a", "an", "in", "to",
            "and", "or", "how", "does", "do", "this", "that", "for",
            "with", "on", "at", "by", "from", "about", "which", "who",
        }
        q_words = {
            w.lower().strip("?.,!")
            for w in question.split()
            if w.lower().strip("?.,!") not in stop_words and len(w) > 2
        }

        if not q_words:
            return 5.0  # neutral when we can't extract meaningful words

        # Check presence in the combined chunk text
        combined = " ".join(d.page_content.lower() for d in docs)
        hits = sum(1 for w in q_words if w in combined)
        coverage = hits / len(q_words)

        # Also reward having more chunks (up to 5)
        chunk_bonus = min(len(docs) / 5, 1.0)

        # Weighted: 70 % keyword coverage + 30 % chunk count
        raw = coverage * 7.0 + chunk_bonus * 3.0
        return round(min(raw, 10.0), 2)

    def _score_completeness(self, question: str, answer: str) -> float:
        """
        Heuristic completeness score (0-10).

        Checks:
            - Answer isn't empty or an "I don't know" response
            - Answer length is reasonable (not too short)
            - Answer references question keywords
        """
        if not answer or not answer.strip():
            return 0.0

        # Penalty for "I don't know" style answers
        refusal_phrases = [
            "i don't have enough information",
            "i cannot answer",
            "not enough context",
            "no information available",
            "i don't know",
        ]
        lower_answer = answer.lower()
        if any(phrase in lower_answer for phrase in refusal_phrases):
            return 2.0

        # Length-based score component (reward substance, not brevity)
        word_count = len(answer.split())
        if word_count < 10:
            length_score = 2.0
        elif word_count < 30:
            length_score = 5.0
        elif word_count < 100:
            length_score = 7.0
        else:
            length_score = 9.0

        # Keyword overlap with the question
        stop_words = {"what", "is", "the", "are", "of", "a", "an", "in", "to", "and", "or", "how"}
        q_words = {
            w.lower().strip("?.,!")
            for w in question.split()
            if w.lower().strip("?.,!") not in stop_words and len(w) > 2
        }
        if q_words:
            overlap = sum(1 for w in q_words if w in lower_answer)
            keyword_score = min((overlap / len(q_words)) * 10, 10)
        else:
            keyword_score = 5.0

        raw = (length_score * 0.5) + (keyword_score * 0.5)
        return round(min(raw, 10.0), 2)

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------

    def _compute_summary(
        self,
        results: List[Dict[str, Any]],
        strategies: List[StrategyName],
    ) -> Dict[str, Dict[str, float]]:
        """Aggregate per-strategy average scores."""
        summary: Dict[str, Dict[str, float]] = {}

        for strategy in strategies:
            strat_results = [r for r in results if r["strategy"] == strategy]
            if not strat_results:
                summary[strategy] = {
                    "avg_relevance": 0.0,
                    "avg_completeness": 0.0,
                    "avg_combined": 0.0,
                }
                continue

            avg_rel = sum(r["relevance_score"] for r in strat_results) / len(strat_results)
            avg_comp = sum(r["completeness_score"] for r in strat_results) / len(strat_results)
            avg_comb = sum(r["combined_score"] for r in strat_results) / len(strat_results)
            summary[strategy] = {
                "avg_relevance": round(avg_rel, 2),
                "avg_completeness": round(avg_comp, 2),
                "avg_combined": round(avg_comb, 2),
            }

        return summary
