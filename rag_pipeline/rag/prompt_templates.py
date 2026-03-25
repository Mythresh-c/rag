"""
prompt_templates.py — Three Prompt Styles for RAG Responses

Each template is a LangChain PromptTemplate with two variables:
    {context}  — the retrieved chunks joined as text
    {question} — the user's original question

Template 1 · Basic QA         — short, direct answers
Template 2 · Detailed Analysis — structured, expert-level analysis
Template 3 · Bullet Points     — concise key-point format
"""

from typing import Literal, Dict
from langchain_core.prompts import PromptTemplate

# Type alias used by the API layer
TemplateName = Literal["basic", "detailed", "bullet"]


# ---------------------------------------------------------------------------
# Template definitions
# ---------------------------------------------------------------------------

BASIC_QA_TEMPLATE = """Answer the question based only on the context provided.
If the context does not contain enough information, say "I don't have enough information to answer this question."

Context:
{context}

Question: {question}

Answer:"""


DETAILED_ANALYSIS_TEMPLATE = """You are an expert analyst. Using ONLY the context below, provide a detailed, structured analysis.
Include key points, insights, and relevant connections between ideas.
If the context does not contain enough information, clearly state what is missing.

Context:
{context}

Question: {question}

Detailed Analysis:"""


BULLET_POINTS_TEMPLATE = """Based only on the context provided, answer in clear bullet points.
Be concise and precise. Each bullet should convey one distinct point.
If the context does not contain enough information, state that clearly.

Context:
{context}

Question: {question}

Key Points:"""


# ---------------------------------------------------------------------------
# Prompt Registry
# ---------------------------------------------------------------------------

_TEMPLATES: Dict[str, str] = {
    "basic": BASIC_QA_TEMPLATE,
    "detailed": DETAILED_ANALYSIS_TEMPLATE,
    "bullet": BULLET_POINTS_TEMPLATE,
}


class PromptManager:
    """
    Factory for building LangChain PromptTemplate objects from named presets.

    Usage:
        pm = PromptManager()
        prompt = pm.get_prompt("detailed")
        formatted = prompt.format(context="...", question="...")
    """

    @staticmethod
    def get_prompt(template_name: TemplateName = "basic") -> PromptTemplate:
        """
        Return the corresponding PromptTemplate.

        Args:
            template_name: "basic", "detailed", or "bullet".

        Returns:
            A LangChain PromptTemplate ready for .format() or chain usage.
        """
        if template_name not in _TEMPLATES:
            raise ValueError(
                f"Unknown template '{template_name}'. Choose from {list(_TEMPLATES)}"
            )

        return PromptTemplate(
            input_variables=["context", "question"],
            template=_TEMPLATES[template_name],
        )

    @staticmethod
    def list_templates() -> Dict[str, str]:
        """Return a mapping of template names to short descriptions."""
        return {
            "basic": "Short, direct Q&A answer",
            "detailed": "Expert-level structured analysis",
            "bullet": "Concise bullet-point format",
        }

    @staticmethod
    def format_context(documents) -> str:
        """
        Join a list of Document objects into a single context string.

        Each chunk is separated by a double newline for readability.
        """
        return "\n\n".join(doc.page_content for doc in documents)
