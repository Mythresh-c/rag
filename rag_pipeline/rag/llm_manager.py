"""
llm_manager.py — LLM Provider Management with Automatic Failover

Supports three modes controlled by the `llm_provider` parameter:
    "groq"   — Use Groq cloud API exclusively (llama-3.3-70b-versatile).
    "ollama"  — Use a local Ollama instance exclusively (qwen2.5-coder).
    "auto"    — Try Groq first; if it fails (rate limit, network error,
                API key missing) fall back to Ollama transparently.

Every request logs which backend actually handled the generation, making
it easy to demonstrate failover behaviour in portfolio demos.
"""

import os
import logging
from typing import Literal, Dict, Any, Optional

import requests as http_requests
from langchain_groq import ChatGroq
from langchain_ollama import ChatOllama
from langchain_core.language_models.chat_models import BaseChatModel
from dotenv import load_dotenv

load_dotenv()
import os
print("GROQ KEY LOADED:", os.getenv("GROQ_API_KEY", "NOT FOUND"))

logger = logging.getLogger(__name__)

# Type alias used by the API layer
LLMProvider = Literal["groq", "ollama", "auto"]

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
GROQ_MODEL = "llama-3.3-70b-versatile"
OLLAMA_MODEL = "qwen2.5-coder"
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")


class LLMManager:
    """
    Unified interface for generating text from either Groq or Ollama.

    Usage:
        manager = LLMManager()
        answer, meta = manager.generate("Explain RAG in one paragraph.",
                                         provider="auto")
    """

    def __init__(self):
        """Pre-build LLM instances so we can switch quickly at query time."""
        self._groq_llm: Optional[BaseChatModel] = None
        self._ollama_llm: Optional[BaseChatModel] = None
        self._init_groq()
        # Disable Ollama by default due to RAM limits (Fix 4)
        # self._init_ollama()

    # ------------------------------------------------------------------
    # Initialisation helpers
    # ------------------------------------------------------------------

    def _init_groq(self) -> None:
        load_dotenv()  # reload here too!
        api_key = os.getenv("GROQ_API_KEY", "")
        print("KEY IN INIT_GROQ:", api_key)  # debug
        
        if api_key and api_key != "your_groq_api_key_here":
            try:
                self._groq_llm = ChatGroq(
                    model=GROQ_MODEL,
                    api_key=api_key,
                    temperature=0.1,
                    max_tokens=2048,
                )
                logger.info("Groq LLM initialised (%s)", GROQ_MODEL)
                print("✅ Groq LLM ready!")
            except Exception as exc:
                logger.warning("Groq init failed: %s", exc)
        else:
            print("❌ API key still empty in _init_groq!")

    def _init_ollama(self) -> None:
        """Create the Ollama LLM client (availability checked at call time)."""
        try:
            self._ollama_llm = ChatOllama(
                model=OLLAMA_MODEL,
                base_url=OLLAMA_BASE_URL,
                temperature=0.1,
            )
            logger.info("Ollama LLM configured (%s @ %s)", OLLAMA_MODEL, OLLAMA_BASE_URL)
        except Exception as exc:
            logger.warning("Ollama init failed: %s", exc)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        provider: LLMProvider = "auto",
    ) -> tuple[str, Dict[str, Any]]:
        """
        Generate a response for the given prompt.

        Args:
            prompt:   The fully formatted prompt (context + question baked in).
            provider: "groq", "ollama", or "auto".

        Returns:
            (answer_text, metadata_dict)
            metadata_dict includes: llm_used, model, status
        """
        print(f"\n[DEBUG] Processing request. Using LLM provider: {provider.upper()}")
        
        if provider == "groq":
            return self._call_groq(prompt)
        elif provider == "ollama":
            return self._call_ollama(prompt)
        else:
            # Auto mode: Groq first → Ollama fallback
            return self._call_auto(prompt)

    def get_llm(self, provider: LLMProvider = "auto") -> Optional[BaseChatModel]:
        """Return the raw LangChain LLM object (useful for chain composition)."""
        if provider == "groq" and self._groq_llm:
            return self._groq_llm
        if provider == "ollama" and self._ollama_llm:
            return self._ollama_llm
        # For auto, prefer Groq
        return self._groq_llm or self._ollama_llm

    def health_check(self) -> Dict[str, Any]:
        """
        Check the reachability of both LLM backends.

        Returns:
            {"groq": {"available": bool, ...}, "ollama": {"available": bool, ...}}
        """
        return {
            "groq": self._check_groq(),
            "ollama": self._check_ollama(),
        }

    # ------------------------------------------------------------------
    # Internal call handlers
    # ------------------------------------------------------------------

    def _call_groq(self, prompt: str) -> tuple[str, Dict[str, Any]]:
        """Send the prompt to Groq and return the answer + metadata."""
        if not self._groq_llm:
            raise RuntimeError("Groq LLM is not configured (missing API key?).")

        try:
            response = self._groq_llm.invoke(prompt)
            answer = response.content
            meta = {"llm_used": "groq", "model": GROQ_MODEL, "status": "success"}
            logger.info("Groq responded successfully.")
            return answer, meta
        except Exception as exc:
            logger.error("Groq call failed: %s", exc)
            raise

    def _call_ollama(self, prompt: str) -> tuple[str, Dict[str, Any]]:
        """Send the prompt to Ollama and return the answer + metadata."""
        if not self._ollama_llm:
            raise RuntimeError("Ollama LLM is not configured.")

        try:
            response = self._ollama_llm.invoke(prompt)
            answer = response.content
            meta = {"llm_used": "ollama", "model": OLLAMA_MODEL, "status": "success"}
            logger.info("Ollama responded successfully.")
            return answer, meta
        except Exception as exc:
            logger.error("Ollama call failed: %s", exc)
            raise

    def _call_auto(self, prompt: str) -> tuple[str, Dict[str, Any]]:
        """
        Try Groq. Ollama has been disabled as a fallback.
        """
        # Attempt 1 — Groq
        if self._groq_llm:
            try:
                answer, meta = self._call_groq(prompt)
                meta["failover"] = False
                return answer, meta
            except Exception as groq_exc:
                logger.error("Groq failed (%s) — returning error directly (Ollama disabled).", groq_exc)
                raise RuntimeError(
                    f"Groq error: {groq_exc}"
                ) from groq_exc

        raise RuntimeError(
            "Groq LLM is not configured. Set GROQ_API_KEY in .env."
        )

    # ------------------------------------------------------------------
    # Health check helpers
    # ------------------------------------------------------------------

    def _check_groq(self) -> Dict[str, Any]:
        """Verify that the Groq API key is present and the client is ready."""
        available = self._groq_llm is not None
        return {
            "available": available,
            "model": GROQ_MODEL,
            "message": "Ready" if available else "API key missing or invalid",
        }

    def _check_ollama(self) -> Dict[str, Any]:
        """Ping the Ollama HTTP server to confirm it is running."""
        try:
            resp = http_requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
            if resp.status_code == 200:
                models = [m["name"] for m in resp.json().get("models", [])]
                has_model = any(OLLAMA_MODEL in m for m in models)
                return {
                    "available": True,
                    "model": OLLAMA_MODEL,
                    "model_loaded": has_model,
                    "models": models,
                    "message": "Running" if has_model else f"Running but '{OLLAMA_MODEL}' not pulled",
                }
        except Exception:
            pass

        return {
            "available": False,
            "model": OLLAMA_MODEL,
            "message": f"Ollama not reachable at {OLLAMA_BASE_URL}",
        }
