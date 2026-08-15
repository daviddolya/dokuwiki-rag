"""
Contextual retrieval: the LLM writes a short context blurb for every chunk before embedding.

Following Anthropic's method, one or two sentences of context are prepended to the chunk at embed
time, which improves retrieval. The context describes where the fragment sits in the documentation
without repeating its content.

A one-off step during indexing: ~1785 chunks x 1 LLM call is roughly 30 min on qwen2.5:7b.
"""

import logging
import time

import httpx

from chunker import Chunk

logger = logging.getLogger(__name__)

class Contextualizer:
    """Generates LLM context for chunks through Ollama /api/chat."""

    def __init__(
        self,
        ollama_base_url: str,
        model: str,
        prompt_template: str,
        timeout: float = 120.0,
        temperature: float = 0.1,
        max_tokens: int = 100,
        chunk_chars: int = 500,
        disable_thinking: bool = True,
    ) -> None:
        self.ollama_url = ollama_base_url.rstrip("/")
        self.model = model
        self._prompt_template = prompt_template
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._chunk_chars = chunk_chars
        self._disable_thinking = disable_thinking
        self._http = httpx.Client(timeout=httpx.Timeout(timeout))

    def generate_context(
        self,
        chunk_content: str,
        document_title: str,
        namespace: str,
        section_heading: str,
    ) -> str:
        """Generates one or two sentences of context for a chunk."""
        prompt = self._prompt_template.format(
            title=document_title,
            namespace=namespace,
            section_heading=section_heading,
            content=chunk_content[:self._chunk_chars],
        )

        try:
            resp = self._http.post(
                f"{self.ollama_url}/api/chat",
                json={
                    "model": self.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    **({"think": False} if self._disable_thinking else {}),
                    "options": {
                        "temperature": self._temperature,
                        "num_predict": self._max_tokens,
                    },
                },
            )
            resp.raise_for_status()
            data = resp.json()
            context = data.get("message", {}).get("content", "").strip()
            return context
        except Exception as exc:
            logger.warning(
                "Failed to generate context for chunk '%s' (doc=%s): %s",
                section_heading[:40],
                document_title[:40],
                exc,
            )
            return ""

    def contextualize_batch(
        self,
        chunks: list[Chunk],
        batch_size: int = 5,
    ) -> list[Chunk]:
        """Processes chunks, generating context for each one.

        batch_size is not about parallelism (Ollama serves one request at a time)
        but about progress reporting and logging.
        """
        total = len(chunks)
        success = 0
        failed = 0
        t_start = time.perf_counter()

        for i, chunk in enumerate(chunks):
            context = self.generate_context(
                chunk_content=chunk.content,
                document_title=chunk.title,
                namespace=chunk.namespace,
                section_heading=chunk.section_heading,
            )

            if context:
                chunk.context_prefix = context
                success += 1
            else:
                failed += 1

            # Log progress every batch_size chunks, and once at the end
            if (i + 1) % batch_size == 0 or (i + 1) == total:
                elapsed = time.perf_counter() - t_start
                speed = (i + 1) / elapsed if elapsed > 0 else 0
                eta = (total - i - 1) / speed if speed > 0 else 0
                print(
                    f"  Contextualisation: {i + 1}/{total} "
                    f"({success} ok, {failed} skip) "
                    f"[{elapsed:.0f}s, {speed:.1f} chunk/s, ETA {eta:.0f}s]",
                    flush=True,
                )

        logger.info(
            "Contextualisation finished: %d/%d succeeded, %d skipped",
            success, total, failed,
        )
        return chunks
