"""
Indexing control service: start / stop / status of the indexer Docker container.

Uses the Docker SDK to drive the rag-indexer container.
Requires the Docker socket to be mounted into the API container.
"""

import logging
import os
import re
import time
from enum import Enum

import docker
from docker.errors import NotFound, APIError

logger = logging.getLogger(__name__)

CONTAINER_NAME = "rag-indexer"


class IndexerState(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    FINISHED = "finished"
    ERROR = "error"


API_CONTAINER_NAME = "rag-api"


class IndexingService:
    """Drives the indexer Docker container."""

    def __init__(self) -> None:
        self._client: docker.DockerClient | None = None
        self._host_volumes: dict[str, str] | None = None  # container_dest -> host_source

    def _docker(self) -> docker.DockerClient:
        if self._client is None:
            self._client = docker.from_env()
        return self._client

    def _resolve_host_volumes(self) -> dict[str, str]:
        """Resolves host volume paths by inspecting the current API container."""
        if self._host_volumes is not None:
            return self._host_volumes

        client = self._docker()
        try:
            api_container = client.containers.get(API_CONTAINER_NAME)
            mounts = api_container.attrs.get("Mounts", [])
            self._host_volumes = {}
            for m in mounts:
                if m.get("Type") == "bind":
                    self._host_volumes[m["Destination"]] = m["Source"]
            logger.info("Resolved host volumes: %s", self._host_volumes)
        except (NotFound, APIError) as exc:
            logger.warning("Cannot inspect API container, using env fallbacks: %s", exc)
            self._host_volumes = {}

        return self._host_volumes

    def start(
        self,
        use_context: bool = True,
        doc_limit: int = 0,
        chunk_size: int = 512,
        chunk_overlap_pct: float = 0.15,
        embed_batch_size: int = 16,
        context_model: str = "qwen3:8b",
    ) -> dict:
        """Starts the indexer container and returns its status."""
        client = self._docker()

        # Bail out if it is already running
        try:
            existing = client.containers.get(CONTAINER_NAME)
            if existing.status == "running":
                return {"ok": False, "error": "Indexing is already running"}
            existing.remove(force=True)
        except NotFound:
            pass

        # Assemble the command
        cmd = []
        if not use_context:
            cmd.append("--no-context")
        if doc_limit > 0:
            cmd.extend(["--limit", str(doc_limit)])

        # Environment variables
        env = {
            "OLLAMA_BASE_URL": os.getenv("OLLAMA_BASE_URL", "http://ollama:11434"),
            "QDRANT_HOST": os.getenv("QDRANT_HOST", "qdrant"),
            "QDRANT_PORT": os.getenv("QDRANT_PORT", "6333"),
            "QDRANT_COLLECTION": os.getenv("QDRANT_COLLECTION", "wiki_chunks"),
            "WIKI_BASE_URL": os.getenv("WIKI_BASE_URL", "http://wiki.example.com"),
            "WIKI_DATA_PATH": os.getenv("WIKI_DATA_PATH", "/wiki-data/data/pages"),
            "PROMPTS_DIR": "/app/prompts",
            "CHUNK_SIZE": str(chunk_size),
            "CHUNK_OVERLAP_PCT": str(chunk_overlap_pct),
            "EMBED_BATCH_SIZE": str(embed_batch_size),
            "SPARSE_VOCAB_SIZE": os.getenv("SPARSE_VOCAB_SIZE", "30000"),
            "OLLAMA_TIMEOUT": os.getenv("OLLAMA_TIMEOUT", "120"),
            "INDEXER_EMBED_TIMEOUT": os.getenv("INDEXER_EMBED_TIMEOUT", "300"),
            "CONTEXT_MODEL": context_model,
            "CONTEXT_TEMPERATURE": os.getenv("CONTEXT_TEMPERATURE", "0.1"),
            "CONTEXT_MAX_TOKENS": os.getenv("CONTEXT_MAX_TOKENS", "100"),
            "CONTEXT_CHUNK_CHARS": os.getenv("CONTEXT_CHUNK_CHARS", "500"),
            "LLM_DISABLE_THINKING": os.getenv("LLM_DISABLE_THINKING", "true"),
        }

        image = os.getenv("INDEXER_IMAGE", "rag-wiki-2-indexer")
        network = os.getenv("DOCKER_NETWORK", "rag-wiki-2_default")

        # Host paths for the volumes, taken from inspecting the API container
        host_vols = self._resolve_host_volumes()
        wiki_data_host = host_vols.get("/wiki-data", os.getenv("WIKI_DATA_HOST_PATH", ""))
        prompts_host = host_vols.get("/app/prompts", os.getenv("PROMPTS_HOST_PATH", ""))

        if not wiki_data_host or not prompts_host:
            return {
                "ok": False,
                "error": "Could not resolve host paths for the volumes. "
                         "Set WIKI_DATA_HOST_PATH and PROMPTS_HOST_PATH.",
            }

        volumes = {
            wiki_data_host: {"bind": "/wiki-data", "mode": "ro"},
            prompts_host: {"bind": "/app/prompts", "mode": "ro"},
        }

        try:
            container = client.containers.run(
                image=image,
                command=cmd or None,
                name=CONTAINER_NAME,
                environment=env,
                network=network,
                volumes=volumes,
                detach=True,
                remove=False,
            )
            logger.info("Indexer container started: %s", container.short_id)
            return {"ok": True, "container_id": container.short_id}

        except APIError as exc:
            logger.error("Failed to start indexer: %s", exc)
            return {"ok": False, "error": str(exc)}

    def stop(self) -> dict:
        """Stops the indexer container."""
        client = self._docker()
        try:
            container = client.containers.get(CONTAINER_NAME)
            if container.status == "running":
                container.stop(timeout=10)
            container.remove(force=True)
            return {"ok": True}
        except NotFound:
            return {"ok": True, "message": "Container not found"}
        except APIError as exc:
            return {"ok": False, "error": str(exc)}

    def status(self, log_lines: int = 80) -> dict:
        """Returns the container status and the last lines of its log."""
        client = self._docker()
        try:
            container = client.containers.get(CONTAINER_NAME)
        except NotFound:
            return {
                "state": IndexerState.IDLE,
                "running": False,
                "logs": [],
                "progress": _empty_progress(),
            }

        container.reload()
        state_str = container.status  # created, running, exited, ...
        exit_code = container.attrs.get("State", {}).get("ExitCode", -1)
        started_at = container.attrs.get("State", {}).get("StartedAt", "")
        finished_at = container.attrs.get("State", {}).get("FinishedAt", "")

        # Logs
        raw_logs = container.logs(tail=log_lines).decode("utf-8", errors="replace")
        log_entries = [line for line in raw_logs.splitlines() if line.strip()]

        if state_str == "running":
            state = IndexerState.RUNNING
        elif state_str == "exited" and exit_code == 0:
            state = IndexerState.FINISHED
        elif state_str == "exited":
            state = IndexerState.ERROR
        else:
            state = IndexerState.IDLE

        progress = _parse_progress(log_entries)

        return {
            "state": state,
            "running": state_str == "running",
            "exit_code": exit_code,
            "started_at": started_at,
            "finished_at": finished_at,
            "logs": log_entries,
            "progress": progress,
        }

    def cleanup(self) -> None:
        """Removes the stopped indexer container."""
        client = self._docker()
        try:
            container = client.containers.get(CONTAINER_NAME)
            if container.status != "running":
                container.remove(force=True)
        except NotFound:
            pass


def _empty_progress() -> dict:
    return {
        "stage": "",
        "docs_total": 0,
        "chunks_total": 0,
        "chunks_indexed": 0,
    }


def _parse_progress(log_lines: list[str]) -> dict:
    """Extracts progress from run_indexing.py output."""
    progress = _empty_progress()

    for line in log_lines:
        if "Parsing documents" in line:
            progress["stage"] = "parsing"
        elif "Chunking" in line:
            progress["stage"] = "chunking"
        elif "Contextualisation" in line:
            progress["stage"] = "contextualizing"
        elif "Indexing into Qdrant" in line:
            progress["stage"] = "indexing"

        # Documents: 123
        m = re.search(r"Documents:\s+(\d+)", line)
        if m:
            progress["docs_total"] = int(m.group(1))

        # Chunks total: 1785
        m = re.search(r"Chunks total:\s+(\d+)", line)
        if m:
            progress["chunks_total"] = int(m.group(1))

        # Indexed:               1785
        m = re.search(r"Indexed:\s+(\d+)", line)
        if m:
            progress["chunks_indexed"] = int(m.group(1))

        # Contextualisation: 150/1785
        m = re.search(r"Contextualisation:\s+(\d+)/(\d+)", line)
        if m:
            progress["stage"] = "contextualizing"
            progress["ctx_done"] = int(m.group(1))
            progress["ctx_total"] = int(m.group(2))

    return progress
