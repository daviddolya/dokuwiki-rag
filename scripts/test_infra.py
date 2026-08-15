"""Infrastructure check: Ollama, models, Qdrant."""

import sys
import io
import json
import os
import time
import urllib.request
import urllib.error
from pathlib import Path

if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "api"))

from dotenv import load_dotenv
load_dotenv(ROOT / ".env")

OLLAMA_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = os.getenv("QDRANT_PORT", "6333")
QDRANT_URL = f"http://{QDRANT_HOST}:{QDRANT_PORT}"
LLM_MODEL = os.getenv("LLM_MODEL", "qwen3:8b")
EMBED_MODEL = os.getenv("EMBED_MODEL", "bge-m3")
TEST_COLLECTION = "_infra_test"

GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
RESET = "\033[0m"
BOLD = "\033[1m"

passed = 0
failed = 0


def ok(label: str, detail: str = "") -> None:
    global passed
    passed += 1
    suffix = f"  {YELLOW}{detail}{RESET}" if detail else ""
    print(f"  {GREEN}[OK]{RESET}   {label}{suffix}")


def fail(label: str, detail: str = "") -> None:
    global failed
    failed += 1
    suffix = f"\n         {RED}{detail}{RESET}" if detail else ""
    print(f"  {RED}[FAIL]{RESET} {label}{suffix}")


def http_get(url: str, timeout: int = 10) -> tuple[int, dict | str]:
    try:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode()
            try:
                return resp.status, json.loads(body)
            except json.JSONDecodeError:
                return resp.status, body
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()
    except Exception as e:
        return 0, str(e)


def http_post(url: str, data: dict, timeout: int = 120) -> tuple[int, dict | str]:
    try:
        payload = json.dumps(data).encode()
        req = urllib.request.Request(
            url, data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode()
            try:
                return resp.status, json.loads(body)
            except json.JSONDecodeError:
                return resp.status, body
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        try:
            return e.code, json.loads(body)
        except Exception:
            return e.code, body
    except Exception as e:
        return 0, str(e)


def http_put(url: str, data: dict, timeout: int = 30) -> tuple[int, dict | str]:
    try:
        payload = json.dumps(data).encode()
        req = urllib.request.Request(
            url, data=payload,
            headers={"Content-Type": "application/json"},
            method="PUT",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode()
            try:
                return resp.status, json.loads(body)
            except json.JSONDecodeError:
                return resp.status, body
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        try:
            return e.code, json.loads(body)
        except Exception:
            return e.code, body
    except Exception as e:
        return 0, str(e)


def http_delete(url: str, timeout: int = 10) -> tuple[int, dict | str]:
    try:
        req = urllib.request.Request(url, method="DELETE")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode()
            try:
                return resp.status, json.loads(body)
            except json.JSONDecodeError:
                return resp.status, body
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()
    except Exception as e:
        return 0, str(e)


# 1. Ollama
print(f"\n{BOLD}1. Ollama API{RESET}")

status, body = http_get(f"{OLLAMA_URL}/api/tags")
if status == 200:
    ok("Ollama API reachable", f"{OLLAMA_URL}")
else:
    fail("Ollama API unreachable", f"status={status}  {body}")


# 2. Models
print(f"\n{BOLD}2. Models in Ollama{RESET}")

status, body = http_get(f"{OLLAMA_URL}/api/tags")
if status == 200 and isinstance(body, dict):
    models = [m["name"] for m in body.get("models", [])]
    model_names_flat = " ".join(models)

    llm_found = any(LLM_MODEL in m for m in models)
    if llm_found:
        ok(f"LLM model found: {LLM_MODEL}")
    else:
        fail(f"LLM model missing: {LLM_MODEL}", f"Available: {model_names_flat or 'no models'}")

    embed_found = any(EMBED_MODEL in m for m in models)
    if embed_found:
        ok(f"Embedding model found: {EMBED_MODEL}")
    else:
        fail(f"Embedding model missing: {EMBED_MODEL}", f"Available: {model_names_flat or 'no models'}")
else:
    fail("Could not list models", str(body))


# 3. Embedding
print(f"\n{BOLD}3. Test embedding (bge-m3){RESET}")

TEST_TEXT = "test string"
t0 = time.perf_counter()
status, body = http_post(
    f"{OLLAMA_URL}/api/embed",
    {"model": EMBED_MODEL, "input": TEST_TEXT},
    timeout=60,
)
elapsed = time.perf_counter() - t0

if status == 200 and isinstance(body, dict):
    embeddings = body.get("embeddings", [])
    if embeddings and isinstance(embeddings[0], list):
        vec = embeddings[0]
        dim = len(vec)
        norm = sum(x**2 for x in vec) ** 0.5
        ok(f"Embedding returned for '{TEST_TEXT}'", f"dim={dim}  norm={norm:.4f}  t={elapsed:.2f}s")
        if dim == 1024:
            ok("Vector dimension is correct (1024)")
        else:
            fail(f"Unexpected vector dimension: {dim} (expected 1024)")
    else:
        fail("Embedding is empty or malformed", str(body)[:200])
else:
    fail(f"Embedding API error", f"status={status}  {str(body)[:200]}")


# 4. Generation
print(f"\n{BOLD}4. Test generation ({LLM_MODEL}){RESET}")

t0 = time.perf_counter()
status, body = http_post(
    f"{OLLAMA_URL}/v1/chat/completions",
    {
        "model": LLM_MODEL,
        "messages": [{"role": "user", "content": "say hello, in one word"}],
        "max_tokens": 20,
        "temperature": 0.1,
        "stream": False,
    },
    timeout=120,
)
elapsed = time.perf_counter() - t0

if status == 200 and isinstance(body, dict):
    choices = body.get("choices", [])
    if choices:
        reply = choices[0].get("message", {}).get("content", "").strip()
        usage = body.get("usage", {})
        ok(f"Generation succeeded", f'reply="{reply}"  tokens={usage.get("completion_tokens", "?")}  t={elapsed:.1f}s')
    else:
        fail("Empty response from the LLM", str(body)[:200])
else:
    fail(f"Generation error", f"status={status}  {str(body)[:300]}")


# 5. Qdrant
print(f"\n{BOLD}5. Qdrant{RESET}")

status, body = http_get(f"{QDRANT_URL}/")
if status == 200 and isinstance(body, dict):
    version = body.get("version", "?")
    ok(f"Qdrant reachable", f"v{version}  {QDRANT_URL}")
else:
    fail("Qdrant unreachable", f"status={status}  {body}")


# 6. Qdrant - test collection
print(f"\n{BOLD}6. Qdrant - create and drop a collection{RESET}")

http_delete(f"{QDRANT_URL}/collections/{TEST_COLLECTION}")

status, body = http_put(
    f"{QDRANT_URL}/collections/{TEST_COLLECTION}",
    {
        "vectors": {
            "dense": {"size": 1024, "distance": "Cosine"},
        },
        "sparse_vectors": {
            "sparse": {"modifier": "idf"},
        },
    },
)

if status == 200 and isinstance(body, dict) and body.get("result") is True:
    ok(f"Collection '{TEST_COLLECTION}' created (dense 1024 + sparse)")
else:
    fail(f"Could not create the collection", f"status={status}  {str(body)[:200]}")

status, body = http_get(f"{QDRANT_URL}/collections/{TEST_COLLECTION}")
if status == 200 and isinstance(body, dict):
    ok(f"Collection is readable")
else:
    fail("Could not read collection info", f"status={status}")

status, body = http_delete(f"{QDRANT_URL}/collections/{TEST_COLLECTION}")
if status == 200 and isinstance(body, dict) and body.get("result") is True:
    ok(f"Collection '{TEST_COLLECTION}' dropped")
else:
    fail("Could not drop the collection", f"status={status}  {body}")


# Summary
total = passed + failed
print(f"\n{'═' * 52}")
print(f"  Result: {GREEN}{passed} OK{RESET}  /  {RED}{failed} FAIL{RESET}  of {total} checks")
print(f"{'═' * 52}\n")

sys.exit(0 if failed == 0 else 1)
