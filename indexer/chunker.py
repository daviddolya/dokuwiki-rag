"""
Heading-aware chunking WikiDocument -> list[Chunk].

Strategy: split by headings first, then inside a section by paragraphs, lines, sentences, tokens.
Code blocks and tables are atomic and never split.
Chunks within one section overlap by chunk_overlap tokens.
"""

import re
import uuid
import logging
from dataclasses import dataclass
from typing import Literal

import tiktoken

from parser import WikiDocument, Section, DokuWikiParser

logger = logging.getLogger(__name__)

_ENCODER = tiktoken.get_encoding("cl100k_base")
_PARSER = DokuWikiParser()  # only needed for _clean_markup when extracting the preamble


@dataclass
class Chunk:
    chunk_id: str                         # UUID
    document_id: str                      # WikiDocument.page_id
    title: str
    namespace: str
    wiki_url: str
    section_heading: str                  # nearest heading
    heading_hierarchy: list[str]          # heading path from the root
    content: str
    chunk_type: Literal["text", "table", "code"]
    chunk_sequence: int                   # sequence number within the document
    context_prefix: str = ""              # LLM context for contextual retrieval


class HeadingAwareChunker:

    _HEADING_RE = re.compile(
        r'^(={2,6})[ \t]*(.+?)[ \t]*\1[ \t]*$', re.MULTILINE
    )
    _CODE_BLOCK_RE = re.compile(
        r'<(?:code|file)[^>]*>(.*?)</(?:code|file)>',
        re.DOTALL | re.IGNORECASE,
    )

    def __init__(self, chunk_size: int = 512, chunk_overlap: int = 77) -> None:
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(self, doc: WikiDocument) -> list[Chunk]:
        chunks: list[Chunk] = []
        counter = [0]  # a list, so it can be passed by reference into the recursion

        raw_blocks = self._index_raw_blocks(doc.raw_markup)

        preamble = self._extract_preamble(doc.raw_markup)
        if preamble.strip():
            self._emit_chunks(
                preamble, doc,
                heading=doc.title,
                hierarchy=[doc.title],
                chunk_type="text",
                chunks=chunks,
                counter=counter,
            )

        for section in doc.sections:
            self._chunk_section(section, doc, [doc.title], raw_blocks, chunks, counter)

        # fallback: a document with no sections and no preamble
        if not chunks and doc.content.strip():
            self._emit_chunks(
                doc.content, doc,
                heading=doc.title,
                hierarchy=[doc.title],
                chunk_type="text",
                chunks=chunks,
                counter=counter,
            )

        return chunks

    def _chunk_section(
        self,
        section: Section,
        doc: WikiDocument,
        parent_hierarchy: list[str],
        raw_blocks: dict,
        chunks: list[Chunk],
        counter: list[int],
    ) -> None:
        hierarchy = parent_hierarchy + [section.heading]

        if section.content.strip():
            chunk_type = self._detect_chunk_type(section.content, raw_blocks)
            text = f"{section.heading}\n\n{section.content}"
            self._emit_chunks(
                text, doc,
                heading=section.heading,
                hierarchy=hierarchy,
                chunk_type=chunk_type,
                chunks=chunks,
                counter=counter,
            )

        for sub in section.subsections:
            self._chunk_section(sub, doc, hierarchy, raw_blocks, chunks, counter)

    def _emit_chunks(
        self,
        text: str,
        doc: WikiDocument,
        heading: str,
        hierarchy: list[str],
        chunk_type: str,
        chunks: list[Chunk],
        counter: list[int],
    ) -> None:
        # Code and tables are never split
        if chunk_type in ("table", "code"):
            if text.strip():
                chunks.append(
                    self._make_chunk(text, doc, heading, hierarchy, chunk_type, counter)
                )
            return

        for part in self._recursive_split(text):
            if part.strip():
                chunks.append(
                    self._make_chunk(part, doc, heading, hierarchy, chunk_type, counter)
                )

    def _make_chunk(
        self,
        content: str,
        doc: WikiDocument,
        heading: str,
        hierarchy: list[str],
        chunk_type: str,
        counter: list[int],
    ) -> Chunk:
        chunk = Chunk(
            chunk_id=str(uuid.uuid4()),
            document_id=doc.page_id,
            title=doc.title,
            namespace=doc.namespace,
            wiki_url=doc.wiki_url,
            section_heading=heading,
            heading_hierarchy=list(hierarchy),
            content=content.strip(),
            chunk_type=chunk_type,
            chunk_sequence=counter[0],
        )
        counter[0] += 1
        return chunk

    def _recursive_split(self, text: str) -> list[str]:
        """Splits text recursively: paragraphs -> lines -> sentences -> forcibly by tokens."""
        if self._count_tokens(text) <= self.chunk_size:
            return [text]

        parts = text.split("\n\n")
        if len(parts) > 1:
            return self._merge_splits(parts, "\n\n")

        parts = text.split("\n")
        if len(parts) > 1:
            return self._merge_splits(parts, "\n")

        parts = re.split(r"(?<=[.!?])\s+", text)
        if len(parts) > 1:
            return self._merge_splits(parts, " ")

        return self._force_split(text)

    def _merge_splits(self, parts: list[str], separator: str) -> list[str]:
        """Glues the parts into chunks with overlap."""
        result: list[str] = []
        current: list[str] = []
        current_tokens = 0

        for part in parts:
            if not part.strip():
                continue

            part_tokens = self._count_tokens(part)

            if part_tokens > self.chunk_size:
                if current:
                    result.append(separator.join(current))
                    current = self._overlap_tail(current, separator)
                    current_tokens = self._count_tokens(separator.join(current)) if current else 0
                result.extend(self._recursive_split(part))
                continue

            if current and current_tokens + part_tokens > self.chunk_size:
                result.append(separator.join(current))
                current = self._overlap_tail(current, separator)
                current_tokens = self._count_tokens(separator.join(current)) if current else 0

            current.append(part)
            current_tokens += part_tokens

        if current:
            tail = separator.join(current).strip()
            if tail:
                result.append(tail)

        return result

    def _overlap_tail(self, parts: list[str], separator: str) -> list[str]:
        """The tail of parts that fits into chunk_overlap tokens."""
        tail: list[str] = []
        total = 0
        for part in reversed(parts):
            t = self._count_tokens(part)
            if total + t <= self.chunk_overlap:
                tail.insert(0, part)
                total += t
            else:
                break
        return tail

    def _force_split(self, text: str) -> list[str]:
        """Last resort: split straight on token boundaries."""
        tokens = _ENCODER.encode(text)
        result: list[str] = []
        step = max(self.chunk_size - self.chunk_overlap, 1)
        start = 0
        while start < len(tokens):
            end = min(start + self.chunk_size, len(tokens))
            result.append(_ENCODER.decode(tokens[start:end]))
            start += step
        return result

    def _extract_preamble(self, raw_markup: str) -> str:
        """Text preceding the first heading."""
        m = self._HEADING_RE.search(raw_markup)
        if not m or m.start() < 5:
            return ""
        raw_pre = raw_markup[: m.start()].strip()
        if not raw_pre:
            return ""
        return _PARSER._clean_markup(raw_pre)

    def _index_raw_blocks(self, raw_markup: str) -> dict:
        """Collects code fingerprints and a has-tables flag from raw_markup."""
        code_snippets: set[str] = set()
        for m in self._CODE_BLOCK_RE.finditer(raw_markup):
            text = m.group(1).strip()
            if text:
                code_snippets.add(text[:120])

        has_table = bool(re.search(r"^[|^]", raw_markup, re.MULTILINE))
        return {"code": code_snippets, "has_table": has_table}

    def _detect_chunk_type(
        self,
        content: str,
        raw_blocks: dict,
    ) -> Literal["text", "table", "code"]:
        content_stripped = content.strip()

        for snippet in raw_blocks["code"]:
            if content_stripped.startswith(snippet[:80]):
                return "code"

        if raw_blocks["has_table"]:
            lines = [l for l in content_stripped.split("\n") if l.strip()]
            if len(lines) >= 2:
                table_like = sum(
                    1 for l in lines
                    if "  " in l and len(l.split("  ")) >= 2 and len(l.split()) >= 2
                )
                if table_like / len(lines) > 0.5:
                    return "table"

        return "text"

    @staticmethod
    def _count_tokens(text: str) -> int:
        return len(_ENCODER.encode(text))
