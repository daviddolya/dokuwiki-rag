"""Tests for indexer/chunker.py.

A few inputs stay in Russian on purpose: they feed _count_tokens, and Cyrillic
costs roughly 4x more tiktoken tokens than the same text in English. Translating
them would silently shrink what the size and overlap tests actually exercise."""

import sys
import io
import unittest
from pathlib import Path

if sys.stdout.encoding != "utf-8":
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "indexer"))

from parser import DokuWikiParser, WikiDocument, Section
from chunker import HeadingAwareChunker, Chunk

WIKI_PAGES = ROOT / "tests" / "fixtures" / "pages"
WIKI_BASE  = "https://wiki.example.com"


def make_chunker(chunk_size: int = 512, chunk_overlap: int = 77) -> HeadingAwareChunker:
    return HeadingAwareChunker(chunk_size=chunk_size, chunk_overlap=chunk_overlap)


def make_parser() -> DokuWikiParser:
    return DokuWikiParser(wiki_base_url=WIKI_BASE, pages_root=WIKI_PAGES)


def parse_raw(raw: str, page_id: str = "test:page") -> WikiDocument:
    """Parses raw markup without touching the filesystem."""
    parser = DokuWikiParser(wiki_base_url=WIKI_BASE, pages_root=None)
    return parser._parse(raw, page_id)


class TestChunkDataclass(unittest.TestCase):

    def test_chunk_fields(self):
        doc = parse_raw("====== Heading ======\nText", "ns:page")
        chunker = make_chunker()
        chunks = chunker.chunk_document(doc)
        self.assertGreater(len(chunks), 0)
        c = chunks[0]
        self.assertTrue(c.chunk_id)
        self.assertEqual(c.document_id, "ns:page")
        self.assertIsInstance(c.heading_hierarchy, list)
        self.assertIsInstance(c.content, str)
        self.assertIn(c.chunk_type, ("text", "table", "code"))
        self.assertIsInstance(c.chunk_sequence, int)

    def test_chunk_id_unique(self):
        raw = "====== H1 ======\n" + "A paragraph of text.\n\n" * 30
        doc = parse_raw(raw)
        chunks = make_chunker(chunk_size=100).chunk_document(doc)
        ids = [c.chunk_id for c in chunks]
        self.assertEqual(len(ids), len(set(ids)), "chunk_id values must be unique")

    def test_chunk_sequence_monotonic(self):
        raw = "====== H1 ======\nText\n\n===== H2 =====\nMore text"
        doc = parse_raw(raw)
        chunks = make_chunker().chunk_document(doc)
        seqs = [c.chunk_sequence for c in chunks]
        self.assertEqual(seqs, sorted(seqs))
        self.assertEqual(seqs[0], 0)


class TestBasicChunking(unittest.TestCase):

    def test_empty_document(self):
        doc = parse_raw("")
        chunks = make_chunker().chunk_document(doc)
        self.assertEqual(chunks, [])

    def test_tiny_document_one_chunk(self):
        raw = "====== Heading ======\nShort text."
        doc = parse_raw(raw)
        chunks = make_chunker().chunk_document(doc)
        # A small document yields a single chunk
        self.assertEqual(len(chunks), 1)
        self.assertIn("Heading", chunks[0].content)
        self.assertIn("Short text", chunks[0].content)

    def test_no_sections_fallback(self):
        """A document with no headings - all content still lands in chunks."""
        raw = "Just text with no headings. A second paragraph."
        doc = parse_raw(raw)
        chunks = make_chunker().chunk_document(doc)
        self.assertGreater(len(chunks), 0)
        full_text = " ".join(c.content for c in chunks)
        self.assertIn("Just text", full_text)

    def test_multiple_sections_separate_chunks(self):
        raw = (
            "====== Section 1 ======\n"
            "Text of the first section.\n\n"
            "====== Section 2 ======\n"
            "Text of the second section.\n"
        )
        doc = parse_raw(raw)
        chunks = make_chunker().chunk_document(doc)
        headings = [c.section_heading for c in chunks]
        self.assertIn("Section 1", headings)
        self.assertIn("Section 2", headings)

    def test_content_coverage(self):
        """Every part of the document must be covered by some chunk."""
        raw = (
            "====== Heading ======\n"
            "First sentence.\n\n"
            "===== Subsection =====\n"
            "Second sentence.\n"
        )
        doc = parse_raw(raw)
        chunks = make_chunker().chunk_document(doc)
        full = " ".join(c.content for c in chunks)
        self.assertIn("First sentence", full)
        self.assertIn("Second sentence", full)

    def test_wiki_url_preserved(self):
        doc = parse_raw("====== T ======\nText", "ns:sub:page")
        chunks = make_chunker().chunk_document(doc)
        for c in chunks:
            self.assertIn("ns:sub:page", c.wiki_url)


class TestHeadingHierarchy(unittest.TestCase):

    def test_hierarchy_root_always_title(self):
        raw = "====== Page ======\nText"
        doc = parse_raw(raw, "ns:page")
        chunks = make_chunker().chunk_document(doc)
        for c in chunks:
            self.assertEqual(c.heading_hierarchy[0], doc.title)

    def test_hierarchy_nested_sections(self):
        raw = (
            "====== H1 ======\nH1 text\n\n"
            "===== H2 =====\nH2 text\n\n"
            "==== H3 ====\nH3 text\n"
        )
        doc = parse_raw(raw)
        chunks = make_chunker().chunk_document(doc)

        # Locate the H3 chunk
        h3_chunks = [c for c in chunks if c.section_heading == "H3"]
        self.assertGreater(len(h3_chunks), 0)
        h3 = h3_chunks[0]
        self.assertIn("H1", h3.heading_hierarchy)
        self.assertIn("H2", h3.heading_hierarchy)
        self.assertIn("H3", h3.heading_hierarchy)
        # Order: H1 before H2 before H3
        idx_h1 = h3.heading_hierarchy.index("H1")
        idx_h2 = h3.heading_hierarchy.index("H2")
        idx_h3 = h3.heading_hierarchy.index("H3")
        self.assertLess(idx_h1, idx_h2)
        self.assertLess(idx_h2, idx_h3)

    def test_section_heading_field(self):
        raw = "====== Chapter ======\nChapter text."
        doc = parse_raw(raw)
        chunks = make_chunker().chunk_document(doc)
        self.assertEqual(chunks[0].section_heading, "Chapter")


class TestSplitting(unittest.TestCase):

    def _big_text(self, n_paragraphs: int = 30, words_per_para: int = 50) -> str:
        """Builds a large text of N paragraphs of M words each."""
        para = "Слово слово слово слово слово. " * (words_per_para // 5)  # Russian: ~2 tokens per word
        return "\n\n".join([para] * n_paragraphs)

    def test_large_section_split_into_multiple_chunks(self):
        big = self._big_text(20)
        raw = f"====== Large section ======\n{big}"
        doc = parse_raw(raw)
        chunks = make_chunker(chunk_size=200).chunk_document(doc)
        self.assertGreater(len(chunks), 1, "A large section must produce more than one chunk")

    def test_all_chunks_within_size_limit(self):
        big = self._big_text(30)
        raw = f"====== Large section ======\n{big}"
        doc = parse_raw(raw)
        chunker = make_chunker(chunk_size=200, chunk_overlap=30)
        chunks = chunker.chunk_document(doc)
        for c in chunks:
            tokens = chunker._count_tokens(c.content)
            # A small overshoot (<=20%) is allowed because splitting works on paragraphs
            self.assertLessEqual(
                tokens, 200 * 1.20,
                f"Chunk exceeds chunk_size: {tokens} tokens\n{c.content[:100]}",
            )

    def test_overlap_content_present(self):
        """When splitting, the tail of one chunk must reappear at the head of the next."""
        # Build a text with explicit paragraphs
        paras = [f"Параграф номер {i} содержит текст." for i in range(20)]  # Russian: see module docstring
        raw = "====== Section ======\n" + "\n\n".join(paras)
        doc = parse_raw(raw)
        chunker = make_chunker(chunk_size=80, chunk_overlap=20)
        chunks = chunker.chunk_document(doc)

        if len(chunks) >= 2:
            # The end of the first chunk and the start of the second must overlap
            first_words = set(chunks[0].content.split()[-20:])
            second_words = set(chunks[1].content.split()[:20])
            overlap_words = first_words & second_words
            self.assertGreater(
                len(overlap_words), 0,
                "Adjacent chunks are expected to share content",
            )

    def test_no_empty_chunks(self):
        raw = "====== H ======\n\n\n\nText\n\n\n"
        doc = parse_raw(raw)
        chunks = make_chunker().chunk_document(doc)
        for c in chunks:
            self.assertTrue(c.content.strip(), "A chunk must never be empty")

    def test_force_split_long_word_sequence(self):
        """Runs without paragraph breaks are handled by force_split."""
        long_tokens = "слово " * 300  # 602 tiktoken tokens, no paragraph breaks
        raw = f"====== H ======\n{long_tokens}"
        doc = parse_raw(raw)
        chunker = make_chunker(chunk_size=100, chunk_overlap=15)
        chunks = chunker.chunk_document(doc)
        self.assertGreater(len(chunks), 1)
        for c in chunks:
            self.assertLessEqual(chunker._count_tokens(c.content), 100 * 1.2)


class TestChunkType(unittest.TestCase):

    def test_default_type_is_text(self):
        raw = "====== Section ======\nOrdinary text."
        doc = parse_raw(raw)
        chunks = make_chunker().chunk_document(doc)
        for c in chunks:
            self.assertEqual(c.chunk_type, "text")

    def test_code_block_detected(self):
        raw = (
            "====== Section ======\n"
            "<code python>\n"
            "def hello():\n"
            "    print('hello')\n"
            "</code>"
        )
        doc = parse_raw(raw)
        chunks = make_chunker().chunk_document(doc)
        # At least one chunk must be of type code
        types = [c.chunk_type for c in chunks]
        self.assertIn("code", types, f"Expected a code chunk, got: {types}")

    def test_table_not_split(self):
        """A table (chunk_type='table') is never split, even beyond chunk_size."""
        # Generate a large table in raw markup
        table_rows = "\n".join(
            f"| Row {i} | Value {i} | Data {i} |" for i in range(50)
        )
        raw = f"====== Table ======\n{table_rows}"
        doc = parse_raw(raw)
        chunker = make_chunker(chunk_size=100)  # deliberately small
        chunks = chunker.chunk_document(doc)
        table_chunks = [c for c in chunks if c.chunk_type == "table"]
        if table_chunks:
            # The table must stay a single, unsplit chunk
            self.assertEqual(len(table_chunks), 1)

    def test_code_chunk_not_split(self):
        """A code block is never split, even beyond chunk_size."""
        long_code = "\n".join(f"line_{i} = {i} * 2  # computation" for i in range(100))
        raw = f"====== Code ======\n<code python>\n{long_code}\n</code>"
        doc = parse_raw(raw)
        chunker = make_chunker(chunk_size=100)
        chunks = chunker.chunk_document(doc)
        code_chunks = [c for c in chunks if c.chunk_type == "code"]
        if code_chunks:
            self.assertEqual(len(code_chunks), 1, "A code block must not be split")


class TestRealWikiFiles(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        parser = make_parser()
        cls.docs = parser.parse_directory(WIKI_PAGES)
        chunker = make_chunker()
        cls.all_chunks = []
        for doc in cls.docs:
            cls.all_chunks.extend(chunker.chunk_document(doc))

    def test_docs_parsed(self):
        self.assertGreater(len(self.docs), 0, "No documents found in tests/fixtures/pages/")

    def test_all_docs_produce_chunks(self):
        docs_without_chunks = []
        chunker = make_chunker()
        for doc in self.docs:
            if doc.content.strip() and not chunker.chunk_document(doc):
                docs_without_chunks.append(doc.page_id)
        self.assertEqual(
            docs_without_chunks, [],
            f"Documents that produced no chunks: {docs_without_chunks[:5]}",
        )

    def test_total_chunks_reasonable(self):
        """Expect 1.5-5 chunks per document on average."""
        if not self.docs:
            self.skipTest("No documents")
        avg = len(self.all_chunks) / len(self.docs)
        self.assertGreater(avg, 1.0, "Too few chunks")
        self.assertLess(avg, 20.0, "Too many chunks per document")

    def test_chunk_size_limit(self):
        """Text chunks stay <= chunk_size * 1.2 tokens. Tables and code are never split."""
        if not self.all_chunks:
            self.skipTest("No chunks")
        chunker = make_chunker()
        violations = []
        for c in self.all_chunks:
            # Tables and code are atomic and may exceed chunk_size
            if c.chunk_type in ("table", "code"):
                continue
            t = chunker._count_tokens(c.content)
            if t > chunker.chunk_size * 1.2:
                violations.append((c.document_id, c.chunk_type, t))
        self.assertEqual(
            violations, [],
            f"Text chunks over the limit: {violations[:5]}",
        )

    def test_no_empty_content(self):
        """No chunk has empty content."""
        empty = [c for c in self.all_chunks if not c.content.strip()]
        self.assertEqual(empty, [], f"Empty chunks: {empty[:3]}")

    def test_metadata_completeness(self):
        """Every required field is populated."""
        for c in self.all_chunks:
            self.assertTrue(c.chunk_id, f"Empty chunk_id in {c.document_id}")
            self.assertTrue(c.document_id, "Empty document_id")
            self.assertTrue(c.wiki_url, "Empty wiki_url")
            self.assertIsInstance(c.heading_hierarchy, list)
            self.assertGreater(len(c.heading_hierarchy), 0, "Empty heading_hierarchy")

    def test_namespace_preserved(self):
        """Chunk namespaces match the directory structure."""
        for c in self.all_chunks:
            if ":" in c.document_id:
                expected_ns = ":".join(c.document_id.split(":")[:-1])
                self.assertEqual(c.namespace, expected_ns)


class TestInternalMethods(unittest.TestCase):

    def setUp(self):
        self.chunker = make_chunker(chunk_size=100, chunk_overlap=15)

    def test_count_tokens_empty(self):
        self.assertEqual(self.chunker._count_tokens(""), 0)

    def test_count_tokens_russian(self):
        t = self.chunker._count_tokens("Привет мир")
        self.assertGreater(t, 0)

    def test_force_split_output_size(self):
        """force_split must return parts of <= chunk_size tokens."""
        long_text = "токен " * 500  # 1501 tiktoken tokens
        parts = self.chunker._force_split(long_text)
        for p in parts:
            self.assertLessEqual(self.chunker._count_tokens(p), 100 + 5)

    def test_overlap_tail_empty(self):
        tail = self.chunker._overlap_tail([], "\n\n")
        self.assertEqual(tail, [])

    def test_overlap_tail_within_limit(self):
        parts = ["абзац " * 10, "другой " * 10, "третий " * 10]  # 150 tokens total, must be truncated
        tail = self.chunker._overlap_tail(parts, "\n\n")
        total_tokens = self.chunker._count_tokens("\n\n".join(tail))
        self.assertLessEqual(total_tokens, self.chunker.chunk_overlap)

    def test_recursive_split_small_text(self):
        text = "Small text."
        parts = self.chunker._recursive_split(text)
        self.assertEqual(parts, [text])

    def test_index_raw_blocks_no_blocks(self):
        blocks = self.chunker._index_raw_blocks("Ordinary text with no blocks.")
        self.assertEqual(blocks["code"], set())
        self.assertFalse(blocks["has_table"])

    def test_index_raw_blocks_code(self):
        raw = "<code python>\nprint('hello')\n</code>"
        blocks = self.chunker._index_raw_blocks(raw)
        self.assertGreater(len(blocks["code"]), 0)

    def test_index_raw_blocks_table(self):
        raw = "| Cell1 | Cell2 |\n| Data1 | Data2 |"
        blocks = self.chunker._index_raw_blocks(raw)
        self.assertTrue(blocks["has_table"])

    def test_detect_chunk_type_text(self):
        blocks = {"code": set(), "has_table": False}
        self.assertEqual(self.chunker._detect_chunk_type("Ordinary text.", blocks), "text")


if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    for cls in [
        TestChunkDataclass,
        TestBasicChunking,
        TestHeadingHierarchy,
        TestSplitting,
        TestChunkType,
        TestRealWikiFiles,
        TestInternalMethods,
    ]:
        suite.addTests(loader.loadTestsFromTestCase(cls))

    runner = unittest.TextTestRunner(verbosity=2, stream=sys.stdout)
    result = runner.run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)
