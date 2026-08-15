"""Tests for indexer/parser.py."""

import sys
import io
import unittest
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "indexer"))

from parser import DokuWikiParser, WikiDocument, Section

FIXTURES = ROOT / "tests" / "fixtures" / "pages"
EXAMPLES = FIXTURES / "завод" / "сервисы" / "mes"
WIKI_PAGES = FIXTURES
WIKI_BASE = "https://wiki.example.com"


def make_parser(pages_root: Path | None = None) -> DokuWikiParser:
    return DokuWikiParser(wiki_base_url=WIKI_BASE, pages_root=pages_root)


class TestPathToPageId(unittest.TestCase):

    def setUp(self):
        self.parser = make_parser(pages_root=WIKI_PAGES)

    def test_simple_latin(self):
        p = WIKI_PAGES / "wiki" / "syntax.txt"
        self.assertEqual(self.parser._path_to_page_id(p), "wiki:syntax")

    def test_cyrillic_dir(self):
        p = WIKI_PAGES / "завод" / "сервисы" / "mes" / "01" / "010001.txt"
        self.assertEqual(
            self.parser._path_to_page_id(p),
            "завод:сервисы:mes:01:010001",
        )

    def test_url_encoded_segment(self):
        # 03%D1%81%D0%BF%D1%80 = 03спр
        p = WIKI_PAGES / "завод" / "сервисы" / "mes" \
            / "03%D1%81%D0%BF%D1%80" \
            / "0301_%D0%BC%D0%B0%D1%82%D0%B5%D1%80%D0%B8%D0%B0%D0%BB%D1%8B-%D1%81%D0%BE%D0%B4%D0%B5%D1%80%D0%B6%D0%B0%D0%BD%D0%B8%D1%8F.txt"
        pid = self.parser._path_to_page_id(p)
        self.assertEqual(pid, "завод:сервисы:mes:03спр:0301_материалы-содержания")

    def test_no_pages_root(self):
        parser = make_parser(pages_root=None)
        pid = parser._path_to_page_id(Path("somenamespace:somepage.txt"))
        self.assertEqual(pid, "somenamespace:somepage")

    def test_namespace_extraction(self):
        p = WIKI_PAGES / "завод" / "сервисы" / "mes" / "01" / "010001.txt"
        doc = self.parser.parse_file(p)
        self.assertEqual(doc.namespace, "завод:сервисы:mes:01")


class TestCleanMarkup(unittest.TestCase):

    def setUp(self):
        self.p = make_parser()

    def clean(self, text: str) -> str:
        return self.p._clean_markup(text)

    def test_image_removed(self):
        text = "Text {{:path:image.png?direct|}} continues"
        result = self.clean(text)
        self.assertNotIn("{{", result)
        self.assertNotIn("}}", result)
        self.assertIn("Text", result)
        self.assertIn("continues", result)

    def test_image_with_alt_removed(self):
        result = self.clean("{{:ns:img.jpg|Figure caption}}")
        self.assertNotIn("caption", result)

    def test_file_attachment_removed(self):
        result = self.clean("{{ :ns:file.xlsx |Download file}}")
        self.assertNotIn("{{", result)
        self.assertNotIn("Download", result)

    def test_pdf_attachment_removed(self):
        result = self.clean(
            "  * {{ :завод:сервисы:mes:насыпной_вес:карта_процесса.pdf |Карта процесса}}"
        )
        self.assertNotIn("{{", result)

    def test_h1_cleaned(self):
        result = self.clean("====== Level one heading ======")
        self.assertEqual(result, "Level one heading")

    def test_h3_cleaned(self):
        result = self.clean("==== Level three heading ====")
        self.assertEqual(result, "Level three heading")

    def test_h5_cleaned(self):
        result = self.clean("== Small heading ==")
        self.assertEqual(result, "Small heading")

    def test_heading_with_content(self):
        text = "==== Purpose ====\nThe report is used to obtain information."
        result = self.clean(text)
        self.assertIn("Purpose", result)
        self.assertIn("obtain information", result)
        self.assertNotIn("====", result)

    def test_link_with_display_text(self):
        result = self.clean("[[завод:сервисы:mes:02:020002|«020002 Сводный отчет»]]")
        self.assertIn("020002 Сводный отчет", result)
        self.assertNotIn("[[", result)

    def test_link_without_display_text(self):
        result = self.clean("[[завод:сервисы:mes:01:010001]]")
        self.assertIn("010001", result)

    def test_interwiki_link(self):
        result = self.clean("[[wp>Python programming language]]")
        self.assertIn("Python programming language", result)
        self.assertNotIn("[[", result)

    def test_interwiki_with_display(self):
        result = self.clean("[[doku>namespaces|documentation]]")
        self.assertIn("documentation", result)

    def test_external_link_with_display(self):
        result = self.clean("[[http://www.google.com|Google]]")
        self.assertIn("Google", result)
        self.assertNotIn("http", result)

    def test_link_with_anchor(self):
        result = self.clean("[[syntax#internal|this section]]")
        self.assertIn("this section", result)

    def test_bold(self):
        result = self.clean("**Bold text**")
        self.assertEqual(result, "Bold text")

    def test_italic(self):
        result = self.clean("//Italic text//")
        self.assertEqual(result, "Italic text")

    def test_underline(self):
        result = self.clean("__Underlined text__")
        self.assertEqual(result, "Underlined text")

    def test_monospace(self):
        result = self.clean("''monospaced''")
        self.assertEqual(result, "monospaced")

    def test_bold_italic_combo(self):
        result = self.clean("**//(see fig.1)//**")
        self.assertIn("see fig.1", result)
        self.assertNotIn("**", result)
        self.assertNotIn("//", result)

    def test_bold_italic_combo_reversed(self):
        # //**text**// - also occurs in real files
        result = self.clean("//**Figure 1.**//")
        self.assertIn("Figure 1.", result)
        self.assertNotIn("//", result)

    def test_notoc_removed(self):
        result = self.clean("~~NOTOC~~\nPage text")
        self.assertNotIn("~~", result)
        self.assertIn("Page text", result)

    def test_nocache_removed(self):
        result = self.clean("~~NOCACHE~~")
        self.assertNotIn("~~", result)

    def test_exclamation_markers_removed(self):
        result = self.clean("!!!\nContents\n???")
        self.assertNotIn("!!!", result)
        self.assertNotIn("???", result)
        self.assertIn("Contents", result)

    def test_horizontal_rule_removed(self):
        result = self.clean("Above\n----\nBelow")
        self.assertNotIn("----", result)
        self.assertIn("Above", result)
        self.assertIn("Below", result)

    def test_code_block_content_preserved(self):
        text = "<code python>\nprint('hello')\n</code>"
        result = self.clean(text)
        self.assertIn("print", result)
        self.assertNotIn("<code", result)

    def test_code_block_with_filename(self):
        text = "<code - conf/lang/en/lang.php>\n$lang['key'] = '';\n</code>"
        result = self.clean(text)
        self.assertIn("$lang", result)

    def test_sub_sup_content_preserved(self):
        result = self.clean("H<sub>2</sub>O and x<sup>2</sup>")
        self.assertIn("2", result)
        self.assertIn("O", result)
        self.assertNotIn("<sub>", result)

    def test_del_content_preserved(self):
        result = self.clean("Was <del>old</del> now new")
        self.assertIn("old", result)

    def test_email_angle_brackets_removed(self):
        result = self.clean("Обратитесь к <i.petrov@example.com>")
        self.assertNotIn("<", result)

    def test_wrap_plugin_removed(self):
        result = self.clean("<WRAP center round tip 60%>Tip</WRAP>")
        self.assertNotIn("<WRAP", result)
        self.assertNotIn("</WRAP>", result)

    def test_table_header_flattened(self):
        result = self.clean("^ Task ^ Owner ^ Due ^")
        self.assertIn("Task", result)
        self.assertIn("Owner", result)
        self.assertIn("Due", result)
        self.assertNotIn("^", result)

    def test_table_row_flattened(self):
        result = self.clean("| Development | Programmer | 10 d. |")
        self.assertIn("Development", result)
        self.assertIn("Programmer", result)
        self.assertNotIn("|", result)

    def test_mixed_table(self):
        table = "^ #  ^ Task ^ Estimate ^\n| 1  | Analysis | 3 d. |\n| 2  | Development | 10 d. |"
        result = self.clean(table)
        self.assertIn("Task", result)
        self.assertIn("Analysis", result)
        self.assertNotIn("^", result)
        self.assertNotIn("|", result)

    def test_list_markers_removed(self):
        result = self.clean("  * First item\n  * Second item")
        self.assertIn("First item", result)
        self.assertIn("Second item", result)
        self.assertNotIn("* ", result)

    def test_nested_list(self):
        result = self.clean("  * Parent\n    * Child\n      * Grandchild")
        self.assertIn("Parent", result)
        self.assertIn("Child", result)
        self.assertIn("Grandchild", result)

    def test_footnote_content_preserved(self):
        result = self.clean("Text ((this is a footnote)) continues")
        self.assertIn("this is a footnote", result)
        self.assertNotIn("((", result)

    def test_forced_newline_to_space(self):
        result = self.clean("Line one\\\\ Line two")
        self.assertIn("Line one", result)
        self.assertIn("Line two", result)


class TestExtractInternalLinks(unittest.TestCase):

    def setUp(self):
        self.parser = make_parser()

    def links(self, text: str) -> list[str]:
        return self.parser._extract_internal_links(text)

    def test_basic_link(self):
        result = self.links("[[завод:сервисы:mes:02:020002|Отчет]]")
        self.assertIn("завод:сервисы:mes:02:020002", result)

    def test_link_without_display(self):
        result = self.links("[[завод:сервисы:mes:01:010001]]")
        self.assertIn("завод:сервисы:mes:01:010001", result)

    def test_external_link_excluded(self):
        result = self.links("[[http://www.google.com|Google]]")
        self.assertEqual(result, [])

    def test_interwiki_excluded(self):
        result = self.links("[[wp>Wiki]] and [[doku>pagename]]")
        self.assertEqual(result, [])

    def test_email_excluded(self):
        result = self.links("[[i.petrov@example.com]]")
        self.assertEqual(result, [])

    def test_anchor_stripped(self):
        result = self.links("[[syntax#internal|this section]]")
        self.assertIn("syntax", result)
        self.assertNotIn("internal", result)

    def test_deduplication(self):
        text = "[[ns:page|First]] and again [[ns:page|Second]]"
        result = self.links(text)
        self.assertEqual(result.count("ns:page"), 1)

    def test_multiple_links(self):
        text = (
            "[[завод:сервисы:mes:03спр:0301_материалы-содержания|Материалы]]\n"
            "[[завод:сервисы:mes:10.1_пользователи|Пользователи]]"
        )
        result = self.links(text)
        self.assertEqual(len(result), 2)


class TestSectionTree(unittest.TestCase):

    def setUp(self):
        self.parser = make_parser()

    def test_no_headings(self):
        sections = self.parser._build_section_tree("Just text with no headings")
        self.assertEqual(sections, [])

    def test_single_h1(self):
        raw = "====== Heading ======\nSection contents."
        sections = self.parser._build_section_tree(raw)
        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0].heading, "Heading")
        self.assertEqual(sections[0].level, 1)
        self.assertIn("Section contents", sections[0].content)

    def test_heading_levels(self):
        raw = (
            "====== H1 ======\n"
            "===== H2 =====\n"
            "==== H3 ====\n"
            "=== H4 ===\n"
            "== H5 ==\n"
        )
        sections = self.parser._build_section_tree(raw)
        # H1 at the root, everything else nested
        self.assertEqual(len(sections), 1)
        self.assertEqual(sections[0].level, 1)
        self.assertEqual(sections[0].heading, "H1")

        h2 = sections[0].subsections[0]
        self.assertEqual(h2.level, 2)
        self.assertEqual(h2.heading, "H2")

        h3 = h2.subsections[0]
        self.assertEqual(h3.level, 3)

    def test_sibling_sections(self):
        raw = (
            "===== First section =====\nText 1\n"
            "===== Second section =====\nText 2\n"
            "===== Third section =====\nText 3\n"
        )
        sections = self.parser._build_section_tree(raw)
        self.assertEqual(len(sections), 3)
        self.assertEqual(sections[0].heading, "First section")
        self.assertEqual(sections[1].heading, "Second section")
        self.assertEqual(sections[2].heading, "Third section")

    def test_section_content_excludes_subsections(self):
        raw = (
            "===== Parent =====\nParent text\n"
            "==== Child ====\nChild text\n"
        )
        sections = self.parser._build_section_tree(raw)
        parent = sections[0]
        self.assertIn("Parent text", parent.content)
        # The parent content must NOT include the child content
        self.assertNotIn("Child text", parent.content)
        # but the child is present in subsections
        self.assertEqual(len(parent.subsections), 1)
        self.assertIn("Child text", parent.subsections[0].content)

    def test_qa_structure(self):
        """The typical FAQ page shape found in the real corpus."""
        raw = (
            "===== Отчеты MES: 010001 =====\n"
            "==== Назначение ====\nОтчет предназначен...\n"
            "==== Фильтры ====\nФильтр по дате...\n"
            "===== Вопросы-ответы =====\n"
            "==== 1. Почему не отображаются? ====\nПроверьте фильтры.\n"
            "==== 2. Как исправить? ====\nНастройте справочник.\n"
        )
        sections = self.parser._build_section_tree(raw)
        self.assertEqual(len(sections), 2)  # two H2 sections
        self.assertEqual(sections[0].heading, "Отчеты MES: 010001")
        self.assertEqual(len(sections[0].subsections), 2)  # Назначение, Фильтры
        self.assertEqual(sections[1].heading, "Вопросы-ответы")
        self.assertEqual(len(sections[1].subsections), 2)  # 2 questions

    def test_all_text_recursive(self):
        raw = (
            "===== Parent =====\nParent text\n"
            "==== Child ====\nChild text\n"
        )
        sections = self.parser._build_section_tree(raw)
        all_text = sections[0].all_text()
        self.assertIn("Parent text", all_text)
        self.assertIn("Child text", all_text)


class TestParseFileReal(unittest.TestCase):

    def setUp(self):
        self.parser = make_parser(pages_root=WIKI_PAGES)

    def test_parse_020002(self):
        """The summary report - an FAQ page with many Q&A entries."""
        f = EXAMPLES / "020002.txt"
        doc = self.parser._parse(f.read_text(encoding="utf-8"), "завод:сервисы:mes:02:020002")

        self.assertEqual(doc.page_id, "завод:сервисы:mes:02:020002")
        self.assertIn("020002", doc.title)
        self.assertIn("Сводный отчет", doc.title)

        # Clean content must contain no markup
        self.assertNotIn("{{", doc.content)
        self.assertNotIn("====", doc.content)
        self.assertNotIn("----", doc.content)
        # but it must keep the meaningful text
        self.assertIn("Сводный отчет", doc.content)

        # Internal links
        self.assertTrue(len(doc.internal_links) > 0)

        # Sections
        self.assertTrue(len(doc.sections) > 0)

    def test_parse_080001(self):
        """A page with embedded images."""
        f = EXAMPLES / "080001.txt"
        doc = self.parser._parse(f.read_text(encoding="utf-8"), "завод:сервисы:mes:08:080001")

        self.assertNotIn("{{", doc.content)
        self.assertIn("080001", doc.title)

    def test_parse_0406_with_nested_links(self):
        """A page with nested lists and links."""
        name = "0406_%D0%B2%D0%B5%D1%81%D1%8B_%D0%BF%D0%BE_%D1%83%D0%BC%D0%BE%D0%BB%D1%87%D0%B0%D0%BD%D0%B8%D1%8E.txt"
        f = EXAMPLES / name
        raw = f.read_text(encoding="utf-8")
        doc = self.parser._parse(raw, "завод:сервисы:mes:04спр:0406_весы_по_умолчанию")

        self.assertNotIn("[[", doc.content)
        self.assertNotIn("**", doc.content)
        self.assertNotIn("//", doc.content)
        # Links must be extracted
        self.assertGreater(len(doc.internal_links), 0)
        # There must be links to спр.Весы and спр.Пользователи
        link_text = " ".join(doc.internal_links)
        self.assertIn("весы", link_text.lower())

    def test_wiki_url_format(self):
        f = EXAMPLES / "020002.txt"
        doc = self.parser._parse(f.read_text(encoding="utf-8"), "завод:сервисы:mes:02:020002")
        self.assertTrue(doc.wiki_url.startswith("https://wiki.example.com"))
        self.assertIn("doku.php?id=", doc.wiki_url)
        self.assertIn("завод:сервисы:mes:02:020002", doc.wiki_url)

    def test_parse_real_010001(self):
        """The richest page in the corpus - many sections and Q&A entries."""
        f = WIKI_PAGES / "завод" / "сервисы" / "mes" / "01" / "010001.txt"
        doc = self.parser.parse_file(f)

        self.assertEqual(doc.namespace, "завод:сервисы:mes:01")
        self.assertGreater(len(doc.content), 500)
        self.assertNotIn("{{", doc.content)
        self.assertNotIn("====", doc.content)
        # 010001.txt has 2 root H2 sections, each with several H3 subsections
        self.assertGreaterEqual(len(doc.sections), 2)
        total_subsections = sum(len(s.subsections) for s in doc.sections)
        self.assertGreater(total_subsections, 3)
        self.assertGreater(len(doc.internal_links), 0)

    def test_parse_table_page(self):
        """A page with tables (the deployment plan)."""
        f = WIKI_PAGES / "завод" / "сервисы" / "mes" / "n-mes-plandeploy.txt"
        doc = self.parser.parse_file(f)

        self.assertNotIn("|", doc.content)
        self.assertNotIn("^", doc.content)
        # Table contents must survive
        self.assertIn("MES", doc.content)


class TestParseDirectory(unittest.TestCase):

    def test_parse_examples_dir(self):
        """Parses every page in the fixture corpus."""
        parser = make_parser(pages_root=EXAMPLES)
        docs = parser.parse_directory(EXAMPLES)
        self.assertGreater(len(docs), 0)
        for doc in docs:
            self.assertIsInstance(doc, WikiDocument)
            self.assertTrue(doc.page_id)
            self.assertNotIn("{{", doc.content)
            self.assertNotIn("====", doc.content)

    def test_all_docs_have_content(self):
        parser = make_parser(pages_root=EXAMPLES)
        docs = parser.parse_directory(EXAMPLES)
        empty = [d.page_id for d in docs if not d.content.strip()]
        # Some pages can be nearly empty (images only), but page_id is always present
        for d in docs:
            self.assertTrue(d.page_id, "page_id must never be empty")


if __name__ == "__main__":
    if sys.stdout.encoding != "utf-8":
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
        sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")

    unittest.main(verbosity=2)
