"""
Parser for DokuWiki .txt files -> WikiDocument.

DokuWiki heading levels:
  ====== H1 ======  (6 signs)
  ...
  == H5 ==          (2 signs)
"""

import re
import urllib.parse
import logging
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class Section:
    heading: str
    level: int                          # 1 (H1) .. 5 (H5)
    content: str                        # clean text of this section only
    subsections: list["Section"] = field(default_factory=list)

    def all_text(self) -> str:
        """Recursively collects the section text together with its subsections."""
        parts = [self.heading, self.content]
        for sub in self.subsections:
            parts.append(sub.all_text())
        return "\n\n".join(p for p in parts if p.strip())


@dataclass
class WikiDocument:
    page_id: str            # "завод:сервисы:mes:01:010001"
    title: str              # first heading, or the last segment of page_id
    namespace: str          # everything before the last : in page_id
    wiki_url: str           # {WIKI_BASE_URL}/doku.php?id={page_id}
    content: str            # the whole document as clean text
    sections: list[Section]
    internal_links: list[str]   # page_id of every link target, deduplicated
    raw_markup: str


class DokuWikiParser:

    _HEADING_RE = re.compile(
        r'^(={2,6})[ \t]*(.+?)[ \t]*\1[ \t]*$',
        re.MULTILINE,
    )

    def __init__(
        self,
        wiki_base_url: str = "http://wiki.example.com",
        pages_root: Path | None = None,
    ) -> None:
        self.wiki_base_url = wiki_base_url.rstrip("/")
        self.pages_root = Path(pages_root) if pages_root else None

    def parse_file(self, filepath: Path | str) -> WikiDocument:
        filepath = Path(filepath)
        try:
            raw = filepath.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            raise ValueError(f"Could not read {filepath}: {exc}") from exc

        page_id = self._path_to_page_id(filepath)
        return self._parse(raw, page_id)

    def parse_directory(self, dirpath: Path | str) -> list[WikiDocument]:
        """Recursively parses every .txt file, skipping the ones that fail."""
        dirpath = Path(dirpath)
        docs: list[WikiDocument] = []
        skipped = 0

        for txt_file in sorted(dirpath.rglob("*.txt")):
            try:
                docs.append(self.parse_file(txt_file))
            except Exception as exc:
                skipped += 1
                logger.warning("Skipping %s: %s", txt_file.name, exc)

        if skipped:
            logger.warning("Files skipped: %d", skipped)

        return docs

    def _path_to_page_id(self, filepath: Path) -> str:
        """
        File path -> DokuWiki page_id.
        pages/завод/сервисы/mes/010001.txt -> завод:сервисы:mes:010001
        File names are often URL-encoded, so every segment is decoded separately.
        """
        if self.pages_root:
            try:
                rel = filepath.relative_to(self.pages_root)
            except ValueError:
                rel = Path(filepath.name)
        else:
            rel = Path(filepath.name)

        parts = [urllib.parse.unquote(str(p)) for p in rel.parts]
        parts[-1] = Path(parts[-1]).stem
        return ":".join(parts)

    def _extract_title(self, raw: str, page_id: str) -> str:
        """First heading, or a readable name derived from page_id."""
        m = self._HEADING_RE.search(raw)
        if m:
            return m.group(2).strip()
        last = page_id.split(":")[-1]
        return last.replace("_", " ")

    def _extract_internal_links(self, raw: str) -> list[str]:
        """Internal DokuWiki links -> page_id. External URLs, interwiki and email are skipped."""
        pattern = re.compile(r'\[\[([^\]|]+?)(?:\|[^\]]+)?\]\]')
        seen: dict[str, None] = {}

        for m in pattern.finditer(raw):
            target = m.group(1).strip()
            if (
                target.startswith(("http://", "https://", "ftp://", "\\\\", "//"))
                or ">" in target   # interwiki: wp>Wiki
                or "@" in target   # email
            ):
                continue
            target = target.split("#")[0].strip()
            if target:
                seen[target] = None

        return list(seen.keys())

    def _build_section_tree(self, raw: str) -> list[Section]:
        matches = list(self._HEADING_RE.finditer(raw))
        if not matches:
            return []

        flat: list[tuple[int, str, str]] = []
        for i, m in enumerate(matches):
            # six '=' signs -> H1, two -> H5
            level = 7 - len(m.group(1))
            heading = m.group(2).strip()

            start = m.end()
            end = matches[i + 1].start() if i + 1 < len(matches) else len(raw)
            content = self._clean_markup(raw[start:end])

            flat.append((level, heading, content))

        return self._nest_sections(flat)

    def _nest_sections(self, flat: list[tuple[int, str, str]]) -> list[Section]:
        root: list[Section] = []
        stack: list[tuple[int, Section]] = []

        for level, heading, content in flat:
            section = Section(heading=heading, level=level, content=content)

            # Pop everything at the current level or deeper
            while stack and stack[-1][0] >= level:
                stack.pop()

            if stack:
                stack[-1][1].subsections.append(section)
            else:
                root.append(section)

            stack.append((level, section))

        return root

    def _clean_markup(self, text: str) -> str:
        """Strips DokuWiki markup, leaving readable text."""

        # Code and file blocks - keep the contents
        text = re.sub(
            r'<code[^>]*>(.*?)</code>',
            lambda m: m.group(1).strip(),
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        text = re.sub(
            r'<file[^>]*>(.*?)</file>',
            lambda m: m.group(1).strip(),
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )

        # Images and attachments - dropped entirely, the files are not reachable
        text = re.sub(r'\{\{[^}]*\}\}', '', text)

        # nowiki and html
        text = re.sub(r'<nowiki>.*?</nowiki>', '', text, flags=re.DOTALL)
        text = re.sub(r'<html>.*?</html>', '', text, flags=re.DOTALL | re.IGNORECASE)

        # WRAP plugin and inline tags
        text = re.sub(r'</?WRAP[^>]*>', '', text, flags=re.IGNORECASE)
        text = re.sub(
            r'<(sub|sup|del|ins|em|s)>(.*?)</\1>',
            r'\2',
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(r'<[^@\s>]+@[^>]+>', '', text)  # email in <angle brackets>
        text = re.sub(r'</?[a-zA-Z][a-zA-Z0-9]*(?:\s[^>]*)?\s*/?>', '', text)

        # Headings - drop the '=' signs, keep the text
        text = re.sub(
            r'^(={2,6})[ \t]*(.+?)[ \t]*\1[ \t]*$',
            lambda m: m.group(2).strip(),
            text,
            flags=re.MULTILINE,
        )

        # Links
        text = re.sub(r'\[\[[^\]|]*\|([^\]]+)\]\]', r'\1', text)  # [[t|display]] -> display
        text = re.sub(
            r'\[\[([^\]]+)\]\]',
            lambda m: urllib.parse.unquote(
                m.group(1).split('#')[0]   # drop the #anchor
                          .split('>')[-1]  # drop the interwiki prefix
                          .split(':')[-1]  # keep the last namespace segment
                          .strip()
            ),
            text,
        )

        # Formatting - combinations first, otherwise the regex catches only the outer markers
        text = re.sub(r'\*\*//(.+?)//\*\*', r'\1', text)
        text = re.sub(r'//__(.+?)__//\s*', r'\1', text)
        text = re.sub(r'\*\*(.+?)\*\*', r'\1', text)
        text = re.sub(r'//(.+?)//', r'\1', text)
        text = re.sub(r'__(.+?)__', r'\1', text)
        text = re.sub(r"''(.+?)''", r'\1', text)

        text = re.sub(r'\(\((.+?)\)\)', r'\1', text, flags=re.DOTALL)  # footnotes ((text))
        text = re.sub(r'\\\\', ' ', text)  # forced line break

        # Service tokens
        text = re.sub(r'~~[A-Z_]+~~', '', text)
        text = re.sub(r'^[!?]{2,3}\s*$', '', text, flags=re.MULTILINE)

        text = re.sub(r'^-{4,}\s*$', '', text, flags=re.MULTILINE)  # horizontal rules

        text = self._flatten_tables(text)

        # DokuWiki lists: "  * item", "    * nested"
        text = re.sub(r'^([ \t]+)[*-][ \t]+', r'\1', text, flags=re.MULTILINE)

        text = re.sub(r'^[ \t]+$', '', text, flags=re.MULTILINE)
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()

    def _flatten_tables(self, text: str) -> str:
        """
        DokuWiki tables -> flat text.
        ^ Heading ^ Heading ^  ->  Heading  Heading
        """
        lines = text.split('\n')
        result = []
        for line in lines:
            stripped = line.strip()
            if stripped.startswith('^') or stripped.startswith('|'):
                cells = re.split(r'[|^]', stripped)
                cells = [c.strip() for c in cells if c.strip()]
                if cells:
                    result.append('  '.join(cells))
            else:
                result.append(line)
        return '\n'.join(result)

    def _parse(self, raw: str, page_id: str) -> WikiDocument:
        sections = self._build_section_tree(raw)
        content = self._clean_markup(raw)
        title = self._extract_title(raw, page_id)
        internal_links = self._extract_internal_links(raw)

        parts = page_id.split(":")
        namespace = ":".join(parts[:-1]) if len(parts) > 1 else ""
        wiki_url = f"{self.wiki_base_url}/doku.php?id={page_id}"

        return WikiDocument(
            page_id=page_id,
            title=title,
            namespace=namespace,
            wiki_url=wiki_url,
            content=content,
            sections=sections,
            internal_links=internal_links,
            raw_markup=raw,
        )
