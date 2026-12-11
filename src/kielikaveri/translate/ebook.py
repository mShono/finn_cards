"""Books in EPUB and FB2 (plan 2026-11-20-kirjakaveri-reader, "Ф1").

The result is the same chapters.Book a .txt becomes, plus the title from
the book's metadata: chapters come from the book's own markup, not from
the heading regexes. Without usable markup (fewer than two chapters) the
whole text goes through split_book, as a .txt does.

- FB2 (and FB2 in a zip): the main <body>s, not the "notes" ones. A
  <section> with titled <section>s inside is a part; the innermost titled
  sections are chapters. The book's own <title>, its <epigraph>s and the
  annotation are front matter.
- EPUB 2 and 3: documents in spine order, chapters cut at the targets of
  the table of contents (nav.xhtml, else the NCX), several chapters in one
  document cut at their anchors. Without a usable table of contents a
  document's first h1-h3 is its chapter's title. Cover, title page and
  contents before the first chapter are front matter.

Footnotes (their references and their text), pictures, <binary> and tables
are dropped; verse, epigraphs and quotes are ordinary paragraphs.

A book is untrusted input, so: XML is parsed by defusedxml - no entity
declarations (billion laughs, XXE), nothing fetched; a zip is checked by
its directory before anything is unpacked (number of files, unpacked size)
and every read is capped; nesting depth, the number of elements and the
amount of text are capped while parsing, so neither a bomb nor a huge XML
gets far. Every refusal is an EbookError subclass with a short `reason`
for the log; the book's text never goes into an exception message.
"""

from __future__ import annotations

import html.entities
import io
import posixpath
import re
import struct
import zipfile
import zlib
from dataclasses import dataclass, field
from urllib.parse import unquote
from xml.etree.ElementTree import Element, ParseError, TreeBuilder

from defusedxml.common import DefusedXmlException
from defusedxml.ElementTree import DefusedXMLParser

from kielikaveri.translate.chapters import (
    MAX_CHAPTERS,
    Book,
    Chapter,
    _split_long,
    split_book,
)

TXT = "txt"
FB2 = "fb2"
FB2_ZIP = "fb2.zip"
EPUB = "epub"
# By name or MIME type only, before the download: a zip may hold an FB2 or
# be an EPUB under another name - the content decides.
ZIP = "zip"

# A zip is refused by its directory before anything is unpacked: more files
# than any book has, or more bytes than any book's text and pictures.
MAX_ZIP_FILES = 2000
MAX_UNPACKED_BYTES = 50_000_000
# Real books nest ~15 levels deep; a deeper document is an attack on the
# parser (and on the recursive walks below, bounded by this too).
MAX_XML_DEPTH = 100
# Over the whole book. A book the bot takes is at most MAX_CHAPTERS chapters
# of MAX_CHAPTER_CHARS (9M chars) - more text is refused anyway, so the
# parse stops there instead of holding all of it in memory.
MAX_TEXT_CHARS = 12_000_000
MAX_ELEMENTS = 500_000
MAX_TITLE_CHARS = 200

_EPUB_MIMES = {"application/epub+zip"}
_FB2_MIMES = {
    "application/x-fictionbook+xml",
    "application/x-fictionbook",
    "application/fb2",
    "application/fb2+xml",
    "text/fb2+xml",
}
_ZIP_MIMES = {
    "application/zip",
    "application/x-zip",
    "application/x-zip-compressed",
    "application/fb2+zip",
    "application/x-zip-compressed-fb2",
}

# Font obfuscation (IDPF and Adobe) is in many free EPUBs and hides nothing
# but fonts; any other algorithm is DRM.
_FONT_OBFUSCATION = {"http://www.idpf.org/2008/embedding", "http://ns.adobe.com/pdf/enc#RC"}


class EbookError(ValueError):
    """The file is refused; `reason` is a short word for the log."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class BrokenBookError(EbookError):
    """Not a readable EPUB/FB2: a broken zip or XML, no book inside, or XML
    that tries entity tricks."""


class DrmError(EbookError):
    """The book's content is encrypted."""


class TooLargeError(EbookError):
    """Over the unpacked-size, file-count, element or text caps."""


@dataclass
class ParsedEbook:
    format: str  # FB2, FB2_ZIP or EPUB
    title: str | None  # from the metadata, None if it has none
    book: Book
    # Every paragraph in reading order, one per line: the book's language,
    # its hash and - for a Finnish one - the text in "📥 Входящие".
    text: str


def guess_format(file_name: str | None, mime_type: str | None) -> str | None:
    """What the upload claims to be, before downloading it: TXT, FB2, EPUB,
    ZIP or None. The name decides first (a ".fb2" sent as text/plain is
    still an FB2), then the MIME type."""
    name = (file_name or "").lower()
    if name.endswith(".txt"):
        return TXT
    if name.endswith(".epub"):
        return EPUB
    if name.endswith(".fb2"):
        return FB2
    if name.endswith(".zip"):
        return ZIP
    mime = (mime_type or "").lower()
    if mime == "text/plain":
        return TXT
    if mime in _EPUB_MIMES:
        return EPUB
    if mime in _FB2_MIMES:
        return FB2
    if mime in _ZIP_MIMES:
        return ZIP
    return None


def parse_ebook(raw: bytes) -> ParsedEbook:
    """An EPUB, an FB2 or a zipped FB2 - told apart by the bytes, not the name."""
    if raw[:4] in (b"PK\x03\x04", b"PK\x05\x06"):
        return _parse_zip(raw)
    if _looks_like_xml(raw):
        return _parse_fb2(raw, FB2, _Budget())
    raise BrokenBookError("not_a_book")


def _looks_like_xml(raw: bytes) -> bool:
    head = raw[:64]
    if head.startswith((b"\xff\xfe", b"\xfe\xff")):
        return True
    return head.removeprefix(b"\xef\xbb\xbf").lstrip().startswith(b"<")


# --- XML --------------------------------------------------------------------------


@dataclass
class _Budget:
    """Shared by every document of one book."""

    elements: int = 0
    chars: int = 0


class _Builder(TreeBuilder):
    """TreeBuilder that counts as it goes: depth, elements and text are
    refused the moment they pass the caps, before the tree is complete.
    The text of FB2 <binary> (base64 pictures, most of a file's bytes) is
    never kept."""

    def __init__(self, budget: _Budget) -> None:
        super().__init__()
        self._budget = budget
        self._depth = 0
        self._binary = 0

    def start(self, tag, attrs):
        self._depth += 1
        if self._depth > MAX_XML_DEPTH:
            raise TooLargeError("too_deep")
        self._budget.elements += 1
        if self._budget.elements > MAX_ELEMENTS:
            raise TooLargeError("too_many_elements")
        if _local(tag) == "binary":
            self._binary += 1
        return super().start(tag, attrs)

    def end(self, tag):
        self._depth -= 1
        if _local(tag) == "binary":
            self._binary -= 1
        return super().end(tag)

    def data(self, data):
        if self._binary:
            return None
        self._budget.chars += len(data)
        if self._budget.chars > MAX_TEXT_CHARS:
            raise TooLargeError("too_much_text")
        return super().data(data)


_FEED_CHUNK = 1 << 20


def _parse_xml(data: bytes, budget: _Budget) -> Element:
    parser = DefusedXMLParser(
        target=_Builder(budget), forbid_dtd=False, forbid_entities=True, forbid_external=True
    )
    try:
        for start in range(0, len(data), _FEED_CHUNK):
            parser.feed(data[start : start + _FEED_CHUNK])
        return parser.close()
    except EbookError:
        raise
    except DefusedXmlException:
        raise BrokenBookError("unsafe_xml") from None
    except (ParseError, ValueError, LookupError):
        # LookupError: an encoding Python does not know in the XML declaration.
        raise BrokenBookError("bad_xml") from None


_XML_ENTITIES = {b"amp", b"lt", b"gt", b"quot", b"apos"}
_HTML_ENTITIES = {name.encode(): code for name, code in html.entities.name2codepoint.items()}
_ENTITY_RE = re.compile(rb"&([A-Za-z][A-Za-z0-9]{1,31});")


def _numeric_entities(data: bytes) -> bytes:
    """&nbsp; and the like are XHTML's DTD entities: a parser that loads no
    DTD calls them undefined. Rewritten as character references; ASCII-safe,
    so for UTF-8 and the 8-bit encodings only."""
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data

    def replace(match: re.Match[bytes]) -> bytes:
        name = match.group(1)
        if name in _XML_ENTITIES or name not in _HTML_ENTITIES:
            return match.group(0)
        return b"&#%d;" % _HTML_ENTITIES[name]

    return _ENTITY_RE.sub(replace, data)


def _local(tag: object) -> str:
    # Comments and processing instructions have a function for a tag.
    return tag.rsplit("}", 1)[-1] if isinstance(tag, str) else ""


def _attr(element: Element, name: str) -> str:
    """An attribute by its local name, whatever its namespace (epub:type)."""
    for key, value in element.attrib.items():
        if key == name or key.endswith("}" + name):
            return value
    return ""


def _child(element: Element, name: str) -> Element | None:
    return next((c for c in element if _local(c.tag) == name), None)


def _children(element: Element, name: str) -> list[Element]:
    return [c for c in element if _local(c.tag) == name]


def _descendant(element: Element, name: str) -> Element | None:
    return next((e for e in element.iter() if _local(e.tag) == name), None)


_SPACE_RE = re.compile(r"\s+")


def _clean(text: str) -> str:
    """No-break spaces become spaces, soft hyphens and zero-width marks go,
    runs of whitespace (line breaks inside a paragraph) become one space."""
    text = text.replace("\u00ad", "").replace("\u200b", "").replace("\ufeff", "")
    return _SPACE_RE.sub(" ", text).strip()


def _title(text: str | None) -> str | None:
    title = _clean(text or "")[:MAX_TITLE_CHARS].strip()
    return title or None


# --- zip --------------------------------------------------------------------------


def _zip_entry_count(raw: bytes) -> int | None:
    """The file count from the end-of-central-directory record, read before
    ZipFile builds an object for every entry. None if there is no record
    (ZipFile then refuses the file itself)."""
    end = raw.rfind(b"PK\x05\x06", max(0, len(raw) - 65_557))
    if end < 0 or end + 22 > len(raw):
        return None
    return struct.unpack_from("<H", raw, end + 10)[0]


class _Zip:
    """Reads members of a zip within the caps."""

    def __init__(self, raw: bytes) -> None:
        count = _zip_entry_count(raw)
        if count is not None and count > MAX_ZIP_FILES:
            raise TooLargeError("zip_files")
        try:
            self._zip = zipfile.ZipFile(io.BytesIO(raw))
            infos = self._zip.infolist()
        except (
            zipfile.BadZipFile,
            zipfile.LargeZipFile,
            struct.error,
            ValueError,
            EOFError,
            OSError,
        ):
            raise BrokenBookError("bad_zip") from None
        if len(infos) > MAX_ZIP_FILES:
            raise TooLargeError("zip_files")
        if sum(info.file_size for info in infos) > MAX_UNPACKED_BYTES:
            raise TooLargeError("unpacked_size")
        self._infos = {info.filename: info for info in infos if not info.is_dir()}
        self._folded = {name.casefold(): name for name in self._infos}
        self._read = 0

    @property
    def names(self) -> list[str]:
        return list(self._infos)

    def find(self, name: str) -> str | None:
        if name in self._infos:
            return name
        return self._folded.get(name.casefold())

    def read(self, name: str) -> bytes:
        info = self._infos[name]
        if info.flag_bits & 0x1:
            raise DrmError("zip_password")
        try:
            with self._zip.open(info) as member:
                # Never more than the directory promised: ZipExtFile stops
                # at file_size, and the +1 tells a lying entry apart.
                data = member.read(info.file_size + 1)
        except (
            zipfile.BadZipFile,
            zlib.error,
            struct.error,
            ValueError,
            EOFError,
            OSError,
            NotImplementedError,
            RuntimeError,
        ):
            raise BrokenBookError("bad_zip") from None
        if len(data) > info.file_size:
            raise BrokenBookError("bad_zip")
        self._read += len(data)
        if self._read > MAX_UNPACKED_BYTES:
            raise TooLargeError("unpacked_size")
        return data


def _parse_zip(raw: bytes) -> ParsedEbook:
    archive = _Zip(raw)
    if archive.find("META-INF/container.xml") or archive.find("mimetype"):
        return _parse_epub(archive)
    fb2 = [name for name in archive.names if name.lower().endswith(".fb2")]
    if len(fb2) != 1:
        raise BrokenBookError("zip_without_fb2" if not fb2 else "zip_many_fb2")
    return _parse_fb2(archive.read(fb2[0]), FB2_ZIP, _Budget())


# --- the common end ---------------------------------------------------------------


@dataclass
class _Draft:
    title: str
    part: str | None
    paragraphs: list[str] = field(default_factory=list)


def _assemble(
    fmt: str,
    title: str | None,
    front: list[str],
    drafts: list[_Draft],
    reading_order: list[str],
) -> ParsedEbook:
    """Drafts with text become chapters (cut to MAX_CHAPTER_CHARS as a
    .txt's are); fewer than two - the markup tells nothing, the text is
    split as a .txt."""
    drafts = [d for d in drafts if d.paragraphs]
    text = "\n".join(reading_order)
    if len(drafts) < 2:
        return ParsedEbook(fmt, title, split_book(text), text)
    # An untitled chapter is called by its number - only here, so the
    # number never reaches the text split_book reads.
    chapters = [
        Chapter(number=n, part=d.part, title=d.title or str(n), paragraphs=d.paragraphs)
        for n, d in enumerate(drafts, start=1)
    ]
    return ParsedEbook(fmt, title, Book(front_matter=front, chapters=_split_long(chapters)), text)


def _reading_order(front: list[str], drafts: list[_Draft]) -> list[str]:
    lines = list(front)
    for draft in drafts:
        if draft.title:
            lines.append(draft.title)
        lines.extend(draft.paragraphs)
    return lines


def _is_book_wrapper(label: str, book_title: str | None) -> bool:
    """The only top-level section or contents entry, untitled or titled as
    the book, wraps the book - it is not a part. Titled otherwise it is the
    book's one part ("Часть первая" of an unfinished book)."""
    key = _label_key(label)
    title = _label_key(book_title or "")
    return not key or (bool(title) and (key in title or title in key))


def _join_title(parts: list[str]) -> str:
    """ "Глава первая" + "Том играет" -> "Глава первая. Том играет"."""
    title = ""
    for part in filter(None, parts):
        if not title:
            title = part
        elif title[-1] in ".!?:;…":
            title = f"{title} {part}"
        else:
            title = f"{title}. {part}"
    return title[:MAX_TITLE_CHARS]


# Deeper markup is tried first; if it gives more chapters than the bot
# takes (a book whose chapters have numbered titled scenes), the next
# shallower one: the scenes then stay inside their chapters.
_LEVELS = (3, 2, 1)


def _fit_levels(build) -> list[_Draft]:
    drafts: list[_Draft] = []
    for levels in _LEVELS:
        drafts = build(levels)
        if sum(1 for d in drafts if d.paragraphs) <= MAX_CHAPTERS:
            break
    return drafts


# --- FB2 --------------------------------------------------------------------------

_FB2_NOTES_BODIES = {"notes", "comments", "footnotes"}
_FB2_PARAGRAPHS = {"p", "v", "subtitle", "text-author"}
_FB2_SKIPPED = {"image", "binary", "table", "empty-line"}


def _fb2_inline(element: Element) -> str:
    """A paragraph's text without footnote references and pictures."""
    pieces = [element.text or ""]
    for child in element:
        tag = _local(child.tag)
        if not (tag == "image" or (tag == "a" and _attr(child, "type") == "note")):
            pieces.append(_fb2_inline(child))
        pieces.append(child.tail or "")
    return "".join(pieces)


def _fb2_paragraphs(element: Element, out: list[str]) -> list[str]:
    """Every paragraph inside `element` (titles, epigraphs, verse, nested
    sections included), in order."""
    for child in element:
        tag = _local(child.tag)
        if tag in _FB2_SKIPPED or not tag:
            continue
        if tag in _FB2_PARAGRAPHS:
            text = _clean(_fb2_inline(child))
            if text:
                out.append(text)
        else:
            _fb2_paragraphs(child, out)
    return out


def _fb2_title(section: Element) -> str:
    title = _child(section, "title")
    return _join_title(_fb2_paragraphs(title, [])) if title is not None else ""


def _fb2_has_titled_sections(section: Element) -> bool:
    return any(_child(s, "title") is not None for s in _children(section, "section"))


def _fb2_drafts(
    sections: list[Element], levels: int, ancestors: tuple[str, ...], drafts: list[_Draft]
) -> list[_Draft]:
    part = " / ".join(ancestors) or None
    for section in sections:
        title = _fb2_title(section)
        if len(ancestors) + 1 < levels and _fb2_has_titled_sections(section):
            # A part: what stands before its first section (its epigraph)
            # opens its first chapter, text after a section continues it.
            intro: list[str] = []
            start = len(drafts)
            for child in section:
                tag = _local(child.tag)
                if tag == "section":
                    _fb2_drafts([child], levels, (*ancestors, title or "…"), drafts)
                elif tag != "title":
                    _fb2_paragraphs_of(
                        child, drafts[-1].paragraphs if len(drafts) > start else intro
                    )
            drafts[start].paragraphs[:0] = intro
            continue
        paragraphs: list[str] = []
        for child in section:
            if _local(child.tag) != "title":
                _fb2_paragraphs_of(child, paragraphs)
        drafts.append(_Draft(title, part, paragraphs))
    return drafts


def _fb2_paragraphs_of(element: Element, out: list[str]) -> None:
    """`element` itself if it is a paragraph, else the paragraphs inside it."""
    tag = _local(element.tag)
    if tag in _FB2_SKIPPED or not tag:
        return
    if tag in _FB2_PARAGRAPHS:
        text = _clean(_fb2_inline(element))
        if text:
            out.append(text)
    else:
        _fb2_paragraphs(element, out)


def _parse_fb2(raw: bytes, fmt: str, budget: _Budget) -> ParsedEbook:
    root = _parse_xml(raw, budget)
    if _local(root.tag) != "FictionBook":
        raise BrokenBookError("not_fb2")
    info = _descendant(root, "title-info")
    title = None
    front: list[str] = []
    if info is not None:
        book_title = _child(info, "book-title")
        title = _title("".join(book_title.itertext())) if book_title is not None else None
        annotation = _child(info, "annotation")
        if annotation is not None:
            _fb2_paragraphs(annotation, front)

    bodies = [
        body
        for body in _children(root, "body")
        if _attr(body, "name").lower() not in _FB2_NOTES_BODIES
    ]
    sections: list[Element] = []
    for body in bodies:
        for child in body:
            if _local(child.tag) == "section":
                sections.append(child)
            elif not sections:
                # The book's own title and epigraphs, before any section.
                _fb2_paragraphs_of(child, front)
    # One section around the whole book is the book, not a part.
    if (
        len(sections) == 1
        and _fb2_has_titled_sections(sections[0])
        and _is_book_wrapper(_fb2_title(sections[0]), title)
    ):
        wrapper = sections[0]
        for child in wrapper:
            if _local(child.tag) == "section":
                break
            _fb2_paragraphs_of(child, front)
        sections = _children(wrapper, "section")

    drafts = _fit_levels(lambda levels: _fb2_drafts(sections, levels, (), []))
    return _assemble(fmt, title, front, drafts, _reading_order(front, drafts))


# --- EPUB -------------------------------------------------------------------------

_XHTML_TYPES = {"application/xhtml+xml", "text/html", "application/xml", "text/xml"}
_HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
# Elements whose children are paragraphs; anything else holding no such
# element is a paragraph itself.
_BLOCKS = {
    "address", "article", "aside", "blockquote", "body", "center", "dd", "details",
    "div", "dl", "dt", "figcaption", "footer", "header", "hgroup", "html", "li", "main",
    "ol", "p", "pre", "section", "summary", "ul", *_HEADINGS,
}  # fmt: skip
_SKIPPED_TAGS = {
    "audio", "canvas", "embed", "figure", "head", "iframe", "img", "image", "math",
    "nav", "object", "script", "style", "svg", "table", "video",
}  # fmt: skip
# epub:type and DPUB-ARIA roles of footnotes, their references, page
# numbers and the book's own navigation.
_SKIPPED_TYPES = {
    "footnote", "footnotes", "endnote", "endnotes", "rearnote", "rearnotes", "note",
    "noteref", "pagebreak", "page-list", "toc", "landmarks",
    "doc-footnote", "doc-endnote", "doc-endnotes", "doc-noteref", "doc-pagebreak",
    "doc-toc", "doc-pagelist",
}  # fmt: skip
# "1", "[12]", "*", "**" - a link or superscript like this is a footnote mark.
_NOTE_MARK_RE = re.compile(r"^\[?(?:\d{1,3}|\*{1,3})\]?$")


def _skipped(element: Element) -> bool:
    tag = _local(element.tag)
    if not tag or tag in _SKIPPED_TAGS:
        return True
    kinds = set(_attr(element, "type").split()) | set(_attr(element, "role").split())
    if kinds & _SKIPPED_TYPES:
        return True
    if tag in ("a", "sup"):
        if tag == "a":
            linked = "#" in _attr(element, "href")
        else:
            linked = any(_local(e.tag) == "a" and "#" in _attr(e, "href") for e in element.iter())
        return linked and bool(_NOTE_MARK_RE.match(_clean("".join(element.itertext()))))
    return False


@dataclass
class _Para:
    text: str
    heading: int  # 1-6 for h1-h6, 0 otherwise


class _XhtmlWalk:
    """One document's paragraphs and where its ids point (the index of the
    paragraph they open), for cutting chapters at the contents' anchors."""

    def __init__(self) -> None:
        self.paragraphs: list[_Para] = []
        self.anchors: dict[str, int] = {}
        self._run: list[list[str]] = [[]]
        self._heading = 0

    def walk(self, element: Element) -> None:
        if _skipped(element):
            return
        self._anchor(element)
        tag = _local(element.tag)
        if any(_local(c.tag) in _BLOCKS and not _skipped(c) for c in element):
            self._flush()
            self._text(element.text)
            for child in element:
                if _local(child.tag) in _BLOCKS:
                    self._flush()
                    self.walk(child)
                else:
                    self._inline(child)
                self._text(child.tail)
            self._flush()
        else:
            self._flush()
            self._heading = _HEADINGS.get(tag, 0)
            self._text(element.text)
            for child in element:
                self._inline(child)
                self._text(child.tail)
            self._flush()

    def _inline(self, element: Element) -> None:
        if _local(element.tag) == "br":
            self._run.append([])
            return
        if _skipped(element):
            return
        self._anchor(element)
        self._text(element.text)
        for child in element:
            self._inline(child)
            self._text(child.tail)

    def _anchor(self, element: Element) -> None:
        anchor = element.get("id") or (element.get("name") if _local(element.tag) == "a" else None)
        if anchor and anchor not in self.anchors:
            self.anchors[anchor] = len(self.paragraphs)

    def _text(self, text: str | None) -> None:
        if text:
            self._run[-1].append(text)

    def _flush(self) -> None:
        for pieces in self._run:
            text = _clean("".join(pieces))
            if text:
                self.paragraphs.append(_Para(text, self._heading))
        self._run = [[]]
        self._heading = 0


@dataclass
class _Toc:
    label: str
    target: tuple[str, str] | None  # (document, fragment)
    children: list[_Toc]


def _resolve(base: str, href: str) -> tuple[str, str]:
    path, _, fragment = href.partition("#")
    path = unquote(path)
    full = posixpath.normpath(posixpath.join(posixpath.dirname(base), path)) if path else base
    return full.lstrip("/"), unquote(fragment)


def _nav_toc(nav: Element, base: str) -> list[_Toc]:
    navs = [e for e in nav.iter() if _local(e.tag) == "nav"]
    toc = next((n for n in navs if "toc" in _attr(n, "type").split()), navs[0] if navs else None)
    if toc is None:
        return []
    ol = _descendant(toc, "ol")
    return _nav_list(ol, base) if ol is not None else []


def _nav_list(ol: Element, base: str) -> list[_Toc]:
    nodes = []
    for li in _children(ol, "li"):
        link = _child(li, "a")
        if link is None:
            link = _child(li, "span")
        label = _clean("".join(link.itertext())) if link is not None else ""
        href = link.get("href") if link is not None and _local(link.tag) == "a" else None
        sub = _child(li, "ol")
        children = _nav_list(sub, base) if sub is not None else []
        nodes.append(_Toc(label, _resolve(base, href) if href else None, children))
    return nodes


def _ncx_toc(ncx: Element, base: str) -> list[_Toc]:
    nav_map = _descendant(ncx, "navMap")
    return _ncx_points(nav_map, base) if nav_map is not None else []


def _ncx_points(parent: Element, base: str) -> list[_Toc]:
    nodes = []
    for point in _children(parent, "navPoint"):
        label_el = _child(point, "navLabel")
        label = _clean("".join(label_el.itertext())) if label_el is not None else ""
        content = _child(point, "content")
        src = content.get("src") if content is not None else None
        nodes.append(_Toc(label, _resolve(base, src) if src else None, _ncx_points(point, base)))
    return nodes


_FRONT_LABEL_RE = re.compile(
    r"^(?:обложка|cover|титул|титульный лист|title|title page|titlepage|half title|"
    r"содержание|оглавление|contents|table of contents|toc|copyright|copyright page|"
    r"копирайт|аннотация|annotation|информация|information|об издании)$"
)
_NOTES_LABEL_RE = re.compile(r"^(?:примечания|сноски|комментарии|notes|endnotes|footnotes)$")


def _label_key(text: str) -> str:
    return _clean(re.sub(r"[^\w\s]", " ", text.casefold()))


def _same_heading(paragraph: _Para, label: str) -> bool:
    """The chapter's printed heading, now its title: "Глава 1" under the
    contents' "Глава 1. Начало"."""
    a, b = _label_key(paragraph.text), _label_key(label)
    if not a or not b:
        return False
    return a == b or (paragraph.heading > 0 and (a in b or b in a))


def _drop_heading(paragraphs: list[_Para], label: str) -> list[_Para]:
    start = 0
    while start < min(3, len(paragraphs)) and _same_heading(paragraphs[start], label):
        start += 1
    return paragraphs[start:]


@dataclass
class _Marker:
    label: str
    part: str | None
    is_part: bool
    position: int  # paragraph index in the whole book


def _markers(
    nodes: list[_Toc],
    levels: int,
    ancestors: tuple[str, ...],
    where,
    out: list[_Marker],
) -> list[_Marker]:
    for node in nodes:
        is_part = bool(node.children) and len(ancestors) + 1 < levels
        position = where(node.target)
        if position is not None:
            out.append(_Marker(node.label, " / ".join(ancestors) or None, is_part, position))
        if is_part:
            _markers(node.children, levels, (*ancestors, node.label or "…"), where, out)
    return out


def _toc_drafts(
    paragraphs: list[_Para], markers: list[_Marker]
) -> tuple[list[_Para], list[_Draft]]:
    """Cut the book at the markers, in reading order: what is before the
    first one is front matter, a part's own text opens its first chapter."""
    markers = sorted(markers, key=lambda m: m.position)
    front = paragraphs[: markers[0].position] if markers else paragraphs
    drafts: list[_Draft] = []
    intro: list[_Para] = []
    leading = True
    for index, marker in enumerate(markers):
        end = markers[index + 1].position if index + 1 < len(markers) else len(paragraphs)
        segment = _drop_heading(paragraphs[marker.position : end], marker.label)
        key = _label_key(marker.label)
        if marker.is_part:
            intro.extend(segment)
            continue
        if _NOTES_LABEL_RE.match(key):
            continue
        if _FRONT_LABEL_RE.match(key):
            if leading:
                front = front + intro + segment
            intro = []
            continue
        leading = False
        texts = [p.text for p in intro + segment]
        drafts.append(_Draft(marker.label, marker.part, texts))
        intro = []
    if intro and drafts:
        drafts[-1].paragraphs.extend(p.text for p in intro)
    return front, drafts


def _heading_drafts(
    documents: list[list[_Para]],
) -> tuple[list[_Para], list[_Draft]]:
    """No usable contents: a document opening with an h1-h3 starts a
    chapter, one without continues the previous chapter."""
    front: list[_Para] = []
    drafts: list[_Draft] = []
    for document in documents:
        heading = next((p for p in document if 0 < p.heading <= 3), None)
        if heading is not None:
            body = _drop_heading(document, heading.text)
            drafts.append(_Draft(heading.text, None, [p.text for p in body]))
        elif drafts:
            drafts[-1].paragraphs.extend(p.text for p in document)
        else:
            front.extend(document)
    return front, drafts


def _parse_epub(archive: _Zip) -> ParsedEbook:
    _check_drm(archive)
    budget = _Budget()
    container_name = archive.find("META-INF/container.xml")
    opf_path = None
    if container_name:
        rootfile = _descendant(_parse_xml(archive.read(container_name), budget), "rootfile")
        opf_path = rootfile.get("full-path") if rootfile is not None else None
    opf_name = archive.find(opf_path) if opf_path else None
    if opf_name is None:
        opf_name = next((n for n in archive.names if n.lower().endswith(".opf")), None)
    if opf_name is None:
        raise BrokenBookError("no_opf")
    opf = _parse_xml(archive.read(opf_name), budget)

    metadata = _descendant(opf, "metadata")
    title_el = _descendant(metadata, "title") if metadata is not None else None
    title = _title("".join(title_el.itertext())) if title_el is not None else None

    manifest: dict[str, tuple[str, str, str]] = {}
    manifest_el = _descendant(opf, "manifest")
    for item in _children(manifest_el, "item") if manifest_el is not None else []:
        href = item.get("href")
        if item.get("id") and href:
            path, _ = _resolve(opf_name, href)
            manifest[item.get("id")] = (
                path,
                item.get("media-type", ""),
                item.get("properties", ""),
            )

    spine_el = _descendant(opf, "spine")
    if spine_el is None:
        raise BrokenBookError("no_spine")
    nav_path = next((p for p, _, props in manifest.values() if "nav" in props.split()), None)
    ncx_path = manifest.get(spine_el.get("toc", ""), (None,))[0]
    if ncx_path is None:
        ncx_path = next(
            (p for p, kind, _ in manifest.values() if kind == "application/x-dtbncx+xml"), None
        )

    # Documents in reading order; the contents page itself is not text.
    documents: list[list[_Para]] = []
    paragraphs: list[_Para] = []
    starts: dict[str, int] = {}
    anchors: dict[tuple[str, str], int] = {}
    for itemref in _children(spine_el, "itemref"):
        if itemref.get("linear", "yes") == "no":
            continue
        entry = manifest.get(itemref.get("idref", ""))
        if entry is None or entry[1] not in _XHTML_TYPES or entry[0] == nav_path:
            continue
        name = archive.find(entry[0])
        if name is None or entry[0] in starts:
            continue
        walk = _XhtmlWalk()
        document = _parse_xml(_numeric_entities(archive.read(name)), budget)
        body = _descendant(document, "body")
        walk.walk(body if body is not None else document)
        starts[entry[0]] = len(paragraphs)
        for anchor, index in walk.anchors.items():
            anchors[(entry[0], anchor)] = len(paragraphs) + index
        documents.append(walk.paragraphs)
        paragraphs.extend(walk.paragraphs)
    if not paragraphs:
        raise BrokenBookError("no_text")

    toc: list[_Toc] = []
    for path, reader in ((nav_path, _nav_toc), (ncx_path, _ncx_toc)):
        name = archive.find(path) if path else None
        if name and not toc:
            try:
                toc = reader(_parse_xml(_numeric_entities(archive.read(name)), budget), name)
            except BrokenBookError:
                # A broken contents page loses the chapters, not the book.
                toc = []

    def where(target: tuple[str, str] | None) -> int | None:
        if target is None or target[0] not in starts:
            return None
        return anchors.get(target, starts[target[0]]) if target[1] else starts[target[0]]

    # A book with one wrapper entry around everything: its children count.
    if len(toc) == 1 and toc[0].children and _is_book_wrapper(toc[0].label, title):
        toc = [_Toc(toc[0].label, toc[0].target, []), *toc[0].children]

    front, drafts = [], []
    if toc:
        found: list[tuple[list[_Para], list[_Draft]]] = []

        def build(levels: int) -> list[_Draft]:
            result = _toc_drafts(paragraphs, _markers(toc, levels, (), where, []))
            found.append(result)
            return result[1]

        drafts = _fit_levels(build)
        front = found[-1][0]
    if sum(1 for d in drafts if d.paragraphs) < 2:
        front, drafts = _heading_drafts(documents)
    front_texts = [p.text for p in front]
    if sum(1 for d in drafts if d.paragraphs) < 2:
        return _assemble(EPUB, title, [], [], [p.text for p in paragraphs])
    return _assemble(EPUB, title, front_texts, drafts, _reading_order(front_texts, drafts))


def _check_drm(archive: _Zip) -> None:
    name = archive.find("META-INF/encryption.xml")
    if name is None:
        return
    try:
        root = _parse_xml(archive.read(name), _Budget())
    except BrokenBookError:
        raise DrmError("encryption_xml") from None
    for method in (e for e in root.iter() if _local(e.tag) == "EncryptionMethod"):
        if method.get("Algorithm") not in _FONT_OBFUSCATION:
            raise DrmError("drm")
