"""EPUB and FB2 parsing (translate/ebook.py, plan 2026-11-20-kirjakaveri-reader,
"Ф1"): chapters from the markup, what is dropped, and the refusals that keep
a hostile file from taking the bot down. The bot side is in
tests/test_bot_ebooks.py. All files are synthetic (tests/ebook_helpers.py)."""

import io
import struct
import zipfile

import pytest
from ebook_helpers import (
    PARAGRAPH,
    epub,
    fb2,
    li,
    nav,
    nav_point,
    ncx,
    p,
    section,
    xhtml,
    zipped,
)

from kielikaveri.translate import ebook
from kielikaveri.translate.chapters import MAX_CHAPTERS
from kielikaveri.translate.ebook import (
    EPUB,
    FB2,
    FB2_ZIP,
    TXT,
    ZIP,
    BrokenBookError,
    DrmError,
    TooLargeError,
    guess_format,
    parse_ebook,
)


def _titles(parsed) -> list[str]:
    return [c.title for c in parsed.book.chapters]


@pytest.mark.parametrize(
    ("name", "mime", "expected"),
    [
        ("kirja.txt", "application/octet-stream", TXT),
        ("kirja.fb2", "text/plain", FB2),  # the name wins over the MIME type
        ("Kirja.EPUB", None, EPUB),
        ("kirja.fb2.zip", "application/zip", ZIP),
        ("download", "application/epub+zip", EPUB),
        ("download", "application/x-fictionbook+xml", FB2),
        ("download", "text/plain", TXT),
        ("kirja.mobi", "application/x-mobipocket-ebook", None),
        ("kirja.pdf", "application/pdf", None),
    ],
)
def test_guess_format_by_name_then_mime(name, mime, expected):
    assert guess_format(name, mime) == expected


# --- FB2 ---------------------------------------------------------------------------


def test_fb2_parts_hold_chapters_and_inner_untitled_sections_stay_inside():
    body = (
        "<title><p>Автор</p><p>Название</p></title>"
        "<epigraph><p>Эпиграф книги.</p></epigraph>"
        + section(
            "Часть первая",
            "<epigraph><p>Эпиграф части.</p></epigraph>",
            section("Глава 1", p("Первая."), section(None, p("Сцена внутри главы."))),
            section("Глава 2", p("Вторая.")),
            p("После глав части."),
        )
        + section("Часть вторая", section("Глава 3", p("Третья.")))
    )

    parsed = parse_ebook(fb2(body))

    assert parsed.format == FB2
    assert parsed.title == "Синтетическая книга"
    chapters = parsed.book.chapters
    assert [(c.number, c.part, c.title) for c in chapters] == [
        (1, "Часть первая", "Глава 1"),
        (2, "Часть первая", "Глава 2"),
        (3, "Часть вторая", "Глава 3"),
    ]
    # The part's epigraph opens its first chapter, its text after a chapter
    # continues it; an untitled inner section is part of the chapter.
    assert chapters[0].paragraphs == ["Эпиграф части.", "Первая.", "Сцена внутри главы."]
    assert chapters[1].paragraphs == ["Вторая.", "После глав части."]
    assert parsed.book.front_matter == [
        "Аннотация книги.",
        "Автор",
        "Название",
        "Эпиграф книги.",
    ]


def test_fb2_drops_footnotes_pictures_and_binaries():
    body = section(
        "Глава 1",
        '<p>Текст<a l:href="#n1" type="note">[1]</a> <emphasis>дальше</emphasis>.'
        '<image l:href="#pic"/></p>',
        '<image l:href="#pic"/>',
        "<table><tr><td>Ячейка</td></tr></table>",
        "<p>Мягкий пере­нос и неразрывный пробел.</p>",
    ) + section("Глава 2", p())
    notes = '<body name="notes">' + section("1", p("Текст сноски.")) + "</body>"
    binary = '<binary id="pic" content-type="image/png">' + "QUJD" * 1000 + "</binary>"

    parsed = parse_ebook(fb2(body, extra=notes + binary))

    first = parsed.book.chapters[0]
    assert first.paragraphs == ["Текст дальше.", "Мягкий перенос и неразрывный пробел."]
    assert _titles(parsed) == ["Глава 1", "Глава 2"]
    assert "сноски" not in parsed.text and "QUJD" not in parsed.text


def test_fb2_title_paragraphs_are_joined():
    body = section(None, "<title><p>Глава первая</p><p>Том играет</p></title>", p()) + section(
        "Глава вторая", p()
    )

    assert _titles(parse_ebook(fb2(body))) == ["Глава первая. Том играет", "Глава вторая"]


def test_fb2_encoding_comes_from_the_xml_declaration():
    raw = fb2(section("Глава 1", p()) + section("Глава 2", p()), encoding="windows-1251")

    parsed = parse_ebook(raw)

    assert parsed.title == "Синтетическая книга"
    assert parsed.book.chapters[0].paragraphs == [PARAGRAPH.strip()]


def test_zipped_fb2_is_read():
    raw = zipped({"kirja.fb2": fb2(section("Глава 1", p()) + section("Глава 2", p()))})

    parsed = parse_ebook(raw)

    assert parsed.format == FB2_ZIP
    assert _titles(parsed) == ["Глава 1", "Глава 2"]


def test_one_section_around_the_whole_book_is_not_a_part():
    body = section("Синтетическая книга", section("Глава 1", p()), section("Глава 2", p()))

    parsed = parse_ebook(fb2(body))

    assert [(c.part, c.title) for c in parsed.book.chapters] == [
        (None, "Глава 1"),
        (None, "Глава 2"),
    ]
    assert "Синтетическая книга" in parsed.book.front_matter


def test_fb2_without_chapter_markup_is_split_as_text():
    body = section(None, p("Глава 1"), p(), p(), p("Глава 2"), p())

    parsed = parse_ebook(fb2(body))

    # split_book's regexes found the headings inside the one section.
    assert _titles(parsed) == ["Глава 1", "Глава 2"]


def test_titled_scenes_beyond_the_chapter_limit_stay_inside_their_chapters():
    scenes = "".join(section(str(n), p("Сцена.")) for n in range(MAX_CHAPTERS))
    body = section("Глава 1", scenes) + section("Глава 2", scenes)

    parsed = parse_ebook(fb2(body))

    assert _titles(parsed) == ["Глава 1", "Глава 2"]
    assert len(parsed.book.chapters[0].paragraphs) == 2 * MAX_CHAPTERS


# --- EPUB --------------------------------------------------------------------------

COVER = xhtml('<div><img src="cover.jpg" alt="Обложка"/></div><p>Синтетическая книга</p>')


def _two_in_one_book(**kwargs) -> bytes:
    """Cover, then two chapters in one document (cut at the anchor), a
    third in its own, then endnotes."""
    chapters = xhtml(
        '<h2 id="c1">Глава 1</h2>'
        '<p>Начало<a epub:type="noteref" href="notes.xhtml#n1">1</a> <em>главы</em>.</p>'
        "<p>Строка стиха<br/>вторая строка</p>"
        '<aside epub:type="footnote" id="fn"><p>Сноска внизу.</p></aside>'
        '<div class="text"><p>Мягкий пере&shy;нос и&nbsp;пробел.</p></div>'
        '<h2 id="c2">Глава 2</h2>'
        f"<p>{PARAGRAPH}</p><p>Со ссылкой<sup><a href='notes.xhtml#n2'>2</a></sup>.</p>"
    )
    third = xhtml(f"<h2>Глава 3</h2><p>{PARAGRAPH}</p>")
    notes = xhtml('<section epub:type="endnotes"><p id="n1">Текст примечания.</p></section>')
    return epub(
        {"cover.xhtml": COVER, "ch.xhtml": chapters, "ch3.xhtml": third, "notes.xhtml": notes},
        **kwargs,
    )


def test_epub_chapters_follow_the_contents_and_anchors():
    contents = nav(
        li("Обложка", "text/cover.xhtml")
        + li("Глава 1", "text/ch.xhtml#c1")
        + li("Глава 2", "text/ch.xhtml#c2")
        + li("Глава 3", "text/ch3.xhtml")
        + li("Примечания", "text/notes.xhtml")
    )

    parsed = parse_ebook(_two_in_one_book(nav_doc=contents))

    assert parsed.format == EPUB
    assert parsed.title == "Синтетическая книга"
    assert _titles(parsed) == ["Глава 1", "Глава 2", "Глава 3"]
    first, second, _ = parsed.book.chapters
    # The heading became the title; the noteref, the footnote and the
    # entities are gone; <br/> splits lines as in a .txt.
    assert first.paragraphs == [
        "Начало главы.",
        "Строка стиха",
        "вторая строка",
        "Мягкий перенос и пробел.",
    ]
    assert second.paragraphs == [PARAGRAPH.strip(), "Со ссылкой."]
    assert parsed.book.front_matter == ["Синтетическая книга"]
    # Neither the contents page nor the endnotes are anywhere in the book.
    assert "Содержание" not in parsed.text and "примечания" not in parsed.text


def test_epub2_ncx_parts_and_no_contents_in_the_spine():
    documents = {
        "part1.xhtml": xhtml("<h1>Часть первая</h1><p>Вступление к части.</p>"),
        "one.xhtml": xhtml(f"<h2>Глава 1</h2><p>{PARAGRAPH}</p>"),
        "part2.xhtml": xhtml("<h1>Часть вторая</h1>"),
        "two.xhtml": xhtml(f"<h2>Глава 2</h2><p>{PARAGRAPH}</p>"),
    }
    points = nav_point(
        "Часть первая", "text/part1.xhtml", nav_point("Глава 1", "text/one.xhtml")
    ) + nav_point("Часть вторая", "text/part2.xhtml", nav_point("Глава 2", "text/two.xhtml"))

    parsed = parse_ebook(epub(documents, ncx_doc=ncx(points)))

    assert [(c.part, c.title) for c in parsed.book.chapters] == [
        ("Часть первая", "Глава 1"),
        ("Часть вторая", "Глава 2"),
    ]
    assert parsed.book.chapters[0].paragraphs == ["Вступление к части.", PARAGRAPH.strip()]


def test_one_contents_entry_around_the_book_is_front_matter_and_children_chapters():
    """A store's excerpt: "Author. Title. Book one" over the chapters, its
    credits before chapter 1, an ad as the last entry."""
    book = xhtml(
        '<h1 id="top">Автор. Название. Книга первая</h1><p>Редактор: Иванов</p>'
        f'<h2 id="c1">Глава 1</h2><p>{PARAGRAPH}</p>'
        f'<h2 id="c2">Глава 2</h2><p>{PARAGRAPH}</p>'
        '<h2 id="end">Конец ознакомительного фрагмента</h2><p>Купите книгу.</p>'
    )
    children = "".join(
        nav_point(label, f"text/book.xhtml#{anchor}")
        for label, anchor in (("Глава 1", "c1"), ("Глава 2", "c2"))
    ) + nav_point("Конец ознакомительного фрагмента", "text/book.xhtml#end")
    points = nav_point("Автор. Название. Книга первая", "text/book.xhtml#top", children)

    parsed = parse_ebook(epub({"book.xhtml": book}, ncx_doc=ncx(points)))

    assert [(c.part, c.title) for c in parsed.book.chapters] == [
        (None, "Глава 1"),
        (None, "Глава 2"),
    ]
    assert parsed.book.front_matter == ["Автор. Название. Книга первая", "Редактор: Иванов"]
    assert all("Купите" not in p for c in parsed.book.chapters for p in c.paragraphs)


def test_epub_without_contents_takes_each_documents_heading():
    documents = {
        "cover.xhtml": COVER,
        "one.xhtml": xhtml(f"<h1>Пролог</h1><p>{PARAGRAPH}</p>"),
        "more.xhtml": xhtml("<p>Продолжение пролога.</p>"),
        "two.xhtml": xhtml(f"<h2>Глава 1</h2><p>{PARAGRAPH}</p>"),
    }

    parsed = parse_ebook(epub(documents))

    assert _titles(parsed) == ["Пролог", "Глава 1"]
    assert parsed.book.chapters[0].paragraphs[-1] == "Продолжение пролога."
    assert parsed.book.front_matter == ["Синтетическая книга"]


def test_epub_without_any_markup_is_split_as_text():
    body = "".join(f"<p>{PARAGRAPH}</p>" for _ in range(3))
    documents = {
        "a.xhtml": xhtml(f"<p>Глава 1</p>{body}"),
        "b.xhtml": xhtml(f"<p>Глава 2</p>{body}"),
    }

    assert _titles(parse_ebook(epub(documents))) == ["Глава 1", "Глава 2"]


@pytest.mark.parametrize(
    ("algorithm", "refused"),
    [
        ("http://www.w3.org/2001/04/xmlenc#aes128-cbc", True),
        ("http://www.idpf.org/2008/embedding", False),  # only fonts are obfuscated
    ],
)
def test_encrypted_epub_is_drm_but_font_obfuscation_is_not(algorithm, refused):
    encryption = (
        '<encryption xmlns="urn:oasis:names:tc:opendocument:xmlns:container" '
        'xmlns:enc="http://www.w3.org/2001/04/xmlenc#"><enc:EncryptedData>'
        f'<enc:EncryptionMethod Algorithm="{algorithm}"/>'
        '<enc:CipherData><enc:CipherReference URI="OEBPS/text/ch3.xhtml"/></enc:CipherData>'
        "</enc:EncryptedData></encryption>"
    )
    raw = _two_in_one_book(extra={"META-INF/encryption.xml": encryption})

    if refused:
        with pytest.raises(DrmError):
            parse_ebook(raw)
    else:
        assert parse_ebook(raw).book.chapters


def test_password_protected_zip_is_drm():
    raw = bytearray(zipped({"kirja.fb2": fb2(section("Глава 1", p()))}))
    # Bit 0 of the flags, local header and central directory: "encrypted".
    raw[raw.find(b"PK\x03\x04") + 6] |= 0x1
    raw[raw.find(b"PK\x01\x02") + 8] |= 0x1

    with pytest.raises(DrmError):
        parse_ebook(bytes(raw))


# --- hostile and broken files ------------------------------------------------------


def test_zip_bomb_is_refused_by_its_directory_before_unpacking(monkeypatch):
    buffer = io.BytesIO()
    with (
        zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive,
        archive.open("kirja.fb2", "w") as member,
    ):
        chunk = b"\0" * 1_000_000
        for _ in range(ebook.MAX_UNPACKED_BYTES // len(chunk) + 1):
            member.write(chunk)
    raw = buffer.getvalue()
    assert len(raw) < 200_000
    reads = []
    monkeypatch.setattr(zipfile.ZipFile, "open", lambda *a, **k: reads.append(a))

    with pytest.raises(TooLargeError) as error:
        parse_ebook(raw)

    assert error.value.reason == "unpacked_size"
    assert reads == []


def test_zip_with_too_many_files_is_refused():
    raw = zipped({f"f{n}.txt": b"" for n in range(ebook.MAX_ZIP_FILES + 1)})

    with pytest.raises(TooLargeError):
        parse_ebook(raw)


def test_zip_entry_that_understates_its_size_is_not_unpacked_past_it():
    raw = bytearray(zipped({"kirja.fb2": fb2(section("Глава 1", p() * 100))}))
    # Both the local header and the central directory claim 10 bytes.
    local = raw.find(b"PK\x03\x04")
    central = raw.find(b"PK\x01\x02")
    struct.pack_into("<I", raw, local + 22, 10)
    struct.pack_into("<I", raw, central + 24, 10)

    with pytest.raises(BrokenBookError):
        parse_ebook(bytes(raw))


BILLION_LAUGHS = (
    '<?xml version="1.0"?><!DOCTYPE FictionBook ['
    '<!ENTITY a "aaaaaaaaaa">'
    + "".join(f'<!ENTITY {chr(98 + n)} "{("&" + chr(97 + n) + ";") * 10}">' for n in range(8))
    + "]><FictionBook><body><section><p>&i;</p></section></body></FictionBook>"
)
XXE = (
    '<?xml version="1.0"?><!DOCTYPE FictionBook [<!ENTITY x SYSTEM "file:///etc/passwd">]>'
    "<FictionBook><body><section><p>&x;</p></section></body></FictionBook>"
)


@pytest.mark.parametrize("xml", [BILLION_LAUGHS, XXE], ids=["billion_laughs", "xxe"])
def test_xml_entity_tricks_are_refused(xml):
    with pytest.raises(BrokenBookError) as error:
        parse_ebook(xml.encode())

    assert error.value.reason == "unsafe_xml"


def test_xml_entity_tricks_inside_an_epub_are_refused():
    contents = nav(li("Глава 1", "text/a.xhtml"))
    evil = XXE.replace("FictionBook", "html")

    with pytest.raises(BrokenBookError):
        parse_ebook(epub({"a.xhtml": evil, "b.xhtml": xhtml("<p>x</p>")}, nav_doc=contents))


def test_deep_nesting_is_refused_while_parsing():
    depth = 100_000
    raw = fb2("<section>" * depth + "<p>x</p>" + "</section>" * depth)

    with pytest.raises(TooLargeError) as error:
        parse_ebook(raw)

    assert error.value.reason == "too_deep"


@pytest.mark.parametrize(
    ("cap", "reason"),
    [("MAX_TEXT_CHARS", "too_much_text"), ("MAX_ELEMENTS", "too_many_elements")],
)
def test_huge_xml_is_refused_while_parsing(monkeypatch, cap, reason):
    monkeypatch.setattr(ebook, cap, 1000)
    raw = fb2("".join(section(f"Глава {n}", p()) for n in range(300)))

    with pytest.raises(TooLargeError) as error:
        parse_ebook(raw)

    assert error.value.reason == reason


@pytest.mark.parametrize(
    "raw",
    [
        b"PK\x03\x04" + b"\x00" * 100,  # a zip signature and nothing behind it
        fb2(section("Глава 1", p()))[:-40],  # cut short
        zipped({"readme.txt": "no book here"}),
        b"%PDF-1.7\n" + b"\x00" * 100,
        b'<?xml version="1.0"?><html><body><p>x</p></body></html>',
    ],
    ids=["broken_zip", "broken_xml", "zip_without_book", "not_a_book", "xml_not_fb2"],
)
def test_broken_file_is_a_broken_book_not_a_traceback(raw):
    with pytest.raises(BrokenBookError):
        parse_ebook(raw)
