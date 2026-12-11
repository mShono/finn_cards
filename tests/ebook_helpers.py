"""Synthetic EPUB and FB2 files for the tests (plan 2026-11-20-kirjakaveri-reader,
"Ф1"): built in memory, no user's book in the repository."""

from __future__ import annotations

import io
import zipfile

PARAGRAPH = "Он ушёл из дома рано утром, и никто не видел, куда он пошёл. " * 6
FB2_NS = 'xmlns="http://www.gribuser.ru/xml/fictionbook/2.0" xmlns:l="http://www.w3.org/1999/xlink"'


def fb2(body: str, *, title: str = "Синтетическая книга", extra: str = "", encoding="utf-8"):
    """An FB2 file: `body` is the inside of the main <body>, `extra` goes
    after it (a notes body, <binary>)."""
    xml = (
        f'<?xml version="1.0" encoding="{encoding}"?>\n'
        f"<FictionBook {FB2_NS}><description><title-info>"
        f"<book-title>{title}</book-title>"
        "<annotation><p>Аннотация книги.</p></annotation>"
        f"</title-info></description><body>{body}</body>{extra}</FictionBook>"
    )
    return xml.encode(encoding)


def section(title: str | None, *inner: str) -> str:
    heading = f"<title><p>{title}</p></title>" if title is not None else ""
    return f"<section>{heading}{''.join(inner)}</section>"


def p(text: str = PARAGRAPH) -> str:
    return f"<p>{text}</p>"


def zipped(files: dict[str, bytes | str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


XHTML_DOCTYPE = (
    '<?xml version="1.0" encoding="utf-8"?>\n'
    '<!DOCTYPE html PUBLIC "-//W3C//DTD XHTML 1.1//EN" '
    '"http://www.w3.org/TR/xhtml11/DTD/xhtml11.dtd">\n'
)


def xhtml(body: str) -> str:
    return (
        f'{XHTML_DOCTYPE}<html xmlns="http://www.w3.org/1999/xhtml" '
        f'xmlns:epub="http://www.idpf.org/2007/ops"><head><title>x</title></head>'
        f"<body>{body}</body></html>"
    )


def nav(entries: str) -> str:
    """entries: the <li>s of the contents' top <ol>."""
    return xhtml(f'<nav epub:type="toc"><h1>Содержание</h1><ol>{entries}</ol></nav>')


def li(label: str, href: str, children: str = "") -> str:
    sub = f"<ol>{children}</ol>" if children else ""
    return f'<li><a href="{href}">{label}</a>{sub}</li>'


def ncx(points: str) -> str:
    return (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/" version="2005-1">'
        f"<navMap>{points}</navMap></ncx>"
    )


def nav_point(label: str, src: str, children: str = "") -> str:
    return (
        f"<navPoint><navLabel><text>{label}</text></navLabel>"
        f'<content src="{src}"/>{children}</navPoint>'
    )


def epub(
    documents: dict[str, str],
    *,
    title: str = "Синтетическая книга",
    nav_doc: str | None = None,
    nav_in_spine: bool = True,
    ncx_doc: str | None = None,
    extra: dict[str, bytes | str] | None = None,
) -> bytes:
    """An EPUB under OEBPS/: `documents` (name -> xhtml) in spine order,
    the contents as nav.xhtml (EPUB 3) and/or toc.ncx (EPUB 2)."""
    items = [
        f'<item id="d{n}" href="text/{name}" media-type="application/xhtml+xml"/>'
        for n, name in enumerate(documents)
    ]
    spine = [f'<itemref idref="d{n}"/>' for n in range(len(documents))]
    files: dict[str, bytes | str] = {f"OEBPS/text/{name}": body for name, body in documents.items()}
    if nav_doc is not None:
        items.append(
            '<item id="nav" href="nav.xhtml" media-type="application/xhtml+xml" properties="nav"/>'
        )
        if nav_in_spine:
            spine.insert(0, '<itemref idref="nav"/>')
        files["OEBPS/nav.xhtml"] = nav_doc
    toc_attr = ""
    if ncx_doc is not None:
        items.append('<item id="ncx" href="toc.ncx" media-type="application/x-dtbncx+xml"/>')
        toc_attr = ' toc="ncx"'
        files["OEBPS/toc.ncx"] = ncx_doc
    opf = (
        '<?xml version="1.0" encoding="utf-8"?>'
        '<package xmlns="http://www.idpf.org/2007/opf" version="3.0">'
        '<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">'
        f"<dc:title>{title}</dc:title></metadata>"
        f"<manifest>{''.join(items)}</manifest>"
        f"<spine{toc_attr}>{''.join(spine)}</spine></package>"
    )
    container = (
        '<?xml version="1.0"?><container version="1.0" '
        'xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>'
        '<rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/>'
        "</rootfiles></container>"
    )
    return zipped(
        {
            "mimetype": "application/epub+zip",
            "META-INF/container.xml": container,
            "OEBPS/content.opf": opf,
            **files,
            **(extra or {}),
        }
    )
