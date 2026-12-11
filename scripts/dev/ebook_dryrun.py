"""Dry run of the EPUB/FB2 parser on real files, no bot and no OpenAI (plan
2026-11-20-kirjakaveri-reader, "Ф1"): what the bot would store.

    uv run python scripts/dev/ebook_dryrun.py [FILE_OR_DIR ...]

Without arguments it reads *.fb2, *.epub and *.fb2.zip in
/mnt/d/Mariia/Downloads. Prints the structure only - format, title,
chapters, parts, the first headings, sizes, front matter lengths, language -
never the book's paragraphs.
"""

from __future__ import annotations

import resource
import statistics
import sys
import time
from pathlib import Path

from kielikaveri.lang_detect import file_lang
from kielikaveri.translate.ebook import EbookError, parse_ebook

DEFAULT_DIR = Path("/mnt/d/Mariia/Downloads")
PATTERNS = ("*.fb2", "*.epub", "*.fb2.zip")


def _files(arguments: list[str]) -> list[Path]:
    roots = [Path(a) for a in arguments] or [DEFAULT_DIR]
    files: list[Path] = []
    for root in roots:
        if root.is_dir():
            files.extend(sorted(f for pattern in PATTERNS for f in root.glob(pattern)))
        else:
            files.append(root)
    return files


def _report(path: Path) -> None:
    raw = path.read_bytes()
    print(f"== {path.name} ({len(raw) / 1e6:.1f} MB)")
    started = time.perf_counter()
    try:
        parsed = parse_ebook(raw)
    except EbookError as error:
        print(f"   refused: {type(error).__name__} reason={error.reason}")
        return
    seconds = time.perf_counter() - started
    book = parsed.book
    sizes = [c.chars for c in book.chapters]
    parts = list(dict.fromkeys(c.part for c in book.chapters if c.part))
    print(f"   format={parsed.format} title={parsed.title!r} lang={file_lang(parsed.text)}")
    print(f"   parsed in {seconds:.2f}s, text {len(parsed.text):,} chars")
    print(f"   chapters={len(book.chapters)} parts={len(parts)} {parts[:5]}")
    for chapter in book.chapters[:5]:
        print(f"     {chapter.number}. {chapter.title!r} ({chapter.chars:,} chars)")
    print(
        f"   chapter chars: min {min(sizes):,} median {int(statistics.median(sizes)):,} "
        f"max {max(sizes):,}; untitled {sum(1 for c in book.chapters if not c.title)}"
    )
    lengths = [len(f) for f in book.front_matter]
    print(f"   front_matter: {len(lengths)} paragraphs, lengths {lengths[:10]}")


def main() -> None:
    files = _files(sys.argv[1:])
    if not files:
        print("no .fb2, .epub or .fb2.zip files found")
    for path in files:
        _report(path)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"peak RSS {peak:.0f} MB (FST models included)")


if __name__ == "__main__":
    main()
