#!/usr/bin/env python3
"""
Clean Project Gutenberg plain-text books for model training.
Non-English books (by the Gutenberg 'Language:' header) are skipped.

What it does, in order:
  1. Decodes as UTF-8 (BOM-safe), falling back to cp1252 / latin-1.
  2. Converts CRLF / CR line endings to LF.
  3. Keeps only the text between the "*** START OF ... ***" and
     "*** END OF ... ***" markers (plus older variants such as
     "*END*THE SMALL PRINT" and "End of the Project Gutenberg EBook").
  4. Removes credit lines at the top of the body ("Produced by...",
     "E-text prepared by...", "Transcribed from...", etc.).
  5. Removes any leftover "End of Project Gutenberg..." lines / license text.
  6. Removes [Illustration] tags.
  7. Unwraps hard-wrapped lines: single newlines inside a paragraph become
     spaces; blank-line paragraph breaks are kept (as exactly one blank line).
  8. Removes italic underscores: _word_ / _a phrase_ -> word / a phrase.
  9. Collapses runs of spaces/tabs to a single space and strips trailing
     (and leading) spaces on each line.
"""
import re
import sys
from pathlib import Path

# ---------- markers ----------
START_RES = [
    re.compile(r"^\s*\*{3}\s*START OF (?:THE|THIS) PROJECT GUTENBERG E-?BOOK.*$", re.I | re.M),
    re.compile(r"^\s*\*{3}\s*START OF THE PROJECT GUTENBERG.*$", re.I | re.M),
    re.compile(r"^.*\*END\*\s*THE SMALL PRINT.*$", re.I | re.M),
]
END_RES = [
    re.compile(r"^\s*\*{3}\s*END OF (?:THE|THIS) PROJECT GUTENBERG.*$", re.I | re.M),
    re.compile(r"^\s*End of (?:the |this )?Project Gutenberg.*$", re.I | re.M),
    re.compile(r"^\s*End of Project Gutenberg'?s.*$", re.I | re.M),
]

# credit / boilerplate paragraphs that often sit right after the START marker
CREDIT_RE = re.compile(
    r"^\s*(?:Produced by|E-?text prepared by|Transcribed (?:from|by)|"
    r"This (?:e-?book|e-?text) was (?:produced|prepared|transcribed)|"
    r"Prepared by|Scanned by|Digitized by|HTML version by|"
    r"Updated editions will replace|Online Distributed Proofreading|"
    r"\(This file was produced|Distributed Proofread)",
    re.I,
)
# stray license lines that can survive if markers were unusual
LICENSE_LINE_RE = re.compile(
    r"^\s*(?:\*+\s*)?(?:End of (?:the |this )?Project Gutenberg|"
    r"\*{3}\s*(?:START|END) OF).*$",
    re.I | re.M,
)
ILLUSTRATION_RE = re.compile(r"\[\s*Illustration[^\]]*\]", re.I | re.S)

# _italic_ spans (applied after unwrapping, so spans may cross former line breaks)
ITALIC_RE = re.compile(r"(?<![\w_])_(?=\S)([^_\n]*?\S)_(?![\w_])")


def decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def strip_boilerplate(text: str, report: dict) -> str:
    # body starts after the first START marker
    start = None
    for rx in START_RES:
        m = rx.search(text)
        if m:
            start = m.end()
            break
    report["start_marker"] = start is not None
    if start is not None:
        text = text[start:]

    # body ends at the earliest END marker
    ends = [m.start() for rx in END_RES for m in [rx.search(text)] if m]
    report["end_marker"] = bool(ends)
    if ends:
        text = text[: min(ends)]
    return text


def drop_credit_paragraphs(paras: list[str]) -> list[str]:
    """Drop credit paragraphs among the first few paragraphs of the body."""
    i = 0
    while i < len(paras) and i < 8:
        if CREDIT_RE.match(paras[i]):
            i += 1
            continue
        break
    return paras[i:]


def clean(text: str, report: dict) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("﻿", "")
    text = strip_boilerplate(text, report)
    text = LICENSE_LINE_RE.sub("", text)
    text = ILLUSTRATION_RE.sub("", text)
    text = text.replace(" ", " ")

    # split into paragraphs on blank lines (lines that are empty or whitespace-only)
    paras = re.split(r"\n[ \t]*\n+", text)
    cleaned = []
    for p in paras:
        lines = [ln.strip() for ln in p.split("\n")]
        p = " ".join(ln for ln in lines if ln)
        p = re.sub(r"[ \t]+", " ", p).strip()
        if p:
            cleaned.append(p)

    cleaned = drop_credit_paragraphs(cleaned)

    out = []
    for p in cleaned:
        if re.fullmatch(r"[_\s]+", p):   # separator lines like "________"
            continue
        p = ITALIC_RE.sub(r"\1", p)
        # leftover lone underscores glued to a word edge (e.g. unmatched _word)
        p = re.sub(r"(?<=\s)_(?=\w)|(?<=\w)_(?=[\s.,;:!?'\")\]]|$)|^_(?=\w)", "", p)
        p = re.sub(r"[ \t]+", " ", p).strip()
        if p:
            out.append(p)
    return "\n\n".join(out) + "\n"


# ---------- language check ----------
LANG_RE = re.compile(r"^\s*Language:\s*(.+?)\s*$", re.I | re.M)
EN_WORDS = set("""the and of to a in that is was he it for with as his on be at by
i had not are but from or have an they which you were her she there would their
we him been has when who will more no if out so said what up its about than into
them can only other could my then do your all me""".split())


def language(raw_text: str) -> tuple[str, bool]:
    """Return (language label, is_english). Uses the Gutenberg 'Language:'
    header line; if it's missing, checks how many words are common English ones."""
    header = raw_text[:20000]
    m = START_RES[0].search(header)
    if m:
        header = header[: m.start()]
    lm = LANG_RE.search(header)
    if lm:
        lang = lm.group(1)
        return lang, "english" in lang.lower()
    words = re.findall(r"[a-zA-Z]+", raw_text[:200000].lower())
    share = sum(w in EN_WORDS for w in words) / max(len(words), 1)
    return f"(no header; {share:.0%} common English words)", share >= 0.25


def main():
    # usage: python dataclean.py [INPUT_DIR] [OUTPUT_DIR] [--delete-non-english]
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    delete_originals = "--delete-non-english" in sys.argv
    here = Path(__file__).resolve().parent
    src = Path(args[0]) if len(args) > 0 else here / "books"
    dst = Path(args[1]) if len(args) > 1 else here / "books_clean"
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(src.glob("*.txt"))
    if not files:
        sys.exit(f"No .txt files found in {src}")
    print(f"Found {len(files)} book(s) in {src}/\n")

    print(f"{'file':40} {'start':>5} {'end':>5} {'chars in':>10} {'chars out':>10}")
    warn, skipped = [], []
    for f in files:
        report = {}
        text = decode(f.read_bytes())
        lang, is_en = language(text.replace("\r\n", "\n"))
        if not is_en:
            skipped.append((f, lang))
            (dst / f.name).unlink(missing_ok=True)  # remove output from earlier runs
            print(f"{f.name[:40]:40} SKIPPED - not English: {lang}")
            continue
        out = clean(text, report)
        (dst / f.name).write_text(out, encoding="utf-8", newline="\n")
        s, e = report["start_marker"], report["end_marker"]
        print(f"{f.name[:40]:40} {'yes' if s else 'NO':>5} {'yes' if e else 'NO':>5} "
              f"{len(text):>10,} {len(out):>10,}")
        if not (s and e):
            warn.append(f.name)
    written = len(list(dst.glob("*.txt")))
    print("\n" + "=" * 50)
    print(f"Books looked at:   {len(files)}")
    print(f"Books output:      {len(files) - len(skipped)}  (cleaned, in {dst.name}/)")
    print(f"Books skipped:     {len(skipped)}  (not English)")
    if written != len(files) - len(skipped):
        print(f"Note: {dst.name}/ holds {written} file(s) total, including leftovers from earlier runs.")
    print("=" * 50)
    if skipped:
        print(f"Skipped {len(skipped)} non-English book(s):")
        for f, lang in skipped:
            print(f"  - {f.name}: {lang}")
            if delete_originals:
                f.unlink()
        if delete_originals:
            print("  (deleted from the input folder)")
        else:
            print("  Originals kept. Rerun with --delete-non-english to delete them.")
    if warn:
        print("Check these by hand (a START or END marker wasn't found):")
        for w in warn:
            print("  -", w)


if __name__ == "__main__":
    main()
