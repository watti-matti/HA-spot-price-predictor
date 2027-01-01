"""Nothing in this repository may describe the home it was developed in.

The repository is public, and a test fixture or a study note is as public
as a field description. So the scope is the **whole repository**. Four
kinds of leak are guarded:

1. **Named identifiers** — the municipality, equipment models and exact
   entity ids of the development home, held as hashes
   (:mod:`tests.site_identifiers`) because a plaintext list would publish
   what it protects.
2. **E-mail addresses** — the project has one public contact address;
   anything else in a file is somebody's personal address.
3. **Local paths** — a path into the Windows ``Users`` folder names the
   developer.
4. **Embedded documents and image metadata** — PDFs are third-party
   copyright (cite them in ``docs/LITERATURE.md``), and a PNG text chunk
   can carry an author, a path or a camera.

Private research data belongs under the gitignored ``studies/_private/``.
"""
from __future__ import annotations

import pathlib
import re
import struct

from .site_identifiers import _digest, site_identifiers_in

REPO = pathlib.Path(__file__).resolve().parents[1]

PUBLIC_EMAIL = "watti.matti@proton.me"
#: Reserved for documentation (RFC 2606), so never a real person.
_EXAMPLE_DOMAINS = ("example.org", "example.com", "example.net")
#: ``icon@2x.png`` is a file name, not an address.
_FILE_SUFFIXES = (".png", ".jpg", ".jpeg", ".svg", ".webp")

_SKIP_DIRS = frozenset({
    ".git", ".claude", "__pycache__", ".pytest_cache", ".ruff_cache",
    ".mypy_cache", ".venv", "venv", "node_modules", "htmlcov", "build",
    "dist", "_private", "output",
})
_BINARY_SUFFIXES = frozenset({
    ".png", ".jpg", ".jpeg", ".gif", ".ico", ".webp", ".pdf", ".zip",
    ".gz", ".pyc", ".db", ".sqlite", ".parquet", ".woff", ".woff2",
})
_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
_USER_PATH = re.compile(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s\"']+", re.IGNORECASE)
#: PNG text chunks a plotting library writes; anything else is suspect.
_ALLOWED_PNG_TEXT = re.compile(rb"^Software\x00Matplotlib version[0-9.]+, https://matplotlib\.org/$")


def _is_personal_email(address: str) -> bool:
    low = address.lower()
    return not (low == PUBLIC_EMAIL or low.endswith(_FILE_SUFFIXES)
                or low.split("@", 1)[1] in _EXAMPLE_DOMAINS)


def _files() -> list[pathlib.Path]:
    out = []
    for path in REPO.rglob("*"):
        parts = path.relative_to(REPO).parts
        if any(p in _SKIP_DIRS or p.endswith(".egg-info") for p in parts):
            continue
        if path.is_file():
            out.append(path)
    return out


def _text_files() -> list[pathlib.Path]:
    return [p for p in _files() if p.suffix.lower() not in _BINARY_SUFFIXES]


def _rel(path: pathlib.Path) -> str:
    return path.relative_to(REPO).as_posix()


def _sweep(check) -> list[str]:
    offenders: list[str] = []
    for path in _text_files():
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            found = check(line)
            if found:
                offenders.append(f"{_rel(path)}:{lineno}: {', '.join(found)}")
    return offenders


# ---------------------------------------------------------------------------
# The guard cannot be vacuous
# ---------------------------------------------------------------------------


def test_there_is_something_to_check():
    rels = {_rel(p) for p in _text_files()}
    assert len(rels) > 250, f"only {len(rels)} files walked"
    for must in ("custom_components/spot_price_predictor/manifest.json",
                 "README.md", "tests/test_pipeline.py", "studies/README.md"):
        assert must in rels, f"{must} is not being checked"


def test_the_matchers_work():
    hashes = {_digest("zz99"), _digest("sensor.some_site_value")}
    assert site_identifiers_in("Inverter ZZ99 unit", hashes) == ["zz99"]
    assert site_identifiers_in("climate.zz99_upstairs", hashes) == ["zz99"]
    assert site_identifiers_in("source: sensor.some_site_value", hashes) == [
        "sensor.some_site_value"]
    assert site_identifiers_in("nothing here", hashes) == []
    assert _EMAIL.findall("mail someone" "@" "host.fi now") == ["someone" "@" "host.fi"]
    assert not _is_personal_email("icon" "@" "2x.png")
    assert _USER_PATH.search("file:///C:/" "Users/someone/Documents/x")
    assert not _USER_PATH.search("C:\\path\\to\\venv")


# ---------------------------------------------------------------------------
# The sweeps
# ---------------------------------------------------------------------------


def test_no_file_names_the_development_site():
    offenders = _sweep(site_identifiers_in)
    assert not offenders, (
        "These identify the home this was developed in. Use a neutral "
        "example instead:\n  " + "\n  ".join(offenders))


def test_the_only_email_address_is_the_public_one():
    offenders = _sweep(
        lambda line: [e for e in _EMAIL.findall(line) if _is_personal_email(e)])
    assert not offenders, (
        f"Only {PUBLIC_EMAIL} may appear in the repository:\n  "
        + "\n  ".join(offenders))


def test_no_local_user_path():
    offenders = _sweep(lambda line: [m.group(0) for m in _USER_PATH.finditer(line)])
    assert not offenders, (
        "A local user path names the developer; use a relative path or an "
        "environment variable:\n  " + "\n  ".join(offenders))


def test_no_embedded_documents():
    pdfs = [_rel(p) for p in _files() if p.suffix.lower() == ".pdf"]
    assert not pdfs, (
        "Cite papers in docs/LITERATURE.md instead of committing them "
        f"(publisher copyright): {pdfs}")


def _png_text_chunks(data: bytes) -> list[bytes]:
    chunks, i = [], 8
    while i + 8 <= len(data):
        (length,) = struct.unpack(">I", data[i:i + 4])
        kind = data[i + 4:i + 8]
        if kind in (b"tEXt", b"iTXt", b"zTXt", b"eXIf"):
            chunks.append(kind + b":" + data[i + 8:i + 8 + length])
        i += 12 + length
    return chunks


def test_images_carry_no_metadata_beyond_the_plotting_library():
    offenders = []
    for path in _files():
        if path.suffix.lower() != ".png":
            continue
        for chunk in _png_text_chunks(path.read_bytes()):
            kind, _, body = chunk.partition(b":")
            if kind != b"tEXt" or not _ALLOWED_PNG_TEXT.match(body):
                offenders.append(f"{_rel(path)}: {chunk[:80]!r}")
    assert not offenders, "Strip image metadata:\n  " + "\n  ".join(offenders)
