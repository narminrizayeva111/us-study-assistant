"""Step 1 — Ingestion: load documents, clean the text, split it into chunks.

Run:  python -m src.ingest
Input:  files in data/raw/ (.pdf, .txt, .md, .html) and URLs listed in data/sources.txt
Output: data/processed/chunks.jsonl  (one JSON object per chunk)
"""
import json
import re
from pathlib import Path

import requests
from bs4 import BeautifulSoup
from pypdf import PdfReader

from src import config


# ---------- loading ----------

def html_to_text(html: str) -> tuple[str, str]:
    """Return (title, main text) of an HTML page without menus, scripts and footers."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "aside", "form"]):
        tag.decompose()
    title = soup.title.get_text(strip=True) if soup.title else ""
    main = soup.find("main") or soup.find("article") or soup.body or soup
    # Remove the site-wide header/footer, but keep <header> blocks INSIDE the main content:
    # some sites (e.g. studyinthestates.dhs.gov) put the whole article text in one.
    for tag in soup(["header", "footer"]):
        if not any(parent is main for parent in tag.parents):
            tag.decompose()
    return title, main.get_text("\n")


def load_file(path: Path) -> dict | None:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(str(path))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        title = path.stem
    elif suffix in {".html", ".htm"}:
        title, text = html_to_text(path.read_text(encoding="utf-8", errors="ignore"))
        title = title or path.stem
    elif suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8", errors="ignore")
        title = path.stem
    else:
        return None
    return {"source": path.name, "url": "", "title": title, "text": text}


def load_url(url: str) -> dict | None:
    try:
        # Many .gov sites block unknown clients, so we send normal browser headers.
        headers = {
            "User-Agent": ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                           "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9",
        }
        resp = requests.get(url, timeout=30, headers=headers)
        resp.raise_for_status()
    except requests.RequestException as err:
        print(f"  ! could not download {url}: {err}")
        print("    -> open it in your browser, File > Save Page As… (HTML) into data/raw/ and run ingest again")
        return None
    if url.lower().endswith(".pdf") or "pdf" in resp.headers.get("Content-Type", ""):
        import io
        reader = PdfReader(io.BytesIO(resp.content))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        return {"source": url, "url": url, "title": url.rsplit("/", 1)[-1], "text": text}
    title, text = html_to_text(resp.text)
    return {"source": url, "url": url, "title": title or url, "text": text}


# ---------- cleaning & chunking ----------

def clean(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)          # collapse spaces
    text = re.sub(r"\n\s*\n+", "\n\n", text)     # collapse blank lines
    return text.strip()


def chunk_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into ~size-character chunks, preferring paragraph/sentence boundaries."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, current = [], ""
    for para in paragraphs:
        # very long paragraph: split it by sentences first
        pieces = re.split(r"(?<=[.!?])\s+", para) if len(para) > size else [para]
        for piece in pieces:
            if len(current) + len(piece) + 1 <= size:
                current = f"{current} {piece}".strip()
            else:
                if current:
                    chunks.append(current)
                # start the new chunk with the tail of the previous one (overlap)
                tail = current[-overlap:] if overlap and current else ""
                current = f"{tail} {piece}".strip()
    if current:
        chunks.append(current)
    return [c for c in chunks if len(c) > 50]  # drop tiny fragments


def load_documents(verbose: bool = True) -> list[dict]:
    """Read every file in data/raw/ and download every URL in data/sources.txt."""
    docs = []
    for path in sorted(config.RAW_DIR.glob("*")):
        doc = load_file(path)
        if doc:
            docs.append(doc)
            if verbose:
                print(f"  + file {path.name}")
    if config.SOURCES_FILE.exists():
        for line in config.SOURCES_FILE.read_text().splitlines():
            url = line.strip()
            if url and not url.startswith("#"):
                doc = load_url(url)
                if doc:
                    docs.append(doc)
                    if verbose:
                        print(f"  + url  {url}")
    return docs


def write_chunks(docs: list[dict], size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP,
                 verbose: bool = True) -> int:
    """Split documents into chunks and save them to data/processed/chunks.jsonl. Returns the chunk count."""
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(config.CHUNKS_FILE, "w", encoding="utf-8") as f:
        for doc in docs:
            chunks = chunk_text(clean(doc["text"]), size, overlap)
            if not chunks and verbose:
                print(f"  ! {doc['source']}: 0 chunks (page is empty or built by JavaScript)"
                      " -> save it manually into data/raw/")
            for i, chunk in enumerate(chunks):
                record = {"id": f"{doc['source']}#{i}", "source": doc["source"], "url": doc["url"],
                          "title": doc["title"], "text": chunk}
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                n += 1
    return n


def main() -> None:
    docs = load_documents()
    n = write_chunks(docs)
    print(f"Done: {len(docs)} documents -> {n} chunks -> {config.CHUNKS_FILE}")


if __name__ == "__main__":
    main()
