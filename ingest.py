"""Sync a GitHub-hosted SRE knowledge base and index it into ChromaDB.

Incremental: only new/changed files are re-embedded; deleted files are purged.

    python ingest.py                # clone/pull KB_REPO_URL, then index
    python ingest.py --local ./kb   # index a local checkout, no git sync
    python ingest.py --rebuild      # wipe the vector store and re-index everything
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import re
import shutil
import subprocess
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

from config import get_vectorstore, settings

log = logging.getLogger("ingest")

SKIP_DIRS = {".git", "node_modules", "vendor", ".venv", "venv", "__pycache__", "site", "dist"}
MAX_FILE_BYTES = 1_000_000

_md_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")],
    strip_headers=False,
)
_text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=settings.chunk_size,
    chunk_overlap=settings.chunk_overlap,
)


# --------------------------------------------------------------------------- git
def _git(*args: str, cwd: Path | None = None) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True)
    return out.stdout.strip()


def sync_repo() -> Path:
    """Shallow-clone or fast-forward the KB repo. Returns the checkout path."""
    if not settings.repo_url:
        raise SystemExit("KB_REPO_URL is not set (or use --local PATH).")
    repo = settings.repo_dir
    if (repo / ".git").exists():
        log.info("Pulling %s (%s)", _redact(settings.repo_url), settings.repo_branch)
        _git("fetch", "--depth", "1", "origin", settings.repo_branch, cwd=repo)
        _git("reset", "--hard", "FETCH_HEAD", cwd=repo)
    else:
        log.info("Cloning %s (%s)", _redact(settings.repo_url), settings.repo_branch)
        repo.parent.mkdir(parents=True, exist_ok=True)
        _git("clone", "--depth", "1", "--branch", settings.repo_branch, settings.repo_url, str(repo))
    return repo


def _commit_sha(root: Path) -> str:
    try:
        return _git("rev-parse", "HEAD", cwd=root)
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "local"


def _redact(url: str) -> str:
    return re.sub(r"//[^@/]+@", "//***@", url)


def github_web_base(url: str) -> str | None:
    """git@github.com:org/kb.git | https://tok@github.com/org/kb -> https://github.com/org/kb"""
    m = re.match(r"(?:https://(?:[^@/]+@)?|git@)github\.com[:/](.+?)(?:\.git)?/?$", url)
    return f"https://github.com/{m.group(1)}" if m else None


# ---------------------------------------------------------------------- loading
def iter_files(root: Path):
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in settings.extensions:
            continue
        if SKIP_DIRS.intersection(path.relative_to(root).parts):
            continue
        if path.stat().st_size > MAX_FILE_BYTES:
            log.warning("Skipping large file %s", path)
            continue
        yield path


def chunk_file(rel: str, text: str, meta: dict) -> list[Document]:
    """Split markdown by headings first, then by size. Each chunk is prefixed with
    its file path and heading trail so retrieval 'knows' where it came from."""
    if rel.lower().endswith((".md", ".mdx")):
        sections = _md_splitter.split_text(text)
    else:
        sections = [Document(page_content=text)]

    docs: list[Document] = []
    for sec in sections:
        trail = " > ".join(sec.metadata[h] for h in ("h1", "h2", "h3") if h in sec.metadata)
        header = f"File: {rel}" + (f"\nSection: {trail}" if trail else "")
        for piece in _text_splitter.split_text(sec.page_content):
            if piece.strip():
                docs.append(
                    Document(page_content=f"{header}\n\n{piece}", metadata={**meta, "section": trail})
                )
    return docs


# ----------------------------------------------------------------------- ingest
def ingest(local: str | None = None, rebuild: bool = False) -> dict[str, int]:
    root = Path(local).resolve() if local else sync_repo()
    sha = _commit_sha(root)
    web_base = github_web_base(settings.repo_url) if settings.repo_url else None

    if rebuild and settings.chroma_dir.exists():
        log.info("Rebuild: wiping %s", settings.chroma_dir)
        shutil.rmtree(settings.chroma_dir)
        get_vectorstore.cache_clear()

    vs = get_vectorstore()
    col = vs._collection  # raw chromadb collection, for metadata filters / deletes

    indexed: dict[str, str] = {}
    for m in col.get(include=["metadatas"])["metadatas"] or []:
        if m and "source" in m:
            indexed[m["source"]] = m.get("file_hash", "")

    stats = {"added": 0, "updated": 0, "unchanged": 0, "removed": 0, "chunks": 0}
    seen: set[str] = set()

    for path in iter_files(root):
        rel = path.relative_to(root).as_posix()
        seen.add(rel)
        text = path.read_text(encoding="utf-8", errors="ignore")
        file_hash = hashlib.sha256(text.encode()).hexdigest()

        if indexed.get(rel) == file_hash:
            stats["unchanged"] += 1
            continue
        if rel in indexed:
            col.delete(where={"source": rel})
            stats["updated"] += 1
        else:
            stats["added"] += 1

        meta = {
            "source": rel,
            "file_hash": file_hash,
            "commit": sha,
            "url": f"{web_base}/blob/{sha}/{rel}" if web_base and sha != "local" else rel,
        }
        docs = chunk_file(rel, text, meta)
        if docs:
            vs.add_documents(docs, ids=[f"{rel}#{i}" for i in range(len(docs))])
            stats["chunks"] += len(docs)
        log.info("Indexed %s (%d chunks)", rel, len(docs))

    for rel in set(indexed) - seen:
        col.delete(where={"source": rel})
        stats["removed"] += 1
        log.info("Removed %s", rel)

    log.info("Done @ %s: %s", sha[:12], stats)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--local", metavar="PATH", help="index a local directory instead of cloning")
    ap.add_argument("--rebuild", action="store_true", help="wipe the vector store first")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ingest(local=args.local, rebuild=args.rebuild)


if __name__ == "__main__":
    main()
