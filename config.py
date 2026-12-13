"""Shared settings and factories. Everything is driven by env vars (or a .env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")  # keep Chroma fully local
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def _env(name: str, default: str) -> str:
    return os.getenv(name) or default


@dataclass(frozen=True)
class Settings:
    # Knowledge base source (public HTTPS, SSH with a deploy key, or https://<token>@github.com/...)
    repo_url: str = _env("KB_REPO_URL", "")
    repo_branch: str = _env("KB_REPO_BRANCH", "main")
    repo_dir: Path = Path(_env("KB_REPO_DIR", "./data/repo"))

    # Vector store
    chroma_dir: Path = Path(_env("CHROMA_DIR", "./data/chroma"))
    collection: str = _env("CHROMA_COLLECTION", "sre-kb")

    # Models
    embed_model: str = _env("EMBED_MODEL", "BAAI/bge-small-en-v1.5")  # ~130 MB, CPU-friendly
    claude_model: str = _env("CLAUDE_MODEL", "claude-sonnet-5-5")
    max_tokens: int = int(_env("MAX_TOKENS", "1500"))

    # Chunking / retrieval
    chunk_size: int = int(_env("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(_env("CHUNK_OVERLAP", "150"))
    top_k: int = int(_env("TOP_K", "5"))
    extensions: tuple[str, ...] = field(
        default_factory=lambda: tuple(
            _env("KB_EXTENSIONS", ".md,.mdx,.txt,.rst,.yaml,.yml").split(",")
        )
    )


settings = Settings()


@lru_cache
def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=settings.embed_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


@lru_cache
def get_vectorstore():
    from langchain_chroma import Chroma

    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=settings.collection,
        embedding_function=get_embeddings(),
        persist_directory=str(settings.chroma_dir),
        collection_metadata={"hnsw:space": "cosine"},
    )
